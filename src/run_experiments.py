"""
Ana deney döngüsü:  her n  ×  her seed  ×  her model  ->  results.csv'ye bir satır.

Çalıştırma (proje kök klasöründen):
    python src/run_experiments.py                 # tam deney, gerçek Covertype verisi
    python src/run_experiments.py --quick         # hızlı deneme (küçük n, 2 seed)
    python src/run_experiments.py --synthetic     # internetsiz test için yapay veri

Özellikler:
  * Her koşum biter bitmez CSV'ye yazılır -> program çökse bile veri kaybolmaz.
  * Tekrar çalıştırıldığında CSV'de zaten olan (model, n, seed) koşumları atlanır
    (resume). Sıfırdan başlamak için results.csv dosyasını silin.
  * Deney sırasında bilgisayarda başka ağır iş yapmayın; ölçümleri bozar.
"""
import argparse
import csv
import gc
import os
import sys
import time
import warnings

from codecarbon import OfflineEmissionsTracker
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

sys.path.insert(0, os.path.dirname(__file__))
import config  # noqa: E402
from data import load_dataset, sample_train, scale, split_fixed_test  # noqa: E402
from measure import run_single  # noqa: E402
from models import build_model  # noqa: E402
from sysinfo import save_system_info  # noqa: E402

# Büyük n'de LogisticRegression yakınsama uyarısı verebilir; çıktıyı kirletmesin.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def parse_args():
    p = argparse.ArgumentParser(description="ML zaman/bellek/enerji deneyleri")
    p.add_argument("--synthetic", action="store_true", help="Yapay veriyle çalış (sadece test için)")
    p.add_argument("--quick", action="store_true", help="Hızlı deneme: küçük n'ler, 2 seed")
    p.add_argument("--sizes", type=int, nargs="+", default=config.TRAIN_SIZES)
    p.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    p.add_argument("--models", nargs="+", default=config.MODELS)
    p.add_argument("--output", default=config.RESULTS_CSV)
    p.add_argument("--no-memory-pass", action="store_true",
                   help="Bellek geçişini atla (süreyi ~yarıya indirir, peak bellek ölçülmez)")
    return p.parse_args()


def already_done(path):
    """CSV'de tamamlanmış (model, n, seed) üçlülerini döndürür."""
    done = set()
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["model"], int(r["n"]), int(r["seed"])))
    return done


def append_row(path, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    if args.quick:
        args.sizes = [1_000, 2_000, 5_000]
        args.seeds = [0, 1]

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    info = save_system_info(config.SYSTEM_INFO_JSON)
    print("Sistem:", info["cpu"], "|", info["ram_total_gb"], "GB RAM |", info["os"])

    print("Veri yükleniyor...", "(YAPAY VERİ)" if args.synthetic else "(Covertype)")
    X, y = load_dataset(synthetic=args.synthetic)
    X_pool, X_test, y_pool, y_test = split_fixed_test(X, y)
    print(f"Toplam: {X.shape}, train havuzu: {X_pool.shape[0]}, sabit test: {X_test.shape[0]}")

    sizes = [n for n in args.sizes if n <= len(X_pool)]
    done = already_done(args.output)
    total = len(sizes) * len(args.seeds) * len(args.models)
    print(f"Toplam koşum: {total}  (zaten tamamlanmış: {len(done)})\n")

    # Tek bir enerji takipçisi açılır; her aşama ayrı bir "task" olarak ölçülür.
    # Offline mod: internete bağlanmadan çalışır.
    tracker = OfflineEmissionsTracker(
        country_iso_code=config.COUNTRY_ISO,
        save_to_file=False,
        log_level="error",
        measure_power_secs=1,
        tracking_mode="process",
    )
    tracker.start()

    # BLAS/OpenMP thread'leri 1'e sabitlenir: tüm modeller tek çekirdekte, adil koşulda.
    with threadpool_limits(limits=1):
        # Isınma (warm-up): ilk çağrıdaki kütüphane yükleme / önbellek etkileri
        # ilk ölçümü şişirmesin diye her model bir kez kayıt dışı çalıştırılır.
        Xw, yw = sample_train(X_pool, y_pool, 1_000, seed=999)
        Xw, Xtw = scale(Xw, X_test[:1000])
        for name in args.models:
            build_model(name, 0).fit(Xw, yw).predict(Xtw)

        i = 0
        for n in sizes:
            for seed in args.seeds:
                # Alt örnekleme + ölçekleme ölçüm DIŞINDA yapılır (tüm modeller için ortak).
                X_n, y_n = sample_train(X_pool, y_pool, n, seed)
                X_tr, X_te = scale(X_n, X_test)

                for name in args.models:
                    i += 1
                    if (name, n, seed) in done:
                        continue

                    gc.collect()  # önceki modelin belleği temizlensin -> daha temiz başlangıç
                    t_start = time.perf_counter()
                    metrics = run_single(
                        lambda: build_model(name, seed), X_tr, y_n, X_te, y_test, tracker,
                        memory_pass=not args.no_memory_pass,
                    )

                    row = {
                        "model": name, "n": n, "seed": seed,
                        "n_features": X_tr.shape[1], "n_test": X_te.shape[0],
                        "dataset": "synthetic" if args.synthetic else "covertype",
                        **metrics,
                    }
                    append_row(args.output, row)
                    print(
                        f"[{i:>3}/{total}] {name:<18} n={n:<7} seed={seed} | "
                        f"fit {metrics['train_time_s']:.3f}s  pred {metrics['infer_time_s']:.3f}s  "
                        f"F1 {metrics['f1_macro']:.3f}  ({time.perf_counter() - t_start:.1f}s)"
                    )

    tracker.stop()
    print(f"\nBitti. Sonuçlar: {args.output}")


if __name__ == "__main__":
    main()
