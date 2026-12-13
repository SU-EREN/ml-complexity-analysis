"""
Ölçüm altyapısı: süre, peak bellek, enerji ve performans.

Her deneyde EĞİTİM (fit) ve TAHMİN (predict) aşamaları AYRI ayrı ölçülür ve
ölçüm İKİ GEÇİŞTE yapılır:

  GEÇİŞ 1 — Zaman + Enerji + Performans  (bellek izleme KAPALI)
  GEÇİŞ 2 — Peak bellek (tracemalloc)    (aynı veri, aynı seed, yeni bir model)

Neden iki geçiş? tracemalloc her bellek ayırmayı kaydettiği için kodu belirgin
şekilde yavaşlatır. Aynı anda ölçersek süre ve enerji değerleri şişer. Ayrı geçiş
ile her ölçüm kendi temiz ortamında yapılır.

1) ZAMAN  -> time.perf_counter()
   time.time() sistem saatidir (NTP düzeltmeleriyle zıplayabilir); perf_counter ise
   monoton ve yüksek çözünürlüklü bir sayaçtır, süre ölçmek için doğru araçtır.

2) BELLEK -> tracemalloc peak + model boyutu
   * peak_mem_mb: aşama süresince Python/NumPy tarafından ayrılan EN YÜKSEK ek bellek
     (çalışma belleği: kopyalanan diziler, ara matrisler, mesafe blokları...).
   * model_size_kb: eğitim bittikten sonra modelin KALICI boyutu (pickle ile).
   Neden süreç RSS'i (psutil) değil? Python/glibc serbest bırakılan belleği işletim
   sistemine hemen geri vermez; sonraki model aynı belleği yeniden kullanır ve RSS
   artmaz. Denemelerimizde RSS farkı tüm modellerde 0 çıktı. tracemalloc ise her
   aşamanın kendi ayırmalarını sayar ve platformdan (Windows/Linux/macOS) bağımsızdır.
   Kısıt (raporda belirtilmeli): scikit-learn'ün C seviyesinde doğrudan malloc ile
   ayırdığı bellek (ör. ağaç düğümleri) tracemalloc'ta görünmez; bu kalıcı yapı
   model_size_kb ile ayrıca ölçülür.

3) ENERJİ -> CodeCarbon (task API). Donanım sayacı (Intel RAPL) erişilebilirse onu,
   değilse CPU TDP'si × kullanım oranı tahminini kullanır. Bu aslında föydeki
   E = P_avg × T ilişkisinin uygulamasıdır. Hangi yöntemin kullanıldığı raporda
   belirtilmeli. Milisaniye süren aşamalarda enerji değeri ölçüm gürültüsüne yakındır.

4) PERFORMANS -> accuracy + macro precision/recall/F1 (7 sınıf, dengesiz veri ->
   macro ortalama her sınıfa eşit ağırlık verir).
"""
import pickle
import time
import tracemalloc

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

KWH_TO_JOULE = 3.6e6


def measure_time_energy(fn, tracker, task_name: str):
    """GEÇİŞ 1: Bir aşamanın süresini ve enerjisini ölçer.

    Sıralama önemli: enerji takibi dışta, zaman içte. Böylece perf_counter
    sadece fn()'in kendisini ölçer; araçların başlatma maliyeti süreye karışmaz.
    """
    tracker.start_task(task_name)
    t0 = time.perf_counter()
    output = fn()
    elapsed = time.perf_counter() - t0
    energy = tracker.stop_task()

    return output, {
        "time_s": elapsed,
        "energy_j": energy.energy_consumed * KWH_TO_JOULE,
        "cpu_energy_j": energy.cpu_energy * KWH_TO_JOULE,
        "ram_energy_j": energy.ram_energy * KWH_TO_JOULE,
    }


def measure_peak_memory(fn):
    """GEÇİŞ 2: Bir aşamada ayrılan en yüksek ek belleği (MB) ölçer."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    output = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return output, peak / 2**20


def run_single(model_factory, X_train, y_train, X_test, y_test, tracker,
               memory_pass: bool = True):
    """Bir modeli eğitir + test eder, tüm ölçümleri tek bir sözlükte döndürür.

    model_factory: her çağrıda YENİ (eğitilmemiş) bir model döndüren fonksiyon.
    Bellek geçişi için ikinci bir model gerekir; aynı modeli tekrar fit etmek
    önceki eğitimin kalıntılarını taşıyabilir.
    """
    row = {}

    # ---- GEÇİŞ 1: zaman + enerji ----
    model = model_factory()
    _, train = measure_time_energy(lambda: model.fit(X_train, y_train), tracker, "train")
    y_pred, infer = measure_time_energy(lambda: model.predict(X_test), tracker, "infer")
    for k, v in train.items():
        row[f"train_{k}"] = v
    for k, v in infer.items():
        row[f"infer_{k}"] = v

    # Tahmin başına ortalama gecikme (latency), milisaniye
    row["infer_latency_ms"] = infer["time_s"] / len(X_test) * 1000

    # Eğitilmiş modelin kalıcı boyutu. KNN'in tüm veriyi sakladığı (O(n·d)) burada görülür.
    row["model_size_kb"] = len(pickle.dumps(model)) / 1024

    # ---- Performans ----
    row["accuracy"] = accuracy_score(y_test, y_pred)
    row["precision_macro"] = precision_score(y_test, y_pred, average="macro", zero_division=0)
    row["recall_macro"] = recall_score(y_test, y_pred, average="macro", zero_division=0)
    row["f1_macro"] = f1_score(y_test, y_pred, average="macro", zero_division=0)
    del model

    # ---- GEÇİŞ 2: peak bellek ----
    if memory_pass:
        model = model_factory()
        _, row["train_peak_mem_mb"] = measure_peak_memory(lambda: model.fit(X_train, y_train))
        _, row["infer_peak_mem_mb"] = measure_peak_memory(lambda: model.predict(X_test))
        del model
    else:
        row["train_peak_mem_mb"] = float("nan")
        row["infer_peak_mem_mb"] = float("nan")

    return row
