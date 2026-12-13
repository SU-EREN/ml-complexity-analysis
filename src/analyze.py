"""
Sonuç analizi: results.csv -> özet tablolar + grafikler + deneysel karmaşıklık üsleri.

Çalıştırma:
    python src/analyze.py                         # results/results.csv kullanır
    python src/analyze.py --input results/x.csv

Üretilenler:
  results/summary.csv            her (model, n) için mean ± std (tüm metrikler)
  results/summary_table.tex      en büyük n için LaTeX tablosu (rapora doğrudan girer)
  results/empirical_slopes.csv   log-log eğimleri (deneysel karmaşıklık üssü)
  figures/*.png / *.pdf          ölçeklenme eğrileri ve trade-off grafikleri

DENEYSEL KARMAŞIKLIK ÜSSÜ (log-log eğimi):
  Süre T(n) ≈ c · n^k  ise  log T = log c + k · log n
  yani log-log düzlemde bu bir doğrudur ve EĞİMİ k'dir.
  k ≈ 1 -> doğrusal, k ≈ 2 -> karesel, k ≈ 0 -> n'den bağımsız.
  Bu k değerleri models.py'deki teorik tabloyla karşılaştırılır.
  Not: küçük n'lerde sabit maliyetler (fonksiyon çağrısı, bellek ayırma) baskındır,
  bu yüzden eğim sadece n >= SLOPE_MIN_N noktalarından hesaplanır.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import config  # noqa: E402

SLOPE_MIN_N = 5_000

# Grafikte gösterilecek metrikler: (sütun, eksen etiketi)
SCALING_PLOTS = [
    ("train_time_s", "Training time (s)"),
    ("infer_time_s", "Inference time (s, 10k test samples)"),
    ("train_peak_mem_mb", "Peak memory during training (MB)"),
    ("infer_peak_mem_mb", "Peak memory during inference (MB)"),
    ("train_energy_j", "Training energy (J)"),
    ("infer_energy_j", "Inference energy (J)"),
    ("model_size_kb", "Model size (KB)"),
    ("f1_macro", "Macro F1-score"),
]

# Log-log eğimi hesaplanacak maliyet metrikleri
SLOPE_METRICS = ["train_time_s", "infer_time_s", "train_energy_j",
                 "infer_energy_j", "model_size_kb", "train_peak_mem_mb"]

MARKERS = {"LogisticRegression": "o", "KNN": "s", "DecisionTree": "^", "RandomForest": "D"}


def summarize(df):
    """Her (model, n) için mean ve std; föy tek koşuma dayalı yorum istemiyor."""
    metric_cols = [c for c in df.columns
                   if c not in ("model", "n", "seed", "dataset", "n_features", "n_test")]
    agg = df.groupby(["model", "n"])[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["runs"] = df.groupby(["model", "n"]).size()
    return agg.reset_index()


def empirical_slopes(summary):
    """Her model ve metrik için log(metrik) ~ log(n) doğrusunun eğimi ve R²."""
    rows = []
    for model, g in summary.groupby("model"):
        g = g[g["n"] >= SLOPE_MIN_N]
        for m in SLOPE_METRICS:
            y = g[f"{m}_mean"].to_numpy()
            x = g["n"].to_numpy()
            ok = y > 0
            if ok.sum() < 2:
                continue
            lx, ly = np.log10(x[ok]), np.log10(y[ok])
            k, b = np.polyfit(lx, ly, 1)
            pred = k * lx + b
            ss_res = ((ly - pred) ** 2).sum()
            ss_tot = ((ly - ly.mean()) ** 2).sum()
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            rows.append({"model": model, "metric": m, "slope_k": round(k, 3),
                         "r2": round(r2, 3), "points": int(ok.sum())})
    return pd.DataFrame(rows)


def plot_scaling(summary, col, ylabel, out_dir, log=True):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for model, g in summary.groupby("model"):
        ax.errorbar(g["n"], g[f"{col}_mean"], yerr=g[f"{col}_std"],
                    marker=MARKERS.get(model, "o"), capsize=3, label=model, linewidth=1.5)
    ax.set_xscale("log")
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("Training set size n")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"scaling_{col}.{ext}"), dpi=200)
    plt.close(fig)


def plot_tradeoff(summary, x_col, x_label, out_dir):
    """En büyük n'de: maliyet (x) vs performans (y). Sol-üst köşe = ucuz ve başarılı."""
    n_max = summary["n"].max()
    g = summary[summary["n"] == n_max]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for _, r in g.iterrows():
        ax.errorbar(r[f"{x_col}_mean"], r["f1_macro_mean"],
                    xerr=r[f"{x_col}_std"], yerr=r["f1_macro_std"],
                    marker=MARKERS.get(r["model"], "o"), capsize=3, markersize=8,
                    label=r["model"], linestyle="none")
    ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Macro F1-score")
    ax.set_title(f"Performance vs. cost (n = {n_max:,})", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"tradeoff_{x_col}.{ext}"), dpi=200)
    plt.close(fig)


def latex_table(summary, path):
    """En büyük n için rapora girecek mean ± std tablosu (IEEE şablonuna uygun)."""
    n_max = summary["n"].max()
    g = summary[summary["n"] == n_max]
    cols = [("train_time_s", "Train (s)", 3), ("infer_time_s", "Infer (s)", 3),
            ("train_peak_mem_mb", "Mem (MB)", 1), ("train_energy_j", "E$_{train}$ (J)", 2),
            ("infer_energy_j", "E$_{infer}$ (J)", 2), ("f1_macro", "F1", 3)]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Results at $n={n_max:,}$ (mean $\pm$ std over {int(g['runs'].iloc[0])} runs)}}",
        r"\label{tab:results}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\hline",
        "Model & " + " & ".join(c[1] for c in cols) + r" \\",
        r"\hline",
    ]
    for _, r in g.iterrows():
        cells = [f"{r[f'{c}_mean']:.{p}f} $\\pm$ {r[f'{c}_std']:.{p}f}" for c, _, p in cols]
        lines.append(f"{r['model']} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=config.RESULTS_CSV)
    p.add_argument("--figures", default=config.FIGURES_DIR)
    args = p.parse_args()

    df = pd.read_csv(args.input)
    os.makedirs(args.figures, exist_ok=True)
    out_dir = os.path.dirname(args.input) or "."

    summary = summarize(df)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    slopes = empirical_slopes(summary)
    slopes.to_csv(os.path.join(out_dir, "empirical_slopes.csv"), index=False)

    for col, label in SCALING_PLOTS:
        plot_scaling(summary, col, label, args.figures, log=(col != "f1_macro"))

    plot_tradeoff(summary, "train_energy_j", "Training energy (J, log)", args.figures)
    plot_tradeoff(summary, "train_time_s", "Training time (s, log)", args.figures)
    plot_tradeoff(summary, "infer_time_s", "Inference time (s, log)", args.figures)

    latex_table(summary, os.path.join(out_dir, "summary_table.tex"))

    # Konsola kısa özet
    print("Koşum sayısı:", len(df), "| Modeller:", ", ".join(sorted(df["model"].unique())))
    print("\nDeneysel karmaşıklık üsleri (log-log eğimi, n >= %d):" % SLOPE_MIN_N)
    if not slopes.empty:
        print(slopes.pivot(index="model", columns="metric", values="slope_k").to_string())
    print(f"\nTablolar: {out_dir}/   Grafikler: {args.figures}/")


if __name__ == "__main__":
    main()
