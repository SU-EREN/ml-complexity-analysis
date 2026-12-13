# ML Modellerinde Zaman, Bellek, Enerji ve Performans Karmaşıklığının Deneysel Analizi

CSE303 / BYM303 / MEK351 Algoritma Analizi — Ders Projesi (Konu 1: Machine Learning)

Bu proje, dört klasik sınıflandırma algoritmasını (Logistic Regression, KNN, Decision Tree,
Random Forest) aynı veri seti üzerinde **eğitim/tahmin süresi, peak bellek, enerji tüketimi
ve sınıflandırma başarısı** açısından karşılaştırır ve ölçülen değerlerin veri büyüklüğü (n)
ile nasıl ölçeklendiğini teorik karmaşıklıkla kıyaslar.

## Kurulum

```bash
python -m venv venv
# Windows: venv\Scripts\activate     Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

Tüm komutlar **proje kök klasöründen** çalıştırılır.

```bash
# 1) Önce hızlı deneme (birkaç dakika) — her şey çalışıyor mu?
python src/run_experiments.py --quick --output results/quick_test.csv

# 2) Tam deney (bilgisayara göre ~30-60 dk). Çalışırken başka ağır iş yapmayın!
python src/run_experiments.py

# 3) Analiz: tablolar + grafikler + deneysel karmaşıklık üsleri
python src/analyze.py
```

* İlk çalıştırmada Covertype veri seti internetten indirilir (~11 MB) ve önbelleğe alınır.
* Deney yarıda kalırsa aynı komutu tekrar çalıştırın: tamamlanmış koşumlar atlanır.
* Sıfırdan başlamak için `results/results.csv` dosyasını silin.
* `--synthetic` bayrağı internetsiz kod testi içindir; **rapordaki sonuçlar için kullanmayın.**

## Dosya yapısı

| Dosya | Görevi |
|---|---|
| `src/config.py` | Tüm sabit kararlar: veri boyutları, seed'ler, test boyutu, modeller |
| `src/data.py` | Veri yükleme, sabit test seti, n boyutlu alt örnekleme, ölçekleme |
| `src/models.py` | Modeller, hiperparametreler ve teorik karmaşıklık tablosu |
| `src/measure.py` | Ölçüm altyapısı: süre, enerji, peak bellek, model boyutu, metrikler |
| `src/sysinfo.py` | Donanım/yazılım bilgisinin kaydı |
| `src/run_experiments.py` | Ana deney döngüsü: n × seed × model → `results/results.csv` |
| `src/analyze.py` | Mean ± std özetleri, LaTeX tablosu, log-log eğimleri, grafikler |

## Çıktılar

| Dosya | İçerik |
|---|---|
| `results/results.csv` | Her koşumun ham ölçümleri (bir satır = bir model × n × seed) |
| `results/system_info.json` | CPU, RAM, OS, kütüphane sürümleri |
| `results/summary.csv` | Her (model, n) için mean ve std |
| `results/summary_table.tex` | En büyük n için rapora hazır LaTeX tablosu |
| `results/empirical_slopes.csv` | Deneysel karmaşıklık üsleri (log-log eğimleri) |
| `figures/scaling_*.png/pdf` | n'ye göre süre, bellek, enerji, model boyutu, F1 eğrileri |
| `figures/tradeoff_*.png/pdf` | Performans–maliyet trade-off grafikleri |

---

## Deney Düzeni (Methodology bölümü için notlar)

**Veri seti:** Covertype (UCI / scikit-learn `fetch_covtype`) — 581.012 örnek, 54 sayısal
özellik, 7 sınıf (orman örtüsü türü). Sınıflar dengesiz.

**Bölme:** Sabit seed (42) ile stratified olarak 10.000 örneklik **sabit test seti** ayrılır;
tüm modeller ve tüm n değerleri aynı test seti üzerinde değerlendirilir. Kalan örnekler
train havuzunu oluşturur.

**Veri boyutları:** n ∈ {1k, 2k, 5k, 10k, 20k, 50k, 100k}; her n için havuzdan stratified
alt örnek çekilir.

**Tekrar:** Her (model, n) konfigürasyonu 5 farklı seed (0–4) ile tekrarlanır; seed hem
alt örneklemeyi hem de modelin iç rastgeleliğini belirler. Sonuçlar mean ± std olarak raporlanır.

**Ön işleme:** StandardScaler yalnızca train alt örneğine fit edilir, test setine sadece
transform uygulanır (data leakage önlemi). Karşılaştırılabilirlik için tüm modellere aynı
ön işleme uygulanır. Ön işleme süresi ölçüme dahil değildir.

**Modeller ve hiperparametreler:**
* Logistic Regression — lbfgs, max_iter=1000
* KNN — k=5, brute-force arama
* Decision Tree — derinlik sınırsız (varsayılan)
* Random Forest — 100 ağaç, max_features=√d

**Adil donanım koşulu:** Tüm modeller tek çekirdekte çalıştırılır (`n_jobs=1` ve
`threadpoolctl` ile BLAS/OpenMP thread'leri 1'e sabitlenir). Böylece paralelleşme farkları
karşılaştırmayı bozmaz ve ölçümler teorik (seri) karmaşıklıkla doğrudan kıyaslanabilir.
Her modelin ilk çalıştırması ısınma (warm-up) olarak yapılır ve kaydedilmez.

**Ölçümler (eğitim ve tahmin ayrı ayrı):**
* *Zaman:* `time.perf_counter()` (monoton, yüksek çözünürlüklü sayaç).
* *Enerji:* CodeCarbon (offline, process tracking). Intel RAPL erişilebilirse donanım
  sayacından, değilse CPU TDP × kullanım oranı tahmininden hesaplanır (E = P_avg × T).
  Çok kısa (ms) aşamalarda enerji değerleri ölçüm gürültüsüne yakındır.
* *Peak bellek:* `tracemalloc` ile **ayrı bir geçişte** ölçülür (tracemalloc kodu
  yavaşlattığı için süre/enerji ölçümüne karışmaması amacıyla). C seviyesindeki doğrudan
  malloc ayırmaları (ör. ağaç düğümleri) tracemalloc'ta görünmediği için modelin kalıcı
  boyutu ayrıca `pickle` ile ölçülür (`model_size_kb`).
  Süreç RSS'i (psutil) denenmiş, ancak Python/glibc belleği işletim sistemine geri
  vermediğinden RSS farkı tüm modellerde ~0 çıkmış ve kullanılmamıştır.
* *Performans:* Accuracy, macro precision, macro recall, macro F1 (dengesiz 7 sınıf).

**Deneysel karmaşıklık üssü:** T(n) ≈ c·n^k varsayımıyla log T = log c + k·log n olur;
log-log düzlemdeki doğrunun eğimi k, deneysel karmaşıklık üssüdür. Küçük n'lerde sabit
maliyetler baskın olduğu için eğim n ≥ 5.000 noktalarından hesaplanır.

**Donanım:** `results/system_info.json` dosyasında. GPU kullanılmamıştır.
