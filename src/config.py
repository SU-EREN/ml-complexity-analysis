"""
Deney ayarları — tüm sabit kararlar tek yerde.

Grubun ortak kararları burada sabitlenir; böylece herkes aynı değerlere
bakar ve rapordaki "Experimental Setup" bölümü doğrudan bu dosyadan yazılabilir.
"""

# Veri bölme için sabit seed: test seti TÜM deneylerde aynı kalır (adil karşılaştırma).
SPLIT_SEED = 42

# Sabit test seti boyutu. Tüm modeller aynı 10.000 örnek üzerinde tahmin yapar,
# böylece inference süreleri birbiriyle doğrudan karşılaştırılabilir.
TEST_SIZE = 10_000

# Eğitim verisi boyutları (n). Ölçeklenme eğrileri bu noktalardan çizilir.
# Logaritmik aralıklı seçildi: log-log grafikte noktalar eşit dağılır.
TRAIN_SIZES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]

# Her konfigürasyon 5 kez tekrarlanır (föy: "mümkünse en az 5 kez").
# Seed hem alt örneklemeyi hem de modelin iç rastgeleliğini belirler.
SEEDS = [0, 1, 2, 3, 4]

# Karşılaştırılan modeller (models.py içindeki isimlerle aynı olmalı).
MODELS = ["LogisticRegression", "KNN", "DecisionTree", "RandomForest"]


# CodeCarbon için ülke kodu (karbon yoğunluğu hesabı için; enerji değerini etkilemez).
COUNTRY_ISO = "TUR"

# Çıktı dosyaları
RESULTS_CSV = "results/results.csv"
SYSTEM_INFO_JSON = "results/system_info.json"
FIGURES_DIR = "figures"
