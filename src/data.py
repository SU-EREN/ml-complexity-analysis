"""
Veri yükleme, sabit train/test bölme ve n boyutlu alt örnekleme.

Akış:
  1) Covertype'ın tamamı yüklenir (581.012 örnek, 54 özellik, 7 sınıf).
  2) Sabit seed ile 10.000 örneklik TEST seti ayrılır  -> hiç değişmez.
  3) Kalan kısım "train havuzu" olur.
  4) Her deneyde havuzdan n örnek, o deneyin seed'i ile çekilir.
  5) StandardScaler SADECE o n örneğe fit edilir, test setine yalnızca transform uygulanır
     (test verisinden bilgi sızmasın diye — data leakage önlemi).
"""
import numpy as np
from sklearn.datasets import fetch_covtype, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import SPLIT_SEED, TEST_SIZE


def load_dataset(synthetic: bool = False):
    """Tüm veriyi (X, y) olarak döndürür.

    synthetic=True: internet yoksa / kodu hızlı test etmek için Covertype ile
    aynı şekle sahip (54 özellik, 7 sınıf) yapay veri üretir. Rapordaki
    sonuçlar için MUTLAKA gerçek veri (synthetic=False) kullanılmalıdır.
    """
    if synthetic:
        X, y = make_classification(
            n_samples=130_000, n_features=54, n_informative=20,
            n_classes=7, n_clusters_per_class=2, random_state=SPLIT_SEED,
        )
        return X.astype(np.float64), y

    # İlk çağrıda internetten indirir (~11 MB), sonra ~/scikit_learn_data altında önbellekte tutar.
    X, y = fetch_covtype(return_X_y=True)
    return X.astype(np.float64), y


def split_fixed_test(X, y):
    """Sabit test setini ayırır. stratify=y -> sınıf oranları test setinde korunur."""
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_SEED
    )
    return X_pool, X_test, y_pool, y_test


def sample_train(X_pool, y_pool, n: int, seed: int):
    """Train havuzundan n örnek çeker (sınıf oranları korunarak)."""
    if n >= len(X_pool):
        return X_pool, y_pool
    X_n, _, y_n, _ = train_test_split(
        X_pool, y_pool, train_size=n, stratify=y_pool, random_state=seed
    )
    return X_n, y_n


def scale(X_train, X_test):
    """Scaler sadece train'e fit edilir; test'e aynı dönüşüm uygulanır.

    Not: Ağaç tabanlı modeller ölçeklemeye ihtiyaç duymaz, ama "karşılaştırılabilir
    preprocessing" şartı için tüm modellere aynı ön işleme uygulanır.
    """
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test)
