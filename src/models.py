"""
Karşılaştırılan modeller ve sabit hiperparametreleri.

Adil karşılaştırma kararları:
  * n_jobs=1  -> Tüm modeller TEK çekirdekte çalışır. Aksi halde Random Forest
                 paralelleşip haksız avantaj kazanır ve teorik karmaşıklıkla
                 kıyaslama bozulur. (BLAS thread'leri de run_experiments.py'de 1'e sabitlenir.)
  * random_state=seed -> Rastgelelik içeren modeller tekrarlanabilir.

Teorik beklentiler (n = örnek sayısı, d = özellik sayısı, c = sınıf sayısı,
k = komşu sayısı, T = ağaç sayısı, I = iterasyon sayısı, m = test örnek sayısı):

  Model                Eğitim                    Tahmin (m örnek)        Model belleği
  -------------------  ------------------------  ----------------------  ----------------
  LogisticRegression   O(I · n · d · c)          O(m · d · c)            O(d · c)
  KNN (brute)          O(1)  (sadece saklar)     O(m · n · d)            O(n · d)
  DecisionTree         O(n · d · log n)          O(m · derinlik)         O(düğüm) ≤ O(n)
  RandomForest         O(T · n · √d · log n)     O(m · T · derinlik)     O(T · düğüm)

Bu tablo, analyze.py'nin hesapladığı deneysel log-log eğimleriyle karşılaştırılır.
(Kişi B'nin kaynaklı teori tablosu raporda esas alınmalıdır.)
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def build_model(name: str, seed: int):
    if name == "LogisticRegression":
        # lbfgs: çok sınıflı (multinomial) problem için standart çözücü.
        # max_iter yüksek tutuldu ki büyük n'de yakınsama uyarısı azalsın.
        return LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)

    if name == "KNN":
        # algorithm="brute": teorik O(m·n·d) tahmin maliyetini net gözlemlemek için.
        # (kd-tree/ball-tree 54 boyutta zaten verimsizdir; "auto" da çoğunlukla brute seçer.)
        return KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=1)

    if name == "DecisionTree":
        # Derinlik sınırsız (varsayılan): ağaç n ile birlikte büyür.
        return DecisionTreeClassifier(random_state=seed)

    if name == "RandomForest":
        # 100 ağaç, her bölünmede √d özellik denenir (varsayılan max_features="sqrt").
        return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)

    raise ValueError(f"Bilinmeyen model: {name}")
