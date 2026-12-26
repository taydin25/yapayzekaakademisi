"""
Amaç: Müşterinin ayrılıp ayrılmayacağını tahmin etmek.
Kullanılan kütüphaneler:
NumPy ile veri oluşturuyoruz.
Pandas ile veriyi inceliyoruz.
Scikit-learn ile iki model eğitiyoruz.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Her çalıştırmada aynı 300 örnek müşteriyi oluşturalım.
rng = np.random.default_rng(42)
df = pd.DataFrame({
    "yas": rng.integers(18, 66, 300),
    "abonelik_ayi": rng.integers(1, 37, 300),
    "destek_sayisi": rng.integers(0, 7, 300),
    "uyelik": rng.choice(["Standart", "Premium"], 300)
})

# Örneğimizde çok destek isteyen ve yeni olan müşteriler daha sık ayrılıyor.
risk = 0.05 + 0.10 * df["destek_sayisi"] + 0.25 * (df["abonelik_ayi"] <= 6)
df["churn"] = (rng.random(300) < risk).astype(int)  # 0 kalır, 1 ayrılır

# 2. Veriyi inceleyelim. Bu örnekte eksik değer yok.
print(df.head())
print("Satır ve sütun sayısı:", df.shape)
print("Kalır (0) ve ayrılır (1):")
print(df["churn"].value_counts())
print("Eksik değerler:")
print(df.isna().sum())

# 3. İlk 6 ayındaki müşterileri yeni kabul edelim.
df["yeni_musteri"] = (df["abonelik_ayi"] <= 6).astype(int)

# 4. Üyelik tipini 0 ve 1 ile gösterelim.
df = pd.get_dummies(df, columns=["uyelik"], dtype=int)
X = df.drop(columns="churn")
y = df["churn"]

# 5. Sınıf oranlarını koruyarak %60 eğitim, %20 doğrulama ve %20 test ayıralım.
X_train, X_kalan, y_train, y_kalan = train_test_split(
    X, y, test_size=0.40, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_kalan, y_kalan, test_size=0.50, stratify=y_kalan, random_state=42
)

# 6. Ölçekleme için sadece eğitim verisini kullanalım.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# 7. İki modeli eğitelim ve doğrulama verisinde karşılaştıralım.
modeller = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}
puanlar = {}
for isim, model in modeller.items():
    model.fit(X_train, y_train)
    tahmin = model.predict(X_val)
    puanlar[isim] = f1_score(y_val, tahmin)
    print(isim, "doğrulama F1:", round(puanlar[isim], 3))

# 8. F1 puanı yüksek olan modeli test edelim.
en_iyi = max(puanlar, key=puanlar.get)
tahmin = modeller[en_iyi].predict(X_test)
print("Seçilen model:", en_iyi)
print("Confusion matrix:")
print(confusion_matrix(y_test, tahmin))
print("Accuracy:", round(accuracy_score(y_test, tahmin), 3))
print("Precision:", round(precision_score(y_test, tahmin), 3))
print("Recall:", round(recall_score(y_test, tahmin), 3))
print("F1:", round(f1_score(y_test, tahmin), 3))

# 9. Sonucu yorumu.
if en_iyi == "Logistic Regression":
    print("Logistic Regression daha iyi çıktı. Destek sayısı arttıkça risk düzenli artıyor.")
else:
    print("KNN daha iyi çıktı. Benzer müşterilerin davranışları da benzer olabilir.")
