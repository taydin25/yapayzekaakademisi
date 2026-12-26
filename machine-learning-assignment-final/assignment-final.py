"""8×8 el yazısı görüntülerinden 0–9 arasındaki rakamı tahmin eder.
NumPy ve pandas ile veri hazırlama, scikit-learn ile sınıflandırma ve
Matplotlib ile görselleştirme yapılır. Python 3.12 ortamında sırasıyla
python -m pip install -r requirements.txt ve python main.py çalıştırın.
Tablolar ve grafikler aynı directory altında sonuclar a kaydedilir.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
OUT = Path(__file__).resolve().parent / "sonuclar"

def inspect_data(X, y):
    stats = X.describe().T
    stats["eksik"] = X.isna().sum()
    q1, q3 = stats["25%"], stats["75%"]
    margin = 1.5 * (q3 - q1)
    stats["IQR_disi"] = ((X < q1 - margin) | (X > q3 + margin)).sum()
    stats.to_csv(OUT / "piksel_istatistikleri.csv")
    print("İlk beş eğitim örneği:", X.join(y).head().to_string(), sep="\n")
    print("Girdi tipleri:", X.dtypes.value_counts().to_dict(), "Hedef:", y.dtype)
    print("Eğitim sınıf sayıları:", y.value_counts().sort_index().to_dict())
    print(stats.round(2).to_string())
    # Kenarda nadiren görülen çizgiler IQR dışına çıkabilir. Geçerli pikselleri koru.
    invalid = ((X < 0) | (X > 16)).sum().sum()
    print("IQR dışı hücre:", stats["IQR_disi"].sum(), "0–16 dışında:", invalid)
    if invalid:
        raise ValueError("Piksel aralığını kontrol edin.")


def features(values):
    images = values.reshape(-1, 8, 8)
    frame = pd.DataFrame(values, columns=[f"p{i}_{j}" for i in range(8) for j in range(8)])
    total = images.sum(axis=(1, 2))
    frame["toplam"] = total
    frame["merkez_payi"] = images[:, 2:6, 2:6].sum(axis=(1, 2)) / np.maximum(total, 1)
    upper = images[:, :4, :].sum(axis=(1, 2))
    frame["yogun_yari"] = np.select(
        [2 * upper > total, 2 * upper < total], ["üst", "alt"], default="eşit"
    )
    return frame


def pipeline(model):
    numeric = [f"p{i}_{j}" for i in range(8) for j in range(8)] + ["toplam", "merkez_payi"]
    transform = ColumnTransformer([
        ("sayisal", StandardScaler(), numeric),
        ("kategori", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["yogun_yari"])
    ])
    # Her CV turunda medyan, ölçek ve sabit sütunlar yeniden öğrenilir.
    return Pipeline([
        ("eksik", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("ozellik", FunctionTransformer(features)),
        ("donusum", transform),
        ("secim", VarianceThreshold()),
        ("model", model)
    ])


def scores(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}


def explain(model, X, y, baseline):
    """Aynı bölgedeki 4 pikseli birlikte karıştırıp makro F1 düşüşünü ölç."""
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(0, 8, 2):
        for j in range(0, 8, 2):
            cols = [f"pixel_{r}_{c}" for r in (i, i+1) for c in (j, j+1)]
            drops = []
            for _ in range(10):
                changed = X.copy()
                changed[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
                pred = model.predict(changed)
                drops.append(baseline - f1_score(y, pred, average="macro"))
            rows.append((i, j, np.mean(drops), np.std(drops)))
    table = pd.DataFrame(rows, columns=["satir", "sutun", "f1_dususu", "std"])
    table = table.sort_values("f1_dususu", ascending=False)
    print("En etkili 2×2 bölgelerin sol üst köşeleri (0 tabanlı):", table.head(3), sep="\n")
    table.to_csv(OUT / "bolge_onemi.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    X, y = load_digits(as_frame=True, return_X_y=True)
    print("Çok sınıflı sınıflandırma | hedef: target (0–9)")
    print("Hedef dahil boyut:", X.join(y).shape, "Eksik hücre:", X.join(y).isna().sum().sum())
    dev, test, yd, yt = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    train, val, yr, yv = train_test_split(dev, yd, test_size=0.25, stratify=yd, random_state=SEED)
    print("Eğitim / doğrulama / test:", len(train), len(val), len(test))
    inspect_data(train, yr)

    candidates = {
        "Logistic Regression": (LogisticRegression(max_iter=2000), {"model__C": [0.1, 1, 10]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED),
                          {"model__n_estimators": [100, 200], "model__max_depth": [12, None]}),
        "SVM (RBF)": (SVC(), {"model__C": [1, 5, 10], "model__gamma": ["scale", 0.005]})
    }
    results = {}
    for name, (estimator, _) in candidates.items():
        fitted = pipeline(estimator).fit(train, yr)
        results[name] = scores(yv, fitted.predict(val))
    comparison = pd.DataFrame.from_dict(results, orient="index").sort_values("f1_macro", ascending=False)
    print("Doğrulama sonuçları:", comparison.round(4), sep="\n")
    comparison.to_csv(OUT / "dogrulama.csv")
    winner = comparison.index[0]
    estimator, params = candidates[winner]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # Model ailesi seçildi. Arama ve otomatik yeniden eğitim için geliştirme verisini kullan.
    search = GridSearchCV(pipeline(estimator), params, scoring="f1_macro", cv=cv, error_score="raise")
    search.fit(dev, yd)
    pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score",
                                    "rank_test_score"]].to_csv(OUT / "arama.csv", index=False)
    print(winner, search.best_params_, "CV makro F1:", search.best_score_)
    best = search.best_estimator_
    names = best["donusum"].get_feature_names_out()
    print("Elenen sabit sütunlar:", names[~best["secim"].get_support()])

    # Test sonuçlarına bakarak model veya parametre değiştirmiyoruz.
    pred = best.predict(test)
    metrics = scores(yt, pred)
    matrix = confusion_matrix(yt, pred, labels=np.arange(10))
    print("Test:", metrics, "\nKarışıklık matrisi:\n", matrix)
    print(classification_report(yt, pred, digits=4, zero_division=0))
    pd.Series(metrics, name="deger").to_csv(OUT / "test.csv")
    pd.DataFrame({"gercek": yt, "tahmin": pred}).to_csv(OUT / "tahminler.csv", index_label="ornek")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(xlabel="Tahmin", ylabel="Gerçek rakam", title=f"{winner} | Test kümesi ({len(test)} örnek)")
    fig.tight_layout()
    fig.savefig(OUT / "matris.png", dpi=150)
    plt.close(fig)
    errors = np.flatnonzero(yt.to_numpy() != pred)
    if len(errors):
        nrows = (len(errors) + 3) // 4
        fig, axes = plt.subplots(nrows, 4, figsize=(8, 2.3 * nrows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, k in zip(axes.flat, errors):
            ax.imshow(test.iloc[k].to_numpy().reshape(8, 8), cmap="gray", vmin=0, vmax=16)
            ax.set_title(f"{yt.iloc[k]} → {pred[k]}")
        fig.suptitle("Yanlış sınıflandırılan rakamlar (gerçek → tahmin)")
        fig.tight_layout()
        fig.savefig(OUT / "hatalar.png", dpi=150)
        plt.close(fig)
    explain(best, test, yt, metrics["f1_macro"])

if __name__ == "__main__":
    main()
