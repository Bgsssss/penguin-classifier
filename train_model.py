"""Training Palmer Penguins mengikuti CRISP-DM. Jalankan: python train_model.py"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
NUM = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CAT = ["island", "sex"]
COLORS = {"Adelie": "#C25A00", "Chinstrap": "#7B3FA0", "Gentoo": "#0B6B70"}


def load_data():
    local = ROOT / "penguins.csv"
    df = pd.read_csv(local if local.exists() else URL)
    df["sex"] = df["sex"].str.title()
    df.to_csv(local, index=False)
    return df


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=130, bbox_inches="tight")
    plt.close("all")


def run_eda(df):
    print("Ukuran:", df.shape)
    print(df.dtypes, "\nMissing:\n", df.isna().sum(), sep="")
    print(df["species"].value_counts())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.flat, NUM):
        sns.histplot(df, x=col, hue="species", palette=COLORS, element="step", ax=ax)
    save("distribusi.png")
    sns.heatmap(df[NUM].corr(), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1)
    save("korelasi.png")
    sns.pairplot(df, vars=NUM, hue="species", palette=COLORS)
    save("pairplot.png")


def build_pipeline(model):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric, NUM), ("cat", categorical, CAT)])
    return Pipeline([("prep", prep), ("model", model)])


CANDIDATES = {
    "Logistic Regression": (LogisticRegression(max_iter=5000),
                            {"model__C": [0.01, 0.1, 1, 10, 100]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
                      {"model__n_estimators": [100, 300],
                       "model__max_depth": [None, 4, 8],
                       "model__min_samples_leaf": [1, 3]}),
    "Support Vector Machine (SVC)": (SVC(probability=True, random_state=42),
                                     {"model__C": [0.1, 1, 10, 100],
                                      "model__kernel": ["linear", "rbf"],
                                      "model__gamma": ["scale", 0.1]}),
}


def main():
    FIG.mkdir(exist_ok=True)
    df = load_data()
    run_eda(df)
    X, y = df[NUM + CAT], df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows, searches, reports = [], {}, []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, (model, grid)) in zip(axes, CANDIDATES.items()):
        gs = GridSearchCV(build_pipeline(model), grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        gs.fit(X_train, y_train)
        pred = gs.predict(X_test)
        searches[name] = gs
        i = gs.best_index_
        rows.append({
            "Algoritma": name,
            "Accuracy": accuracy_score(y_test, pred),
            "F1-Score": f1_score(y_test, pred, average="macro"),
            "CV Score 5-Fold": f"{gs.best_score_:.4f} ± {gs.cv_results_['std_test_score'][i]:.4f}",
        })
        reports.append(
            f"{name}\nParameter: {gs.best_params_}\n"
            f"F1 weighted: {f1_score(y_test, pred, average='weighted'):.4f}\n"
            f"{classification_report(y_test, pred, digits=4)}")
        ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    save("confusion_matrix.png")

    # Model dipilih dari CV data latih, supaya data uji tetap jadi penilaian akhir.
    best = max(searches, key=lambda n: searches[n].best_score_)
    for row in rows:
        row["Status"] = "Best Model (Selected)" if row["Algoritma"] == best else "Tuned with GridSearchCV"
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "model_comparison.csv", index=False)
    (ROOT / "classification_report.txt").write_text("\n".join(reports), encoding="utf-8")

    table.set_index("Algoritma")[["Accuracy", "F1-Score"]].plot.barh(
        figsize=(9, 3.5), color=["#0B5C66", "#8A99A6"])
    plt.xlim(0, 1.05)
    plt.ylabel("")
    plt.legend(loc="lower left")
    save("perbandingan.png")

    model = searches[best].best_estimator_
    imp = permutation_importance(model, X_test, y_test, scoring="f1_macro",
                                 n_repeats=30, random_state=42)
    pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh(
        figsize=(9, 3.5), color="#0B5C66")
    plt.xlabel("Penurunan F1 macro saat fitur diacak")
    save("feature_importance.png")

    joblib.dump(model, ROOT / "best_penguin_model.joblib")
    top = table[table["Algoritma"] == best].iloc[0]
    info = {"name": best, "accuracy": top["Accuracy"], "f1": top["F1-Score"],
            "cv_f1": searches[best].best_score_, "n_test": len(y_test)}
    (ROOT / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
