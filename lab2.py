import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

# ─────────────────────────────────────────────
# 1. Przygotowanie danych (tak samo jak w Lab 1)
# ─────────────────────────────────────────────
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
df = df[['Survived', 'Pclass', 'Sex', 'Age', 'Fare']]

df = df.drop_duplicates()
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

z_scores = np.abs(stats.zscore(df['Fare']))
df = df[z_scores < 3]

X = df.drop('Survived', axis=1)
y = df['Survived']

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 2. Porównanie modeli (brute-force)
# ─────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
    "Random Forest":       RandomForestClassifier(random_state=42),
    "SVM":                 CalibratedClassifierCV(SVC(random_state=42), ensemble=False),
    "kNN":                 KNeighborsClassifier(),
    "XGBoost":             XGBClassifier(eval_metric='logloss', random_state=42),
    "Naive Bayes":         GaussianNB(),
}

print("=" * 60)
print("PORÓWNANIE MODELI")
print("=" * 60)
print(f"{'Model':<22} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
print("-" * 60)

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = auc(fpr, tpr)

    results[name] = {
        "model": model, "acc": acc, "prec": prec,
        "rec": rec, "f1": f1, "auc": auc_score,
        "fpr": fpr, "tpr": tpr, "y_pred": y_pred
    }
    print(f"{name:<22} {acc:>6.4f} {prec:>6.4f} {rec:>6.4f} {f1:>6.4f} {auc_score:>6.4f}")

best_name = max(results, key=lambda n: results[n]["f1"])
print(f"\nNajlepszy model (wg F1-score): {best_name}")

# ─────────────────────────────────────────────
# 3. Dostrajanie hiperparametrów – Random Forest
# (wybrany do strojenia ze względu na wbudowaną
#  analizę istotności cech – feature_importances_)
# ─────────────────────────────────────────────
TUNED_MODEL_NAME = "Random Forest"

print("\n" + "=" * 60)
print(f"DOSTRAJANIE HIPERPARAMETRÓW: {TUNED_MODEL_NAME}")
print("=" * 60)

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth":    [None, 10, 20],
    "min_samples_split": [2, 5, 10],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=5, scoring="f1", n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)

print("Najlepsze parametry:", grid_search.best_params_)
best_model = grid_search.best_estimator_

# ─────────────────────────────────────────────
# 4. Szczegółowa ocena modelu po optymalizacji
# ─────────────────────────────────────────────
y_pred_opt  = best_model.predict(X_test_scaled)
y_prob_opt  = best_model.predict_proba(X_test_scaled)[:, 1]

acc_opt  = accuracy_score(y_test, y_pred_opt)
prec_opt = precision_score(y_test, y_pred_opt, zero_division=0)
rec_opt  = recall_score(y_test, y_pred_opt, zero_division=0)
f1_opt   = f1_score(y_test, y_pred_opt, zero_division=0)
fpr_opt, tpr_opt, _ = roc_curve(y_test, y_prob_opt)
auc_opt  = auc(fpr_opt, tpr_opt)
cm       = confusion_matrix(y_test, y_pred_opt)

print("\nWyniki po dostrojeniu:")
print(f"  Accuracy  : {acc_opt:.4f}")
print(f"  Precision : {prec_opt:.4f}")
print(f"  Recall    : {rec_opt:.4f}")
print(f"  F1-score  : {f1_opt:.4f}")
print(f"  AUC-ROC   : {auc_opt:.4f}")
print(f"  Macierz pomyłek:\n{cm}")

# ─────────────────────────────────────────────
# 5. Wizualizacje
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 5a. Macierz pomyłek
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["Nie przeżył", "Przeżył"],
            yticklabels=["Nie przeżył", "Przeżył"])
axes[0].set_xlabel("Przewidywana klasa")
axes[0].set_ylabel("Rzeczywista klasa")
axes[0].set_title(f"Macierz pomyłek – {TUNED_MODEL_NAME} (opt.)")

# 5b. Krzywe ROC wszystkich modeli
for name, r in results.items():
    axes[1].plot(r["fpr"], r["tpr"], label=f"{name} (AUC={r['auc']:.2f})")
axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("Krzywe ROC – porównanie modeli")
axes[1].legend(loc="lower right", fontsize=7)

# 5c. Istotność cech
importances   = best_model.feature_importances_
feature_names = X.columns
indices       = np.argsort(importances)[::-1]

axes[2].bar(range(len(feature_names)), importances[indices], align="center")
axes[2].set_xticks(range(len(feature_names)))
axes[2].set_xticklabels(feature_names[indices], rotation=45)
axes[2].set_xlabel("Cechy")
axes[2].set_ylabel("Istotność")
axes[2].set_title(f"Istotność cech – {TUNED_MODEL_NAME} (opt.)")

plt.tight_layout()
plt.savefig("lab2_wyniki.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# 6. Wnioski
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("WNIOSKI")
print("=" * 60)
print(f"1. Spośród 6 testowanych modeli najlepszy wynik F1 osiągnął {best_name}.")
print(f"2. Do strojenia wybrano {TUNED_MODEL_NAME} (wspiera analizę istotności cech).")
print(f"   Po dostrojeniu hiperparametrów (GridSearchCV, cv=5):")
print(f"     F1={f1_opt:.4f}, AUC={auc_opt:.4f}, Accuracy={acc_opt:.4f}")
print(f"3. Najważniejszą cechą klasyfikacyjną jest: {feature_names[indices[0]]}.")
print(f"4. Wysoka wartość AUC ({auc_opt:.4f}) wskazuje na dobrą zdolność")
print("   modelu do rozróżniania klas przy różnych progach decyzyjnych.")
print("5. Wyniki zapisano do pliku lab2_wyniki.png.")
