import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ─────────────────────────────────────────────
# 1. Przygotowanie danych (identyczne jak Lab 3)
# ─────────────────────────────────────────────
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

df = df.drop_duplicates()
df['bmi'] = df['bmi'].fillna(df['bmi'].median())

z_scores = np.abs(stats.zscore(df['bmi']))
df = df[z_scores < 3]

df = pd.get_dummies(df, drop_first=True, dtype=int)

X = df.drop('charges', axis=1)
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

feature_names = X.columns.tolist()

# ─────────────────────────────────────────────
# 2. Pomocnicza funkcja metryk
# ─────────────────────────────────────────────
def evaluate(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    if label:
        print(f"\n{'─'*40}")
        print(f"  {label}")
        print(f"{'─'*40}")
        print(f"  MAE:  {mae:>12.2f}")
        print(f"  MSE:  {mse:>12.2f}")
        print(f"  RMSE: {rmse:>12.2f}")
        print(f"  R²:   {r2:>12.4f}")
        print(f"  MAPE: {mape:>11.2f}%")
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MAPE": mape}

# ─────────────────────────────────────────────
# 3. Porównanie modeli (bez strojenia)
# ─────────────────────────────────────────────
print("\n======================================")
print("  PORÓWNANIE MODELI BAZOWYCH")
print("======================================")

models = {
    "Linear Regression":  LinearRegression(),
    "SVR":                SVR(kernel='rbf'),
    "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost":            XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
    "kNN":                KNeighborsRegressor(n_neighbors=5),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    results[name] = evaluate(y_test, y_pred, label=name)

# ─────────────────────────────────────────────
# 4. K-fold Cross-Validation (5-fold) dla każdego modelu
# ─────────────────────────────────────────────
print("\n======================================")
print("  K-FOLD CROSS-VALIDATION (k=5)")
print("======================================")

X_all_scaled = scaler.fit_transform(X)   # skalujemy cały zbiór dla CV
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    cv_scores = cross_val_score(model, X_all_scaled, y, cv=kf,
                                scoring='neg_mean_absolute_error')
    print(f"  {name:<22} MAE CV: {-cv_scores.mean():>9.2f} ± {cv_scores.std():>7.2f}")

# ─────────────────────────────────────────────
# 5. Identyfikacja najlepszego modelu (wg R²)
# ─────────────────────────────────────────────
best_name = max(results, key=lambda n: results[n]["R2"])
print(f"\n>> Najlepszy model: {best_name}  (R² = {results[best_name]['R2']:.4f})")

# ─────────────────────────────────────────────
# 6. Dostrajanie hiperparametrów najlepszego modelu
# ─────────────────────────────────────────────
print("\n======================================")
print(f"  GRID SEARCH – {best_name}")
print("======================================")

param_grids = {
    "Random Forest": {
        "n_estimators":     [100, 200, 300],
        "max_depth":        [None, 5, 10, 15],
        "min_samples_split":[2, 5, 10],
        "max_features":     ["sqrt", "log2"],
    },
    "XGBoost": {
        "n_estimators":     [100, 200, 300],
        "max_depth":        [3, 5, 7],
        "learning_rate":    [0.05, 0.1, 0.2],
        "subsample":        [0.7, 1.0],
        "colsample_bytree": [0.7, 1.0],
    },
    "SVR": {
        "C":       [0.1, 1, 10, 100],
        "epsilon": [0.1, 0.5, 1.0],
        "kernel":  ["rbf", "linear"],
    },
    "kNN": {
        "n_neighbors": [3, 5, 7, 10, 15],
        "metric":      ["euclidean", "manhattan"],
        "weights":     ["uniform", "distance"],
    },
    "Linear Regression": {},   # brak hiperparametrów
}

if best_name in param_grids and param_grids[best_name]:
    base_model = models[best_name]
    grid = GridSearchCV(
        base_model,
        param_grids[best_name],
        cv=5,
        scoring='neg_mean_absolute_error',
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train_scaled, y_train)
    print(f"\n  Najlepsze parametry: {grid.best_params_}")

    best_model = grid.best_estimator_
else:
    best_model = models[best_name]

# ─────────────────────────────────────────────
# 7. Ewaluacja najlepszego modelu po strojeniu
# ─────────────────────────────────────────────
y_pred_best = best_model.predict(X_test_scaled)
residuals   = y_test.values - y_pred_best

print("\n======================================")
print(f"  WYNIKI PO STROJENIU – {best_name}")
print("======================================")
evaluate(y_test, y_pred_best, label=f"{best_name} (po Grid Search)")

# ─────────────────────────────────────────────
# 8. Wizualizacja wyników
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle(f"Lab 4 – Analiza modelu: {best_name}", fontsize=14, fontweight='bold')

# --- 8.1 Porównanie R² modeli ---
ax = axes[0, 0]
names = list(results.keys())
r2_vals = [results[n]["R2"] for n in names]
bars = ax.barh(names, r2_vals, color='steelblue')
ax.bar_label(bars, fmt='%.4f', padding=3)
ax.set_xlabel("R² Score")
ax.set_title("Porównanie R² modeli (bez strojenia)")
ax.set_xlim(0, 1.05)

# --- 8.2 Porównanie RMSE modeli ---
ax = axes[0, 1]
rmse_vals = [results[n]["RMSE"] for n in names]
bars = ax.barh(names, rmse_vals, color='salmon')
ax.bar_label(bars, fmt='%.0f', padding=3)
ax.set_xlabel("RMSE")
ax.set_title("Porównanie RMSE modeli (bez strojenia)")

# --- 8.3 Rzeczywiste vs Przewidywane ---
ax = axes[0, 2]
ax.scatter(y_test, y_pred_best, alpha=0.4, color='steelblue', s=20)
lims = [min(y_test.min(), y_pred_best.min()),
        max(y_test.max(), y_pred_best.max())]
ax.plot(lims, lims, 'r--', linewidth=1.5, label='Idealne dopasowanie')
ax.set_xlabel("Wartości rzeczywiste")
ax.set_ylabel("Wartości przewidywane")
ax.set_title("Rzeczywiste vs Przewidywane")
ax.legend()

# --- 8.4 Reszty vs Przewidywane (homoskedastyczność) ---
ax = axes[1, 0]
ax.scatter(y_pred_best, residuals, alpha=0.4, color='darkorange', s=20)
ax.axhline(0, color='red', linestyle='--', linewidth=1.5)
ax.set_xlabel("Wartości przewidywane")
ax.set_ylabel("Reszty")
ax.set_title("Reszty vs Przewidywane")

# --- 8.5 Histogram reszt ---
ax = axes[1, 1]
ax.hist(residuals, bins=30, color='mediumseagreen', edgecolor='white')
ax.axvline(0, color='red', linestyle='--', linewidth=1.5)
ax.set_xlabel("Reszty")
ax.set_ylabel("Liczba obserwacji")
ax.set_title("Rozkład reszt")

# --- 8.6 QQ-plot reszt (normalność) ---
ax = axes[1, 2]
(osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
ax.plot(osm, osr, 'o', alpha=0.4, markersize=4, color='mediumpurple')
ax.plot(osm, slope * np.array(osm) + intercept, 'r-', linewidth=1.5)
ax.set_xlabel("Kwantyle teoretyczne")
ax.set_ylabel("Kwantyle próby")
ax.set_title("QQ-plot reszt (normalność)")

plt.tight_layout()
plt.savefig("d:/ProjektyPython/UczeniemaszZad1/lab4_wyniki.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# 9. Analiza istotności cech (modele drzewiaste)
# ─────────────────────────────────────────────
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    idx = np.argsort(importances)[::-1]

    fig2, ax2 = plt.subplots(figsize=(9, 5))
    ax2.bar(range(len(importances)), importances[idx], color='teal')
    ax2.set_xticks(range(len(importances)))
    ax2.set_xticklabels([feature_names[i] for i in idx], rotation=30, ha='right')
    ax2.set_ylabel("Ważność cechy")
    ax2.set_title(f"Istotność cech – {best_name}")
    plt.tight_layout()
    plt.savefig("d:/ProjektyPython/UczeniemaszZad1/lab4_feature_importance.png", dpi=150)
    plt.show()

    print("\n======================================")
    print("  ISTOTNOŚĆ CECH")
    print("======================================")
    for i in idx:
        print(f"  {feature_names[i]:<25} {importances[i]:.4f}")

elif best_name == "Linear Regression":
    coefs = best_model.coef_
    idx = np.argsort(np.abs(coefs))[::-1]

    fig2, ax2 = plt.subplots(figsize=(9, 5))
    ax2.bar(range(len(coefs)), coefs[idx], color='teal')
    ax2.set_xticks(range(len(coefs)))
    ax2.set_xticklabels([feature_names[i] for i in idx], rotation=30, ha='right')
    ax2.set_ylabel("Współczynnik regresji")
    ax2.set_title("Współczynniki – Linear Regression")
    plt.tight_layout()
    plt.savefig("d:/ProjektyPython/UczeniemaszZad1/lab4_feature_importance.png", dpi=150)
    plt.show()

# ─────────────────────────────────────────────
# 10. Test normalności reszt (Shapiro-Wilk, próba <5000)
# ─────────────────────────────────────────────
sample = residuals[:5000] if len(residuals) > 5000 else residuals
stat, p_val = stats.shapiro(sample)
print(f"\n  Shapiro-Wilk: statystyka={stat:.4f}, p-value={p_val:.4f}")
if p_val > 0.05:
    print("  -> Reszty mają rozkład normalny (p > 0.05)")
else:
    print("  -> Reszty NIE mają rozkładu normalnego (p ≤ 0.05)")

# ─────────────────────────────────────────────
# 11. Wnioski
# ─────────────────────────────────────────────
print("\n======================================")
print("  WNIOSKI")
print("======================================")
best_r2   = results[best_name]["R2"]
best_rmse = results[best_name]["RMSE"]
tuned_r2   = r2_score(y_test, y_pred_best)
tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred_best))

print(f"  Model bazowy ({best_name}):  R²={best_r2:.4f}, RMSE={best_rmse:.2f}")
print(f"  Model po strojeniu:           R²={tuned_r2:.4f}, RMSE={tuned_rmse:.2f}")
improvement = (tuned_r2 - best_r2) / max(abs(best_r2), 1e-9) * 100
print(f"  Poprawa R² po Grid Search:   {improvement:+.2f}%")
print(f"\n  Najlepsza metoda ogólna:     {best_name}")
print("  Benchmark (Lin. Reg.) R²:   ", f"{results['Linear Regression']['R2']:.4f}")
