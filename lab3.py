import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats

# Wczytanie zbioru danych (Medical Cost Personal Datasets)
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

# --- 1. Definicja problemu ---
# Cel: Przewidywanie kosztów ubezpieczenia (zmienna 'charges') na podstawie cech objaśniających
# (wiek, płeć, BMI, dzieci, palacz, region).

# --- 2. Przygotowanie danych ---
# Usunięcie duplikatów
df = df.drop_duplicates()

# Obsługa braków danych (profilaktycznie wypełniamy medianą dla cechy 'bmi')
df['bmi'] = df['bmi'].fillna(df['bmi'].median())

# Detekcja i usunięcie wartości odstających (Z-score dla BMI)
z_scores = np.abs(stats.zscore(df['bmi']))
df = df[z_scores < 3]

# Kodowanie zmiennych kategorycznych (One-Hot Encoding dla płci, palacza i regionu)
# dtype=int wymagany w pandas 3.x, gdzie domyślnie zwracane są kolumny bool
df = pd.get_dummies(df, drop_first=True, dtype=int)

# Podział na macierz cech (X) i zmienną docelową (y)
X = df.drop('charges', axis=1)
y = df['charges']

# --- 3. Podział zbioru i inżynieria cech ---
# Zbiór treningowy i testowy (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Skalowanie zmiennych (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 4. Benchmarkowy model regresji liniowej ---
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Predykcja
y_pred = model.predict(X_test_scaled)

# --- 5. Ewaluacja modelu ---
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("--- WYNIKI MODELU BENCHMARKOWEGO ---")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.4f}")
