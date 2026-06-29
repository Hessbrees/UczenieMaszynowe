import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from scipy import stats

# 1. Wybór zbioru danych i definicja problemu [cite: 153]
# Cel: Przewidywanie przeżycia pasażera (Survived - zmienna docelowa).
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# Wybieramy tylko kilka cech dla uproszczenia
df = df[['Survived', 'Pclass', 'Sex', 'Age', 'Fare']]

# 2. Przygotowanie danych [cite: 154]
# Usunięcie duplikatów [cite: 27, 31]
df = df.drop_duplicates()

# Obsługa braków danych (imputacja średnią dla wieku) [cite: 43, 54]
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Kodowanie zmiennych kategorycznych (Płeć: female -> 1, male -> 0) [cite: 69]
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Detekcja i usunięcie wartości odstających (Z-score dla opłaty - Fare) [cite: 58, 62, 68]
z_scores = np.abs(stats.zscore(df['Fare']))
df = df[z_scores < 3]

# Podział na cechy (X) i zmienną docelową (y)
X = df.drop('Survived', axis=1)
y = df['Survived']

# 3. Balansowanie zbioru danych przy użyciu SMOTE [cite: 95, 98, 155]
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# 4. Podział na zbiór treningowy (80%) i testowy (20%) [cite: 120, 121, 155]
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# 5. Skalowanie zmiennych numerycznych [cite: 78, 155]
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Zbudowanie modelu regresji logistycznej i predykcja [cite: 126, 144, 145, 156]
model = LogisticRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# Wyświetlenie pierwszych 10 predykcji
print("Pierwsze 10 predykcji na zbiorze testowym:")
print(y_pred[:10])
print("\nDokładność modelu (Accuracy):", model.score(X_test_scaled, y_test))
