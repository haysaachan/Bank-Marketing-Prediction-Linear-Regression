# =====================
# 1. IMPORT LIBRARY
# =====================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================
# 2. LOAD DATASET
# =====================

# Membaca dataset
df = pd.read_csv("bank-full.csv")

print("===== 5 DATA PERTAMA =====")
print(df.head())

# =====================
# 3. DATA UNDERSTANDING
# =====================

print("\n===== JUMLAH DATA DAN FITUR =====")
print("Shape Dataset :", df.shape)

print("\n===== INFORMASI DATASET =====")
print(df.info())
    
print("\n===== DISTRIBUSI TARGET y =====")
print(df['y'].value_counts())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DATA DUPLIKAT =====")
print("Jumlah data duplikat :", df.duplicated().sum())

# =====================
# MEMISAHKAN FITUR
# =====================

numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

categorical_features = df.select_dtypes(include=['object']).columns.tolist()

# Menghapus target dari fitur kategorikal
categorical_features.remove('y')

print("\n===== FITUR NUMERIK =====")
print(numerical_features)

print("\n===== FITUR KATEGORIKAL =====")
print(categorical_features)

# =====================
# 4. DATA PREPROCESSING
# =====================

# Encoding target
df['y'] = df['y'].map({'yes': 1, 'no': 0})

# Missing value numerik -> median
for col in numerical_features:
    df[col] = df[col].fillna(df[col].median())

# Missing value kategorikal -> modus
for col in categorical_features:
    df[col] = df[col].fillna(df[col].mode()[0])

# Menghapus data duplikat
print("\nJumlah data sebelum hapus duplikat :", df.shape)

df = df.drop_duplicates()

print("Jumlah data setelah hapus duplikat :", df.shape)

# =====================
# MEMISAHKAN FITUR DAN TARGET
# =====================

X = df.drop('y', axis=1)
y = df['y']

# =====================
# PREPROCESSING PIPELINE
# =====================

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# =====================
# SPLIT DATA
# =====================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n===== DATA TRAINING & TESTING =====")
print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)

# =====================
# 5. MODELING
# =====================

model = Pipeline([
    ('preprocessing', preprocessor),
    ('linear_regression', LinearRegression())
])

# Training model
model.fit(X_train, y_train)

# =====================
# PREDIKSI
# =====================

# Prediksi kontinu
pred_continuous = model.predict(X_test)

# Konversi menjadi kelas menggunakan threshold 0.5
pred_class = (pred_continuous >= 0.5).astype(int)

# =====================
# 6. EVALUASI MODEL
# =====================

accuracy = accuracy_score(y_test, pred_class)
precision = precision_score(y_test, pred_class)
recall = recall_score(y_test, pred_class)
f1 = f1_score(y_test, pred_class)

print("\n===== HASIL EVALUASI =====")
print("Accuracy  :", round(accuracy, 4))
print("Precision :", round(precision, 4))
print("Recall    :", round(recall, 4))
print("F1 Score  :", round(f1, 4))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, pred_class))

# =====================
# CONFUSION MATRIX
# =====================

cm = confusion_matrix(y_test, pred_class)

print("\n===== CONFUSION MATRIX =====")
print(cm)

# =====================
# VISUALISASI CONFUSION MATRIX
# =====================

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Pred No', 'Pred Yes'],
    yticklabels=['Actual No', 'Actual Yes']
)

plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')

# Simpan gambar confusion matrix
plt.savefig("confusion_matrix.png")

plt.show()

# =====================
# DISTRIBUSI TARGET y
# =====================

print("\n===== DISTRIBUSI TARGET y =====")
print(df['y'].value_counts())

# =====================
# PIE CHART DISTRIBUSI TARGET
# =====================

target_counts = df['y'].value_counts()

plt.figure(figsize=(5,5))

plt.pie(
    target_counts,
    labels=target_counts.index,
    autopct='%1.1f%%'
)

plt.title('Distribusi Target y')

# Simpan gambar pie chart
plt.savefig("piechart_target.png")

plt.show()

# =====================
# 7. ANALISIS HASIL
# =====================

print("\n===== ANALISIS =====")

print("""
1. Linear Regression sebenarnya lebih cocok untuk prediksi nilai kontinu,
   bukan klasifikasi.

2. Pada tugas ini, hasil prediksi diubah menjadi kelas menggunakan
   threshold 0.5.

3. Accuracy model cukup tinggi, tetapi recall masih rendah.
   Artinya model masih kurang baik dalam mendeteksi nasabah
   yang benar-benar berlangganan deposito.

4. Model lebih baik dalam memprediksi kelas 'tidak berlangganan'
   dibanding kelas 'berlangganan'.

5. Dataset bersifat tidak seimbang (imbalanced),
   karena jumlah kelas 'no' jauh lebih banyak dibanding 'yes'.

6. Model yang lebih cocok untuk kasus ini adalah:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - XGBoost
""")

# =====================
# 8. KESIMPULAN
# =====================

print("\n===== KESIMPULAN =====")

print("""
Linear Regression dapat digunakan untuk klasifikasi dengan bantuan
threshold, namun performanya kurang optimal.

Accuracy model cukup tinggi, tetapi recall dan F1-score masih rendah.
Karena itu, Logistic Regression lebih direkomendasikan
untuk kasus klasifikasi seperti prediksi deposito nasabah.
""")