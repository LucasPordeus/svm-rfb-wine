
"""
Experimento de pré-processamento com StandardScaler
Modelo: SVM (SVC kernel RBF)
Dataset: Wine
Compara COM e SEM padronização.
"""

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# =============================
# 1. Carregar dataset WINE
# =============================

wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target
print(X.head())

# =============================
# 2. Dividir em treino e teste
# =============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# -----------------------------
# Função para treinar e avaliar
# -----------------------------
def avaliar(modelo, X_train, X_test, y_train, y_test, desc=""):
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)

    print("\n" + "="*80)
    print(f"RESULTADOS — {desc}")
    print("="*80)

    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"Precision (macro): {precision_score(y_test, pred, average='macro'):.4f}")
    print(f"Recall (macro): {recall_score(y_test, pred, average='macro'):.4f}")
    print(f"F1-score (macro): {f1_score(y_test, pred, average='macro'):.4f}")

    print("\nRelatório de Classificação:")
    print(classification_report(y_test, pred, target_names=wine.target_names))


# =============================
# 3. SVM SEM SCALE
# =============================

svm_no_scale = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)

avaliar(
    svm_no_scale,
    X_train,
    X_test,
    y_train,
    y_test,
    desc="SVM (RBF) SEM StandardScaler"
)

# =============================
# 4. SVM COM SCALE
# =============================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm_scale = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)

avaliar(
    svm_scale,
    X_train_scaled,
    X_test_scaled,
    y_train,
    y_test,
    desc="SVM (RBF) COM StandardScaler"
)
