"""
Ejemplo de uso de diferentes estrategias de balanceo en PrepareData.

Demuestra el uso de: SMOTE, ADASYN, KMeansSMOTE, RandomOverSampler, SVMSMOTE
"""

import sys
sys.path.insert(0, '/home/saidp/Devel/Python/limones_dagoberto')

import pandas as pd
import numpy as np
from DataClasses.PrepareData import PrepareData

# Crear datos desbalanceados de ejemplo
np.random.seed(42)
n_majority = 100
n_minority = 20

data = pd.DataFrame({
    'feature1': np.concatenate([
        np.random.randn(n_majority) + 2,
        np.random.randn(n_minority) - 2
    ]),
    'feature2': np.concatenate([
        np.random.randn(n_majority) + 1,
        np.random.randn(n_minority) - 1
    ]),
    'feature3': np.concatenate([
        np.random.randn(n_majority),
        np.random.randn(n_minority)
    ]),
    'target': [0] * n_majority + [1] * n_minority
})

features = ['feature1', 'feature2', 'feature3']
target = 'target'

print("=" * 70)
print("COMPARACIÓN DE ESTRATEGIAS DE BALANCEO")
print("=" * 70)
print(f"\n📊 Datos originales:")
print(f"   Clase 0: {n_majority} muestras")
print(f"   Clase 1: {n_minority} muestras")
print(f"   Ratio: {n_majority/n_minority:.2f}:1 (desbalanceado)")

# Inicializar PrepareData
prep = PrepareData(data, features, target, random_state=42)

# Lista de estrategias a probar
strategies = [
    ('smote', 'SMOTE (Synthetic Minority Over-sampling)'),
    ('adasyn', 'ADASYN (Adaptive Synthetic Sampling)'),
    ('kmeans_smote', 'KMeans-SMOTE (Clustering-based SMOTE)'),
    ('random', 'Random Over Sampler'),
    ('svm_smote', 'SVM-SMOTE (Support Vector Machine SMOTE)')
]

print("\n" + "=" * 70)
print("RESULTADOS POR ESTRATEGIA")
print("=" * 70)

for strategy_name, strategy_desc in strategies:
    print(f"\n{'─' * 70}")
    print(f"🔹 {strategy_desc}")
    print(f"{'─' * 70}")
    
    try:
        # Aplicar balanceo con la estrategia actual
        X_train, X_test, y_train, y_test = prep.prepare(
            split=True,
            balance=True,
            standardize=False,
            balance_strategy=strategy_name,
            balance_ratio=0.5  # Agregar 50% más de muestras a la clase minoritaria
        )
        
        # Contar clases después del balanceo
        class_counts = pd.Series(y_train).value_counts().sort_index()
        
        print(f"   ✓ Estrategia: {strategy_name}")
        print(f"   ✓ Train shape: {X_train.shape}")
        print(f"   ✓ Distribución después del balanceo:")
        for cls, count in class_counts.items():
            print(f"      - Clase {cls}: {count} muestras")
        
        # Calcular nuevo ratio
        if len(class_counts) == 2:
            ratio = class_counts.max() / class_counts.min()
            print(f"   ✓ Nuevo ratio: {ratio:.2f}:1")
        
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")

# Ejemplo con estandarización incluida
print("\n" + "=" * 70)
print("EJEMPLO COMPLETO: SMOTE + ESTANDARIZACIÓN")
print("=" * 70)

X_train, X_test, y_train, y_test = prep.prepare(
    split=True,
    balance=True,
    standardize=True,
    balance_strategy='smote',
    balance_ratio=0.5
)

print(f"\n✓ Pipeline completo aplicado:")
print(f"   1. División train/test")
print(f"   2. Balanceo con SMOTE")
print(f"   3. Estandarización")
print(f"\n✓ Resultados finales:")
print(f"   - X_train shape: {X_train.shape}")
print(f"   - X_test shape: {X_test.shape}")
print(f"   - Datos estandarizados (media ≈ 0): {np.mean(X_train):.4f}")
print(f"   - Distribución de clases: {pd.Series(y_train).value_counts().to_dict()}")

print("\n" + "=" * 70)
print("✅ DEMOSTRACIÓN COMPLETADA")
print("=" * 70)
