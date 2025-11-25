"""
Ejemplo de uso de la clase PrepareData optimizada.

Este script demuestra las diferentes configuraciones posibles.
"""

import pandas as pd
from DataClasses.PrepareData import PrepareData

# Datos de ejemplo
data = pd.DataFrame({
    'feature1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'feature2': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    'feature3': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'target': [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
})

features = ['feature1', 'feature2', 'feature3']
target = 'target'

# Inicializar PrepareData
prep = PrepareData(data, features, target, random_state=42)

print("=" * 60)
print("EJEMPLOS DE USO DE PrepareData")
print("=" * 60)

# Ejemplo 1: Solo split (configuración por defecto)
print("\n1️⃣  Solo división de datos (split=True)")
print("-" * 60)
X_train, X_test, y_train, y_test = prep.prepare()
print(f"✓ X_train shape: {X_train.shape}")
print(f"✓ X_test shape: {X_test.shape}")
print(f"✓ y_train shape: {y_train.shape}")
print(f"✓ y_test shape: {y_test.shape}")

# Ejemplo 2: Split + Standardize
print("\n2️⃣  División + Estandarización")
print("-" * 60)
X_train, X_test, y_train, y_test = prep.prepare(
    split=True, 
    standardize=True
)
print(f"✓ X_train shape: {X_train.shape}")
print(f"✓ X_test shape: {X_test.shape}")
print(f"✓ Datos estandarizados (media ≈ 0, std ≈ 1)")
print(f"  Media X_train: {X_train.mean():.4f}")
print(f"  Std X_train: {X_train.std():.4f}")

# Ejemplo 3: Split + Balance + Standardize (configuración completa)
print("\n3️⃣  División + Balanceo + Estandarización")
print("-" * 60)
X_train, X_test, y_train, y_test = prep.prepare(
    split=True,
    balance=True,
    standardize=True,
    test_size=0.2,
    balance_ratio=0.3
)
print(f"✓ X_train shape: {X_train.shape}")
print(f"✓ X_test shape: {X_test.shape}")
print(f"✓ y_train shape: {y_train.shape}")
print(f"✓ Distribución de clases después de balanceo:")
print(f"  {y_train.value_counts().to_dict()}")

# Ejemplo 4: Sin split (todos los datos)
print("\n4️⃣  Sin división (split=False)")
print("-" * 60)
X_train, X_test, y_train, y_test = prep.prepare(split=False)
print(f"✓ X_train shape: {X_train.shape}")
print(f"✓ X_test: {X_test}")
print(f"✓ y_train shape: {y_train.shape}")
print(f"✓ y_test: {y_test}")

# Ejemplo 5: Solo estandarización sin split
print("\n5️⃣  Solo estandarización sin división")
print("-" * 60)
X_train, X_test, y_train, y_test = prep.prepare(
    split=False,
    standardize=True
)
print(f"✓ X_train shape: {X_train.shape}")
print(f"✓ Datos estandarizados sin división")

print("\n" + "=" * 60)
print("✅ TODOS LOS EJEMPLOS COMPLETADOS")
print("=" * 60)
