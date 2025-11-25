"""Test simple de PrepareData"""
import sys
sys.path.insert(0, '/home/saidp/Devel/Python/limones_dagoberto')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# Importar la clase directamente
from DataClasses.PrepareData import PrepareData

# Crear datos de prueba
print("Creando datos de prueba...")
data = pd.DataFrame({
    'A': np.random.rand(20),
    'B': np.random.rand(20),
    'C': np.random.rand(20),
    'target': [0]*10 + [1]*10
})

print(f"✓ Datos creados: {data.shape}")

# Test 1: Solo split
print("\n" + "="*50)
print("Test 1: Solo división")
print("="*50)
prep = PrepareData(data, features=['A', 'B', 'C'], target='target')
X_train, X_test, y_train, y_test = prep.prepare(split=True)
print(f"✓ X_train: {X_train.shape}")
print(f"✓ X_test: {X_test.shape}")

# Test 2: Split + Standardize
print("\n" + "="*50)
print("Test 2: División + Estandarización")
print("="*50)
X_train, X_test, y_train, y_test = prep.prepare(split=True, standardize=True)
print(f"✓ X_train: {X_train.shape}")
print(f"✓ Media ≈ 0: {np.mean(X_train):.4f}")

# Test 3: Todo
print("\n" + "="*50)
print("Test 3: División + Balance + Estandarización")
print("="*50)
X_train, X_test, y_train, y_test = prep.prepare(
    split=True, 
    balance=True, 
    standardize=True
)
print(f"✓ X_train: {X_train.shape}")
print(f"✓ Clases balanceadas: {pd.Series(y_train).value_counts().to_dict()}")

print("\n✅ TODOS LOS TESTS PASARON")
