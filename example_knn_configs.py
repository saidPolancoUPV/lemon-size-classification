"""
Ejemplo comparativo de las 5 configuraciones de GridSearchKNeighbors.

Demuestra el uso de: fast, balanced, comprehensive, fine_tuned, production
"""

import sys
sys.path.insert(0, '/home/saidp/Devel/Python/limones_dagoberto')

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from GridSearchClasses import GridSearchKNeighbors

# Crear dataset sintético
print("=" * 70)
print("CREANDO DATASET DE PRUEBA")
print("=" * 70)

X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=8,
    n_redundant=2,
    n_classes=2,
    random_state=42,
    flip_y=0.1
)

# Dividir datos
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Dataset creado:")
print(f"  - Train: {X_train.shape}")
print(f"  - Test: {X_test.shape}")
print(f"  - Features: {X_train.shape[1]}")
print(f"  - Distribución de clases: {np.bincount(y_train)}")

# Configuraciones a probar
configs = [
    ('fast', 'Búsqueda Rápida'),
    ('balanced', 'Búsqueda Equilibrada'),
    ('production', 'Configuración de Producción'),
    # Descomentar para pruebas exhaustivas:
    # ('comprehensive', 'Búsqueda Exhaustiva'),
    # ('fine_tuned', 'Ajuste Fino'),
]

results = []

print("\n" + "=" * 70)
print("COMPARACIÓN DE CONFIGURACIONES")
print("=" * 70)

for config_name, config_desc in configs:
    print(f"\n{'─' * 70}")
    print(f"🔹 {config_desc.upper()} ({config_name})")
    print(f"{'─' * 70}")
    
    try:
        # Crear GridSearch con la configuración
        gs = GridSearchKNeighbors(
            search_type=config_name,
            cv=3,  # Reducido para ejemplo rápido
            scoring='accuracy',
            verbose=0
        )
        
        # Mostrar información del grid
        import numpy as np
        n_combinations = np.prod([len(v) for v in gs.param_grid.values()])
        print(f"📊 Configuración del grid:")
        print(f"   - Combinaciones: {n_combinations}")
        print(f"   - Parámetros: {list(gs.param_grid.keys())}")
        
        # Entrenar
        print(f"\n⏳ Entrenando...")
        import time
        start_time = time.time()
        
        gs.fit(X_train, y_train, scale_features=True)
        
        elapsed_time = time.time() - start_time
        
        # Resultados
        print(f"\n✅ Completado en {elapsed_time:.2f}s")
        print(f"   - Mejor score (CV): {gs.best_score:.4f}")
        print(f"   - Mejores parámetros:")
        for param, value in gs.best_params.items():
            print(f"      • {param}: {value}")
        
        # Guardar resultados
        results.append({
            'config': config_name,
            'description': config_desc,
            'combinations': n_combinations,
            'time': elapsed_time,
            'best_score': gs.best_score,
            'best_params': gs.best_params
        })
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

# Resumen comparativo
print("\n" + "=" * 70)
print("📊 RESUMEN COMPARATIVO")
print("=" * 70)

if results:
    df_results = pd.DataFrame(results)
    
    print(f"\n{'Configuración':<20} {'Combinaciones':<15} {'Tiempo (s)':<12} {'Score CV':<10}")
    print("─" * 70)
    
    for _, row in df_results.iterrows():
        print(f"{row['config']:<20} {row['combinations']:<15} {row['time']:<12.2f} {row['best_score']:<10.4f}")
    
    # Mejor configuración
    best_idx = df_results['best_score'].idxmax()
    best_config = df_results.loc[best_idx]
    
    print("\n" + "=" * 70)
    print("🏆 MEJOR CONFIGURACIÓN")
    print("=" * 70)
    print(f"Configuración: {best_config['config']}")
    print(f"Score: {best_config['best_score']:.4f}")
    print(f"Tiempo: {best_config['time']:.2f}s")
    print(f"Parámetros: {best_config['best_params']}")

print("\n" + "=" * 70)
print("✅ COMPARACIÓN COMPLETADA")
print("=" * 70)
print("\n💡 Recomendaciones:")
print("   1. Usa 'fast' para validación inicial")
print("   2. Usa 'balanced' para desarrollo")
print("   3. Usa 'production' para el modelo final")
print("   4. Usa 'comprehensive' solo si necesitas optimización máxima")
print("   5. Usa 'fine_tuned' para refinar después de encontrar región óptima")
