"""
Script de prueba para verificar que GridSearchKNeighbors se importa correctamente.
"""

import sys
sys.path.insert(0, '/home/saidp/Devel/Python/limones_dagoberto')

print("=" * 60)
print("VERIFICACIÓN DE IMPORT")
print("=" * 60)

try:
    # Intento 1: Import desde el módulo
    from GridSearchClasses import GridSearchKNeighbors
    print("✅ Import exitoso: from GridSearchClasses import GridSearchKNeighbors")
    print(f"   Clase: {GridSearchKNeighbors}")
    print(f"   Nombre: {GridSearchKNeighbors.__name__}")
    
    # Intento 2: Import directo del archivo
    from GridSearchClasses.GridSearchKNeighbors import GridSearchKNeighbors as GSKN
    print("✅ Import exitoso: from GridSearchClasses.GridSearchKNeighbors import GridSearchKNeighbors")
    print(f"   Clase: {GSKN}")
    
    # Verificar que son la misma clase
    print(f"\n✅ Ambos imports apuntan a la misma clase: {GridSearchKNeighbors is GSKN}")
    
    # Crear una instancia de prueba
    print("\n" + "=" * 60)
    print("CREACIÓN DE INSTANCIA DE PRUEBA")
    print("=" * 60)
    
    gs = GridSearchKNeighbors(search_type='fast', cv=3, verbose=0)
    print(f"✅ Instancia creada exitosamente")
    print(f"   Tipo de búsqueda: {gs.search_type}")
    print(f"   CV folds: {gs.cv}")
    print(f"   n_jobs: {gs.n_jobs}")
    print(f"   Parámetros del grid: {gs.param_grid}")
    
    print("\n" + "=" * 60)
    print("✅ TODAS LAS VERIFICACIONES PASARON")
    print("=" * 60)
    
except ImportError as e:
    print(f"❌ Error de import: {e}")
    import traceback
    traceback.print_exc()
    
except Exception as e:
    print(f"❌ Error inesperado: {e}")
    import traceback
    traceback.print_exc()
