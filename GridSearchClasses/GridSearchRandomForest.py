import os
import warnings
import numpy as np
from joblib import parallel_backend

from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from contextlib import contextmanager
import joblib


@contextmanager
def tqdm_joblib(tqdm_object):
    """Context manager to patch joblib to report into tqdm progress bar"""
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


class GridSearchRandomForest:
    def __init__(self, search_type, cv=5, scoring="accuracy", random_state=42, output_dir="rf_model_outputs", verbose=1, n_jobs=-1):
        self.search_type = search_type
        self.cv = cv
        self.scoring = scoring
        self.random_state = random_state
        self.output_dir = output_dir
        self.verbose = verbose
        self.n_jobs = n_jobs

        # Atributos que se llenarán después del fit
        self.grid_search = None
        self.best_model = None
        self.best_score = None
        self.scaler = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.y_pred = None
        self.metrics = {}
        self.best_params = None

        # Crear directorios de salida
        self._create_output_dirs()

        # Configurar parámetros según tipo de búsqueda
        self._setup_search_params()

    def _create_output_dirs(self):
        self.dirs = {
            'base': self.output_dir,
            'models': os.path.join(self.output_dir, 'model_outputs'),
            'reports': os.path.join(self.output_dir, 'classification_reports'),
            'matrices': os.path.join(self.output_dir, 'confusion_matrices')
        }

        for dir_path in self.dirs.values():
            os.makedirs(dir_path, exist_ok=True)

    def _setup_search_params(self):
        """
        Configura los parámetros de búsqueda según el tipo especificado.
        
        Tipos de búsqueda disponibles:
        - 'fast': Búsqueda rápida con parámetros básicos (~24 combinaciones)
        - 'balanced': Búsqueda equilibrada con más opciones (~432 combinaciones)
        - 'comprehensive': Búsqueda exhaustiva para mejor rendimiento (~2,160 combinaciones)
        - 'fine_tuned': Ajuste fino con rangos específicos (~384 combinaciones)
        - 'production': Configuración optimizada para producción (~144 combinaciones)
        """
        configs = {
            # Búsqueda rápida: ideal para pruebas iniciales
            'fast': {
                'estimator': RandomForestClassifier(random_state=self.random_state, n_jobs=self.n_jobs),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5],
                    'max_features': ['sqrt', 'log2']
                }
            },
            
            # Búsqueda balanceada: buen equilibrio tiempo/rendimiento
            'balanced': {
                'estimator': RandomForestClassifier(random_state=self.random_state, n_jobs=self.n_jobs),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, 30, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2'],
                    'bootstrap': [True, False]
                }
            },
            
            # Búsqueda comprehensiva: exploración exhaustiva
            'comprehensive': {
                'estimator': RandomForestClassifier(random_state=self.random_state, n_jobs=self.n_jobs),
                'params': {
                    'n_estimators': [100, 200, 300, 500],
                    'max_depth': [10, 20, 30, 50, None],
                    'min_samples_split': [2, 5, 10, 20],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None],
                    'bootstrap': [True, False],
                    'criterion': ['gini', 'entropy'],
                    'class_weight': [None, 'balanced']
                }
            },
            
            # Ajuste fino: para optimización después de encontrar región óptima
            'fine_tuned': {
                'estimator': RandomForestClassifier(random_state=self.random_state, n_jobs=self.n_jobs),
                'params': {
                    'n_estimators': [150, 200, 250, 300],
                    'max_depth': [15, 20, 25, 30],
                    'min_samples_split': [5, 10, 15],
                    'min_samples_leaf': [2, 3, 4],
                    'max_features': ['sqrt', 'log2'],
                    'bootstrap': [True]
                }
            },
            
            # Producción: configuración optimizada basada en mejores prácticas
            'production': {
                'estimator': RandomForestClassifier(random_state=self.random_state, n_jobs=self.n_jobs),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [20, 30, None],
                    'min_samples_split': [5, 10],
                    'min_samples_leaf': [2, 4],
                    'max_features': ['sqrt'],
                    'class_weight': [None, 'balanced']
                }
            }
        }

        config = configs.get(self.search_type, configs['fast'])
        self.estimator = config['estimator']
        self.param_grid = config['params']

    def fit(self, X_train, y_train, scale_features=False):

        if scale_features:
            self.scaler = StandardScaler()
            self.scaler.fit(X_train)
            X_train = self.scaler.transform(X_train)
        else:
            X_train = X_train
            self.scaler = None
        
        # configura GridSearchCV
        self.grid_search = GridSearchCV(
            estimator=self.estimator,
            param_grid=self.param_grid,
            cv=self.cv,
            n_jobs=1,  # RF ya usa n_jobs internamente
            verbose=self.verbose,
            scoring=self.scoring,
            refit=True,
            error_score='raise'
        )

        # Calcular número de combinaciones
        if isinstance(self.param_grid, list):
            n_combinations = sum(np.prod([len(v) if isinstance(v, (list, np.ndarray)) else 1
                                        for v in grid.values()]) for grid in self.param_grid)
        else:
            n_combinations = np.prod([len(v) if isinstance(v, (list, np.ndarray)) else 1
                                       for v in self.param_grid.values()])

        if self.verbose > 0:
            print("="*60)
            print(f"OPTIMIZACIÓN: {self.search_type.upper()}")
            print("="*60)
            print(f"Total de combinaciones: {n_combinations}")
            print(f"Cross-validation: {self.cv}-fold")
            print(f"Métrica: {self.scoring}")
            print("-"*60)

        # Entrenar
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", message='.*max_iter.*')

        # calcular total de iteraciones para la barra de progreso
        total_iter = n_combinations * self.cv

        with tqdm_joblib(tqdm(desc="GridSearch Progress", total=total_iter)):
            self.grid_search.fit(X_train, y_train)
            
        # Guardar el mejor modelo
        self.best_model = self.grid_search.best_estimator_
        self.best_score = self.grid_search.best_score_
        self.best_params = self.grid_search.best_params_

        if self.verbose > 0:
            print("="*60)
            print("MEJOR MODELO:")
            print("="*60)
            print(f"Mejor puntuación: {self.best_score}")
            print(f"Mejores parámetros: {self.best_params}")
            print("="*60)

        return self
