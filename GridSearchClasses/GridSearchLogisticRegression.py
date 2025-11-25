import os
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib
from tqdm import tqdm
from contextlib import contextmanager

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



class GridSearchLogisticRegression:
    """
    Clase para optimización y evaluación completa de Logistic Regression
    con GridSearchCV, incluyendo reportes detallados y visualizaciones.
    """

    def __init__(self,
                 search_type='fast',
                 cv=5,
                 scoring='accuracy',
                 random_state=42,
                 output_dir='lr_model_outputs',
                 verbose=2):
        """
        Inicializa el optimizador de Logistic Regression.

        Args:
            search_type: Tipo de búsqueda ('lbfgs', 'liblinear', 'saga')
            cv: Número de folds para cross-validation
            scoring: Métrica a optimizar
            random_state: Semilla aleatoria
            output_dir: Directorio base para guardar resultados
            verbose: Nivel de verbosidad (0, 1, 2)
        """
        self.search_type = search_type
        self.cv = cv
        self.scoring = scoring
        self.random_state = random_state
        self.output_dir = output_dir
        self.verbose = verbose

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
        """Crea los directorios necesarios para guardar resultados."""
        self.dirs = {
            'base': self.output_dir,
            'models': os.path.join(self.output_dir, 'model_outputs'),
            'reports': os.path.join(self.output_dir, 'classification_reports'),
            'matrices': os.path.join(self.output_dir, 'confusion_matrices')
        }

        for dir_path in self.dirs.values():
            os.makedirs(dir_path, exist_ok=True)

    def _setup_search_params(self):
        """Configura los parámetros de búsqueda según el tipo seleccionado."""
        
        # Rangos de C
        c_range_fine = np.logspace(-2, 2, 9)
        c_range_coarse = np.logspace(-1, 2, 7)
        
        # Configuración base del estimador
        # n_jobs=1 para evitar sobrecarga con el paralelismo de GridSearchCV
        base_lr = LogisticRegression(random_state=self.random_state)
        base_estimator = OneVsRestClassifier(base_lr, n_jobs=1)

        configs = {
            'fast': {
                'estimator': base_estimator,
                'params': {
                    'estimator__solver': ['lbfgs'],
                    'estimator__C': [0.1, 1.0, 10.0],
                    'estimator__penalty': ['l2'],
                    'estimator__class_weight': [None, 'balanced'],
                    'estimator__max_iter': [500]
                }
            },
            'lbfgs': {
                'estimator': base_estimator,
                'params': {
                    'estimator__solver': ['lbfgs'],
                    'estimator__C': c_range_coarse,
                    'estimator__penalty': ['l2'],
                    'estimator__class_weight': [None, 'balanced'],
                    'estimator__max_iter': [5000]
                }
            },
            'liblinear': {
                'estimator': base_estimator,
                'params': {
                    'estimator__solver': ['liblinear'],
                    'estimator__C': c_range_coarse,
                    'estimator__penalty': ['l1', 'l2'],
                    'estimator__class_weight': [None, 'balanced'],
                    'estimator__max_iter': [5000]
                }
            },
            'saga': {
                'estimator': base_estimator,
                'params': [
                    {
                        'estimator__solver': ['saga'],
                        'estimator__C': c_range_fine,
                        'estimator__penalty': ['l1', 'l2'],
                        'estimator__class_weight': [None, 'balanced'],
                        'estimator__max_iter': [10000]
                    },
                    {
                        'estimator__solver': ['saga'],
                        'estimator__C': c_range_fine,
                        'estimator__penalty': ['elasticnet'],
                        'estimator__l1_ratio': [0.15, 0.5, 0.85],
                        'estimator__class_weight': [None, 'balanced'],
                        'estimator__max_iter': [10000]
                    }
                ]
            }
        }

        config = configs.get(self.search_type, configs['fast'])
        self.estimator = config['estimator']
        self.param_grid = config['params']

    def fit(self, X_train, y_train, scale_features=False):
        """
        Ajusta el modelo usando GridSearchCV.

        Args:
            X_train: Features de entrenamiento
            y_train: Etiquetas de entrenamiento
            scale_features: Si True, escala las features con StandardScaler

        Returns:
            self
        """
        # Escalar features si es necesario
        if scale_features:
            self.scaler = StandardScaler()
            self.X_train_scaled = self.scaler.fit_transform(X_train)
        else:
            self.X_train_scaled = X_train
            self.scaler = None

        # Configurar GridSearchCV
        self.grid_search = GridSearchCV(
            estimator=self.estimator,
            param_grid=self.param_grid,
            cv=self.cv,
            scoring=self.scoring,
            n_jobs=-1,
            verbose=self.verbose,
            return_train_score=True,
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
            warnings.filterwarnings('ignore', category=ConvergenceWarning)
            warnings.filterwarnings('ignore', category=FutureWarning)
            warnings.filterwarnings('ignore', message='.*max_iter.*')
            
            # Calcular total de iteraciones para la barra de progreso
            total_iterations = n_combinations * self.cv
            
            with tqdm_joblib(tqdm(desc="GridSearch Progress", total=total_iterations)):
                self.grid_search.fit(self.X_train_scaled, y_train)

        # Guardar mejor modelo
        self.best_model = self.grid_search.best_estimator_
        self.best_score = self.grid_search.best_score_
        self.best_params = self.grid_search.best_params_

        if self.verbose > 0:
            print("\n" + "="*60)
            print("RESULTADOS DE ENTRENAMIENTO")
            print("="*60)
            print(f"✅ Mejor puntuación CV: {self.grid_search.best_score_:.4f}")
            print(f"📊 Desviación estándar: {self.grid_search.cv_results_['std_test_score'][self.grid_search.best_index_]:.4f}")
            print(f"\n🎯 Mejores parámetros:")
            for param, value in self.grid_search.best_params_.items():
                print(f"   • {param}: {value}")

        return self