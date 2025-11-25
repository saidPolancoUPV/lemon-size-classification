import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE, ADASYN, KMeansSMOTE, SVMSMOTE, RandomOverSampler


class PrepareData:
    """Clase para preparar y validar datos de machine learning."""
    
    def __init__(self, data, features, target, random_state=42):
        """
        Inicializa PrepareData asegurando que data sea un DataFrame.
        
        Parameters
        ----------
        data : DataFrame, array-like, dict, o cualquier tipo convertible
            Datos de entrada a validar/convertir.
        features : list
            Lista de nombres de columnas para las características.
        target : str
            Nombre de la columna objetivo.
        random_state : int, default=42
            Semilla para reproducibilidad.
        """
        # Verificar si es DataFrame, si no, convertir
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)
        
        self.original_data = data
        self.features = features
        self.target = target
        self.random_state = random_state
        self.scaler = None

    
    def prepare(self, split=True, balance=False, standardize=False, 
                test_size=0.2, balance_strategy='smote', balance_ratio=0.2):
        """
        Prepara los datos aplicando los pasos configurados.
        
        Parameters
        ----------
        split : bool, default=True
            Si True, divide los datos en train/test.
        balance : bool, default=False
            Si True, balancea las clases usando la estrategia especificada.
        standardize : bool, default=False
            Si True, estandariza los datos.
        test_size : float, default=0.2
            Proporción de datos para test.
        balance_strategy : str, default='smote'
            Estrategia de balanceo. Opciones:
            - 'smote': SMOTE (Synthetic Minority Over-sampling)
            - 'adasyn': ADASYN (Adaptive Synthetic Sampling)
            - 'kmeans_smote': KMeans-SMOTE (Clustering-based)
            - 'random': Random Over Sampler
            - 'svm_smote': SVM-SMOTE (Support Vector Machine)
        balance_ratio : float, default=0.2
            Proporción de muestras a agregar a la clase minoritaria.
            
        Returns
        -------
        tuple
            Retorna (X_train, X_test, y_train, y_test) según configuración.
            Si no se divide: retorna (X, None, y, None)
        """
        # 1. Preprocesamiento básico
        data = self.original_data.copy()
        data.dropna(inplace=True)
        X = data[self.features]
        y = data[self.target]
        
        # 2. División de datos
        if split:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=self.random_state
            )
        else:
            X_train, X_test, y_train, y_test = X, None, y, None
        
        # 3. Balanceo de datos (solo si hay split)
        if balance and split:
            X_train, y_train = self._apply_balance(
                X_train, y_train, balance_strategy, balance_ratio
            )
        
        # 4. Estandarización
        if standardize:
            X_train, X_test = self._apply_standardization(X_train, X_test)
        
        return X_train, X_test, y_train, y_test

    
    def _apply_balance(self, X_train, y_train, strategy='smote', ratio=0.2):
        """
        Aplica balanceo a los datos de entrenamiento.
        
        Parameters
        ----------
        X_train : array-like
            Datos de entrenamiento.
        y_train : array-like
            Etiquetas de entrenamiento.
        strategy : str, default='smote'
            Estrategia de balanceo: 'smote', 'adasyn', 'kmeans_smote', 
            'random', 'svm_smote'.
        ratio : float, default=0.2
            Proporción de muestras a agregar a la clase minoritaria.
            
        Returns
        -------
        tuple
            (X_resampled, y_resampled) datos balanceados.
        """
        # Calcular estrategia de muestreo
        class_counts = y_train.value_counts()
        minority_class = class_counts.idxmin()
        minority_count = class_counts.min()
        
        samples_to_add = int(minority_count * ratio)
        target_count = minority_count + samples_to_add
        sampling_strategy = {minority_class: target_count}
        
        # Diccionario de estrategias disponibles
        strategies = {
            'smote': SMOTE,
            'adasyn': ADASYN,
            'kmeans_smote': KMeansSMOTE,
            'random': RandomOverSampler,
            'svm_smote': SVMSMOTE
        }
        
        strategy_lower = strategy.lower()
        
        if strategy_lower not in strategies:
            raise ValueError(
                f"Estrategia '{strategy}' no válida. "
                f"Opciones: {list(strategies.keys())}"
            )
        
        try:
            # Crear instancia del sampler
            sampler_class = strategies[strategy_lower]
            sampler = sampler_class(
                sampling_strategy=sampling_strategy, 
                random_state=self.random_state
            )
            
            # Aplicar balanceo
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
            return X_resampled, y_resampled
            
        except Exception as e:
            print(f"⚠️  Error al aplicar {strategy}: {str(e)}")
            print(f"   Retornando datos sin balancear")
            return X_train, y_train

    
    def _apply_standardization(self, X_train, X_test):
        """Aplica estandarización a los datos."""
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test) if X_test is not None else None
        
        return X_train_scaled, X_test_scaled

    
    def get_scaler(self):
        return self.scaler
