# ===================== 1) IMPORTS =====================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import f1_score, precision_score, recall_score

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)



# ===================== 2) CARGA DE DATOS =====================
# Opción A: si ya tienes 'df' en el entorno, se usará tal cual.
# Opción B: define CSV_PATH para cargar desde un archivo.
# Requisitos: TARGET_COLUMN debe existir en df.

# Cargar el dataset desde el archivo CSV que subiste
file_path = 'Data/tallas_features3.csv'
df = pd.read_csv(file_path, delimiter=',')





# Preprocesamiento básico: eliminar filas con datos faltantes
df.dropna(inplace=True)

print("--- Primeras 5 filas del dataset ---")
print(df.head())

print(f"\nDataset limpio. Total de muestras: {len(df)}")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
from imblearn.over_sampling import SMOTE


# Suponiendo que 'df' ya está definido
# 'X' son las columnas que usaremos para predecir (features)
features = ['area_px','eje_mayor_px', 'eje_menor_px', 'relacion_ab', 'rel_cabo_sobre_radio']
X = df[features]

# 'y' es la columna que queremos predecir (la etiqueta de clase)
y = df['etiqueta']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print("Split listo.")
print("Train:", X_train.shape, "Test:", X_test.shape)

# --- Balanceo SOLO con datos de entrenamiento ---
# Identificar la clase minoritaria
class_counts = y_train.value_counts()
minority_class = class_counts.idxmin()
minority_count = class_counts.min()

# Calcular la cantidad de muestras a añadir (20% de la clase minoritaria)
#samples_to_add = int(minority_count * 0.5)
samples_to_add = int(minority_count * 0.0)

# Calcular el número de muestras objetivo para la clase minoritaria
target_minority_count = minority_count + samples_to_add

# Crear el dictionary para SMOTE solo para la clase minoritaria
sampling_strategy = {minority_class: target_minority_count}


smote = SMOTE(random_state=RANDOM_STATE, sampling_strategy=sampling_strategy)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print("SMOTE aplicado en TRAIN (solo a la clase minoritaria).")
print("Conteos post-SMOTE:", y_train_resampled.value_counts().to_dict())

# --- Estandarización consistente ---
# Ajustar con X_train_resampled y transformar tanto train como test
scaler = StandardScaler()
X_train_resampled_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

print("Estandarización realizada. Listo para entrenar.")

from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score

# --- Lista de clasificadores y grids (balanceo ya hecho; usa X_train_resampled_scaled / X_test_scaled) ---
classifiers = [

    # LR con saga + elasticnet (requiere l1_ratio)
    {
        "name": "Logistic regression",
        "estimator": OneVsRestClassifier(
            LogisticRegression(max_iter=5000, random_state=42, solver="liblinear")
        ),
        "params": {
            "estimator__C": [ 3.0, 5.0, 7.0, 10.0, 11.0, 27.0, 46.0, 83.0, 91.0 ],
            "estimator__penalty": ["l1", "l2"],  # saga soporta las tres
        },
    },
    {
        "name": "K-Nearest Neighbors (KNN)",
        "estimator": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        },
    },
    {
        "name": "Support Vector Machine (SVM)",
        "estimator": SVC(probability=True, random_state=42),
        "params": {
            "C": [0.001, 0.01, 0.1, 1.0, 3.0, 5.0, 7.0, 10.0],
            "gamma": ["scale", "auto"],
            "kernel": ["rbf", "poly"],
        },
    },
    {
        "name": "Random Forest (RF)",
        "estimator": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [None, 5, 10, 15, 20],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
        },
    },
    {
        "name": "Gradient Boosting (GB)",
        "estimator": GradientBoostingClassifier(random_state=42),
        "params": {
            "n_estimators": [50, 100, 150, 200],
            "learning_rate": [0.05, 0.1, 0.005],
            "max_depth": [3, 5, 7],   # valores razonables
            "subsample": [0.8, 1.0],
        },
    },
    {
        "name": "Multi-Layer Perceptron (MLP)",
        "estimator": MLPClassifier(max_iter=100, random_state=42),
        "params": {
            "hidden_layer_sizes": [(50, 50,50,50,50,50,50)], # Different hidden layer architectures
            "activation": ['relu', 'tanh'], # Activation functions
            "solver": ['adam', 'sgd'], # Optimizers
            "alpha": [0.0001, 0.001, 0.01], # Regularization parameter
            "learning_rate": ['constant', 'adaptive'], # Learning rate schedules
        },
    },
    {
        "name": "Decision Tree (DT)",
        "estimator": DecisionTreeClassifier(random_state=42),
        "params": {
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 1, 2, 3, 5, 10, 15],
            "min_samples_leaf": [1, 2, 4, 8, 16],
        },
    },
]

from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import numpy as np # Import numpy

# Crear directorios para guardar los resultados si no existen
if not os.path.exists("model_outputs"):
    os.makedirs("model_outputs")
if not os.path.exists("confusion_matrices"):
    os.makedirs("confusion_matrices")
if not os.path.exists("classification_reports"):
    os.makedirs("classification_reports")

best_name = None
best_score = -np.inf
best_clf = None

for config in classifiers:
    name = config["name"]
    estimator = config["estimator"]
    params = config["params"]

    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=params,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
        error_score="raise"
    )

    try:
        # Entrenar con el set balanceado y escalado
        grid_search.fit(X_train_resampled_scaled, y_train_resampled)

        print(f"\n>>> {name}")
        print(f"🏆 Mejor score CV = {grid_search.best_score_:.4f}")
        print(f"⚙️  Mejores parámetros = {grid_search.best_params_}")

        # Evaluar en test con el mejor modelo de este clasificador
        best_model_local = grid_search.best_estimator_
        y_pred_local = best_model_local.predict(X_test_scaled)

        acc_local = accuracy_score(y_test, y_pred_local)
        print(f"🎯 Accuracy en test = {acc_local:.4f}")

        # === Reporte de clasificación ===
        #report = classification_report(y_test, y_pred_local)
        report = classification_report(y_test, y_pred_local,labels=[0,1, 2, 3,4,5])

        report_dict = classification_report(y_test, y_pred_local, output_dict=True)

        print("📋 Reporte de clasificación en test:")
        print(report)
        # Guardar reporte de clasificación
        report_filename = os.path.join("classification_reports", f"{name}_classification_report.txt")
        with open(report_filename, "w") as f:
            f.write(report)

        import pandas as pd
        df_report = pd.DataFrame(report_dict).transpose()
        matrix_metrics = df_report[['precision', 'recall', 'f1-score']]

        print("Classification Report (Matrix Format):")
        print(matrix_metrics)


        # Micro-averaged F1-score
        micro_f1 = f1_score(y_test, y_pred_local, average='micro')
        print(f"Micro-averaged F1-score: {micro_f1}")

        macro_f1 = f1_score(y_test, y_pred_local, average='macro')
        print(f"Macro-averaged F1-score: {macro_f1}")

        # Micro-averaged Precision
        micro_precision = precision_score(y_test, y_pred_local, average='micro')
        print(f"Micro-averaged Precision: {micro_precision}")

        # Micro-averaged Precision
        macro_precision = precision_score(y_test, y_pred_local, average='macro')
        print(f"Macro-averaged Precision: {macro_precision}")


        # Micro-averaged Recall
        micro_recall = recall_score(y_test, y_pred_local, average='micro')
        print(f"Micro-averaged Recall: {micro_recall}")

        macro_recall = recall_score(y_test, y_pred_local, average='macro')
        print(f"Macro-averaged Recall: {macro_recall}")


        # Overall Accuracy (will be equal to micro-averaged scores in this case)
        #accuracy = accuracy_score(y_test, y_pred_local)
        #print(f"Overall Accuracy: {accuracy}")




        



        # === Matriz de confusión ===
        cm = confusion_matrix(y_test, y_pred_local)
        #class_labels = ['Class A', 'Class B', 'Class C','Class D', 'Class E', 'Class F'] # Your desired labels
        class_labels = ["75", "95", "115", "140", "165", "200"]
        
        plt.figure(figsize=(7, 5))
        plt.rcParams['font.size'] = 14 
        #plt.gcf().set_dpi(300)
        plt.rcParams["figure.dpi"] = 300  # Set DPI for inline renderings
        plt.rcParams["savefig.dpi"] = 300 # Set DPI for saved figures
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='gray_r',xticklabels=class_labels, yticklabels=class_labels)
        #plt.imshow(data, cmap='gray')
        #plt.title(f'Matriz de Confusión - {name}')
        plt.title(f'{name}')
        plt.ylabel('Predictec label')
        plt.xlabel('Actual label')
        # Guardar matriz de confusión
        plt.savefig(os.path.join("confusion_matrices", f"{name}_confusion_matrix.png"))
        #plt.show()

        # Guardar si es el mejor global
        if grid_search.best_score_ > best_score:
            best_score = grid_search.best_score_
            best_name = name
            best_clf = best_model_local
            # Guardar el mejor modelo hasta ahora
            model_filename = os.path.join("model_outputs", f"best_model_{name}.pkl")
            joblib.dump(best_clf, model_filename)
            print(f"💾 Mejor modelo '{name}' guardado en '{model_filename}'")

    except Exception as e:
        print(f"\n[AVISO] {name} falló durante GridSearchCV: {e}")
        continue

print(f"\n=== Mejor modelo global ===")
print(f"Modelo: {best_name} con CV acc={best_score:.4f}")

# Guardar el mejor modelo final si no se guardó ya en el loop
if best_clf is not None and not os.path.exists(os.path.join("model_outputs", f"best_model_{best_name}.pkl")):
     model_filename = os.path.join("model_outputs", f"best_model_final_{best_name}.pkl")
     joblib.dump(best_clf, model_filename)
     print(f" Mejor modelo global final '{best_name}' guardado en '{model_filename}'")

