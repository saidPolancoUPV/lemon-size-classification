# Lemon Classification Project

This project focuses on the classification of lemons based on their physical features extracted from images. It utilises various machine learning algorithms to analyse and predict the class of lemons (likely related to size or quality, based on the dataset name `tallas_features3.csv`).

The project is structured with a set of Python scripts for testing and examples, and Jupyter Notebooks for the core model training and evaluation.

## Project Structure

### Jupyter Notebooks (`limones_*.ipynb`)

These notebooks are the primary tools for training specific machine learning models using a custom Grid Search framework. Each notebook focuses on a particular algorithm:

*   **`limones_dt.ipynb`**: Decision Tree Classifier.
*   **`limones_gb.ipynb`**: Gradient Boosting Classifier.
*   **`limones_kneighbors.ipynb`**: K-Nearest Neighbors (KNN) Classifier.
*   **`limones_logisticRegression.ipynb`**: Logistic Regression.
*   **`limones_neuralnet.ipynb`**: Neural Networks (MLP).
*   **`limones_randomforest.ipynb`**: Random Forest Classifier.
*   **`limones_svm.ipynb`**: Support Vector Machine (SVM).

**Workflow in Notebooks:**
1.  **Data Loading**: Loads features from `Data/tallas_features3.csv`.
2.  **Preprocessing**: Utilises the `PrepareData` class to split, balance (using SMOTE), and standardise the dataset.
3.  **Training**: Uses custom classes from `GridSearchClasses` (e.g., `GridSearchDT`, `GridSearchKNeighbors`) to perform hyperparameter tuning across multiple random seeds.
4.  **Evaluation**: Generates classification reports and confusion matrices.
5.  **Output**: Results are saved in model-specific directories (e.g., `dt_model_outputs/`, `knn_model_outputs/`), including trained models (`.pkl`), reports (`.txt`), and plots (`.png`).

### Python Scripts

#### Main Training Script
*   **`entrenamiento_tamano.py`**: This is a comprehensive script that trains and compares multiple standard Scikit-Learn models in a batch. It performs data cleaning, SMOTE balancing, and standardisation before running a Grid Search on a list of classifiers (Logistic Regression, KNN, SVM, RF, GB, MLP, DT). Results are saved to `model_outputs/`, `confusion_matrices/`, and `classification_reports/`.

#### Tests
These files are used to verify the integrity of the utility classes:
*   **`test_prepare_data.py`**: Tests the functionality of the `PrepareData` class, ensuring that data splitting, balancing, and standardisation work as expected.
*   **`test_import_kneighbors.py`**: Verifies that the `GridSearchKNeighbors` class can be correctly imported from the `GridSearchClasses` package.

#### Examples
These scripts serve as documentation and usage examples for the codebase:
*   **`example_prepare_data.py`**: Demonstrates different configurations for preparing the data (e.g., split only, split + standardize, split + balance + standardize).
*   **`example_balancing_strategies.py`**: Provides examples of how to apply different data balancing strategies.
*   **`example_knn_configs.py`**: Shows how to configure the K-Nearest Neighbors model.

## Prerequisites

To replicate the results or execute the code, ensure you have the following dependencies installed:

*   Python 3.x
*   pandas
*   numpy
*   scikit-learn
*   imbalanced-learn (imblearn)
*   matplotlib
*   seaborn
*   joblib

Ensure that the dataset file is located at `Data/tallas_features3.csv`.

## How to Run

### Running the Notebooks
1.  Open the desired notebook (e.g., `limones_dt.ipynb`) in Jupyter Lab, Jupyter Notebook, or VS Code.
2.  Ensure the `DataClasses` and `GridSearchClasses` directories are in your Python path (usually the project root).
3.  Run all cells. The notebook will process the data, train the models across different seeds, and save the artefacts to the corresponding output directory.

### Running the Scripts
To run the main comparison script:
```bash
python entrenamiento_tamano.py
```

To run the tests or examples:
```bash
python test_prepare_data.py
python example_prepare_data.py
```
