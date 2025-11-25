import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

class SaveReportResults:
    def __init__(self, output_dir="model_outputs", expermient_name="results.csv"):
        self.experiment_name = expermient_name
        self.output_dir = output_dir
        self._ptr_file = None

        self._create_output_dirs()
        self._init_file()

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

    def _init_file(self):
        self._ptr_file = open(os.path.join(self.dirs["reports"],self.experiment_name), 'a')
        self._ptr_file.write('search_type,CV,scoring,random_state,cabo,sample_percent,CV_best_score,accuracy,micro_f1,macro_f1,weighted_f1,micro_precision,macro_precision,weighted_precision,micro_recall,macro_recall,weighted_recall\n')

    def addResult(self, result_dict):
        self._ptr_file.write(f"{result_dict.get("search_type", "NA")},{result_dict.get("CV","NA")}, {result_dict.get("scoring", "NA")},{result_dict.get("seed", "NA")},{result_dict.get("features", "NA")},{result_dict.get("samples_percent", "NA")},{result_dict.get("best_score", "NA")},{result_dict.get("accuracy", "NA")},{result_dict.get("micro_f1", "NA")},{result_dict.get("macro_f1", "NA")},{result_dict.get("weighted_f1", "NA")},{result_dict.get("micro_precision", "NA")},{result_dict.get("macro_precision", "NA")},{result_dict.get("weighted_precision", "NA")},{result_dict.get("micro_recall", "NA")},{result_dict.get("macro_recall", "NA")},{result_dict.get("weighted_recall", "NA")}\n")

    def _close_file(self):
        self._ptr_file.close()

    def close(self):
        self._close_file()

    def plot_confusion_matrix(self, img_name, em, class_labels):
        """Genera y guarda la matriz de confusión."""
        cm = em.metrics["confusion_matrix"]
        # Usar labels por defecto si no se proporcionan
        if class_labels is None:
            class_labels = [f"Class {i}" for i in range(cm.shape[0])]

        plt.figure(figsize=(7, 5))
        plt.rcParams['font.size'] = 14
        plt.rcParams["figure.dpi"] = 300
        plt.rcParams["savefig.dpi"] = 300

        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=class_labels, yticklabels=class_labels)

        plt.title('Title')
        plt.ylabel('Predicted label')
        plt.xlabel('Actual label')
        plt.tight_layout()

        # Guardar
        matrix_filename = os.path.join(self.dirs['matrices'], img_name)
        print(matrix_filename)
        plt.savefig(matrix_filename)
        plt.close()

        print(f"💾 Matriz de confusión guardada en: {matrix_filename}")

    def save_reports(self, name_file, em, class_labels=None):
        """
        Guarda el reporte de clasificación y la matriz de confusión.

        Args:
            name_file: Nombre identificador para los archivos
            class_labels: Lista de etiquetas de clase para la matriz de confusión
        """

        # Guardar reporte de clasificación
        report_filename = os.path.join(self.dirs['reports'], f"{name_file}")
        with open(report_filename, 'w') as f:
            f.write(f"REPORTE DE CLASIFICACIÓN - {name_file}\n")
            f.write("="*60 + "\n\n")
            f.write(em.metrics['classification_report'])
            f.write("\n\n" + "="*60 + "\n")
            f.write("MÉTRICAS AGREGADAS\n")
            f.write("="*60 + "\n")
            f.write(f"Accuracy:          {em.metrics['accuracy']:.8f}\n")
            f.write(f"Micro F1:          {em.metrics['micro_f1']:.8f}\n")
            f.write(f"Macro F1:          {em.metrics['macro_f1']:.8f}\n")
            f.write(f"Weighted F1:       {em.metrics['weighted_f1']:.8f}\n")
            f.write(f"Micro Precision:   {em.metrics['micro_precision']:.8f}\n")
            f.write(f"Macro Precision:   {em.metrics['macro_precision']:.8f}\n")
            f.write(f"Micro Recall:      {em.metrics['micro_recall']:.8f}\n")
            f.write(f"Macro Recall:      {em.metrics['macro_recall']:.8f}\n")
            f.write(f"CV Score:          {em.metrics['cv_score']:.8f}\n")
            f.write("\n\n")
            f.write(f"{em.metrics["confusion_matrix"]}\n")
            f.write(f"Best Params: {em.metrics['best_params']}\n")

        print(f"💾 Reporte guardado en: {report_filename}")

    def save_model(self, name, gs, scaler=None, force=False):
        """
        Guarda el mejor modelo entrenado.

        Args:
            name: Nombre del archivo
            force: Si True, guarda siempre. Si False, solo guarda si es mejor

        Returns:
            Path del archivo guardado o None
        """

        model_filename = os.path.join(self.dirs['models'], f"{name}")

        # Guardar modelo y scaler juntos
        model_data = {
            'model': gs.best_model,
            'scaler': scaler,
            'best_params': gs.best_params,
            'best_score': gs.best_score,
        }

        joblib.dump(model_data, model_filename)
        print(f"💾 Modelo '{name}' guardado en: {model_filename}")

        return model_filename