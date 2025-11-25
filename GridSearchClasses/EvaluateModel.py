from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, \
    confusion_matrix


class EvaluateModel:
    def __init__(self):
        self.best_model = None
        self.X_test = None
        self.y_pred = None
        self.metrics = {}

    def _calculate_metrics(self, y_test):
        """Calcula todas las métricas de evaluación."""
        # Accuracy
        self.metrics['accuracy'] = accuracy_score(y_test, self.y_pred)

        # F1-scores
        self.metrics['micro_f1'] = f1_score(y_test, self.y_pred, average='micro')
        self.metrics['macro_f1'] = f1_score(y_test, self.y_pred, average='macro')
        self.metrics['weighted_f1'] = f1_score(y_test, self.y_pred, average='weighted')

        # Precision
        self.metrics['micro_precision'] = precision_score(y_test, self.y_pred, average='micro')
        self.metrics['macro_precision'] = precision_score(y_test, self.y_pred, average='macro')
        self.metrics['weighted_precision'] = precision_score(y_test, self.y_pred, average='weighted')

        # Recall
        self.metrics['micro_recall'] = recall_score(y_test, self.y_pred, average='micro')
        self.metrics['macro_recall'] = recall_score(y_test, self.y_pred, average='macro')
        self.metrics['weighted_recall'] = recall_score(y_test, self.y_pred, average='weighted')

        # Classification report
        self.metrics['classification_report'] = classification_report(y_test, self.y_pred, digits=8)
        self.metrics['classification_report_dict'] = classification_report(
            y_test, self.y_pred, output_dict=True
        )

        # Confusion matrix
        self.metrics['confusion_matrix'] = confusion_matrix(y_test, self.y_pred)

    def predict(self, model, X_test, y_test):
        """
        Realiza predicciones en el conjunto de test.

        Args:
            X_test: Features de test
            y_test: Etiquetas de test

        Returns:
            Predicciones
        """
        self.best_model = model
        self.X_test = X_test

        # Realizar predicciones
        self.y_pred = self.best_model.predict(self.X_test)

        # Calcular métricas si se proporcionaron etiquetas
        if y_test is not None:
            self._calculate_metrics(y_test)

        return self.y_pred

    def print_metrics(self):
        """Imprime todas las métricas calculadas."""
        if not self.metrics:
            print("⚠️ No hay métricas calculadas. Ejecute predict() con y_test primero.")
            return

        print("\n" + "="*60)
        print("MÉTRICAS EN TEST")
        print("="*60)
        print(f"🎯 Accuracy: {self.metrics['accuracy']:.4f}")
        print(f"\n📊 F1-Scores:")
        print(f"   • Micro:    {self.metrics['micro_f1']:.4f}")
        print(f"   • Macro:    {self.metrics['macro_f1']:.4f}")
        print(f"   • Weighted: {self.metrics['weighted_f1']:.4f}")
        print(f"\n🎯 Precision:")
        print(f"   • Micro:    {self.metrics['micro_precision']:.4f}")
        print(f"   • Macro:    {self.metrics['macro_precision']:.4f}")
        print(f"   • Weighted: {self.metrics['weighted_precision']:.4f}")
        print(f"\n🎯 Recall:")
        print(f"   • Micro:    {self.metrics['micro_recall']:.4f}")
        print(f"   • Macro:    {self.metrics['macro_recall']:.4f}")
        print(f"   • Weighted: {self.metrics['weighted_recall']:.4f}")

        print(f"\n📋 Reporte de clasificación:")
        print(self.metrics['classification_report'])

        # Mostrar matriz de métricas
        df_report = pd.DataFrame(self.metrics['classification_report_dict']).transpose()
        matrix_metrics = df_report[['precision', 'recall', 'f1-score']]
        print("\n📊 Classification Report (Matrix Format):")
        print(matrix_metrics)