from sklearn.model_selection import train_test_split

from core.dataset import DatasetParser
from core.model import Model
from core.LogisticRegressionModel import LogisticRegressionModel
from pipeline.ClinicalPredictor import ClinicalPredictor
from pipeline.VirusDiagnosisSystem import VirusDiagnosisSystem


class VirusModelBuilder:
    """Construit le système de diagnostic étape par étape."""

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.system = VirusDiagnosisSystem()

    def build_data(self, test_size=0.2, random_state=42):
        X, y = DatasetParser(self.dataset_path).parse()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        self.system.X_test = self.X_test
        self.system.y_test = self.y_test
        return self

    def build_model(self, model: Model = None):
        # La stratégie est fournie par le client (régression par défaut).
        self.system.model = model if model is not None else LogisticRegressionModel()
        self.system.model.train(self.X_train, self.y_train)
        return self

    def build_predictor(self, threshold=0.5):
        self.system.predictor = ClinicalPredictor(self.system.model, threshold)
        return self

    def get_result(self):
        return self.system
