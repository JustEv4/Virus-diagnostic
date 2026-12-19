from core.model import Model
from pipeline.VirusModelBuilder import VirusModelBuilder


class Trainer:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path

    def train(self, test_size=0.2, random_state=42, model: Model = None):
        # Le Builder construit le pipeline étape par étape.
        system = (
            VirusModelBuilder(self.dataset_path)
            .build_data(test_size=test_size, random_state=random_state)
            .build_model(model)
            .build_predictor()
            .get_result()
        )

        # Conserver le même résultat pour app/main.py et les tests existants.
        return system.model, system.X_test, system.y_test
