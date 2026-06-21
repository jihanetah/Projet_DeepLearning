"""Inférence sur images Fashion-MNIST."""

import subprocess
import sys
from io import BytesIO
from os import PathLike
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from config import FASHION_CLASSES, MODEL_REGISTRY, MODELS_DIR
from data.fashion_mnist import get_inference_transform
from models.fashion import build_fashion_model


class FashionPredictor:
    def __init__(self, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_inference_transform()
        self._models = {}

    def _model_path(self, model_key: str):
        filename = MODEL_REGISTRY[model_key]["file"]
        return MODELS_DIR / filename

    def model_exists(self, model_key: str) -> bool:
        return self._model_path(model_key).exists()

    def _ensure_model_available(self, model_key: str):
        model_path = self._model_path(model_key)
        if model_path.exists():
            return model_path

        project_root = Path(__file__).resolve().parents[2]
        training_script = project_root / "src" / "main_fashion_models.py"

        if not training_script.exists():
            raise FileNotFoundError(
                f"Le script d'entraînement n'existe pas : {training_script}"
            )

        try:
            subprocess.run(
                [sys.executable, str(training_script)],
                cwd=str(project_root),
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "Le téléchargement/entraînement des modèles a échoué. "
                f"Erreur Python : {exc}"
            ) from exc

        if not model_path.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {model_path}. "
                "Lancez python src/main_fashion_models.py puis réessayez."
            )

        return model_path

    def load_model(self, model_key: str):
        if model_key in self._models:
            return self._models[model_key]

        model_type = MODEL_REGISTRY[model_key]["type"]
        model_path = self._ensure_model_available(model_key)

        model = build_fashion_model(model_type)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.to(self.device)
        model.eval()
        self._models[model_key] = model
        return model

    def preprocess(self, image_source):
        if isinstance(image_source, Image.Image):
            image = image_source
        elif hasattr(image_source, "read"):
            image = Image.open(image_source)
        elif isinstance(image_source, (str, bytes, PathLike)):
            image = Image.open(Path(image_source))
        else:
            raise TypeError(
                "Image non supportée pour la prédiction. "
                "Attendez un chemin, un objet pathlib.Path ou un fichier image."
            )

        image = image.convert("L")
        tensor = self.transform(image).unsqueeze(0)
        return tensor.to(self.device)

    def predict(self, model_key: str, image_source):
        model = self.load_model(model_key)
        tensor = self.preprocess(image_source)

        with torch.no_grad():
            logits = model(tensor)
            probabilities = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        predicted_index = int(probabilities.argmax())
        confidence = float(probabilities[predicted_index])

        class_probs = {
            FASHION_CLASSES[index]: float(probabilities[index])
            for index in range(len(FASHION_CLASSES))
        }

        return {
            "class_index": predicted_index,
            "class_name": FASHION_CLASSES[predicted_index],
            "confidence": confidence,
            "probabilities": class_probs,
        }
