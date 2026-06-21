"""Configuration centrale du projet Deep Learning EMSI."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
SAMPLES_DIR = DATA_DIR / "samples"

SEED = 42
IMAGE_SIZE = 28
NUM_CLASSES = 10

FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

MODEL_CHOICES = ["MLP", "CNN", "RNN", "LSTM", "GRU"]

MODEL_REGISTRY = {
    "MLP": {"file": "mlp_fashion_best.pth", "type": "mlp"},
    "CNN": {"file": "cnn_fashion_best.pth", "type": "cnn"},
    "RNN": {"file": "rnn_fashion_best.pth", "type": "rnn"},
    "LSTM": {"file": "lstm_fashion_best.pth", "type": "lstm"},
    "GRU": {"file": "gru_fashion_best.pth", "type": "gru"},
}

SAVED_MODEL_FILES = [info["file"] for info in MODEL_REGISTRY.values()]

RESULTS_CSV = RESULTS_DIR / "fashion_models_results.csv"
DETAILED_RESULTS_CSV = RESULTS_DIR / "fashion_models_detailed.csv"
CONFUSION_MATRIX_FIG = FIGURES_DIR / "confusion_matrix_best_model.png"
CNN_CONFUSION_FIG = FIGURES_DIR / "cnn_confusion_matrix.png"
CNN_FEATURE_MAPS_FIG = FIGURES_DIR / "cnn_feature_maps.png"

MODEL_DESCRIPTIONS = {
    "MLP": "Multi-Layer Perceptron : l'image 28×28 est aplatie en vecteur de 784 pixels.",
    "CNN": "Réseau convolutif : extrait des motifs locaux (bords, textures) avant classification.",
    "RNN": "RNN simple : lit l'image ligne par ligne comme une séquence de 28 vecteurs.",
    "LSTM": "LSTM : mémoire à long terme, plus stable que le RNN pour les séquences.",
    "GRU": "GRU : variante légère du LSTM, bon compromis performance / vitesse.",
}

MODEL_ARCHITECTURES = {
    "MLP": "Flatten → Linear(784,256) → ReLU → Dropout → Linear(256,128) → ReLU → Linear(128,10)",
    "CNN": "Conv2d → Pool → Conv1×1 → Conv2d → Pool → Linear(1568,128) → Linear(128,10)",
    "RNN": "RNN(28→128, 28 steps) → Linear(128,10)",
    "LSTM": "LSTM(28→128, 28 steps) → Linear(128,10)",
    "GRU": "GRU(28→128, 28 steps) → Linear(128,10)",
}


def ensure_project_dirs():
    for path in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, SAMPLES_DIR):
        path.mkdir(parents=True, exist_ok=True)
