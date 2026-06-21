"""
Entraînement des 5 modèles Fashion-MNIST (MLP, CNN, RNN, LSTM, GRU).
Exécuter depuis la racine du projet : python src/main_fashion_models.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from training.fashion import run_fashion_experiments


if __name__ == "__main__":
    run_fashion_experiments(epochs=3)
