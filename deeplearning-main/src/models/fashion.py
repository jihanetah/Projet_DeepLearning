"""Architectures Fashion-MNIST partagées entre entraînement et inférence."""

import torch.nn as nn


class ImageMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class RNNImage(nn.Module):
    def __init__(self, rnn_type="rnn"):
        super().__init__()

        if rnn_type == "rnn":
            self.rnn = nn.RNN(input_size=28, hidden_size=128, batch_first=True)
        elif rnn_type == "lstm":
            self.rnn = nn.LSTM(input_size=28, hidden_size=128, batch_first=True)
        elif rnn_type == "gru":
            self.rnn = nn.GRU(input_size=28, hidden_size=128, batch_first=True)
        else:
            raise ValueError(f"Type RNN inconnu : {rnn_type}")

        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        x = x.squeeze(1)
        _, hidden = self.rnn(x)

        if isinstance(hidden, tuple):
            hidden = hidden[0]

        return self.fc(hidden[-1])


def build_fashion_model(model_type: str) -> nn.Module:
    if model_type == "mlp":
        return ImageMLP()
    if model_type == "cnn":
        return CNNModel()
    if model_type in {"rnn", "lstm", "gru"}:
        return RNNImage(model_type)
    raise ValueError(f"Modèle inconnu : {model_type}")
