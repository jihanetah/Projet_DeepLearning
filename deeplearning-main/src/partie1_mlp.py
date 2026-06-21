"""
Partie I – MLP et ingénierie PyTorch
Dataset tabulaire : Breast Cancer Wisconsin (classification binaire)
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from utils_common import set_seed, get_device, ensure_dirs, save_figure, inspect_model

set_seed()
device = get_device()
ensure_dirs("models", "figures", "results")

# ── 1. Préparation des données ──────────────────────────────────────────────
data = load_breast_cancer()
X = data.data.astype("float32")
y = data.target.astype("int64")

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

input_dim = X_train.shape[1]
n_classes = len(set(y))

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
    batch_size=32, shuffle=True
)
val_loader = DataLoader(
    TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
    batch_size=64
)
test_loader = DataLoader(
    TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
    batch_size=64
)

print(f"Dataset: Breast Cancer Wisconsin | features={input_dim} | train={len(X_train)} val={len(X_val)} test={len(X_test)}")


# ── 2. Deux versions du MLP ─────────────────────────────────────────────────
class MLPSequential(nn.Module):
    """Version nn.Sequential"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes)
        )

    def forward(self, x):
        return self.net(x)


class MLPCustom(nn.Module):
    """Version classe personnalisée"""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, n_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


# ── 3. Stratégies d'initialisation ────────────────────────────────────────────
def apply_init(model, strategy="xavier"):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if strategy == "xavier":
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif strategy == "constant":
                nn.init.constant_(m.weight, 0.01)
                nn.init.constant_(m.bias, 0.0)
            elif strategy == "gaussian":
                nn.init.normal_(m.weight, mean=0.0, std=0.05)
                nn.init.zeros_(m.bias)
    return model


def train_eval(model, epochs=40, lr=1e-3):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state, best_acc = None, 0.0

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb.to(device))
                preds.extend(out.argmax(1).cpu().numpy())
                labels.extend(yb.numpy())
        acc = accuracy_score(labels, preds)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_acc


def full_metrics(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(yb.numpy())

    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="weighted", zero_division=0),
        "recall": recall_score(labels, preds, average="weighted", zero_division=0),
        "f1": f1_score(labels, preds, average="weighted", zero_division=0),
        "y_true": labels,
        "y_pred": preds,
    }


# ── 4. Expériences : initialisation ───────────────────────────────────────────
init_results = []
best_init_model = None
best_init_name = ""
best_init_acc = 0.0

for strategy in ["xavier", "constant", "gaussian"]:
    model = apply_init(MLPCustom(), strategy)
    inspect_model(model, f"MLP init={strategy}", f"results/partie1_params_{strategy}.txt")
    model, val_acc = train_eval(model, epochs=40)
    test_m = full_metrics(model, test_loader)
    init_results.append({
        "Initialisation": strategy,
        "Val Accuracy": round(val_acc, 4),
        "Test Accuracy": round(test_m["accuracy"], 4),
        "Precision": round(test_m["precision"], 4),
        "Recall": round(test_m["recall"], 4),
        "F1": round(test_m["f1"], 4),
    })
    print(f"Init {strategy}: val_acc={val_acc:.4f}, test_f1={test_m['f1']:.4f}")
    if val_acc > best_init_acc:
        best_init_acc = val_acc
        best_init_model = model
        best_init_name = strategy

pd.DataFrame(init_results).to_csv("results/partie1_init_comparison.csv", index=False)

# ── 5. Comparaison Sequential vs Custom (Xavier) ──────────────────────────────
arch_results = []
for name, cls in [("Sequential", MLPSequential), ("Custom", MLPCustom)]:
    model = apply_init(cls(), "xavier")
    model, val_acc = train_eval(model, epochs=40)
    test_m = full_metrics(model, test_loader)
    arch_results.append({
        "Architecture": name,
        "Val Accuracy": round(val_acc, 4),
        "Test Accuracy": round(test_m["accuracy"], 4),
        "F1": round(test_m["f1"], 4),
    })

pd.DataFrame(arch_results).to_csv("results/partie1_architecture_comparison.csv", index=False)

# ── 6. Sauvegarde / rechargement du meilleur modèle ───────────────────────────
save_path = "models/partie1_mlp_best.pth"
torch.save(best_init_model.state_dict(), save_path)

reloaded = MLPCustom()
reloaded.load_state_dict(torch.load(save_path, map_location=device))
reloaded.to(device)
final_metrics = full_metrics(reloaded, test_loader)

report = classification_report(final_metrics["y_true"], final_metrics["y_pred"], target_names=data.target_names)
with open("results/partie1_classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

cm = confusion_matrix(final_metrics["y_true"], final_metrics["y_pred"])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=data.target_names, yticklabels=data.target_names)
plt.xlabel("Prédit")
plt.ylabel("Réel")
save_figure("figures/partie1_confusion_matrix.png", f"Partie I – MLP (init={best_init_name})")

# Courbe comparatif initialisations
df_init = pd.read_csv("results/partie1_init_comparison.csv")
plt.figure(figsize=(7, 4))
plt.bar(df_init["Initialisation"], df_init["Test Accuracy"])
plt.ylabel("Test Accuracy")
save_figure("figures/partie1_init_comparison.png", "Influence de l'initialisation")

# ── 7. Question de synthèse ───────────────────────────────────────────────────
synthesis = f"""
Question de synthèse – Partie I
Dataset réel : Breast Cancer Wisconsin ({input_dim} features, classification binaire)

Résultats expérimentaux :
- Meilleure initialisation : {best_init_name} (val_acc={best_init_acc:.4f})
- Test accuracy : {final_metrics['accuracy']:.4f}
- F1-score : {final_metrics['f1']:.4f}

Analyse :
Un MLP bien paramétré (normalisation StandardScaler, initialisation Xavier, dropout)
constitue une solution pertinente pour la classification tabulaire sur ce dataset réel,
car les features sont numériques, de dimension modérée ({input_dim}) et relativement
séparables linéairement/non-linéairement dans l'espace des caractéristiques.

Limites observées :
- Pas d'exploitation explicite de la structure spatiale ou temporelle des données.
- Sensibilité à l'initialisation (comparaison xavier/constant/gaussian).
- Risque de sur-apprentissage sans régularisation sur des jeux plus bruités.
- Moins interprétable qu'un modèle linéaire ou un arbre de décision.
"""
with open("results/partie1_synthese.txt", "w", encoding="utf-8") as f:
    f.write(synthesis.strip())

print("Partie I terminée.")
print(f"Meilleur modèle sauvegardé : {save_path} (init={best_init_name})")
print(f"Test accuracy={final_metrics['accuracy']:.4f}, F1={final_metrics['f1']:.4f}")
