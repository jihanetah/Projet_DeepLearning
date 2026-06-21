"""
Partie II – CNN et vision par ordinateur
Dataset : Fashion-MNIST
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import pandas as pd
import matplotlib.pyplot as plt

from utils_common import set_seed, get_device, ensure_dirs, save_figure

set_seed()
device = get_device()
ensure_dirs("models", "figures", "results", "data")

# ── 1. Implémentations manuelles ──────────────────────────────────────────────
def manual_cross_correlation2d(image, kernel, padding=0):
    """Corrélation croisée 2D manuelle (sans PyTorch)."""
    img = np.asarray(image, dtype=np.float32)
    ker = np.asarray(kernel, dtype=np.float32)
    if padding > 0:
        img = np.pad(img, padding, mode="constant")
    h, w = img.shape
    kh, kw = ker.shape
    out_h = h - kh + 1
    out_w = w - kw + 1
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            region = img[i:i + kh, j:j + kw]
            out[i, j] = np.sum(region * ker)
    return out


def manual_max_pool2d(x, pool_size=2, stride=2):
    h, w = x.shape
    out_h = (h - pool_size) // stride + 1
    out_w = (w - pool_size) // stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            region = x[i * stride:i * stride + pool_size, j * stride:j * stride + pool_size]
            out[i, j] = region.max()
    return out


def manual_avg_pool2d(x, pool_size=2, stride=2):
    h, w = x.shape
    out_h = (h - pool_size) // stride + 1
    out_w = (w - pool_size) // stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            region = x[i * stride:i * stride + pool_size, j * stride:j * stride + pool_size]
            out[i, j] = region.mean()
    return out


def conv_output_size(input_size, kernel_size, padding=0, stride=1):
    return (input_size + 2 * padding - kernel_size) // stride + 1


def compare_manual_vs_pytorch():
    """Compare les implémentations manuelles avec PyTorch."""
    img = np.array([[1, 2, 3, 0],
                    [0, 1, 2, 3],
                    [3, 0, 1, 2],
                    [2, 3, 0, 1]], dtype=np.float32)
    kernel = np.array([[1, 0], [0, -1]], dtype=np.float32)

    manual = manual_cross_correlation2d(img, kernel, padding=0)
    t_img = torch.tensor(img).unsqueeze(0).unsqueeze(0)
    t_ker = torch.tensor(kernel).unsqueeze(0).unsqueeze(0)
    torch_out = F.conv2d(t_img, t_ker, padding=0).squeeze().numpy()

    manual_pool = manual_max_pool2d(manual, pool_size=2, stride=2)
    torch_pool = F.max_pool2d(torch.tensor(manual).unsqueeze(0).unsqueeze(0), 2, 2).squeeze().numpy()

    lines = [
        "=== Comparaison manuel vs PyTorch ===",
        f"Taille sortie conv (calcul): {conv_output_size(4, 2, padding=0, stride=1)}",
        f"Taille sortie après max-pool (calcul): {conv_output_size(manual.shape[0], 2, padding=0, stride=2)}",
        "",
        "Corrélation croisée manuelle:",
        str(manual),
        "",
        "Corrélation croisée PyTorch:",
        str(torch_out),
        "",
        f"Différence max conv: {np.max(np.abs(manual - torch_out)):.6f}",
        "",
        "Max-pool manuel:",
        str(manual_pool),
        "",
        "Max-pool PyTorch:",
        str(torch_pool),
        "",
        f"Différence max pool: {np.max(np.abs(manual_pool - torch_pool)):.6f}",
        "",
        "Average-pool manuel:",
        str(manual_avg_pool2d(manual, 2, 2)),
    ]
    with open("results/partie2_manual_vs_pytorch.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Comparaison manuel/PyTorch enregistrée.")


compare_manual_vs_pytorch()

# ── 2. Chargement Fashion-MNIST ───────────────────────────────────────────────
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_full = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)
train_set, val_set = random_split(train_full, [50000, 10000], generator=torch.Generator().manual_seed(42))
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=64)
test_loader = DataLoader(test_set, batch_size=64)


class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)


class LeNetCNN(nn.Module):
    """CNN inspiré de LeNet avec options configurables."""
    def __init__(self, padding=0, stride=1, pool_type="max", n_filters=16, use_1x1=False):
        super().__init__()
        self.use_1x1 = use_1x1
        self.conv1 = nn.Conv2d(1, n_filters, kernel_size=5, padding=padding, stride=stride)
        self.conv2 = nn.Conv2d(n_filters, 32, kernel_size=5, padding=padding, stride=stride)
        self.conv1x1 = nn.Conv2d(n_filters, n_filters, kernel_size=1) if use_1x1 else None
        self.pool = nn.MaxPool2d(2) if pool_type == "max" else nn.AvgPool2d(2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 120), nn.ReLU(),
            nn.Linear(120, 10)
        )

    def forward(self, x):
        x = F.relu(self.conv1(x))
        if self.conv1x1 is not None:
            x = F.relu(self.conv1x1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = self.adaptive_pool(x)
        return self.classifier(x)


def train_model(model, epochs=3):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    best_acc, best_state = 0.0, None

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                preds = model(xb.to(device)).argmax(1).cpu()
                correct += (preds == yb).sum().item()
                total += yb.size(0)
        acc = correct / total
        print(f"  epoch {epoch + 1}: val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return best_acc


# ── 3. MLP vs CNN ─────────────────────────────────────────────────────────────
print("Entraînement MLP vs CNN (baseline)...")
mlp_acc = train_model(SimpleMLP())
cnn_baseline = LeNetCNN(padding=0, pool_type="max", n_filters=16, use_1x1=False)
cnn_acc = train_model(cnn_baseline)
torch.save(cnn_baseline.state_dict(), "models/partie2_cnn_best.pth")

comparison = pd.DataFrame([
    {"Model": "MLP", "Validation Accuracy": round(mlp_acc, 4)},
    {"Model": "CNN LeNet", "Validation Accuracy": round(cnn_acc, 4)},
])
comparison.to_csv("results/partie2_mlp_vs_cnn.csv", index=False)

# ── 4. Ablations architecturales ──────────────────────────────────────────────
ablation_configs = [
    {"padding": 0, "stride": 1, "pool_type": "max", "n_filters": 8, "use_1x1": False},
    {"padding": 2, "stride": 1, "pool_type": "max", "n_filters": 16, "use_1x1": False},
    {"padding": 0, "stride": 2, "pool_type": "max", "n_filters": 16, "use_1x1": False},
    {"padding": 0, "stride": 1, "pool_type": "avg", "n_filters": 16, "use_1x1": False},
    {"padding": 0, "stride": 1, "pool_type": "max", "n_filters": 32, "use_1x1": False},
    {"padding": 0, "stride": 1, "pool_type": "max", "n_filters": 16, "use_1x1": True},
]

ablation_results = []
for i, cfg in enumerate(ablation_configs):
    label = f"pad={cfg['padding']}_str={cfg['stride']}_pool={cfg['pool_type']}_f={cfg['n_filters']}_1x1={cfg['use_1x1']}"
    print(f"Ablation {i + 1}/{len(ablation_configs)}: {label}")
    model = LeNetCNN(**cfg)
    acc = train_model(model, epochs=2)
    ablation_results.append({"Config": label, **cfg, "Val Accuracy": round(acc, 4)})

pd.DataFrame(ablation_results).to_csv("results/partie2_ablation.csv", index=False)

# ── 5. Visualisation des cartes de caractéristiques ───────────────────────────
cnn_baseline.eval()
sample, _ = next(iter(test_loader))
sample = sample[:1].to(device)

activations = []
x = sample
for layer in [cnn_baseline.conv1, cnn_baseline.pool, cnn_baseline.conv2, cnn_baseline.pool]:
    if isinstance(layer, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
        x = layer(x) if not isinstance(layer, nn.Conv2d) else F.relu(layer(x))
        if isinstance(layer, nn.Conv2d):
            activations.append(x.detach().cpu())

fig, axes = plt.subplots(1, min(8, activations[0].shape[1]), figsize=(14, 3))
for i, ax in enumerate(axes):
    ax.imshow(activations[0][0, i].numpy(), cmap="viridis")
    ax.set_title(f"Filtre {i + 1}")
    ax.axis("off")
save_figure("figures/partie2_feature_maps.png", "Cartes de caractéristiques – couche conv1")

# ── 6. Question de synthèse ───────────────────────────────────────────────────
synthesis = f"""
Question de synthèse – Partie II
Dataset réel : Fashion-MNIST (28×28, 10 classes)

Résultats :
- MLP validation accuracy : {mlp_acc:.4f}
- CNN LeNet validation accuracy : {cnn_acc:.4f}
- Écart CNN - MLP : {cnn_acc - mlp_acc:.4f}

Analyse :
Un CNN est plus pertinent qu'un MLP pour la classification d'images car il exploite
la localité spatiale (convolution), le partage des poids et la hiérarchie des
représentations. Le MLP aplatit l'image et ignore la structure 2D.

Influence des hyperparamètres (ablations) :
- padding : préserve les dimensions et les informations en bordure ;
- stride : réduit la résolution spatiale plus rapidement ;
- pooling (max vs avg) : max capture les activations dominantes, avg lisse ;
- nombre de filtres : augmente la capacité de représentation ;
- convolution 1×1 : mélange les canaux sans changer la résolution spatiale.

Les calculs manuels de corrélation croisée et pooling concordent avec PyTorch
(voir results/partie2_manual_vs_pytorch.txt).
"""
with open("results/partie2_synthese.txt", "w", encoding="utf-8") as f:
    f.write(synthesis.strip())

print("Partie II terminée.")
print(f"MLP={mlp_acc:.4f} | CNN={cnn_acc:.4f}")
