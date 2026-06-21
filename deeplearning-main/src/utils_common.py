import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    return device


def ensure_dirs(*paths):
    for path in paths:
        os.makedirs(path, exist_ok=True)


def save_figure(path, title=None):
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def inspect_model(model, name, out_path):
    lines = [f"=== {name} ==="]
    lines.append("Paramètres (named_parameters):")
    for pname, param in model.named_parameters():
        lines.append(f"  {pname}: shape={tuple(param.shape)}, mean={param.data.mean():.6f}")
    lines.append(f"Nombre de clés dans state_dict: {len(model.state_dict())}")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
