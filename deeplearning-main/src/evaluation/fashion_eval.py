"""Métriques, matrices de confusion et rapports pour le dashboard."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn

from config import (
    DETAILED_RESULTS_CSV,
    FASHION_CLASSES,
    FIGURES_DIR,
    MODEL_CHOICES,
    MODEL_REGISTRY,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_CSV,
    SAMPLES_DIR,
    ensure_project_dirs,
)
from data.fashion_mnist import get_fashion_loaders
from models.fashion import build_fashion_model


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def model_key_to_csv_name(model_key: str) -> str:
    return f"{MODEL_REGISTRY[model_key]['type']}_fashion"


def csv_name_to_model_key(name: str) -> str:
    model_type = name.replace("_fashion", "")
    for key, info in MODEL_REGISTRY.items():
        if info["type"] == model_type:
            return key
    raise ValueError(f"Nom de modèle inconnu : {name}")


def accuracy_score(y_true, y_pred) -> float:
    return float(np.mean(np.array(y_true) == np.array(y_pred)))


def confusion_matrix_np(y_true, y_pred, n_classes=NUM_CLASSES):
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def per_class_recall(confusion_matrix: np.ndarray) -> dict:
    recalls = {}
    for index, class_name in enumerate(FASHION_CLASSES):
        row_sum = confusion_matrix[index].sum()
        recalls[class_name] = float(confusion_matrix[index, index] / row_sum) if row_sum else 0.0
    return recalls


def per_class_precision(confusion_matrix: np.ndarray) -> dict:
    precisions = {}
    for index, class_name in enumerate(FASHION_CLASSES):
        col_sum = confusion_matrix[:, index].sum()
        precisions[class_name] = float(confusion_matrix[index, index] / col_sum) if col_sum else 0.0
    return precisions


def per_class_f1(confusion_matrix: np.ndarray) -> dict:
    recalls = per_class_recall(confusion_matrix)
    precisions = per_class_precision(confusion_matrix)
    f1_scores = {}
    for class_name in FASHION_CLASSES:
        precision = precisions[class_name]
        recall = recalls[class_name]
        if precision + recall == 0:
            f1_scores[class_name] = 0.0
        else:
            f1_scores[class_name] = 2 * precision * recall / (precision + recall)
    return f1_scores


def classification_report_from_matrix(confusion_matrix: np.ndarray) -> pd.DataFrame:
    recalls = per_class_recall(confusion_matrix)
    precisions = per_class_precision(confusion_matrix)
    f1_scores = per_class_f1(confusion_matrix)
    supports = [int(confusion_matrix[index].sum()) for index in range(NUM_CLASSES)]

    return pd.DataFrame({
        "Classe": FASHION_CLASSES,
        "Précision": [precisions[name] for name in FASHION_CLASSES],
        "Rappel": [recalls[name] for name in FASHION_CLASSES],
        "F1-score": [f1_scores[name] for name in FASHION_CLASSES],
        "Support": supports,
    })


def load_model_for_eval(model_key: str, device):
    model_type = MODEL_REGISTRY[model_key]["type"]
    model_path = MODELS_DIR / MODEL_REGISTRY[model_key]["file"]
    model = build_fashion_model(model_type)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict_on_loader(model, data_loader, device):
    y_true, y_pred = [], []
    with torch.no_grad():
        for x_batch, y_batch in data_loader:
            logits = model(x_batch.to(device))
            y_true.extend(y_batch.numpy())
            y_pred.extend(logits.argmax(1).cpu().numpy())
    return y_true, y_pred


def evaluate_single_model(model_key: str, test_loader, device):
    model_path = MODELS_DIR / MODEL_REGISTRY[model_key]["file"]
    if not model_path.exists():
        return None

    model = load_model_for_eval(model_key, device)
    y_true, y_pred = predict_on_loader(model, test_loader, device)
    test_acc = accuracy_score(y_true, y_pred)
    confusion = confusion_matrix_np(y_true, y_pred)

    return {
        "model_key": model_key,
        "model_name": model_key_to_csv_name(model_key),
        "parameters": count_parameters(model),
        "test_accuracy": test_acc,
        "y_true": y_true,
        "y_pred": y_pred,
        "confusion_matrix": confusion,
        "per_class_recall": per_class_recall(confusion),
        "per_class_precision": per_class_precision(confusion),
        "per_class_f1": per_class_f1(confusion),
        "classification_report": classification_report_from_matrix(confusion),
    }


def load_validation_results() -> pd.DataFrame:
    if not RESULTS_CSV.exists():
        return pd.DataFrame(columns=["Model", "Validation Accuracy"])

    df = pd.read_csv(RESULTS_CSV)
    if "Validation Accuracy" not in df.columns:
        return pd.DataFrame(columns=["Model", "Validation Accuracy"])
    return df


def evaluate_all_models(force_recompute=False):
    ensure_project_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if DETAILED_RESULTS_CSV.exists() and not force_recompute:
        cached = pd.read_csv(DETAILED_RESULTS_CSV)
        if len(cached) == len(MODEL_CHOICES) and cached["Test Accuracy"].notna().all():
            return cached

    val_df = load_validation_results()
    val_lookup = dict(zip(val_df["Model"], val_df["Validation Accuracy"])) if not val_df.empty else {}

    _, _, test_loader = get_fashion_loaders(download=False)
    rows = []

    for model_key in MODEL_CHOICES:
        model_name = model_key_to_csv_name(model_key)
        model_path = MODELS_DIR / MODEL_REGISTRY[model_key]["file"]

        if not model_path.exists():
            rows.append({
                "Model": model_name,
                "Model Key": model_key,
                "Validation Accuracy": val_lookup.get(model_name),
                "Test Accuracy": None,
                "Parameters": None,
                "Status": "missing",
            })
            continue

        result = evaluate_single_model(model_key, test_loader, device)
        rows.append({
            "Model": model_name,
            "Model Key": model_key,
            "Validation Accuracy": val_lookup.get(model_name),
            "Test Accuracy": result["test_accuracy"],
            "Parameters": result["parameters"],
            "Status": "ready",
        })

    df = pd.DataFrame(rows)
    ready_rows = df[df["Status"] == "ready"]
    if not ready_rows.empty:
        df.to_csv(DETAILED_RESULTS_CSV, index=False)
    return df


def get_confusion_matrix_for_model(model_key: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_fashion_loaders(download=False)
    result = evaluate_single_model(model_key, test_loader, device)
    if result is None:
        return None
    return result


def save_confusion_matrix_figure(confusion_matrix, model_name, output_path):
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=FASHION_CLASSES,
        yticklabels=FASHION_CLASSES,
        cbar_kws={"label": "Nombre d'images"},
    )
    plt.title(f"Matrice de confusion – {model_name}")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()


def save_all_confusion_matrices():
    ensure_project_dirs()
    for model_key in MODEL_CHOICES:
        result = get_confusion_matrix_for_model(model_key)
        if result is None:
            continue
        output_path = FIGURES_DIR / f"confusion_{MODEL_REGISTRY[model_key]['type']}_fashion.png"
        save_confusion_matrix_figure(result["confusion_matrix"], result["model_name"], output_path)


def get_model_summary(model_key: str) -> dict:
    info = MODEL_REGISTRY[model_key]
    model_path = MODELS_DIR / info["file"]

    summary = {
        "model_key": model_key,
        "model_name": model_key_to_csv_name(model_key),
        "file_name": info["file"],
        "model_type": info["type"].upper(),
        "path": str(model_path),
        "exists": model_path.exists(),
        "size_kb": round(model_path.stat().st_size / 1024, 2) if model_path.exists() else None,
        "validation_accuracy": None,
        "test_accuracy": None,
        "parameters": None,
        "layers": [],
    }

    val_df = load_validation_results()
    if not val_df.empty:
        row = val_df[val_df["Model"] == summary["model_name"]]
        if not row.empty:
            summary["validation_accuracy"] = float(row.iloc[0]["Validation Accuracy"])

    if DETAILED_RESULTS_CSV.exists():
        detail_df = pd.read_csv(DETAILED_RESULTS_CSV)
        row = detail_df[detail_df["Model Key"] == model_key]
        if not row.empty and pd.notna(row.iloc[0]["Test Accuracy"]):
            summary["test_accuracy"] = float(row.iloc[0]["Test Accuracy"])
            summary["parameters"] = int(row.iloc[0]["Parameters"])

    if not model_path.exists():
        return summary

    device = torch.device("cpu")
    model = load_model_for_eval(model_key, device)
    summary["parameters"] = count_parameters(model)
    summary["layers"] = [
        {"name": name, "shape": tuple(param.shape), "params": param.numel()}
        for name, param in model.named_parameters()
    ]

    if summary["test_accuracy"] is None:
        _, _, test_loader = get_fashion_loaders(download=False)
        eval_result = evaluate_single_model(model_key, test_loader, device)
        if eval_result is not None:
            summary["test_accuracy"] = eval_result["test_accuracy"]

    return summary


def extract_cnn_feature_maps(image_tensor, model):
    """Extrait les activations de la première couche convolutive du CNN."""
    activations = None
    x = image_tensor

    for layer in model.features:
        x = layer(x)
        if isinstance(layer, nn.Conv2d) and activations is None:
            activations = x.detach().cpu()

    return activations


def build_cnn_feature_maps_figure(image_source=None):
    """Génère une figure matplotlib avec les vraies cartes de caractéristiques CNN."""
    from data.fashion_mnist import get_inference_transform
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_for_eval("CNN", device)
    transform = get_inference_transform()

    if image_source is None:
        sample_files = sorted(SAMPLES_DIR.glob("*.png")) if SAMPLES_DIR.exists() else []
        if not sample_files:
            _, _, test_loader = get_fashion_loaders(download=False)
            sample_batch, _ = next(iter(test_loader))
            image_tensor = sample_batch[:1].to(device)
            caption = "Image du jeu de test Fashion-MNIST"
        else:
            image = Image.open(sample_files[0]).convert("L")
            image_tensor = transform(image).unsqueeze(0).to(device)
            caption = sample_files[0].name
    elif hasattr(image_source, "read"):
        image = Image.open(image_source).convert("L")
        image_tensor = transform(image).unsqueeze(0).to(device)
        caption = "Image importée"
    else:
        image = Image.open(image_source).convert("L")
        image_tensor = transform(image).unsqueeze(0).to(device)
        caption = Path(str(image_source)).name

    feature_maps = extract_cnn_feature_maps(image_tensor, model)
    n_maps = min(8, feature_maps.shape[1])

    fig, axes = plt.subplots(1, n_maps + 1, figsize=(2.2 * (n_maps + 1), 2.8))
    if n_maps + 1 == 1:
        axes = [axes]

    original = image_tensor.squeeze().cpu().numpy()
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Entrée")
    axes[0].axis("off")

    for index in range(n_maps):
        axes[index + 1].imshow(feature_maps[0, index].numpy(), cmap="viridis")
        axes[index + 1].set_title(f"Filtre {index + 1}")
        axes[index + 1].axis("off")

    fig.suptitle(f"Cartes de caractéristiques CNN – {caption}", fontsize=11)
    plt.tight_layout()
    return fig


class FashionEvaluator:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_results(self, force_recompute=False) -> pd.DataFrame:
        return evaluate_all_models(force_recompute=force_recompute)

    def get_confusion(self, model_key: str):
        return get_confusion_matrix_for_model(model_key)

    def get_summary(self, model_key: str):
        return get_model_summary(model_key)
