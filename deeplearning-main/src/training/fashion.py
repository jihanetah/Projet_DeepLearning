"""Entraînement et évaluation des modèles Fashion-MNIST."""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import (
    CONFUSION_MATRIX_FIG,
    DETAILED_RESULTS_CSV,
    MODELS_DIR,
    RESULTS_CSV,
    RESULTS_DIR,
    ensure_project_dirs,
)
from data.fashion_mnist import get_fashion_loaders
from evaluation.fashion_eval import (
    csv_name_to_model_key,
    evaluate_single_model,
    save_all_confusion_matrices,
    save_confusion_matrix_figure,
)
from models.fashion import build_fashion_model
from utils_common import get_device, set_seed


def accuracy_score(y_true, y_pred):
    return float(np.mean(np.array(y_true) == np.array(y_pred)))


def confusion_matrix_np(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[int(true_label), int(pred_label)] += 1
    return cm


def train_model(model, name, train_loader, val_loader, device, epochs=3):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_acc = 0.0
    model_path = MODELS_DIR / f"{name}_best.pth"

    for epoch in range(epochs):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                logits = model(x_batch.to(device))
                y_true.extend(y_batch.numpy())
                y_pred.extend(logits.argmax(1).cpu().numpy())

        acc = accuracy_score(y_true, y_pred)
        print(f"{name} epoch {epoch + 1} val_acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), model_path)

    return best_acc


def evaluate_best_model(best_model_name, test_loader, device):
    model_type = best_model_name.replace("_fashion", "")
    model = build_fashion_model(model_type)
    model.load_state_dict(
        torch.load(MODELS_DIR / f"{best_model_name}_best.pth", map_location=device)
    )
    model.to(device)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            logits = model(x_batch.to(device))
            y_true.extend(y_batch.numpy())
            y_pred.extend(logits.argmax(1).cpu().numpy())

    return y_true, y_pred


def save_confusion_matrix(y_true, y_pred, best_model_name):
    cm = confusion_matrix_np(y_true, y_pred, 10)
    save_confusion_matrix_figure(cm, best_model_name, CONFUSION_MATRIX_FIG)


def run_fashion_experiments(epochs=3):
    ensure_project_dirs()
    set_seed()
    device = get_device()

    train_loader, val_loader, test_loader = get_fashion_loaders()

    experiments = [
        ("mlp_fashion", build_fashion_model("mlp"), "MLP"),
        ("cnn_fashion", build_fashion_model("cnn"), "CNN"),
        ("rnn_fashion", build_fashion_model("rnn"), "RNN"),
        ("lstm_fashion", build_fashion_model("lstm"), "LSTM"),
        ("gru_fashion", build_fashion_model("gru"), "GRU"),
    ]

    val_results = []
    detailed_results = []

    for name, model, model_key in experiments:
        val_acc = train_model(model, name, train_loader, val_loader, device, epochs=epochs)
        val_results.append({"Model": name, "Validation Accuracy": val_acc})

        eval_result = evaluate_single_model(model_key, test_loader, device)
        detailed_results.append({
            "Model": name,
            "Model Key": model_key,
            "Validation Accuracy": val_acc,
            "Test Accuracy": eval_result["test_accuracy"],
            "Parameters": eval_result["parameters"],
            "Status": "ready",
        })

    val_df = pd.DataFrame(val_results)
    val_df.to_csv(RESULTS_CSV, index=False)

    detail_df = pd.DataFrame(detailed_results)
    detail_df.to_csv(DETAILED_RESULTS_CSV, index=False)

    best_model_name = val_df.sort_values("Validation Accuracy", ascending=False).iloc[0]["Model"]
    print("Meilleur modèle :", best_model_name)

    best_key = csv_name_to_model_key(best_model_name)
    best_eval = evaluate_single_model(best_key, test_loader, device)
    save_confusion_matrix(best_eval["y_true"], best_eval["y_pred"], best_model_name)
    save_all_confusion_matrices()

    final_result_path = RESULTS_DIR / "final_result.txt"
    with open(final_result_path, "w", encoding="utf-8") as file:
        file.write(str(detail_df))
        file.write(f"\n\nMeilleur modèle : {best_model_name}")

    print("Projet Fashion-MNIST terminé.")
    return detail_df, best_model_name
