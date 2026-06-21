"""Pages Streamlit du dashboard Deep Learning."""

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from config import (
    FASHION_CLASSES,
    MODEL_ARCHITECTURES,
    MODEL_CHOICES,
    MODEL_DESCRIPTIONS,
    MODEL_REGISTRY,
    MODELS_DIR,
    SAMPLES_DIR,
)
from dashboard.services import (
    clear_dashboard_caches,
    load_cnn_feature_maps,
    load_confusion,
    load_model_summary,
    load_results,
)
from inference.predictor import FashionPredictor


@st.cache_resource
def get_predictor():
    return FashionPredictor()


def _format_percent(value):
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value) * 100:.2f}%"


def _ready_models_count(results_df):
    if results_df.empty:
        return 0
    if "Status" in results_df.columns:
        return int((results_df["Status"] == "ready").sum())
    return len(results_df)


def _true_label_from_sample(filename: str | None) -> str | None:
    if not filename or filename == "—":
        return None
    try:
        class_index = int(Path(filename).name.split("_")[0])
        return FASHION_CLASSES[class_index]
    except (ValueError, IndexError):
        return None


def _dynamic_comparison_analysis(best_row, worst_row, ready_df):
    best_key = best_row["Model Key"]
    worst_key = worst_row["Model Key"]
    gap = best_row["Test Accuracy"] - worst_row["Test Accuracy"]

    lines = [
        f"**{best_key}** obtient la meilleure accuracy test "
        f"({_format_percent(best_row['Test Accuracy'])}) sur les 10 000 images réelles du jeu de test.",
        f"**{worst_key}** est le moins performant "
        f"({_format_percent(worst_row['Test Accuracy'])}).",
        f"L'écart entre le meilleur et le pire modèle est de {_format_percent(gap)}.",
    ]

    if best_key == "CNN":
        lines.append(
            "Le CNN exploite la structure 2D de l'image ; ce résultat confirme son avantage sur ce dataset."
        )
    elif worst_key == "RNN":
        lines.append(
            "Le RNN lit l'image ligne par ligne, ce qui explique en partie ses performances plus faibles."
        )

    val_test_gap = ready_df["Validation Accuracy"] - ready_df["Test Accuracy"]
    max_gap_row = ready_df.loc[val_test_gap.idxmax()]
    if val_test_gap.max() > 0.02:
        lines.append(
            f"**{max_gap_row['Model Key']}** montre le plus grand écart validation/test "
            f"({_format_percent(val_test_gap.max())}), signe d'une légère différence de généralisation."
        )

    return "\n\n".join(f"- {line}" for line in lines)


def render_home():
    st.title("Classification Fashion-MNIST")
    st.subheader("Comparaison de MLP, CNN, RNN, LSTM et GRU")

    results_df = load_results()
    ready_count = _ready_models_count(results_df)
    models_on_disk = sum(
        1 for key in MODEL_CHOICES if (MODELS_DIR / MODEL_REGISTRY[key]["file"]).exists()
    )

    st.markdown(
        """
        <div style="padding: 0.8rem 1rem; border-left: 5px solid #2563eb; background: #eff6ff; border-radius: 0.6rem; margin-bottom: 1rem;">
        Ce projet compare plusieurs architectures sur Fashion-MNIST. Les performances affichées sont calculées à partir des modèles entraînés et du vrai jeu de test.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset", "Fashion-MNIST")
    col2.metric("Classes", str(len(FASHION_CLASSES)))
    col3.metric("Modèles chargés", f"{models_on_disk}/{len(MODEL_CHOICES)}")
    col4.metric("Évalués", f"{ready_count}/{len(MODEL_CHOICES)}")

    if not results_df.empty and results_df["Test Accuracy"].notna().any():
        best_row = results_df.dropna(subset=["Test Accuracy"]).sort_values(
            "Test Accuracy", ascending=False
        ).iloc[0]
        st.success(
            f"Meilleur modèle (test réel) : **{best_row['Model Key']}** "
            f"({_format_percent(best_row['Test Accuracy'])})"
        )
    elif models_on_disk == 0:
        st.warning("Aucun modèle trouvé. Lancez : `python src/main_fashion_models.py`")

    if SAMPLES_DIR.exists():
        sample_files = sorted(SAMPLES_DIR.glob("*.png"))
        if sample_files:
            st.markdown("### Exemples du dataset")
            cols = st.columns(min(5, len(sample_files)))
            for index, sample_path in enumerate(sample_files[:5]):
                with cols[index]:
                    st.image(str(sample_path), caption=sample_path.stem, use_container_width=True)


def render_prediction():
    st.title("Prédiction")
    st.caption("Inférence réelle : le modèle .pth sélectionné classifie l'image importée.")

    model_choice = st.selectbox("Choisir le modèle", MODEL_CHOICES, key="pred_model")
    predictor = get_predictor()

    uploaded_file = st.file_uploader(
        "Importer une image Fashion-MNIST",
        type=["png", "jpg", "jpeg"],
    )

    sample_choice = None
    if SAMPLES_DIR.exists():
        sample_files = sorted(SAMPLES_DIR.glob("*.png"))
        if sample_files:
            sample_choice = st.selectbox(
                "Ou choisir un exemple du dataset",
                ["—"] + [path.name for path in sample_files],
            )

    image_source = uploaded_file
    true_label = None
    if image_source is None and sample_choice and sample_choice != "—":
        image_source = SAMPLES_DIR / sample_choice
        true_label = _true_label_from_sample(sample_choice)

    if image_source is not None:
        st.image(image_source, caption="Image sélectionnée", width=250)
        if true_label:
            st.info(f"Classe réelle (dataset) : **{true_label}**")

    if st.button("Prédire", type="primary"):
        if image_source is None:
            st.warning("Importez une image ou choisissez un exemple.")
            return

        if not predictor.model_exists(model_choice):
            st.error(
                f"Modèle {MODEL_REGISTRY[model_choice]['file']} introuvable. "
                "Lancez : python src/main_fashion_models.py"
            )
            return

        try:
            result = predictor.predict(model_choice, image_source)
        except Exception as exc:
            st.error(f"Erreur de prédiction : {exc}")
            return

        predicted = result["class_name"]
        confidence = result["confidence"]

        if true_label:
            if predicted == true_label:
                st.success(
                    f"Prédiction correcte : **{predicted}** "
                    f"({_format_percent(confidence)}) — classe réelle : {true_label}"
                )
            else:
                st.error(
                    f"Prédiction : **{predicted}** ({_format_percent(confidence)}) — "
                    f"classe réelle : **{true_label}**"
                )
        else:
            st.success(f"Prédiction : **{predicted}** ({_format_percent(confidence)})")

        probs_df = pd.DataFrame({
            "Classe": list(result["probabilities"].keys()),
            "Probabilité": list(result["probabilities"].values()),
        }).sort_values("Probabilité", ascending=False)

        st.bar_chart(probs_df.set_index("Classe"))
        st.dataframe(
            probs_df.assign(Probabilité=probs_df["Probabilité"].map(lambda x: f"{x * 100:.2f}%")),
            width="stretch",
            hide_index=True,
        )


def render_comparison():
    st.title("Comparaison des modèles")

    col_refresh, col_info = st.columns([1, 3])
    with col_refresh:
        refresh = st.button("Recalculer sur le jeu de test")
    with col_info:
        st.caption(
            "Chaque modèle est évalué en chargeant son fichier .pth et en prédisant "
            "les 10 000 images du jeu de test Fashion-MNIST."
        )

    if refresh:
        clear_dashboard_caches()

    results_df = load_results(force_recompute=refresh)

    if results_df.empty or (results_df["Status"] == "missing").all():
        st.error("Aucun modèle trouvé. Lancez : python src/main_fashion_models.py")
        return

    ready_df = results_df[results_df["Status"] == "ready"].copy()
    if ready_df.empty:
        st.warning("Modèles manquants dans le dossier models/.")
        st.dataframe(results_df, width="stretch")
        return

    ready_df = ready_df.sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
    ready_df["Rang"] = range(1, len(ready_df) + 1)

    best_row = ready_df.iloc[0]
    worst_row = ready_df.iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Meilleur modèle", str(best_row["Model Key"]))
    m2.metric("Accuracy test max", _format_percent(best_row["Test Accuracy"]))
    m3.metric("Accuracy test min", _format_percent(worst_row["Test Accuracy"]))
    m4.metric(
        "Écart best/worst",
        _format_percent(best_row["Test Accuracy"] - worst_row["Test Accuracy"]),
    )

    display_df = ready_df[[
        "Rang", "Model Key", "Validation Accuracy", "Test Accuracy", "Parameters", "Status"
    ]].copy()
    display_df["Validation Accuracy"] = display_df["Validation Accuracy"].map(_format_percent)
    display_df["Test Accuracy"] = display_df["Test Accuracy"].map(_format_percent)
    display_df["Parameters"] = display_df["Parameters"].map(
        lambda x: f"{int(x):,}".replace(",", " ") if pd.notna(x) else "—"
    )

    st.markdown("### Tableau comparatif (données réelles)")
    st.dataframe(display_df, width="stretch", hide_index=True)

    chart_df = ready_df.set_index("Model Key")[["Validation Accuracy", "Test Accuracy"]]
    st.markdown("### Validation vs test")
    st.bar_chart(chart_df)

    st.markdown("### Analyse")
    st.markdown(_dynamic_comparison_analysis(best_row, worst_row, ready_df))


def render_confusion_matrix():
    st.title("Matrice de confusion")

    results_df = load_results()
    ready_models = results_df[results_df["Status"] == "ready"]["Model Key"].tolist() if not results_df.empty else []

    if not ready_models:
        st.error("Aucun modèle disponible. Lancez : python src/main_fashion_models.py")
        return

    default_index = 0
    if not results_df.empty and results_df["Test Accuracy"].notna().any():
        best_key = results_df.sort_values("Test Accuracy", ascending=False).iloc[0]["Model Key"]
        if best_key in ready_models:
            default_index = ready_models.index(best_key)

    model_choice = st.selectbox("Choisir le modèle", ready_models, index=default_index, key="cm_model")
    st.caption("Matrice calculée en temps réel sur les 10 000 images de test.")

    confusion_data = load_confusion(model_choice)
    if confusion_data is None:
        st.error(f"Impossible d'évaluer le modèle {model_choice}.")
        return

    matrix = confusion_data["confusion_matrix"]
    test_acc = confusion_data["test_accuracy"]
    report_df = confusion_data["classification_report"].copy()

    total_errors = int(matrix.sum() - matrix.trace())
    st.metric("Accuracy test (réelle)", _format_percent(test_acc))
    st.write(f"Erreurs totales sur 10 000 images : **{total_errors}**")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=FASHION_CLASSES,
        yticklabels=FASHION_CLASSES,
        ax=ax,
        cbar_kws={"label": "Nombre d'images"},
    )
    ax.set_title(f"Matrice de confusion – {model_choice} (jeu de test)")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    report_display = report_df.copy()
    for col in ("Précision", "Rappel", "F1-score"):
        report_display[col] = report_display[col].map(lambda x: f"{x * 100:.1f}%")

    st.markdown("### Rapport de classification (test réel)")
    st.dataframe(report_display, width="stretch", hide_index=True)

    weak_classes = report_df.nsmallest(3, "F1-score")
    st.markdown("### Classes les plus difficiles")
    for _, row in weak_classes.iterrows():
        st.write(
            f"- **{row['Classe']}** : F1={row['F1-score'] * 100:.1f}%, "
            f"rappel={row['Rappel'] * 100:.1f}%, support={int(row['Support'])}"
        )

    if model_choice == "CNN":
        st.subheader("Cartes de caractéristiques CNN (modèle réel)")
        sample_name = None
        if SAMPLES_DIR.exists():
            sample_files = sorted(SAMPLES_DIR.glob("*.png"))
            if sample_files:
                sample_name = st.selectbox(
                    "Image pour visualiser les filtres conv1",
                    [path.name for path in sample_files],
                    key="fm_sample",
                )
        fm_fig = load_cnn_feature_maps(sample_name)
        st.pyplot(fm_fig)
        plt.close(fm_fig)


def render_models():
    st.title("Modèles sauvegardés")

    if st.button("Actualiser les infos des modèles", key="refresh_models"):
        clear_dashboard_caches()
        st.rerun()

    clear_dashboard_caches()
    model_choice = st.selectbox("Choisir un modèle", MODEL_CHOICES, key="models_page")

    try:
        summary = load_model_summary(model_choice)
    except Exception as exc:
        st.error(
            f"Impossible de charger les informations du modèle {model_choice}. "
            f"Erreur : {exc}"
        )
        return

    if not summary.get("exists", False):
        st.info(
            "Vérification des modèles en cours... Si les poids viennent d'être générés, "
            "rechargez simplement la page pour actualiser l'affichage."
        )
        try:
            clear_dashboard_caches()
            summary = load_model_summary(model_choice)
        except Exception as exc:
            st.error(
                f"Le modèle {model_choice} n'a toujours pas pu être chargé. "
                f"Erreur : {exc}"
            )
            return

    if not summary.get("exists", False):
        st.error(
            "Modèle non trouvé. Lancez : python src/main_fashion_models.py "
            "puis rechargez la page."
        )
        return

    model_path = summary.get("path", "")
    file_name = summary.get("file_name", "—")
    model_type = summary.get("model_type", model_choice)
    validation_acc = summary.get("validation_accuracy")
    test_acc = summary.get("test_accuracy")
    params = summary.get("parameters")
    layers = summary.get("layers", [])
    size_kb = summary.get("size_kb")

    st.success("Modèle trouvé — métriques calculées à partir du fichier .pth")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Type", model_type)
    c2.metric("Validation", _format_percent(validation_acc))
    c3.metric("Test (réel)", _format_percent(test_acc))
    c4.metric(
        "Paramètres",
        f"{int(params):,}".replace(",", " ") if params is not None else "—",
    )

    st.markdown("### Informations fichier")
    info_rows = [
        {"Propriété": "Fichier", "Valeur": file_name},
        {"Propriété": "Chemin", "Valeur": model_path},
        {"Propriété": "Taille", "Valeur": f"{size_kb} KB" if size_kb is not None else "—"},
    ]

    if model_path:
        try:
            info_rows.append(
                {
                    "Propriété": "Dernière modification",
                    "Valeur": datetime.fromtimestamp(
                        Path(model_path).stat().st_mtime
                    ).strftime("%d/%m/%Y %H:%M"),
                }
            )
        except Exception:
            info_rows.append(
                {
                    "Propriété": "Dernière modification",
                    "Valeur": "inconnue",
                }
            )

    st.dataframe(pd.DataFrame(info_rows), width="stretch", hide_index=True)

    st.markdown("### Architecture")
    st.info(MODEL_ARCHITECTURES.get(model_choice, "—"))
    st.write(MODEL_DESCRIPTIONS.get(model_choice, ""))

    if layers:
        st.markdown("### Couches et paramètres (chargées depuis le .pth)")
        layers_df = pd.DataFrame(layers)
        if "shape" in layers_df.columns:
            layers_df["shape"] = layers_df["shape"].astype(str)
        st.dataframe(layers_df, width="stretch", hide_index=True)

    predictor = get_predictor()
    if SAMPLES_DIR.exists():
        st.markdown("### Test rapide (inférence réelle)")
        sample_files = sorted(SAMPLES_DIR.glob("*.png"))
        if sample_files:
            sample_path = st.selectbox(
                "Image de test",
                [path.name for path in sample_files],
                key="quick_sample",
            )
            if st.button(f"Tester {model_choice}", key="quick_test"):
                try:
                    result = predictor.predict(model_choice, SAMPLES_DIR / sample_path)
                except Exception as exc:
                    st.error(f"Erreur lors de la prédiction : {exc}")
                    return
                true_label = _true_label_from_sample(sample_path)
                st.image(str(SAMPLES_DIR / sample_path), width=120)
                status = "correcte" if true_label and result["class_name"] == true_label else "obtenue"
                st.write(
                    f"Image `{sample_path}` → prédiction **{result['class_name']}** "
                    f"({_format_percent(result['confidence'])})"
                )
                if true_label:
                    st.write(f"Classe réelle : **{true_label}** — prédiction {status}.")


def render_about():
    st.title("About")
    st.write(
        """
        Projet de Deep Learning réalisé avec PyTorch et Streamlit.

        Toutes les pages utilisent les modèles entraînés (`models/*.pth`) et le dataset
        Fashion-MNIST réel. Aucune métrique n'est simulée.
        """
    )
    st.markdown("### Structure du projet")
    st.code(
        """
├── app.py                 # Point d'entrée Streamlit
├── src/
│   ├── config.py          # Chemins et constantes
│   ├── models/            # Architectures réseaux
│   ├── data/              # Chargement Fashion-MNIST
│   ├── training/          # Entraînement et évaluation
│   ├── evaluation/        # Métriques et matrices de confusion
│   ├── inference/         # Prédiction sur images
│   ├── dashboard/         # Pages Streamlit
│   ├── partie1_mlp.py     # Partie I – tabulaire
│   ├── partie2_cnn.py     # Partie II – CNN
│   └── partie3_seq2seq.py # Partie III – séquences
├── models/                # Poids sauvegardés (.pth)
├── results/               # CSV et rapports
├── figures/               # Graphiques
└── data/                  # Dataset et échantillons
        """,
        language="text",
    )
    st.markdown("### Réalisé par")
    st.write("Tahrane Jihane")


PAGES = {
    "Home": render_home,
    "Prediction": render_prediction,
    "Comparaison": render_comparison,
    "Confusion Matrix": render_confusion_matrix,
    "Modèles": render_models,
    "About": render_about,
}


def render_page(menu: str):
    page = PAGES.get(menu, render_home)
    page()
