"""Services partagés pour le dashboard Streamlit."""

import streamlit as st

from evaluation.fashion_eval import FashionEvaluator, build_cnn_feature_maps_figure


@st.cache_resource
def get_evaluator():
    return FashionEvaluator()


@st.cache_data(show_spinner="Calcul des métriques sur les 10 000 images de test...")
def load_results(force_recompute=False):
    return get_evaluator().get_results(force_recompute=force_recompute)


@st.cache_data(show_spinner="Évaluation réelle du modèle sur le jeu de test...")
def load_confusion(model_key: str):
    return get_evaluator().get_confusion(model_key)


@st.cache_data(show_spinner="Chargement des détails du modèle...")
def load_model_summary(model_key: str):
    return get_evaluator().get_summary(model_key)


def load_cnn_feature_maps(image_name: str | None = None):
    from config import SAMPLES_DIR

    image_source = None
    if image_name and image_name != "—":
        image_source = SAMPLES_DIR / image_name
    return build_cnn_feature_maps_figure(image_source)


def clear_dashboard_caches():
    load_results.clear()
    load_confusion.clear()
    load_model_summary.clear()
