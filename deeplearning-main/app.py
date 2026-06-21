"""
Dashboard Streamlit – point d'entrée du projet Fashion-MNIST.
Exécuter depuis la racine du projet : streamlit run app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import streamlit as st

from dashboard.pages import render_page

st.set_page_config(
    page_title="Dashboard Deep Learning EMSI",
    page_icon="🧠",
    layout="wide",
)

st.sidebar.title("🧠 Deep Learning")
st.sidebar.caption("Fashion-MNIST · EMSI")
menu = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "Comparaison", "Confusion Matrix", "Modèles", "About"],
)

render_page(menu)
