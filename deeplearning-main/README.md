# Projet Deep Learning EMSI

Conception, implémentation, comparaison et analyse critique de modèles de deep learning pour données tabulaires, images et séquences.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
& "C:\Users\pc\Downloads\deeplearning-main\deeplearning-main\.venv\Scripts\python.exe" -m streamlit run "C:\Users\pc\Downloads\deeplearning-main\deeplearning-main\app.py" 
## Structure du projet

```
├── app.py                      # Dashboard Streamlit
├── src/
│   ├── config.py               # Chemins, classes, registre des modèles
│   ├── models/fashion.py       # Architectures MLP, CNN, RNN, LSTM, GRU
│   ├── data/fashion_mnist.py   # Chargement Fashion-MNIST
│   ├── training/fashion.py     # Entraînement et évaluation
│   ├── evaluation/fashion_eval.py  # Métriques test et matrices de confusion
│   ├── inference/predictor.py  # Prédiction sur images
│   ├── dashboard/pages.py      # Pages du dashboard
│   ├── partie1_mlp.py          # Partie I – MLP tabulaire
│   ├── partie2_cnn.py          # Partie II – CNN
│   ├── partie3_seq2seq.py      # Partie III – Seq2Seq
│   ├── main_fashion_models.py  # Entraînement des 5 modèles Fashion-MNIST
│   └── run_all.py              # Lance les 3 parties
├── models/                     # Poids sauvegardés (.pth)
├── results/                    # CSV et rapports
├── figures/                    # Graphiques et matrices de confusion
└── data/
    ├── FashionMNIST/           # Dataset (téléchargé automatiquement)
    └── samples/                # 10 images d'exemple pour tester
```

## Exécution

Depuis la racine du projet (dossier contenant `app.py` et `src/`) :

```bash
# Partie I – MLP tabulaire (Breast Cancer Wisconsin)
python src/partie1_mlp.py

# Partie II – CNN images (Fashion-MNIST)
python src/partie2_cnn.py

# Partie III – Seq2Seq texte (anglais → français)
python src/partie3_seq2seq.py

# Toutes les parties
python src/run_all.py

# Entraînement des 5 modèles Fashion-MNIST (dashboard)
python src/main_fashion_models.py

# Dashboard Streamlit (prédiction réelle incluse)
streamlit run app.py
```
cd C:\Users\pc\Downloads\deeplearning-main\deeplearning-main
python -m pip install -r requirements.txt
python -m streamlit run app.py 

& "C:\Users\pc\Downloads\deeplearning-main\deeplearning-main\.venv\Scripts\python.exe" -m streamlit run "C:\Users\pc\Downloads\deeplearning-main\deeplearning-main\app.py"
## Dashboard

Le dashboard Streamlit permet de :

- **Prédire** la classe d'une image (upload ou exemple dans `data/samples/`)
- **Comparer** les 5 modèles avec accuracy validation + test
- **Analyser** la matrice de confusion par modèle (avec rappel par classe)
- **Inspecter** chaque modèle sauvegardé (architecture, paramètres, métriques)

## Livrables

| Dossier | Contenu |
|---------|---------|
| `src/partie1_mlp.py` | MLP tabulaire, initialisations, métriques complètes |
| `src/partie2_cnn.py` | CNN, conv manuelle, ablations, feature maps |
| `src/partie3_seq2seq.py` | RNN/LSTM/GRU, Seq2Seq, beam search, BLEU |
| `RAPPORT.md` | Rapport scientifique structuré |
| `results/` | CSV, rapports, questions de synthèse |
| `figures/` | Matrices de confusion, graphiques, feature maps |
| `models/` | Modèles sauvegardés (.pth) |

## Rapport

Le rapport complet se trouve dans `RAPPORT.md`. Les questions de synthèse détaillées sont aussi dans `results/partie*_synthese.txt`.
