"""
Lance les trois parties du projet Deep Learning EMSI.
Exécuter depuis la racine du projet :
    python src/run_all.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = [
    "src/partie1_mlp.py",
    "src/partie2_cnn.py",
    "src/partie3_seq2seq.py",
]


def main():
    for script in SCRIPTS:
        print("\n" + "=" * 60)
        print(f"Exécution : {script}")
        print("=" * 60)
        result = subprocess.run(
            [sys.executable, str(ROOT / script)],
            cwd=str(ROOT),
        )
        if result.returncode != 0:
            print(f"Erreur dans {script} (code {result.returncode})")
            sys.exit(result.returncode)

    print("\nToutes les parties ont été exécutées avec succès.")
    print("Consultez results/ et figures/ pour les livrables.")


if __name__ == "__main__":
    main()
