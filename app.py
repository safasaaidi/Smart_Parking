"""Point d'entrée Streamlit du dashboard Smart Parking."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Permet ``streamlit run app.py`` directement depuis le dépôt, sans installation
# éditable du paquet. Le chemin reste relatif au fichier, pas au dossier courant.
_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from smart_parking.dashboard.views import run_dashboard  # noqa: E402

st.set_page_config(
    page_title="Smart Parking",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

run_dashboard()
