"""Thème visuel du dashboard M5.

Ce module centralise le CSS et les composants HTML (cartes, badges, légende,
alertes). Il ne décide jamais de l'occupation : il ne fait que mettre en forme
les résultats produits par M4.
"""

from __future__ import annotations

import html
from typing import Any, Sequence

import streamlit as st

from smart_parking.dashboard.presentation import ParkingSummary

STATUS_UI: dict[str, dict[str, str]] = {
    "free": {
        "label": "Libre",
        "icon": "🟢",
        "color": "#16a34a",
        "bg": "#dcfce7",
        "border": "#86efac",
        "text": "#166534",
    },
    "occupied": {
        "label": "Occupée",
        "icon": "🔴",
        "color": "#dc2626",
        "bg": "#fee2e2",
        "border": "#fca5a5",
        "text": "#991b1b",
    },
    "uncertain": {
        "label": "Incertaine",
        "icon": "🟠",
        "color": "#d97706",
        "bg": "#fef3c7",
        "border": "#fcd34d",
        "text": "#92400e",
    },
    "unavailable": {
        "label": "Indisponible",
        "icon": "⚪",
        "color": "#64748b",
        "bg": "#f1f5f9",
        "border": "#cbd5e1",
        "text": "#475569",
    },
}

UNKNOWN_UI = {
    "label": "Inconnu",
    "icon": "❔",
    "color": "#64748b",
    "bg": "#f1f5f9",
    "border": "#cbd5e1",
    "text": "#475569",
}

PRIORITY_UI: dict[str, tuple[str, str]] = {
    "critical": ("Critique", "🚨"),
    "warning": ("Attention", "⚠️"),
    "info": ("Information", "ℹ️"),
}


_CSS = """
<style>
:root {
    --sp-ink: #0f172a;
    --sp-muted: #64748b;
    --sp-line: #e2e8f0;
    --sp-blue: #2563eb;
    --sp-blue-dark: #1d4ed8;
    --sp-green: #16a34a;
    --sp-red: #dc2626;
    --sp-amber: #d97706;
}

html, body, [class*="css"] {
    font-family: "Segoe UI", "Inter", system-ui, -apple-system, "Helvetica Neue",
        Arial, sans-serif;
}

.stApp {
    background:
        radial-gradient(1100px 420px at 8% -10%, rgba(37, 99, 235, 0.13), transparent 60%),
        radial-gradient(900px 380px at 100% 0%, rgba(14, 165, 233, 0.10), transparent 55%),
        linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
}

[data-testid="stHeader"] {
    background: rgba(248, 250, 252, 0.72);
    backdrop-filter: blur(10px);
}

.block-container {
    max-width: 1500px;
    padding-top: 1.2rem;
    padding-bottom: 2.6rem;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid var(--sp-line);
    box-shadow: 8px 0 24px rgba(15, 23, 42, 0.03);
}

[data-testid="stSidebar"] hr {
    border-color: var(--sp-line);
}

.sp-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 0 14px;
    border-bottom: 1px solid var(--sp-line);
    margin-bottom: 16px;
}

.sp-brand-logo {
    width: 44px;
    height: 44px;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    color: #ffffff;
    background: linear-gradient(135deg, #2563eb, #0ea5e9);
    box-shadow: 0 8px 18px rgba(37, 99, 235, 0.28);
}

.sp-brand-title {
    color: var(--sp-ink);
    font-size: 1.02rem;
    font-weight: 800;
    line-height: 1.1;
}

.sp-brand-sub {
    color: var(--sp-muted);
    font-size: 0.76rem;
}

/* ---------- Hero ---------- */
.sp-hero {
    position: relative;
    overflow: hidden;
    margin: 0 0 1.15rem;
    padding: 30px 34px 26px;
    border-radius: 22px;
    color: #ffffff;
    background: linear-gradient(125deg, #0b1220 0%, #12275e 46%, #1d4ed8 100%);
    box-shadow: 0 18px 40px rgba(15, 23, 42, 0.18);
}

.sp-hero::after {
    content: "";
    position: absolute;
    right: -90px;
    top: -130px;
    width: 330px;
    height: 330px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(96, 165, 250, 0.45), transparent 65%);
}

.sp-hero-kicker {
    position: relative;
    z-index: 1;
    margin-bottom: 8px;
    color: #93c5fd;
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.sp-hero h1 {
    position: relative;
    z-index: 1;
    margin: 0;
    color: #ffffff;
    font-size: 2.15rem;
    line-height: 1.08;
    letter-spacing: -0.02em;
}

.sp-hero p {
    position: relative;
    z-index: 1;
    max-width: 860px;
    margin: 0.55rem 0 0;
    color: #dbeafe;
    font-size: 1rem;
}

.sp-hero-chips {
    position: relative;
    z-index: 1;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 18px;
}

.sp-hero-chip {
    padding: 5px 12px;
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.12);
    color: #eff6ff;
    font-size: 0.78rem;
    font-weight: 600;
}

/* ---------- KPI ---------- */
.sp-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(148px, 1fr));
    gap: 12px;
    margin: 0.35rem 0 1rem;
}

.sp-kpi {
    position: relative;
    overflow: hidden;
    padding: 15px 17px 14px;
    border: 1px solid var(--sp-line);
    border-radius: 16px;
    background: #ffffff;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05);
}

.sp-kpi::before {
    content: "";
    position: absolute;
    inset: 0 auto 0 0;
    width: 5px;
    background: var(--tone, var(--sp-blue));
}

.sp-kpi-head {
    display: flex;
    align-items: center;
    gap: 7px;
}

.sp-kpi-icon {
    font-size: 0.9rem;
}

.sp-kpi-label {
    color: var(--sp-muted);
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}

.sp-kpi-value {
    margin-top: 6px;
    color: var(--sp-ink);
    font-size: 1.8rem;
    font-weight: 800;
    line-height: 1.15;
}

.sp-kpi-hint {
    margin-top: 2px;
    color: #94a3b8;
    font-size: 0.72rem;
}

.sp-kpi-bar {
    height: 7px;
    margin-top: 9px;
    border-radius: 999px;
    background: #e2e8f0;
    overflow: hidden;
}

.sp-kpi-bar > span {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2563eb, #0ea5e9);
}

/* ---------- Badges et légende ---------- */
.sp-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border: 1px solid transparent;
    border-radius: 999px;
    font-size: 0.95rem;
    font-weight: 800;
}

.sp-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 4px 0 10px;
}

.sp-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 11px;
    border: 1px solid var(--sp-line);
    border-radius: 999px;
    background: #ffffff;
    color: #334155;
    font-size: 0.76rem;
    font-weight: 600;
}

.sp-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
}

/* ---------- Alertes ---------- */
.sp-alert {
    margin-bottom: 10px;
    padding: 14px 17px;
    border: 1px solid var(--sp-line);
    border-left: 6px solid var(--accent, var(--sp-blue));
    border-radius: 14px;
    background: #ffffff;
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.045);
}

.sp-alert-critical { --accent: #dc2626; }
.sp-alert-warning { --accent: #d97706; }
.sp-alert-info { --accent: #2563eb; }

.sp-alert-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 5px;
}

.sp-alert-pill {
    color: var(--accent, var(--sp-blue));
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.sp-alert-code {
    padding: 2px 7px;
    border: 1px solid var(--sp-line);
    border-radius: 6px;
    background: #f8fafc;
    color: var(--sp-muted);
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.74rem;
}

.sp-alert-msg {
    color: #1e293b;
    font-size: 0.9rem;
    line-height: 1.45;
}

/* ---------- Composants Streamlit ---------- */
[data-testid="stMetric"] {
    padding: 14px 16px;
    border: 1px solid var(--sp-line);
    border-radius: 14px;
    background: #ffffff;
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.045);
}

[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 6px;
    padding: 6px;
    border-radius: 14px;
    background: #eef2f7;
}

[data-testid="stTabs"] [data-baseweb="tab"] {
    padding: 8px 16px;
    border-radius: 9px;
    color: #475569;
    font-weight: 600;
}

[data-testid="stTabs"] [aria-selected="true"] {
    color: var(--sp-ink);
    background: #ffffff;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}

.stButton > button {
    border-radius: 10px;
    border: 1px solid #cbd5e1;
    font-weight: 700;
}

.stButton > button[kind="primary"] {
    border: 0;
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    box-shadow: 0 8px 18px rgba(37, 99, 235, 0.25);
}

.stButton > button[kind="primary"]:hover {
    filter: brightness(1.05);
    transform: translateY(-1px);
}

[data-testid="stDataFrame"] {
    overflow: hidden;
    border: 1px solid var(--sp-line);
    border-radius: 14px;
}

[data-testid="stExpander"] {
    border: 1px solid var(--sp-line);
    border-radius: 12px;
    background: #ffffff;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

[data-testid="stImage"] img {
    border-radius: 14px;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.12);
}

hr {
    border-color: var(--sp-line);
}
</style>
"""


def inject_styles() -> None:
    """Injecte le CSS global. À appeler une fois par rendu Streamlit."""

    st.markdown(_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, chips: Sequence[str] = ()) -> None:
    chip_html = "".join(
        f'<span class="sp-hero-chip">{html.escape(chip)}</span>' for chip in chips
    )
    st.markdown(
        (
            '<div class="sp-hero">'
            '<div class="sp-hero-kicker">Vision par ordinateur • Dashboard</div>'
            f"<h1>{html.escape(title)}</h1>"
            f"<p>{html.escape(subtitle)}</p>"
            f'<div class="sp-hero-chips">{chip_html}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    st.markdown(
        (
            '<div class="sp-brand">'
            '<div class="sp-brand-logo">🅿️</div>'
            "<div>"
            '<div class="sp-brand-title">Smart Parking</div>'
            '<div class="sp-brand-sub">OpenCV • SQLite • Streamlit</div>'
            "</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _kpi(
    label: str,
    value: str,
    *,
    tone: str,
    icon: str,
    hint: str,
    bar_width: float | None = None,
) -> str:
    bar = ""
    if bar_width is not None:
        width = max(0.0, min(100.0, float(bar_width)))
        bar = (
            '<div class="sp-kpi-bar">'
            f'<span style="width:{width:.1f}%"></span>'
            "</div>"
        )
    return (
        f'<div class="sp-kpi" style="--tone:{tone}">'
        '<div class="sp-kpi-head">'
        f'<span class="sp-kpi-icon">{icon}</span>'
        f'<span class="sp-kpi-label">{html.escape(label)}</span>'
        "</div>"
        f'<div class="sp-kpi-value">{html.escape(value)}</div>'
        f'<div class="sp-kpi-hint">{html.escape(hint)}</div>'
        f"{bar}"
        "</div>"
    )


def kpi_grid_html(summary: ParkingSummary) -> str:
    """Cartes de synthèse colorées, sans modifier les compteurs de M4."""

    percentage = summary.occupancy_percentage
    percentage_text = "—" if percentage is None else f"{percentage:.1f}%"
    cards = [
        _kpi(
            "Places",
            str(summary.total),
            tone="#2563eb",
            icon="🅿️",
            hint="dans cette frame",
        ),
        _kpi(
            "Libres",
            str(summary.free),
            tone=STATUS_UI["free"]["color"],
            icon="🟢",
            hint=f"{summary.available_capacity} disponibles",
        ),
        _kpi(
            "Occupées",
            str(summary.occupied),
            tone=STATUS_UI["occupied"]["color"],
            icon="🔴",
            hint="véhicules détectés",
        ),
        _kpi(
            "Incertaines",
            str(summary.uncertain),
            tone=STATUS_UI["uncertain"]["color"],
            icon="🟠",
            hint="à vérifier",
        ),
        _kpi(
            "Indisponibles",
            str(summary.unavailable),
            tone=STATUS_UI["unavailable"]["color"],
            icon="⚪",
            hint="hors service",
        ),
        _kpi(
            "Occupation résolue",
            percentage_text,
            tone="#0ea5e9",
            icon="📊",
            hint="occupées / (libres + occupées)",
            bar_width=percentage,
        ),
    ]
    return f'<div class="sp-kpi-grid">{"".join(cards)}</div>'


def status_badge_html(status: str | None) -> str:
    ui = STATUS_UI.get(status or "", UNKNOWN_UI)
    return (
        f'<span class="sp-badge" style="color:{ui["text"]};'
        f'background:{ui["bg"]};border-color:{ui["border"]}">'
        f'{ui["icon"]} {html.escape(ui["label"])}'
        "</span>"
    )


def legend_html() -> str:
    chips = "".join(
        (
            '<span class="sp-chip">'
            f'<span class="sp-dot" style="background:{ui["color"]}"></span>'
            f'{html.escape(ui["label"])}'
            "</span>"
        )
        for ui in STATUS_UI.values()
    )
    return f'<div class="sp-legend">{chips}</div>'


def alert_card_html(alert: Any) -> str:
    """Carte d'alerte M9. Le contenu est échappé avant insertion HTML."""

    priority = str(getattr(alert, "priority", "info"))
    label, icon = PRIORITY_UI.get(priority, ("Information", "ℹ️"))
    code = html.escape(str(getattr(alert, "code", "")))
    message = html.escape(str(getattr(alert, "message", "")))
    css_priority = priority if priority in PRIORITY_UI else "info"
    return (
        f'<div class="sp-alert sp-alert-{css_priority}">'
        '<div class="sp-alert-top">'
        f'<span class="sp-alert-pill">{icon} {html.escape(label)}</span>'
        f'<span class="sp-alert-code">{code}</span>'
        "</div>"
        f'<div class="sp-alert-msg">{message}</div>'
        "</div>"
    )
