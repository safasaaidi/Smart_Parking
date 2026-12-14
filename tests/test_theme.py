"""Tests M5 — composants visuels du dashboard."""

from __future__ import annotations

from types import SimpleNamespace

from smart_parking.dashboard.presentation import ParkingSummary
from smart_parking.dashboard.theme import (
    STATUS_UI,
    alert_card_html,
    kpi_grid_html,
    legend_html,
    status_badge_html,
)


def _summary() -> ParkingSummary:
    return ParkingSummary(
        total=5,
        free=2,
        occupied=1,
        uncertain=1,
        unavailable=1,
        available_capacity=4,
        resolved=3,
        occupancy_rate=1 / 3,
        occupancy_percentage=100 / 3,
    )


def test_kpi_grid_contains_counts_and_occupancy_bar() -> None:
    html = kpi_grid_html(_summary())
    assert "Occupation résolue" in html
    assert "Places" in html
    assert ">5<" in html
    assert ">2<" in html
    assert "33.3%" in html
    assert "sp-kpi-bar" in html
    assert 'width:33.3%' in html
    assert html.count('class="sp-kpi"') == 6


def test_kpi_grid_handles_missing_rate() -> None:
    summary = ParkingSummary(
        total=1,
        free=0,
        occupied=0,
        uncertain=1,
        unavailable=0,
        available_capacity=1,
        resolved=0,
        occupancy_rate=None,
        occupancy_percentage=None,
    )
    html = kpi_grid_html(summary)
    assert "—" in html
    assert "sp-kpi-bar" not in html


def test_status_badge_uses_status_palette() -> None:
    badge = status_badge_html("free")
    assert "Libre" in badge
    assert STATUS_UI["free"]["text"] in badge
    assert STATUS_UI["free"]["bg"] in badge
    assert STATUS_UI["free"]["border"] in badge
    assert "Inconnu" in status_badge_html(None)
    assert "Inconnu" in status_badge_html("statut_inattendu")


def test_legend_lists_every_status() -> None:
    legend = legend_html()
    for ui in STATUS_UI.values():
        assert ui["label"] in legend
        assert ui["color"] in legend


def test_alert_card_escapes_content() -> None:
    alert = SimpleNamespace(
        priority="critical",
        code="parking_full<script>",
        message="<b>Complet</b> & saturé",
    )
    html = alert_card_html(alert)
    assert "sp-alert-critical" in html
    assert "Critique" in html
    assert "&lt;b&gt;Complet&lt;/b&gt; &amp; saturé" in html
    assert "<script>" not in html


def test_alert_card_falls_back_to_info() -> None:
    alert = SimpleNamespace(priority="inconnu", code="x", message="y")
    html = alert_card_html(alert)
    assert "sp-alert-info" in html
    assert "Information" in html
