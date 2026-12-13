"""M5 — interface Streamlit de Smart Parking.

Trois modes explicites :
- **Démonstration locale** : fichiers d'expérimentation ou imports manuels,
  clairement signalés comme non représentatifs du flux final ;
- **Pipeline M1-M3 (vidéo)** : M1 + M2 + M3 (+ M7 optionnel) via
  ``VideoSnapshotProvider`` ;
- **Intégration M1-M3 (adaptateur)** : attend un ``SnapshotProvider`` fourni par
  le code appelant.

Aucun faux module d'acquisition n'est simulé.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import streamlit as st

from smart_parking.alerts import AlertEngine
from smart_parking.common.models import OccupancyResult
from smart_parking.dashboard.presentation import (
    alerts_to_dataframe,
    annotate_parking,
    format_duration,
    latest_results_by_space,
    metrics_to_dataframe,
    results_to_dataframe,
    series_to_dataframe,
    statistics_to_dataframe,
    status_label,
    summarize_results,
)
from smart_parking.dashboard.sources import (
    DataSourceError,
    ParkingSnapshot,
    SnapshotProvider,
    build_snapshot,
    decode_uploaded_image,
    decode_uploaded_json,
    discover_demo_frames,
    get_demo_paths,
    load_demo_snapshot,
    load_spaces_config,
    parse_space_config,
)
from smart_parking.detection import (
    DetectionInputError,
    DetectorConfig,
    DetectorConfigError,
    detect_all_spaces,
)
from smart_parking.history import HistoryRepository, HistoryStorageError, HistoryValidationError
from smart_parking.preprocessing import PreprocessConfig, PreprocessError
from smart_parking.shadows import ShadowConfig, ShadowError


@dataclass(frozen=True)
class PeriodSettings:
    label: str
    duration: timedelta
    bucket_seconds: float


_PERIODS: dict[str, PeriodSettings] = {
    "1 heure": PeriodSettings("1 heure", timedelta(hours=1), 300.0),
    "6 heures": PeriodSettings("6 heures", timedelta(hours=6), 900.0),
    "24 heures": PeriodSettings("24 heures", timedelta(hours=24), 1800.0),
    "7 jours": PeriodSettings("7 jours", timedelta(days=7), 7200.0),
}


def project_root() -> Path:
    """Racine du dépôt, configurable via ``SMART_PARKING_ROOT``."""

    configured = os.environ.get("SMART_PARKING_ROOT")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[3]


def default_db_path(root: Path) -> Path:
    configured = os.environ.get("SMART_PARKING_DB")
    if configured:
        return Path(configured).expanduser()
    return root / "data" / "outputs" / "parking_history.db"


def run_dashboard(live_provider: SnapshotProvider | None = None) -> None:
    """Point d'entrée Streamlit.

    ``live_provider`` permet de brancher M1/M2/M3 ultérieurement ::

        run_dashboard(live_provider=MonAdaptateurM1M2M3())
    """

    root = project_root()
    st.title("🅿️ Smart Parking — dashboard")
    st.caption(
        "M4 occupation • M6 historique SQLite • M9 alertes • M5 visualisation. "
        "La confiance n'est pas calibrée tant que des données annotées réelles "
        "n'ont pas été utilisées."
    )

    with st.sidebar:
        st.header("Source de données")
        mode = st.radio(
            "Mode",
            [
                "Démonstration locale",
                "Pipeline M1-M3 (vidéo)",
                "Intégration M1-M3 (adaptateur)",
            ],
            index=2 if live_provider is not None else 0,
            help=(
                "La démonstration lit des fichiers d'expérimentation. "
                "Le pipeline local utilise M1+M2+M3. "
                "L'intégration attend un adaptateur fourni par le code."
            ),
        )
        db_path_text = st.text_input(
            "Base SQLite (M6)",
            value=str(default_db_path(root)),
            help="Chemin du fichier de persistance. Évitez ':memory:'.",
        )
        period_label = st.selectbox(
            "Période des statistiques",
            list(_PERIODS),
            index=2,
        )
        detector_config = _detector_config_sidebar()

    try:
        repository = HistoryRepository(db_path_text)
    except (HistoryValidationError, HistoryStorageError, OSError) as exc:
        st.error(f"Base d'historique indisponible : {exc}")
        st.stop()
        return

    period = _PERIODS[period_label]

    snapshot: ParkingSnapshot | None = None
    if mode == "Intégration M1-M3 (adaptateur)":
        if live_provider is None:
            st.info(
                "Aucun adaptateur n'est branché. "
                "Le dashboard n'invente pas de flux caméra. "
                "Fournissez un `SnapshotProvider` à `run_dashboard()` ou "
                "utilisez le mode « Pipeline M1-M3 (vidéo) ». "
            )
            with st.expander("Contrat d'intégration attendu"):
                st.markdown(
                    """
                    Votre adaptateur doit retourner un `ParkingSnapshot` avec :

                    - `frame_gray` : frame prétraitée M3, `uint8` 2D ;
                    - `reference_gray` : référence vide compatible ;
                    - `spaces` : places M2 (`space_id`, `polygon`, `available`) ;
                    - `polygon_reference_size` : résolution des polygones ;
                    - `source_label` et `metadata`.

                    M4 reste le seul module qui décide de l'occupation.
                    """
                )
        else:
            try:
                snapshot = live_provider.load_snapshot()
            except Exception as exc:  # noqa: BLE001 - affichage utilisateur
                st.error(f"Impossible de charger le snapshot M1-M3 : {exc}")
    elif mode == "Pipeline M1-M3 (vidéo)":
        snapshot = _pipeline_snapshot_sidebar(root)
    else:
        snapshot = _demo_snapshot_sidebar(root)

    if snapshot is not None:
        _render_analysis(snapshot, detector_config, repository, period)
    elif mode == "Démonstration locale":
        st.warning(
            "Aucune donnée de démonstration disponible. Importez une frame, "
            "sa référence vide et un fichier de polygones dans la barre latérale."
        )

    _render_history_section(repository, period)
    st.divider()
    st.caption(
        "Projet pédagogique — OpenCV, NumPy, Pandas, Streamlit, SQLite. "
        "Aucune validation sur un parking réel n'est revendiquée."
    )


def _detector_config_sidebar() -> DetectorConfig:
    with st.sidebar.expander("Paramètres M4", expanded=False):
        pixel_diff = st.number_input(
            "Seuil de différence pixel", min_value=0, max_value=255, value=20, step=1
        )
        ratio_free = st.number_input(
            "Ratio changé — libre", min_value=0.0, max_value=1.0, value=0.02, step=0.01
        )
        ratio_occupied = st.number_input(
            "Ratio changé — occupé", min_value=0.0, max_value=1.0, value=0.08, step=0.01
        )
        mean_free = st.number_input(
            "Différence moyenne — libre", min_value=0.0, value=5.0, step=1.0
        )
        mean_occupied = st.number_input(
            "Différence moyenne — occupé", min_value=0.0, value=12.0, step=1.0
        )
        std_free = st.number_input(
            "Écart-type — libre", min_value=0.0, value=30.0, step=1.0
        )
        std_occupied = st.number_input(
            "Écart-type — occupé", min_value=0.0, value=35.0, step=1.0
        )
        morphology = st.checkbox("Nettoyage morphologique", value=True)
        kernel = st.selectbox("Noyau morphologique", [1, 3, 5, 7], index=2)
        edge_vote = st.checkbox("Vote des contours Canny", value=True)
        min_free = st.slider("Votes libres minimum", 1, 4, 2)
        min_occupied = st.slider("Votes occupés minimum", 1, 4, 2)
    try:
        return DetectorConfig(
            pixel_diff_threshold=int(pixel_diff),
            diff_ratio_free=float(ratio_free),
            diff_ratio_occupied=float(ratio_occupied),
            diff_mean_free=float(mean_free),
            diff_mean_occupied=float(mean_occupied),
            std_free=float(std_free),
            std_occupied=float(std_occupied),
            morphology_enabled=bool(morphology),
            morph_kernel_size=int(kernel),
            enable_edge_vote=bool(edge_vote),
            min_free_votes=int(min_free),
            min_occupied_votes=int(min_occupied),
        )
    except DetectorConfigError as exc:
        st.sidebar.error(f"Paramètres M4 invalides : {exc}")
        return DetectorConfig()


def _demo_snapshot_sidebar(root: Path) -> ParkingSnapshot | None:
    with st.sidebar:
        st.header("Démonstration")
        defaults = get_demo_paths(root)
        has_demo = all(path.is_file() for path in defaults.values())
        use_demo = st.checkbox(
            "Utiliser les fichiers de démonstration du dépôt",
            value=has_demo,
            help=(
                "Images extraites de la vidéo d'expérimentation. "
                "Ce n'est pas le flux final M1/M3."
            ),
        )
        frame_options = discover_demo_frames(root)
        selected_frame_path: Path | None = None
        if use_demo:
            if not frame_options:
                st.warning("Fichiers de démonstration introuvables ou incompatibles.")
            else:
                labels = [item["label"] for item in frame_options]
                selected_label = st.selectbox("Frame de démonstration", labels, index=0)
                selected_frame_path = Path(
                    frame_options[labels.index(selected_label)]["path"]
                )
                st.caption(f"Fichier : `{selected_frame_path}`")

        st.markdown("**Import manuel (mode démo)**")
        frame_upload = st.file_uploader(
            "Frame courante (PNG/JPG)",
            type=["png", "jpg", "jpeg", "bmp"],
            key="upload_frame",
        )
        reference_upload = st.file_uploader(
            "Référence vide (PNG/JPG)",
            type=["png", "jpg", "jpeg", "bmp"],
            key="upload_reference",
        )
        config_upload = st.file_uploader(
            "Polygones M2 (JSON)", type=["json"], key="upload_config"
        )

    try:
        if frame_upload is not None or reference_upload is not None:
            if frame_upload is None or reference_upload is None:
                st.error("Importez la frame ET sa référence vide pour utiliser vos images.")
                return None
            frame = decode_uploaded_image(frame_upload.getvalue(), grayscale=True)
            reference = decode_uploaded_image(reference_upload.getvalue(), grayscale=True)
            if config_upload is not None:
                payload = decode_uploaded_json(config_upload.getvalue())
                space_config = parse_space_config(payload)
            else:
                if not defaults["config"].is_file():
                    st.error("Aucun fichier de polygones JSON fourni.")
                    return None
                space_config = load_spaces_config(defaults["config"])
            return build_snapshot(
                frame,
                reference,
                space_config,
                source_label="Import manuel — mode démonstration",
                is_demo=True,
                metadata={
                    "frame_name": getattr(frame_upload, "name", "upload"),
                    "reference_name": getattr(reference_upload, "name", "upload"),
                },
            )

        if use_demo:
            if selected_frame_path is None:
                return None
            if not defaults["config"].is_file():
                st.error(f"Configuration de démonstration absente : {defaults['config']}")
                return None
            return load_demo_snapshot(
                root,
                config_path=defaults["config"],
                frame_path=selected_frame_path,
                reference_path=defaults["reference"],
            )
    except DataSourceError as exc:
        st.error(str(exc))
        return None
    except Exception as exc:  # noqa: BLE001 - l'UI doit rester utilisable
        st.error(f"Impossible de préparer la démonstration : {exc}")
        return None
    return None


def _pipeline_snapshot_sidebar(root: Path) -> ParkingSnapshot | None:
    """Construit un snapshot via M1 (vidéo) + M2 (JSON) + M3 (prétraitement)."""

    # Import local : évite un cycle dashboard.views <-> pipeline <-> dashboard.
    from smart_parking.pipeline import PipelineError, VideoSnapshotProvider

    default_video = root / "data" / "raw" / "parking_mouvements.mp4"
    default_reference = root / "data" / "outputs" / "reference_vide.png"
    default_config = root / "config" / "parking_spaces.demo.json"
    if not default_config.is_file():
        default_config = root / "config" / "parking_spaces.example.json"

    with st.sidebar:
        st.header("Pipeline M1-M3")
        source_text = st.text_input(
            "Vidéo ou index caméra (M1)",
            value=str(default_video) if default_video.is_file() else "",
            help="Chemin d'un fichier vidéo, ou un index entier (ex. 0) pour une caméra.",
        )
        config_text = st.text_input(
            "Configuration des places (M2)",
            value=str(default_config),
        )
        reference_mode = st.radio(
            "Référence vide",
            ["Image de référence", "Frame de référence dans la vidéo"],
        )
        reference_path_text = ""
        reference_frame_index = 0
        if reference_mode == "Image de référence":
            reference_path_text = st.text_input(
                "Image de référence (couleur)",
                value=str(default_reference) if default_reference.is_file() else "",
            )
        else:
            reference_frame_index = int(
                st.number_input("Index de la frame vide", min_value=0, value=0, step=1)
            )
        frame_index = int(
            st.number_input("Index de la frame à analyser", min_value=0, value=0, step=1)
        )

        with st.expander("Prétraitement M3", expanded=False):
            use_clahe = st.checkbox("CLAHE", value=True)
            clahe_clip = st.number_input(
                "Limite CLAHE", min_value=0.1, value=2.0, step=0.1
            )
            use_blur = st.checkbox("Flou gaussien", value=True)
            blur_kernel = st.selectbox("Noyau du flou", [1, 3, 5, 7], index=2)

        with st.expander("Ombres M7", expanded=False):
            use_shadows = st.checkbox("Supprimer les ombres avant M3", value=False)
            min_value_ratio = st.number_input(
                "Rapport V minimal", min_value=0.0, max_value=1.0, value=0.35, step=0.05
            )
            max_value_ratio = st.number_input(
                "Rapport V maximal", min_value=0.0, max_value=1.0, value=0.98, step=0.01
            )

    try:
        if not source_text.strip():
            st.error("Indiquez une vidéo ou un index de caméra pour le pipeline M1.")
            return None
        source: str | int
        if source_text.strip().isdigit():
            source = int(source_text.strip())
        else:
            source = source_text.strip()

        preprocess_config = PreprocessConfig(
            use_clahe=bool(use_clahe),
            clahe_clip_limit=float(clahe_clip),
            use_blur=bool(use_blur),
            blur_kernel_size=int(blur_kernel),
        )
        shadow_config = None
        if use_shadows:
            shadow_config = ShadowConfig(
                min_value_ratio=float(min_value_ratio),
                max_value_ratio=float(max_value_ratio),
            )

        provider = VideoSnapshotProvider(
            source,
            config_text.strip(),
            reference_path=(
                reference_path_text.strip()
                if reference_mode == "Image de référence"
                else None
            ),
            reference_frame_index=(
                reference_frame_index
                if reference_mode == "Frame de référence dans la vidéo"
                else None
            ),
            frame_index=frame_index,
            preprocess_config=preprocess_config,
            shadow_config=shadow_config,
        )
        return provider.load_snapshot()
    except (PipelineError, PreprocessError, ShadowError) as exc:
        st.error(f"Pipeline M1-M3 impossible : {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 - l'UI doit rester utilisable
        st.error(f"Erreur inattendue du pipeline M1-M3 : {exc}")
        return None


def _snapshot_fingerprint(snapshot: ParkingSnapshot, config: DetectorConfig) -> str:
    digest = hashlib.sha256()
    digest.update(snapshot.frame_gray.tobytes())
    digest.update(snapshot.reference_gray.tobytes())
    digest.update(
        repr(
            [
                (space.space_id, space.polygon, space.available)
                for space in snapshot.spaces
            ]
        ).encode("utf-8")
    )
    digest.update(repr(config.to_dict()).encode("utf-8"))
    digest.update(repr(snapshot.polygon_reference_size).encode("utf-8"))
    return digest.hexdigest()


def _render_analysis(
    snapshot: ParkingSnapshot,
    detector_config: DetectorConfig,
    repository: HistoryRepository,
    period: PeriodSettings,
) -> None:
    fingerprint = _snapshot_fingerprint(snapshot, detector_config)
    stored = st.session_state.get("analysis")

    if snapshot.is_demo:
        st.warning(
            "Mode démonstration : données locales d'expérimentation. "
            "Aucune conclusion sur un parking réel ne doit être tirée de ces images."
        )
    else:
        st.success(f"Source d'intégration : {snapshot.source_label}")

    info_columns = st.columns([2, 1])
    with info_columns[0]:
        st.write(
            f"**{len(snapshot.spaces)} place(s)** • "
            f"frame {snapshot.frame_gray.shape[1]}x{snapshot.frame_gray.shape[0]} • "
            f"référence compatible"
        )
        if snapshot.metadata:
            with st.expander("Métadonnées de la source"):
                st.json(snapshot.metadata)
    with info_columns[1]:
        analyze_clicked = st.button("Analyser cette frame", type="primary", use_container_width=True)

    if analyze_clicked:
        with st.spinner("Analyse M4 en cours…"):
            try:
                results = detect_all_spaces(
                    snapshot.frame_gray,
                    snapshot.reference_gray,
                    snapshot.spaces,
                    detector_config,
                    polygon_reference_size=snapshot.polygon_reference_size,
                    continue_on_error=True,
                )
            except (DetectionInputError, ValueError) as exc:
                st.error(f"Analyse impossible : {exc}")
                return

            engine = _get_alert_engine(repository)
            stats_before = repository.get_statistics(
                datetime.now(timezone.utc) - period.duration,
                datetime.now(timezone.utc),
            )
            series_before = repository.get_occupancy_series(
                datetime.now(timezone.utc) - period.duration,
                datetime.now(timezone.utc),
                bucket_seconds=period.bucket_seconds,
            )
            alerts = engine.evaluate(
                results,
                stats=stats_before,
                occupancy_series=series_before,
            )
            saved_ids: list[int | None] = []
            save_error: str | None = None
            try:
                saved_ids = repository.record_many(results)
            except (HistoryValidationError, HistoryStorageError) as exc:
                save_error = str(exc)

            st.session_state["analysis"] = {
                "fingerprint": fingerprint,
                "results": results,
                "alerts": alerts,
                "saved_ids": saved_ids,
                "save_error": save_error,
                "analyzed_at": datetime.now(timezone.utc),
                "source_label": snapshot.source_label,
            }
            stored = st.session_state["analysis"]

    if not stored or stored.get("fingerprint") != fingerprint:
        st.info(
            "La frame ou les paramètres ont changé. Cliquez sur **Analyser cette frame** "
            "pour produire de nouveaux résultats."
        )
        if stored:
            st.caption(
                f"Derniers résultats affichés pour : {stored.get('source_label', 'source inconnue')}"
            )
        return

    results: list[OccupancyResult] = stored["results"]
    alerts = stored["alerts"]
    if stored.get("save_error"):
        st.error(f"Résultats affichés mais non enregistrés dans M6 : {stored['save_error']}")

    summary = summarize_results(results)
    _render_summary(summary)
    st.divider()

    latest = latest_results_by_space(results)
    space_ids = [space.space_id for space in snapshot.spaces]
    selected = st.selectbox(
        "Inspecter une place",
        ["—"] + space_ids,
        index=0,
    )
    selected_id = None if selected == "—" else selected

    map_column, details_column = st.columns([3, 2])
    with map_column:
        annotated = annotate_parking(
            snapshot.frame_gray,
            snapshot.spaces,
            results,
            selected_space_id=selected_id,
            polygon_reference_size=snapshot.polygon_reference_size,
        )
        st.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            caption="Vue du parking — vert libre, rouge occupé, orange incertain, gris indisponible",
            use_container_width=True,
        )
    with details_column:
        if selected_id is None:
            st.markdown("#### Alertes M9")
            _render_alerts(alerts)
        else:
            result = latest.get(selected_id)
            _render_space_details(selected_id, result)

    st.divider()
    alerts_tab, stats_tab, history_tab = st.tabs(
        ["Alertes M9", "Statistiques M6", "Historique récent"]
    )
    with alerts_tab:
        _render_alerts(alerts, full_list=True)
    with stats_tab:
        _render_statistics(repository, period)
    with history_tab:
        _render_recent_history(repository)


def _get_alert_engine(repository: HistoryRepository) -> AlertEngine:
    """Un moteur par session, initialisé avec l'état persisté."""

    engine = st.session_state.get("alert_engine")
    engine_db = st.session_state.get("alert_engine_db")
    db_key = str(repository.db_path)
    if engine is None or engine_db != db_key:
        engine = AlertEngine()
        engine.seed_statuses(repository.get_current_results().values())
        st.session_state["alert_engine"] = engine
        st.session_state["alert_engine_db"] = db_key
    return engine


def _render_summary(summary) -> None:
    columns = st.columns(6)
    columns[0].metric("Places", summary.total)
    columns[1].metric("Libres", summary.free)
    columns[2].metric("Occupées", summary.occupied)
    columns[3].metric("Incertaines", summary.uncertain)
    columns[4].metric("Indisponibles", summary.unavailable)
    columns[5].metric(
        "Occupation résolue",
        "n/a" if summary.occupancy_percentage is None else f"{summary.occupancy_percentage:.1f}%",
        help="Occupées / (libres + occupées). Les statuts incertain et indisponible sont exclus.",
    )


def _render_space_details(space_id: str, result: OccupancyResult | None) -> None:
    st.markdown(f"#### Place {space_id}")
    if result is None:
        st.info("Aucun résultat pour cette place.")
        return
    st.metric("Statut", status_label(result.status))
    st.caption(
        "Confiance : non calibrée (None). La décision est expliquée par les métriques."
    )
    st.dataframe(metrics_to_dataframe(result), use_container_width=True, hide_index=True)
    metrics = result.metrics
    decision = metrics.get("decision") if isinstance(metrics, dict) else None
    if isinstance(decision, dict):
        reasons = decision.get("reason") or []
        if reasons:
            with st.expander("Justification de la décision", expanded=True):
                for reason in reasons:
                    st.write(f"- {reason}")


def _render_alerts(alerts: Sequence[Any], *, full_list: bool = False) -> None:
    if not alerts:
        st.success("Aucune alerte active pour cette analyse.")
        return
    displayed = alerts if full_list else alerts[:3]
    for alert in displayed:
        prefix = {
            "critical": "🚨 Critique",
            "warning": "⚠️ Attention",
            "info": "ℹ️ Information",
        }.get(alert.priority, alert.priority)
        text = f"**{prefix} — {alert.code}**\n\n{alert.message}"
        if alert.priority == "critical":
            st.error(text)
        elif alert.priority == "warning":
            st.warning(text)
        else:
            st.info(text)
        if full_list and alert.details:
            with st.expander(f"Détails {alert.code}"):
                st.json(alert.details)
    if not full_list and len(alerts) > len(displayed):
        st.caption(f"{len(alerts) - len(displayed)} autre(s) alerte(s) dans l'onglet Alertes M9.")


def _render_statistics(repository: HistoryRepository, period: PeriodSettings) -> None:
    st.markdown("#### Statistiques sur la période")
    end = datetime.now(timezone.utc)
    start = end - period.duration
    try:
        stats = repository.get_statistics(start, end)
        series = repository.get_occupancy_series(
            start,
            end,
            bucket_seconds=period.bucket_seconds,
        )
    except (HistoryValidationError, HistoryStorageError) as exc:
        st.error(f"Statistiques indisponibles : {exc}")
        return

    if not stats.has_data:
        st.info(
            "Aucun événement enregistré sur cette période. "
            "Lancez une analyse puis revenez ici."
        )
        return

    columns = st.columns(4)
    columns[0].metric(
        "Taux d'occupation",
        "n/a" if stats.occupancy_rate is None else f"{100 * stats.occupancy_rate:.1f}%",
    )
    columns[1].metric("Événements", stats.total_events)
    columns[2].metric("Temps observé", format_duration(stats.observed_seconds))
    columns[3].metric(
        "Temps incertain",
        format_duration(stats.status_seconds["uncertain"]),
    )

    frame = series_to_dataframe(series)
    if not frame.empty:
        st.line_chart(
            frame.set_index("horodatage UTC")["taux occupation (%)"],
            height=260,
        )
    st.dataframe(
        statistics_to_dataframe(stats),
        use_container_width=True,
        hide_index=True,
    )


def _render_recent_history(repository: HistoryRepository, *, limit: int = 50) -> None:
    try:
        history = repository.get_history(limit=limit, ascending=False)
    except (HistoryValidationError, HistoryStorageError) as exc:
        st.error(f"Historique indisponible : {exc}")
        return
    if not history:
        st.info("Aucun événement enregistré.")
        return
    st.dataframe(results_to_dataframe(history), use_container_width=True, hide_index=True)


def _render_history_section(repository: HistoryRepository, period: PeriodSettings) -> None:
    st.divider()
    st.subheader("Historique et statistiques")
    _render_statistics(repository, period)
    st.subheader("Derniers événements")
    _render_recent_history(repository)
