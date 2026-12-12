"""TumorInsight: Research-oriented Indian breast cancer analytics & benchmark dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.eda import build_patient_table

PROJECT_ROOT = Path(__file__).resolve().parent
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_cleaned.csv"
EDA_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "summary_statistics.json"
EVAL_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "model_evaluation_summary.json"
CV_TABLE_PATH = PROJECT_ROOT / "outputs" / "tables" / "model_comparison_cv.csv"
TEST_TABLE_PATH = PROJECT_ROOT / "outputs" / "tables" / "model_comparison_test.csv"
MODELS_DIR = PROJECT_ROOT / "models"

ROSE_PRIMARY = "#B56576"
ROSE_DEEP = "#8E4A59"
ROSE_SOFT = "#DFB2BC"
ROSE_TINT = "#F7ECEF"
SLATE_PRIMARY = "#4A6572"
SLATE_LIGHT = "#8FA3B0"
AMBER_CONFLICT = "#C97B4B"
NEUTRAL_GREY = "#9AA5B1"
TEXT_DARK = "#1F2933"
TEXT_MUTED = "#52606D"
BORDER_COLOR = "#E5E7EB"


st.set_page_config(
    page_title="TumorInsight | Breast Cancer Research Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply minimal white/grey surfaces, muted rose accents, and clean typography."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: {TEXT_DARK};
        }}
        .stApp {{
            background-color: #F9FAFB;
            color: {TEXT_DARK};
        }}
        /* Light top header bar (fix dark-mode black header bar) */
        header[data-testid="stHeader"] {{
            background-color: #F9FAFB !important;
            border-bottom: 1px solid {BORDER_COLOR};
            color: {TEXT_DARK} !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        header[data-testid="stHeader"] span,
        div[data-testid="stToolbar"] button,
        div[data-testid="stToolbar"] svg,
        div[data-testid="stToolbar"] span {{
            color: {TEXT_DARK} !important;
            fill: {TEXT_DARK} !important;
        }}
        div[data-testid="stDecoration"] {{
            background: linear-gradient(90deg, {ROSE_PRIMARY}, {SLATE_PRIMARY});
            height: 2px;
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1380px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF !important;
            border-right: 1px solid {BORDER_COLOR};
            color: {TEXT_DARK} !important;
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.25rem;
        }}
        /* Force high-contrast dark text across sidebar & widgets even under OS dark theme */
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] p {{
            color: {TEXT_DARK} !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] p {{
            color: {TEXT_MUTED} !important;
        }}
        section[data-testid="stSidebar"] button[kind="headerNoPadding"],
        section[data-testid="stSidebar"] svg {{
            color: {TEXT_MUTED} !important;
        }}
        /* Sidebar brand & nav */
        .ti-brand {{
            padding-bottom: 0.75rem;
            border-bottom: 1px solid {BORDER_COLOR};
            margin-bottom: 0.85rem;
        }}
        .ti-brand-name {{
            font-size: 1.25rem;
            font-weight: 700;
            color: {TEXT_DARK};
            letter-spacing: -0.02em;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }}
        .ti-brand-dot {{
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background-color: {ROSE_PRIMARY};
            display: inline-block;
        }}
        .ti-brand-sub {{
            font-size: 0.78rem;
            color: {TEXT_MUTED};
            margin-top: 0.2rem;
        }}
        div[data-testid="stSidebar"] div[role="radiogroup"] label {{
            border-radius: 8px;
            padding: 0.34rem 0.6rem;
            margin-bottom: 0.18rem;
            border: 1px solid transparent;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        div[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            color: {TEXT_DARK} !important;
            font-weight: 500 !important;
            font-size: 0.91rem !important;
        }}
        div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: #F4F5F7 !important;
        }}
        div[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {ROSE_TINT} !important;
            border-color: #E8CBD2 !important;
        }}
        div[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: {ROSE_DEEP} !important;
            font-weight: 600 !important;
        }}
        /* Multiselect, selectbox, slider, segmented control, expander light-surface overrides */
        div[data-baseweb="select"] > div {{
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            color: {TEXT_DARK} !important;
        }}
        div[data-baseweb="select"] input,
        div[data-baseweb="select"] span {{
            color: {TEXT_DARK} !important;
        }}
        span[data-baseweb="tag"] {{
            background-color: {ROSE_TINT} !important;
            border: 1px solid #E8CBD2 !important;
            color: {ROSE_DEEP} !important;
        }}
        span[data-baseweb="tag"] span {{
            color: {ROSE_DEEP} !important;
            font-weight: 500 !important;
        }}
        div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
        div[data-testid="stSlider"] div[data-testid="stTickBarMax"],
        div[data-testid="stSlider"] div[data-testid="stThumbValue"] {{
            color: {TEXT_DARK} !important;
        }}
        div[data-testid="stMainBlockContainer"] label,
        div[data-testid="stMainBlockContainer"] div[data-testid="stWidgetLabel"] p,
        div[data-testid="stMainBlockContainer"] div[data-testid="stCaptionContainer"] p,
        div[data-testid="stMainBlockContainer"] h1,
        div[data-testid="stMainBlockContainer"] h2,
        div[data-testid="stMainBlockContainer"] h3,
        div[data-testid="stMainBlockContainer"] h4 {{
            color: {TEXT_DARK} !important;
        }}
        div[data-testid="stExpander"] {{
            background-color: #FFFFFF !important;
            border: 1px solid {BORDER_COLOR} !important;
            border-radius: 10px !important;
        }}
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary p {{
            color: {TEXT_DARK} !important;
            font-weight: 600 !important;
        }}
        button[kind="secondary"] {{
            background-color: #FFFFFF !important;
            color: {TEXT_DARK} !important;
            border: 1px solid #CBD5E1 !important;
        }}
        button[kind="secondary"]:hover {{
            background-color: {ROSE_TINT} !important;
            border-color: {ROSE_PRIMARY} !important;
            color: {ROSE_DEEP} !important;
        }}
        div[data-testid="stButtonGroup"] button {{
            background-color: #F3F4F6 !important;
            color: {TEXT_DARK} !important;
            border-color: #D1D5DB !important;
        }}
        div[data-testid="stButtonGroup"] button[aria-checked="true"],
        div[data-testid="stButtonGroup"] button[aria-pressed="true"] {{
            background-color: {ROSE_TINT} !important;
            color: {ROSE_DEEP} !important;
            border-color: {ROSE_PRIMARY} !important;
            font-weight: 600 !important;
        }}
        /* Header card */
        .ti-header-card {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_COLOR};
            border-left: 4px solid {ROSE_PRIMARY};
            border-radius: 12px;
            padding: 1.15rem 1.45rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .ti-title {{
            font-size: 1.5rem;
            font-weight: 700;
            color: {TEXT_DARK};
            margin: 0;
            letter-spacing: -0.025em;
        }}
        .ti-subtitle {{
            font-size: 0.92rem;
            color: {TEXT_MUTED};
            margin-top: 0.25rem;
            margin-bottom: 0.65rem;
        }}
        .ti-pill {{
            display: inline-block;
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.045em;
            text-transform: uppercase;
            padding: 0.20rem 0.60rem;
            border-radius: 999px;
            margin-right: 0.45rem;
        }}
        .ti-pill-rose {{
            background-color: {ROSE_TINT};
            color: {ROSE_DEEP};
            border: 1px solid #E8CBD2;
        }}
        .ti-pill-slate {{
            background-color: #EEF2F5;
            color: {SLATE_PRIMARY};
            border: 1px solid #D9E2E8;
        }}
        /* KPI cards */
        .ti-kpi {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_COLOR};
            border-radius: 11px;
            padding: 0.95rem 1.1rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .ti-kpi-rose {{
            border-top: 3px solid {ROSE_PRIMARY};
        }}
        .ti-kpi-slate {{
            border-top: 3px solid {SLATE_PRIMARY};
        }}
        .ti-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {TEXT_MUTED};
            margin-top: 0.42rem;
            margin-bottom: 0.15rem;
        }}
        .ti-kpi-value {{
            font-size: 1.52rem;
            font-weight: 700;
            color: {TEXT_DARK};
            line-height: 1.18;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
        }}
        .ti-kpi-sub {{
            font-size: 0.77rem;
            color: {TEXT_MUTED};
            margin-top: 0.28rem;
            font-variant-numeric: tabular-nums;
        }}
        /* Section subheader & containers */
        .ti-group-label {{
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {TEXT_MUTED};
            margin: 0.35rem 0 0.5rem 0;
        }}
        .ti-insight-box {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_COLOR};
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            line-height: 1.55;
            font-size: 0.91rem;
        }}
        .ti-meta-strip {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 0.75rem;
            background-color: #FFFFFF;
            border: 1px solid {BORDER_COLOR};
            border-radius: 11px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 1rem;
        }}
        .ti-meta-item-k {{
            font-size: 0.70rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {TEXT_MUTED};
        }}
        .ti-meta-item-v {{
            font-size: 0.90rem;
            font-weight: 600;
            color: {TEXT_DARK};
            margin-top: 0.12rem;
            font-variant-numeric: tabular-nums;
        }}
        .ti-cohort-box {{
            background-color: #F8F9FA;
            border: 1px solid {BORDER_COLOR};
            border-radius: 9px;
            padding: 0.7rem 0.85rem;
            font-size: 0.82rem;
            color: {TEXT_DARK};
            font-variant-numeric: tabular-nums;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 385) -> go.Figure:
    """Apply consistent minimal white/grey Plotly chart styling with high-contrast text."""
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color=TEXT_DARK,
            size=12,
        ),
        margin=dict(l=48, r=24, t=58, b=58),
        legend=dict(
            bgcolor="rgba(255,255,255,0.94)",
            bordercolor=BORDER_COLOR,
            borderwidth=1,
            font=dict(size=11, color=TEXT_DARK),
        ),
        title=dict(font=dict(size=14, color=TEXT_DARK), x=0.01),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDER_COLOR, font=dict(color=TEXT_DARK, size=12)),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#CBD5E1",
        automargin=True,
        title_font=dict(color=TEXT_DARK, size=12),
        tickfont=dict(color=TEXT_MUTED, size=11),
    )
    fig.update_yaxes(
        gridcolor="#F1F3F5",
        linecolor="#CBD5E1",
        automargin=True,
        title_font=dict(color=TEXT_DARK, size=12),
        tickfont=dict(color=TEXT_MUTED, size=11),
    )
    return fig


def render_plotly(fig: go.Figure, height: int = 385) -> None:
    """Render a Plotly chart without Streamlit dark-theme color overrides."""
    st.plotly_chart(style_plotly(fig, height=height), theme=None, width="stretch")


def render_kpi_card(unit: str, label: str, value: str, subtext: str, accent: str = "slate") -> None:
    """Render a styled KPI card with an explicit unit-of-analysis badge."""
    pill_cls = "ti-pill-rose" if accent == "rose" else "ti-pill-slate"
    card_cls = "ti-kpi-rose" if accent == "rose" else "ti-kpi-slate"
    st.markdown(
        f"""
        <div class="ti-kpi {card_cls}">
            <span class="ti-pill {pill_cls}">{unit}</span>
            <div class="ti-kpi-label">{label}</div>
            <div class="ti-kpi-value">{value}</div>
            <div class="ti-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_cleaned_data() -> pd.DataFrame:
    """Load cleaned mammography metadata CSV."""
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset missing: {CLEANED_DATA_PATH}")
    return pd.read_csv(CLEANED_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> dict[str, Any]:
    """Load a JSON artifact from disk."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv_artifact(path_str: str) -> pd.DataFrame:
    """Load a CSV summary artifact from disk."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Required table missing: {path}")
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_saved_model_importances(eval_payload: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Read-only extraction of coefficients/feature importances from saved pipelines."""
    extracted: dict[str, pd.DataFrame] = {}
    saved_models = eval_payload.get("saved_models", {})
    for key in ("logistic_regression", "random_forest", "gradient_boosting"):
        model_path = Path(saved_models.get(key, MODELS_DIR / f"{key}.joblib"))
        if not model_path.exists():
            continue
        pipe = joblib.load(model_path)
        preprocessor = pipe.named_steps["preprocessor"]
        classifier = pipe.named_steps["classifier"]
        feature_names = [
            name.replace("num__", "").replace("cat__", "")
            for name in preprocessor.get_feature_names_out()
        ]
        if hasattr(classifier, "coef_"):
            vals = classifier.coef_[0]
            metric_col = "Coefficient (log-odds)"
        elif hasattr(classifier, "feature_importances_"):
            vals = classifier.feature_importances_
            metric_col = "Feature Importance"
        else:
            continue
        df_imp = pd.DataFrame({"Feature": feature_names, metric_col: vals})
        df_imp["AbsValue"] = df_imp[metric_col].abs()
        df_imp = df_imp.sort_values("AbsValue", ascending=True)
        extracted[key] = df_imp
    return extracted


def _reset_cohort_filters(defaults: dict[str, Any]) -> None:
    """Reset sidebar filter keys cleanly before widget instantiation."""
    for k, v in defaults.items():
        st.session_state[k] = v


def apply_sidebar_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, str, bool]:
    """Render navigation and exploratory cohort filters in the sidebar."""
    min_age, max_age = int(df["age_years"].min()), int(df["age_years"].max())
    densities = sorted(df["breast_density"].unique().tolist())
    lateralities = sorted(df["laterality"].unique().tolist())
    m_types = sorted(df["mammography_type"].unique().tolist())
    m_views = sorted(df["mammography_view"].unique().tolist())
    birads_vals = sorted(df["birads_category"].unique().tolist())
    labels = sorted(df["cancer_label"].unique().tolist())

    defaults = {
        "filter_age": (min_age, max_age),
        "filter_density": densities,
        "filter_lat": lateralities,
        "filter_type": m_types,
        "filter_view": m_views,
        "filter_birads": birads_vals,
        "filter_labels": labels,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    with st.sidebar:
        st.markdown(
            """
            <div class="ti-brand">
                <div class="ti-brand-name"><span class="ti-brand-dot"></span>TumorInsight</div>
                <div class="ti-brand-sub">Indian Breast Cancer Research Platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        section = st.radio(
            "Navigation",
            [
                "Overview",
                "Patient Analytics",
                "Clinical Analytics",
                "Model Performance",
                "Research Insights",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Cohort Filters**")
        st.caption("Applies to Overview, Patient & Clinical Analytics.")

        age_range = st.slider("Age (years)", min_value=min_age, max_value=max_age, key="filter_age")
        sel_density = st.multiselect("Breast Density", densities, key="filter_density")
        sel_lat = st.multiselect("Laterality", lateralities, key="filter_lat")
        sel_type = st.multiselect("Mammography Type", m_types, key="filter_type")
        sel_view = st.multiselect("Mammography View", m_views, key="filter_view")
        sel_birads = st.multiselect("BI-RADS Category", birads_vals, key="filter_birads")
        sel_labels = st.multiselect("Image Cancer Label", labels, key="filter_labels")

        mask = (
            df["age_years"].between(age_range[0], age_range[1])
            & df["breast_density"].isin(sel_density)
            & df["laterality"].isin(sel_lat)
            & df["mammography_type"].isin(sel_type)
            & df["mammography_view"].isin(sel_view)
            & df["birads_category"].isin(sel_birads)
            & df["cancer_label"].isin(sel_labels)
        )
        filtered_df = df.loc[mask].copy()
        is_filtered = len(filtered_df) != len(df)

        st.divider()
        st.markdown(
            f"""
            <div class="ti-cohort-box">
                <div style="font-weight:600;color:{TEXT_MUTED};font-size:0.72rem;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:0.35rem;">Active Cohort Scope</div>
                <div>Images: <strong>{len(filtered_df):,}</strong> / {len(df):,}</div>
                <div>Patients: <strong>{filtered_df['patient_id'].nunique():,}</strong> / {df['patient_id'].nunique():,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if is_filtered:
            st.markdown("")
            st.button(
                "Reset All Filters",
                on_click=_reset_cohort_filters,
                args=(defaults,),
                width="stretch",
            )

    return filtered_df, section, is_filtered


def render_page_header(title: str, subtitle: str, is_filtered: bool, benchmark_page: bool = False) -> None:
    """Render consistent editorial page header."""
    if benchmark_page:
        scope_badge = '<span class="ti-pill ti-pill-slate">Locked Evaluation Artifacts · No Live Retraining</span>'
    elif is_filtered:
        scope_badge = '<span class="ti-pill ti-pill-rose">Filtered Subset Active</span>'
    else:
        scope_badge = '<span class="ti-pill ti-pill-slate">Full Cohort · 2,636 Patients / 9,097 Views</span>'

    st.markdown(
        f"""
        <div class="ti-header-card">
            <div class="ti-title">{title}</div>
            <div class="ti-subtitle">{subtitle}</div>
            <span class="ti-pill ti-pill-rose">Research Analytics Only · Non-Diagnostic</span>
            {scope_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(
    df: pd.DataFrame,
    patient_df: pd.DataFrame,
    eda_summary: dict[str, Any],
    is_filtered: bool,
) -> None:
    """Render the Overview section distinguishing image-level and patient-level metrics."""
    render_page_header(
        "Cohort Overview",
        "Dual-level cohort summary separating view-level records from patient-grouped clinical observations.",
        is_filtered,
    )

    img_total = len(df)
    img_cancer = int((df["is_cancer"] == 1).sum())
    img_dense = int((df["breast_density"] == "dense").sum())
    pt_total = len(patient_df)
    pt_cancer = int((patient_df["is_cancer_any"] == 1).sum())
    pt_discordant = int((patient_df["cancer_status_3class"] == "discordant_mixed").sum())
    pt_conf_dens = int((patient_df["density_status_3class"] == "conflicting_mixed").sum())

    st.markdown('<div class="ti-group-label">Unit-of-Analysis Snapshot</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Image-Level", "Mammography Views", f"{img_total:,}", f"Across {pt_total:,} unique patients", "slate")
    with c2:
        render_kpi_card(
            "Image-Level",
            "Cancer-Labeled Views",
            f"{img_cancer:,}",
            f"{(img_cancer / img_total * 100):.2f}% positive · {img_dense:,} dense views",
            "rose",
        )
    with c3:
        render_kpi_card(
            "Patient-Level",
            "Patients (Any Cancer)",
            f"{pt_cancer:,} / {pt_total:,}",
            f"{(pt_cancer / pt_total * 100):.2f}% prevalence · {pt_discordant} discordant",
            "rose",
        )
    with c4:
        render_kpi_card(
            "Patient-Level",
            "Median Patient Age",
            f"{patient_df['age_years'].median():.0f} yrs",
            f"IQR {patient_df['age_years'].quantile(0.25):.0f}–{patient_df['age_years'].quantile(0.75):.0f} · {pt_conf_dens} density conflicts",
            "slate",
        )

    st.markdown("")
    col_left, col_right = st.columns(2)

    with col_left:
        img_counts = df["cancer_label"].value_counts()
        pt_counts = patient_df["cancer_status_3class"].value_counts()
        comp_df = pd.DataFrame(
            {
                "Group": [
                    "Image:<br>not_cancer",
                    "Image:<br>cancer",
                    "Patient:<br>not_cancer_only",
                    "Patient:<br>discordant_mixed",
                    "Patient:<br>cancer_only",
                ],
                "Count": [
                    int(img_counts.get("not_cancer", 0)),
                    int(img_counts.get("cancer", 0)),
                    int(pt_counts.get("not_cancer_only", 0)),
                    int(pt_counts.get("discordant_mixed", 0)),
                    int(pt_counts.get("cancer_only", 0)),
                ],
                "Share": [
                    int(img_counts.get("not_cancer", 0)) / img_total * 100,
                    int(img_counts.get("cancer", 0)) / img_total * 100,
                    int(pt_counts.get("not_cancer_only", 0)) / pt_total * 100,
                    int(pt_counts.get("discordant_mixed", 0)) / pt_total * 100,
                    int(pt_counts.get("cancer_only", 0)) / pt_total * 100,
                ],
                "Color": [SLATE_PRIMARY, ROSE_PRIMARY, SLATE_PRIMARY, AMBER_CONFLICT, ROSE_DEEP],
            }
        )
        fig_comp = go.Figure(
            go.Bar(
                x=comp_df["Group"],
                y=comp_df["Count"],
                marker_color=comp_df["Color"],
                text=[f"{c:,}<br>({s:.1f}%)" for c, s in zip(comp_df["Count"], comp_df["Share"])],
                textposition="outside",
                hovertemplate="%{x}<br>Count: %{y:,}<extra></extra>",
            )
        )
        fig_comp.add_vline(x=1.5, line_dash="dot", line_color="#CBD5E1", line_width=1.5)
        fig_comp.update_layout(
            title="Diagnostic Composition: Image-Level vs. Patient-Level",
            yaxis_title="Count (Views or Patients)",
        )
        fig_comp.update_yaxes(range=[0, max(comp_df["Count"].max() * 1.22, 10)])
        render_plotly(fig_comp, height=400)

    with col_right:
        img_med = float(df["age_years"].median())
        pt_med = float(patient_df["age_years"].median())
        fig_age = go.Figure()
        fig_age.add_trace(
            go.Histogram(
                x=df["age_years"],
                xbins=dict(start=20, end=90, size=5),
                histnorm="probability density",
                name=f"Image-level (n={img_total:,}, med={img_med:.0f}y)",
                marker_color=SLATE_LIGHT,
                opacity=0.6,
                hovertemplate="Age %{x}y<br>Density: %{y:.4f}<extra>Image-level</extra>",
            )
        )
        fig_age.add_trace(
            go.Histogram(
                x=patient_df["age_years"],
                xbins=dict(start=20, end=90, size=5),
                histnorm="probability density",
                name=f"Patient-level (n={pt_total:,}, med={pt_med:.0f}y)",
                marker_color=ROSE_PRIMARY,
                opacity=0.55,
                hovertemplate="Age %{x}y<br>Density: %{y:.4f}<extra>Patient-level</extra>",
            )
        )
        fig_age.add_vline(
            x=pt_med,
            line_dash="dash",
            line_color=ROSE_DEEP,
            line_width=1.5,
            annotation_text=f"Patient median: {pt_med:.0f}y",
            annotation_position="top right",
            annotation_font_color=ROSE_DEEP,
        )
        fig_age.update_layout(
            barmode="overlay",
            title="Age Distribution Comparison: Image-Level vs. Patient-Level",
            xaxis_title="Age (years)",
            yaxis_title="Probability Density",
        )
        render_plotly(fig_age, height=400)

    with st.expander("Documented Image-to-Patient Aggregation Rules", expanded=False):
        rules = eda_summary["aggregation_rules"]
        rules_df = pd.DataFrame(
            [
                {"Field": "Unit of Analysis", "Aggregation Rule": f"{rules['unit_of_analysis']['image_level']} {rules['unit_of_analysis']['patient_level']}"},
                {"Field": "Age", "Aggregation Rule": rules["age_years"]},
                {"Field": "Cancer Label", "Aggregation Rule": rules["cancer_label"]},
                {"Field": "Breast Density", "Aggregation Rule": rules["breast_density"]},
                {"Field": "BI-RADS Category", "Aggregation Rule": rules["birads_category"]},
                {"Field": "Laterality", "Aggregation Rule": rules["laterality"]},
                {"Field": "Missingness", "Aggregation Rule": rules["missingness"]},
            ]
        )
        st.dataframe(rules_df, hide_index=True, width="stretch")


def render_patient_analytics(df: pd.DataFrame, patient_df: pd.DataFrame, is_filtered: bool) -> None:
    """Render patient-level analytics preserving conflicting density and cancer observations."""
    render_page_header(
        "Patient Analytics",
        "Patient-grouped distributions preserving discordant unilateral diagnoses and mixed density observations.",
        is_filtered,
    )

    pt_total = len(patient_df)
    bilateral_cnt = int((patient_df["laterality_coverage"] == "bilateral_L_R").sum())
    discordant_cnt = int((patient_df["cancer_status_3class"] == "discordant_mixed").sum())
    conf_dens_cnt = int((patient_df["density_status_3class"] == "conflicting_mixed").sum())
    med_imgs = float(patient_df["image_count"].median())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Patient-Level", "Unique Patients", f"{pt_total:,}", f"Median {med_imgs:.0f} views/patient", "slate")
    with c2:
        render_kpi_card(
            "Patient-Level",
            "Bilateral Imaging (L & R)",
            f"{bilateral_cnt:,}",
            f"{(bilateral_cnt / pt_total * 100):.1f}% of patients",
            "slate",
        )
    with c3:
        render_kpi_card(
            "Patient-Level",
            "Discordant Cancer Labels",
            f"{discordant_cnt:,}",
            "Both cancer & not_cancer views preserved",
            "rose",
        )
    with c4:
        render_kpi_card(
            "Patient-Level",
            "Conflicting Breast Density",
            f"{conf_dens_cnt:,}",
            "Both dense & not_dense views preserved",
            "rose",
        )

    st.markdown("")
    col1, col2 = st.columns(2)

    with col1:
        age_bins = pd.cut(patient_df["age_years"], bins=[20, 30, 40, 50, 60, 70, 90], right=False)
        age_ct = pd.crosstab(age_bins, patient_df["cancer_label_any"]).reindex(
            columns=["not_cancer", "cancer"], fill_value=0
        )
        age_ct["total"] = age_ct["not_cancer"] + age_ct["cancer"]
        age_ct["cancer_rate"] = np.where(age_ct["total"] > 0, age_ct["cancer"] / age_ct["total"] * 100, 0.0)
        bracket_labels = [str(idx) for idx in age_ct.index]

        fig_age = make_subplots(specs=[[{"secondary_y": True}]])
        fig_age.add_trace(
            go.Bar(
                x=bracket_labels,
                y=age_ct["not_cancer"],
                name="Not Cancer",
                marker_color=SLATE_LIGHT,
                hovertemplate="Age %{x}<br>Not Cancer: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_age.add_trace(
            go.Bar(
                x=bracket_labels,
                y=age_ct["cancer"],
                name="Cancer (Any View)",
                marker_color=ROSE_PRIMARY,
                hovertemplate="Age %{x}<br>Cancer: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_age.add_trace(
            go.Scatter(
                x=bracket_labels,
                y=age_ct["cancer_rate"].round(2),
                customdata=age_ct["total"],
                name="Cancer Rate (%)",
                mode="lines+markers",
                line=dict(color=ROSE_DEEP, width=2.5),
                marker=dict(size=7),
                hovertemplate="Age %{x}<br>Cancer Rate: %{y:.2f}% (n=%{customdata:,})<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_age.update_layout(barmode="stack", title="Patient Age Brackets & Cancer Prevalence (%)")
        fig_age.update_xaxes(title_text="Age Bracket (years)")
        fig_age.update_yaxes(title_text="Patient Count", secondary_y=False)
        fig_age.update_yaxes(title_text="Cancer Rate (%)", secondary_y=True, showgrid=False)
        render_plotly(fig_age, height=400)

    with col2:
        dens_order = ["not_dense_only", "dense_only", "conflicting_mixed"]
        dens_grp = (
            patient_df.groupby("density_status_3class")["is_cancer_any"]
            .agg(["count", "mean"])
            .reindex(dens_order)
            .fillna(0)
        )
        dens_grp["cancer_rate"] = dens_grp["mean"] * 100
        dens_labels = ["Not Dense Only", "Dense Only", "Conflicting (Mixed)"]

        fig_dens = make_subplots(specs=[[{"secondary_y": True}]])
        fig_dens.add_trace(
            go.Bar(
                x=dens_labels,
                y=dens_grp["count"],
                name="Patient Count",
                marker_color=[NEUTRAL_GREY, SLATE_PRIMARY, AMBER_CONFLICT],
                text=[f"{int(v):,}" for v in dens_grp["count"]],
                textposition="outside",
                hovertemplate="%{x}<br>Patients: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_dens.add_trace(
            go.Scatter(
                x=dens_labels,
                y=dens_grp["cancer_rate"].round(2),
                name="Any-Cancer Rate (%)",
                mode="lines+markers",
                line=dict(color=ROSE_DEEP, width=2.5),
                marker=dict(size=8),
                hovertemplate="%{x}<br>Any-Cancer Rate: %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_dens.update_layout(title="Patient Breast Density Groups (Preserving Conflicts)")
        fig_dens.update_yaxes(title_text="Patient Count", range=[0, max(dens_grp["count"].max() * 1.2, 10)], secondary_y=False)
        fig_dens.update_yaxes(title_text="Any-Cancer Rate (%)", range=[0, max(dens_grp["cancer_rate"].max() * 1.32, 10)], secondary_y=True, showgrid=False)
        render_plotly(fig_dens, height=400)

    col3, col4 = st.columns(2)
    with col3:
        cov_order = ["L_only", "R_only", "bilateral_L_R"]
        cov_all = patient_df["laterality_coverage"].value_counts().reindex(cov_order, fill_value=0)
        cancer_rows = df[df["is_cancer"] == 1]
        if len(cancer_rows) > 0:
            cancer_lat = (
                cancer_rows.groupby("patient_id")["laterality"]
                .agg(lambda s: "bilateral_L_R" if set(s) == {"L", "R"} else f"{next(iter(set(s)))}_only")
                .value_counts()
                .reindex(cov_order, fill_value=0)
            )
        else:
            cancer_lat = pd.Series(0, index=cov_order)

        fig_lat = go.Figure()
        fig_lat.add_trace(
            go.Bar(
                x=["Left Only", "Right Only", "Bilateral (L & R)"],
                y=cov_all.values,
                name=f"All Patients (n={pt_total:,})",
                marker_color=SLATE_PRIMARY,
                text=[f"{int(v):,}" for v in cov_all.values],
                textposition="outside",
                hovertemplate="%{x}<br>All Patients: %{y:,}<extra></extra>",
            )
        )
        fig_lat.add_trace(
            go.Bar(
                x=["Left Only", "Right Only", "Bilateral (L & R)"],
                y=cancer_lat.values,
                name=f"Cancer Involvement (n={int(cancer_lat.sum()):,})",
                marker_color=ROSE_PRIMARY,
                text=[f"{int(v):,}" for v in cancer_lat.values],
                textposition="outside",
                hovertemplate="%{x}<br>Cancer Patients: %{y:,}<extra></extra>",
            )
        )
        fig_lat.update_layout(
            barmode="group",
            title="Patient Laterality Coverage vs. Cancer Involvement",
            yaxis_title="Patient Count",
        )
        fig_lat.update_yaxes(range=[0, max(cov_all.max(), cancer_lat.max(), 1) * 1.18])
        render_plotly(fig_lat, height=375)

    with col4:
        views_ct = pd.crosstab(patient_df["image_count"], patient_df["cancer_status_3class"])
        for col_name in ("not_cancer_only", "discordant_mixed", "cancer_only"):
            if col_name not in views_ct.columns:
                views_ct[col_name] = 0
        fig_views = go.Figure()
        for col_name, color, label in [
            ("not_cancer_only", SLATE_PRIMARY, "not_cancer_only"),
            ("discordant_mixed", AMBER_CONFLICT, "discordant_mixed"),
            ("cancer_only", ROSE_DEEP, "cancer_only"),
        ]:
            fig_views.add_trace(
                go.Bar(
                    x=views_ct.index.astype(str),
                    y=views_ct[col_name],
                    name=label,
                    marker_color=color,
                    hovertemplate="%{x} views<br>" + label + ": %{y:,}<extra></extra>",
                )
            )
        fig_views.update_layout(
            barmode="stack",
            title="Images per Patient by Conflict & Cancer Status",
            xaxis_title="Images per Patient",
            yaxis_title="Patient Count",
        )
        render_plotly(fig_views, height=375)


def render_clinical_analytics(df: pd.DataFrame, patient_df: pd.DataFrame, is_filtered: bool) -> None:
    """Render clinical BI-RADS, acquisition modality/view, and missingness analytics."""
    render_page_header(
        "Clinical Analytics",
        "BI-RADS assessment distribution, acquisition protocol patterns, and non-random ICD-11 missingness.",
        is_filtered,
    )

    img_total = len(df)
    high_susp = int(df["birads_category"].isin([4, 5, 6]).sum())
    b56_df = df[df["birads_category"].isin([5, 6])]
    b56_rate = (b56_df["is_cancer"].mean() * 100) if len(b56_df) > 0 else 0.0
    icd_present = int(df["has_icd11_code"].sum())
    rep_missing = int((~df["has_ground_truth_report"]).sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Image-Level", "BI-RADS 4–6 Views", f"{high_susp:,}", f"{(high_susp / img_total * 100):.2f}% of views", "rose")
    with c2:
        render_kpi_card("Image-Level", "BI-RADS 5–6 Malignancy", f"{b56_rate:.1f}%", f"Across {len(b56_df):,} views", "rose")
    with c3:
        render_kpi_card("Image-Level", "ICD-11 (2C6Z) Coded", f"{icd_present:,}", f"{(100 - icd_present / img_total * 100):.2f}% missing", "slate")
    with c4:
        render_kpi_card("Image-Level", "Missing Reports", f"{rep_missing:,}", f"{(rep_missing / img_total * 100):.3f}% of views", "slate")

    st.markdown("")
    unit_mode = (
        st.segmented_control(
            "BI-RADS Unit of Analysis",
            options=["Image-Level (per view)", "Patient-Level (max BI-RADS)"],
            default="Image-Level (per view)",
            selection_mode="single",
            required=True,
        )
        or "Image-Level (per view)"
    )

    col1, col2 = st.columns(2)
    cats = list(range(0, 7))
    if unit_mode.startswith("Image-Level"):
        ct = pd.crosstab(df["birads_category"], df["cancer_label"]).reindex(cats, fill_value=0)
        for c in ("not_cancer", "cancer"):
            if c not in ct.columns:
                ct[c] = 0
        rates = (df.groupby("birads_category")["is_cancer"].mean().reindex(cats) * 100).fillna(0.0)
        title_left = "BI-RADS Distribution (Image-Level)"
        title_right = "Image-Level Malignancy Rate (%) by BI-RADS"
        unit_label = "Views"
    else:
        ct = pd.crosstab(patient_df["birads_max"], patient_df["cancer_label_any"]).reindex(cats, fill_value=0)
        for c in ("not_cancer", "cancer"):
            if c not in ct.columns:
                ct[c] = 0
        rates = (patient_df.groupby("birads_max")["is_cancer_any"].mean().reindex(cats) * 100).fillna(0.0)
        title_left = "Patient Max BI-RADS Distribution (Patient-Level)"
        title_right = "Patient-Level Any-Cancer Rate (%) by Max BI-RADS"
        unit_label = "Patients"

    with col1:
        fig_b1 = go.Figure()
        fig_b1.add_trace(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=ct["not_cancer"],
                name="not_cancer",
                marker_color=SLATE_PRIMARY,
                hovertemplate="%{x}<br>not_cancer: %{y:,}<extra></extra>",
            )
        )
        fig_b1.add_trace(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=ct["cancer"],
                name="cancer",
                marker_color=ROSE_PRIMARY,
                hovertemplate="%{x}<br>cancer: %{y:,}<extra></extra>",
            )
        )
        fig_b1.update_layout(barmode="stack", title=title_left, yaxis_title=unit_label)
        render_plotly(fig_b1, height=385)

    with col2:
        totals = ct["not_cancer"] + ct["cancer"]
        fig_b2 = go.Figure(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=rates.round(2),
                customdata=totals.values,
                marker_color=ROSE_PRIMARY,
                text=[f"{v:.1f}%" for v in rates.values],
                textposition="outside",
                hovertemplate="%{x}<br>Malignancy: %{y:.2f}% (n=%{customdata:,})<extra></extra>",
            )
        )
        fig_b2.update_layout(title=title_right, yaxis_title="Malignancy Rate (%)")
        fig_b2.update_yaxes(range=[0, 118])
        render_plotly(fig_b2, height=385)

    col3, col4 = st.columns(2)
    with col3:
        acq_df = (
            df.groupby(["mammography_type", "mammography_view"])
            .agg(images=("sample_id", "count"), cancer_rate=("is_cancer", lambda s: s.mean() * 100))
            .reset_index()
        )
        acq_df["Combo"] = acq_df["mammography_type"] + " · " + acq_df["mammography_view"]
        fig_acq = make_subplots(specs=[[{"secondary_y": True}]])
        fig_acq.add_trace(
            go.Bar(
                x=acq_df["Combo"],
                y=acq_df["images"],
                name="Image Count",
                marker_color=SLATE_PRIMARY,
                hovertemplate="%{x}<br>Images: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_acq.add_trace(
            go.Scatter(
                x=acq_df["Combo"],
                y=acq_df["cancer_rate"].round(2),
                name="Cancer Rate (%)",
                mode="lines+markers",
                line=dict(color=ROSE_DEEP, width=2.5),
                marker=dict(size=8),
                hovertemplate="%{x}<br>Cancer Rate: %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_acq.update_layout(title="Acquisition Modality & View Breakdown (Image-Level)")
        fig_acq.update_yaxes(title_text="Image Count", secondary_y=False)
        fig_acq.update_yaxes(title_text="Cancer Rate (%)", secondary_y=True, showgrid=False)
        render_plotly(fig_acq, height=385)

    with col4:
        icd_ct = pd.crosstab(df["birads_category"], df["has_icd11_code"]).reindex(cats, fill_value=0)
        for col_bool in (False, True):
            if col_bool not in icd_ct.columns:
                icd_ct[col_bool] = 0
        row_tot = icd_ct.sum(axis=1).replace(0, np.nan)
        pct_present = (icd_ct[True] / row_tot * 100).fillna(0.0)
        pct_missing = (icd_ct[False] / row_tot * 100).fillna(0.0)

        fig_miss = go.Figure()
        fig_miss.add_trace(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=pct_present.round(2),
                name="Present (2C6Z)",
                marker_color=ROSE_PRIMARY,
                hovertemplate="%{x}<br>2C6Z Present: %{y:.2f}%<extra></extra>",
            )
        )
        fig_miss.add_trace(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=pct_missing.round(2),
                name="Missing (N/A)",
                marker_color=SLATE_LIGHT,
                hovertemplate="%{x}<br>Missing: %{y:.2f}%<extra></extra>",
            )
        )
        fig_miss.update_layout(
            barmode="stack",
            title="Non-Random ICD-11 Missingness by BI-RADS Category (%)",
            yaxis_title="Share of Images (%)",
        )
        render_plotly(fig_miss, height=385)


def render_model_performance(
    eval_summary: dict[str, Any],
    cv_table: pd.DataFrame,
    test_table: pd.DataFrame,
) -> None:
    """Render leakage-free model benchmark comparison, fold stability, and confusion matrices."""
    render_page_header(
        "Model Performance",
        "Leakage-free baselines using age, breast density, laterality, mammography type & view only.",
        is_filtered=False,
        benchmark_page=True,
    )

    split = eval_summary["split_summary"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Train Split",
            "Patient-Grouped Train",
            f"{split['train_images']:,} views",
            f"{split['train_patients']:,} patients ({split['train_positive_rate']*100:.2f}% pos)",
            "slate",
        )
    with c2:
        render_kpi_card(
            "Test Split",
            "Held-Out Test",
            f"{split['test_images']:,} views",
            f"{split['test_patients']:,} patients ({split['test_positive_rate']*100:.2f}% pos)",
            "slate",
        )
    with c3:
        best_cv = cv_table.sort_values("roc_auc_mean", ascending=False).iloc[0]
        render_kpi_card(
            "5-Fold CV",
            "Best Mean ROC-AUC",
            f"{best_cv['roc_auc_mean']:.4f}",
            f"{best_cv['model']} (±{best_cv['roc_auc_std']:.4f})",
            "rose",
        )
    with c4:
        best_test = test_table.sort_values("roc_auc", ascending=False).iloc[0]
        render_kpi_card(
            "Held-Out Test",
            "Best Test ROC-AUC",
            f"{best_test['roc_auc']:.4f}",
            f"{best_test['model']} (Recall {best_test['recall']:.4f})",
            "rose",
        )

    st.markdown("")
    eval_mode = (
        st.segmented_control(
            "Evaluation Regime",
            options=["5-Fold Patient-Grouped CV (Training Split)", "Held-Out Patient-Grouped Test Set"],
            default="5-Fold Patient-Grouped CV (Training Split)",
            selection_mode="single",
            required=True,
        )
        or "5-Fold Patient-Grouped CV (Training Split)"
    )

    col_left, col_right = st.columns([1.3, 1.0])
    metrics_list = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    model_colors = {
        "Random Forest": ROSE_PRIMARY,
        "Gradient Boosting": ROSE_DEEP,
        "Logistic Regression": SLATE_PRIMARY,
        "DummyClassifier (Stratified)": NEUTRAL_GREY,
    }

    with col_left:
        fig_bar = go.Figure()
        if eval_mode.startswith("5-Fold"):
            for _, row in cv_table.iterrows():
                fig_bar.add_trace(
                    go.Bar(
                        x=metric_labels,
                        y=[row[f"{m}_mean"] for m in metrics_list],
                        error_y=dict(type="data", array=[row[f"{m}_std"] for m in metrics_list], visible=True, thickness=1.2),
                        name=row["model"],
                        marker_color=model_colors.get(row["model"], SLATE_LIGHT),
                        hovertemplate="%{x}: %{y:.4f}<extra>" + row["model"] + "</extra>",
                    )
                )
            fig_bar.update_layout(barmode="group", title="5-Fold CV Metrics (Mean ± 1 SD)", yaxis_title="Score")
        else:
            for _, row in test_table.iterrows():
                fig_bar.add_trace(
                    go.Bar(
                        x=metric_labels,
                        y=[row[m] for m in metrics_list],
                        name=row["model"],
                        marker_color=model_colors.get(row["model"], SLATE_LIGHT),
                        hovertemplate="%{x}: %{y:.4f}<extra>" + row["model"] + "</extra>",
                    )
                )
            fig_bar.update_layout(barmode="group", title="Held-Out Patient-Grouped Test Metrics", yaxis_title="Score")
        fig_bar.update_yaxes(range=[0, 0.85])
        render_plotly(fig_bar, height=420)

    with col_right:
        model_keys = list(eval_summary["models"].keys())
        model_display_map = {eval_summary["models"][k]["display_name"]: k for k in model_keys}
        chosen_display = st.selectbox("Confusion Matrix Model", list(model_display_map.keys()))
        chosen_key = model_display_map[chosen_display]
        model_data = eval_summary["models"][chosen_key]

        if eval_mode.startswith("5-Fold"):
            cm = model_data["cv_5fold"]["oof_overall"]["confusion_matrix"]
            cm_title = f"{chosen_display} — OOF CV Matrix"
        else:
            cm = model_data["held_out_test"]["confusion_matrix"]
            cm_title = f"{chosen_display} — Held-Out Test Matrix"

        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        total_cm = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
        specificity = cm["tn"] / (cm["tn"] + cm["fp"]) if (cm["tn"] + cm["fp"]) > 0 else 0.0
        npv = cm["tn"] / (cm["tn"] + cm["fn"]) if (cm["tn"] + cm["fn"]) > 0 else 0.0

        text_grid = [
            [f"TN: {cm['tn']:,}<br>({cm['tn']/total_cm*100:.1f}%)", f"FP: {cm['fp']:,}<br>({cm['fp']/total_cm*100:.1f}%)"],
            [f"FN: {cm['fn']:,}<br>({cm['fn']/total_cm*100:.1f}%)", f"TP: {cm['tp']:,}<br>({cm['tp']/total_cm*100:.1f}%)"],
        ]
        fig_cm = go.Figure(
            go.Heatmap(
                z=z,
                x=["Pred: Not Cancer (0)", "Pred: Cancer (1)"],
                y=["Actual: Not Cancer (0)", "Actual: Cancer (1)"],
                text=text_grid,
                texttemplate="%{text}",
                textfont=dict(size=13),
                xgap=3,
                ygap=3,
                colorscale=[[0.0, "#F5F6F8"], [0.5, "#DFB2BC"], [1.0, ROSE_PRIMARY]],
                showscale=False,
                hovertemplate="%{y} vs %{x}<br>%{text}<extra></extra>",
            )
        )
        fig_cm.update_yaxes(autorange="reversed")
        fig_cm.update_layout(title=cm_title)
        render_plotly(fig_cm, height=325)
        st.caption(f"Specificity: **{specificity:.4f}** · Negative Predictive Value (NPV): **{npv:.4f}** · Threshold: 0.50 (training-balanced)")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        fold_metric = (
            st.segmented_control(
                "Cross-Validation Fold Metric",
                options=["ROC-AUC", "PR-AUC"],
                default="ROC-AUC",
                selection_mode="single",
                required=True,
            )
            or "ROC-AUC"
        )
        fold_rows = []
        for _, mdata in eval_summary["models"].items():
            for fold in mdata["cv_5fold"]["folds"]:
                fold_rows.append(
                    {
                        "Model": mdata["display_name"],
                        "Fold": f"Fold {fold['fold'] + 1}",
                        "ROC-AUC": fold["roc_auc"],
                        "PR-AUC": fold["pr_auc"],
                    }
                )
        fold_df = pd.DataFrame(fold_rows)
        fig_fold = px.line(
            fold_df,
            x="Fold",
            y=fold_metric,
            color="Model",
            markers=True,
            color_discrete_map=model_colors,
            title=f"{fold_metric} Stability Across 5 Patient-Grouped CV Folds",
        )
        fig_fold.update_yaxes(range=[0.05, 0.25] if fold_metric == "PR-AUC" else [0.40, 0.75])
        render_plotly(fig_fold, height=350)

    with col_f2:
        importances = load_saved_model_importances(eval_summary)
        imp_choice = st.selectbox(
            "Saved Model Feature Signal (Read-Only)",
            ["random_forest", "gradient_boosting", "logistic_regression"],
            format_func=lambda k: eval_summary["models"][k]["display_name"],
        )
        if imp_choice in importances:
            df_imp = importances[imp_choice]
            val_col = [c for c in df_imp.columns if c not in ("Feature", "AbsValue")][0]
            colors = [ROSE_PRIMARY if v >= 0 else SLATE_PRIMARY for v in df_imp[val_col]]
            fig_imp = go.Figure(
                go.Bar(
                    x=df_imp[val_col].round(4),
                    y=df_imp["Feature"],
                    orientation="h",
                    marker_color=colors,
                    hovertemplate="%{y}: %{x:.4f}<extra></extra>",
                )
            )
            fig_imp.update_layout(
                title=f"{eval_summary['models'][imp_choice]['display_name']} — {val_col}",
                xaxis_title=val_col,
            )
            render_plotly(fig_imp, height=350)

    st.markdown("#### Benchmark Comparison Table")
    st.dataframe(cv_table if eval_mode.startswith("5-Fold") else test_table, hide_index=True, width="stretch")


def render_research_insights(
    eda_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    overview_tbl: pd.DataFrame,
    missing_tbl: pd.DataFrame,
) -> None:
    """Render empirical insights, dataset attribution, and methodological limitations."""
    render_page_header(
        "Research Insights & Limitations",
        "Key empirical findings, dataset provenance, leakage safeguards, and clinical boundaries.",
        is_filtered=False,
    )

    img = eda_summary["image_level"]
    pt = eda_summary["patient_level"]

    st.markdown(
        f"""
        <div class="ti-meta-strip">
            <div><div class="ti-meta-item-k">Dataset Source</div><div class="ti-meta-item-v">imdb_metadata.csv</div></div>
            <div><div class="ti-meta-item-k">Sample Type ID</div><div class="ti-meta-item-v">MAMOSMT_10000000072</div></div>
            <div><div class="ti-meta-item-k">Cohort Scale</div><div class="ti-meta-item-v">{pt['total_patients']:,} patients · {img['total_images']:,} views</div></div>
            <div><div class="ti-meta-item-k">Modalities &amp; Views</div><div class="ti-meta-item-v">2D-Mammo / C-view · CC / MLO</div></div>
            <div><div class="ti-meta-item-k">Age Range</div><div class="ti-meta-item-v">{int(pt['age_years']['min'])}–{int(pt['age_years']['max'])} yrs (med {pt['age_years']['median']:.0f}y)</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="ti-insight-box">
                <h4 style="margin-top:0;color:{ROSE_DEEP};">Key Empirical Findings</h4>
                <ul style="padding-left:1.15rem;margin-bottom:0;">
                    <li><strong>Image vs. Patient Prevalence Gap:</strong> Cancer prevalence is <strong>{img['cancer_rate_pct']}%</strong> at image level (<code>{img['cancer_label_counts']['cancer']}/{img['total_images']:,}</code>) versus <strong>{pt['cancer_any_rate_pct']}%</strong> at patient level (<code>{pt['cancer_any_counts']['cancer']}/{pt['total_patients']:,}</code>), driven by <strong>{pt['cancer_status_3class_counts']['discordant_mixed']}</strong> patients with unilateral or view-discordant malignancy.</li>
                    <li><strong>Breast Density &amp; Intra-Patient Conflicts:</strong> Dense views show higher malignancy (<strong>{img['density_cancer_rate_pct']['dense']}%</strong> vs. <strong>{img['density_cancer_rate_pct']['not_dense']}%</strong>), and <strong>{pt['density_status_3class_counts']['conflicting_mixed']}</strong> patients have conflicting density classifications across views.</li>
                    <li><strong>BI-RADS Risk Calibration:</strong> Malignancy jumps from <strong>0.0%–0.05%</strong> in BI-RADS 1–3 to <strong>{img['birads_cancer_rate_pct']['4']}%</strong> in BI-RADS 4 and <strong>100%</strong> in BI-RADS 5–6; BI-RADS 0 shows <strong>{img['birads_cancer_rate_pct']['0']}%</strong> malignancy (8/30 views).</li>
                    <li><strong>Non-Random Missingness:</strong> <code>icd11_code</code> is absent in <strong>{img['missing_columns']['icd11_code']['missing_pct']:.2f}%</strong> of images, and <code>2C6Z</code> appears almost exclusively on malignant studies (788/876 cancer views vs. 28/8,221 non-cancer views), making it an administrative leakage proxy.</li>
                    <li><strong>Metadata-Only Predictive Ceiling:</strong> Excluding BI-RADS, ICD-11, and reports yields modest baseline discrimination (<strong>ROC-AUC 0.60–0.63</strong> in 5-fold patient-grouped CV; <strong>0.57–0.60</strong> on held-out test), confirming that imaging pixels/radiomics are essential for screening accuracy.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="ti-insight-box">
                <h4 style="margin-top:0;color:{TEXT_DARK};">Dataset Attribution &amp; Provenance</h4>
                <p style="margin-bottom:0.7rem;">
                    <strong>Dataset:</strong> De-identified Indian Mammography Metadata (<code>data/raw/imdb_metadata.csv</code>).<br>
                    <strong>Label Provenance:</strong> Combined radiological BI-RADS assessments and partial histopathology annotations (<code>Histopath:</code> text present in 700 reports; 55 of those state no records or no follow-up).
                </p>
                <h4 style="margin-top:0.85rem;color:{ROSE_DEEP};">Methodological &amp; Clinical Limitations</h4>
                <ul style="padding-left:1.15rem;margin-bottom:0;">
                    <li><strong>No Pixel / Radiomic Features:</strong> Models evaluate tabular demographic and acquisition metadata only; mammogram pixel arrays are not included in this repository.</li>
                    <li><strong>Incomplete Histopathology Confirmation:</strong> Not every record has biopsy-verified pathology; benign/negative BI-RADS 1–3 labels rely primarily on radiological assessment.</li>
                    <li><strong>Subgroup Sample Variance:</strong> Extreme age brackets such as <code>[20, 30)</code> contain small patient counts (<code>n = 18</code>), causing noisy subgroup cancer rates (38.89%).</li>
                    <li><strong>Research Boundary:</strong> This application is strictly for retrospective cohort analysis and benchmark reproducibility—<strong>not</strong> a clinical decision support or diagnostic tool.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Image vs. Patient Overview Table")
        st.dataframe(overview_tbl, hide_index=True, width="stretch")
    with t2:
        st.markdown("#### Column Missingness Table")
        st.dataframe(missing_tbl, hide_index=True, width="stretch")


def _missing_required_artifacts() -> list[Path]:
    """Return any required local datasets or generated artifacts that are missing."""
    required_paths = [
        CLEANED_DATA_PATH,
        EDA_SUMMARY_PATH,
        EVAL_SUMMARY_PATH,
        CV_TABLE_PATH,
        TEST_TABLE_PATH,
        PROJECT_ROOT / "outputs" / "tables" / "image_vs_patient_overview.csv",
        PROJECT_ROOT / "outputs" / "tables" / "missingness_summary.csv",
    ]
    return [path for path in required_paths if not path.exists()]


def render_missing_artifacts_guide(missing_paths: list[Path]) -> None:
    """Display clear setup instructions when local datasets or outputs are absent."""
    render_page_header(
        "TumorInsight — Setup Required",
        "Local datasets and generated pipeline artifacts are excluded from Git for patient data privacy.",
        is_filtered=False,
    )
    missing_list = "\n".join(
        f"- `{p.relative_to(PROJECT_ROOT) if p.is_relative_to(PROJECT_ROOT) else p}`"
        for p in missing_paths
    )
    st.warning(
        "Required local data or evaluation artifacts were not found:\n\n"
        f"{missing_list}"
    )
    st.info(
        "Follow these steps from the repository root to prepare the dataset and launch the dashboard:"
    )
    st.code(
        "# 1. Place the de-identified dataset at:\n"
        "#    data/raw/imdb_metadata.csv\n\n"
        "# 2. Clean and validate metadata:\n"
        "python src/preprocess.py\n\n"
        "# 3. Generate EDA outputs:\n"
        "python src/eda.py\n\n"
        "# 4. Train and evaluate baseline models:\n"
        "python src/train.py\n\n"
        "# 5. Refresh or restart Streamlit:\n"
        "streamlit run app.py",
        language="bash",
    )


def main() -> None:
    """Entrypoint for the TumorInsight Streamlit research dashboard."""
    inject_custom_css()

    missing_paths = _missing_required_artifacts()
    if missing_paths:
        render_missing_artifacts_guide(missing_paths)
        return

    df = load_cleaned_data()
    eda_summary = load_json_artifact(str(EDA_SUMMARY_PATH))
    eval_summary = load_json_artifact(str(EVAL_SUMMARY_PATH))
    cv_table = load_csv_artifact(str(CV_TABLE_PATH))
    test_table = load_csv_artifact(str(TEST_TABLE_PATH))
    overview_tbl = load_csv_artifact(str(PROJECT_ROOT / "outputs" / "tables" / "image_vs_patient_overview.csv"))
    missing_tbl = load_csv_artifact(str(PROJECT_ROOT / "outputs" / "tables" / "missingness_summary.csv"))

    filtered_df, section, is_filtered = apply_sidebar_filters(df)

    if len(filtered_df) == 0 and section in ("Overview", "Patient Analytics", "Clinical Analytics"):
        st.warning("No records match the current sidebar filter selection. Adjust filters to view cohort analytics.")
        return

    patient_df = build_patient_table(filtered_df) if len(filtered_df) > 0 else pd.DataFrame()

    if section == "Overview":
        render_overview(filtered_df, patient_df, eda_summary, is_filtered)
    elif section == "Patient Analytics":
        render_patient_analytics(filtered_df, patient_df, is_filtered)
    elif section == "Clinical Analytics":
        render_clinical_analytics(filtered_df, patient_df, is_filtered)
    elif section == "Model Performance":
        render_model_performance(eval_summary, cv_table, test_table)
    elif section == "Research Insights":
        render_research_insights(eda_summary, eval_summary, overview_tbl, missing_tbl)


if __name__ == "__main__":
    main()
