"""TumorInsight: a research-only editorial analytics platform for Indian breast
cancer mammography metadata.

The interface is organised around a single principle: image-level (view-level)
records and patient-level clinical observations are never conflated. Every
statistic, filter, model benchmark and limitation shown here is derived from the
local cleaned dataset and the locked evaluation artifacts. Nothing is retrained
or fabricated at render time, and the application is non-diagnostic.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.patient import build_patient_table

PROJECT_ROOT = Path(__file__).resolve().parent
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_cleaned.csv"
EDA_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "summary_statistics.json"
EVAL_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "model_evaluation_summary.json"
CV_TABLE_PATH = PROJECT_ROOT / "outputs" / "tables" / "model_comparison_cv.csv"
TEST_TABLE_PATH = PROJECT_ROOT / "outputs" / "tables" / "model_comparison_test.csv"
MODELS_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Editorial palette — warm ivory, deep burgundy, dusty rose, charcoal, teal.
# ---------------------------------------------------------------------------
IVORY = "#FAF6EF"
IVORY_DEEP = "#F2EBDD"
PAPER = "#FFFDF8"
BURGUNDY = "#6E1B2E"
BURGUNDY_SOFT = "#8E3346"
ROSE = "#BF8A97"
ROSE_TINT = "#F1E2E5"
CHARCOAL = "#262421"
INK = "#3A3733"
MUTED = "#6E6960"
TEAL = "#2E6E6A"
TEAL_SOFT = "#E3EDEB"
LINE = "#E3D9C7"
LINE_SOFT = "#EEE6D8"
AMBER = "#A9762B"

# Chart semantic colours (teal = reference / not-cancer, burgundy = cancer).
C_NOT = TEAL
C_CANCER = BURGUNDY
C_DISCORDANT = AMBER
C_NOT_DENSE = "#93B4AE"
C_DENSE = ROSE
C_MUTED = "#9A948A"
CHART_COLORWAY = [C_NOT, C_CANCER, C_DENSE, C_DISCORDANT, C_MUTED, BURGUNDY_SOFT]

MODEL_COLORS = {
    "Random Forest": BURGUNDY,
    "Gradient Boosting": "#9A3B4E",
    "Logistic Regression": TEAL,
    "DummyClassifier (Stratified)": C_MUTED,
}

st.set_page_config(
    page_title="TumorInsight | Breast Cancer Research Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS_TEMPLATE = r"""
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,500;0,9..144,600;0,9..144,700;1,9..144,400&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root, .stApp {
    --ivory: __IVORY__;
    --ivory-deep: __IVORY_DEEP__;
    --paper: __PAPER__;
    --burgundy: __BURGUNDY__;
    --burgundy-soft: __BURGUNDY_SOFT__;
    --rose: __ROSE__;
    --rose-tint: __ROSE_TINT__;
    --charcoal: __CHARCOAL__;
    --ink: __INK__;
    --muted: __MUTED__;
    --teal: __TEAL__;
    --teal-soft: __TEAL_SOFT__;
    --line: __LINE__;
    --line-soft: __LINE_SOFT__;
    --amber: __AMBER__;
}

html, body, [class*="css"], .stApp, .stMarkdown, p, li, label,
input, textarea, select, button, td, th {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: var(--ink);
}

.stApp { background-color: var(--ivory) !important; }

header[data-testid="stHeader"] {
    background-color: var(--ivory) !important;
    border-bottom: 1px solid var(--line);
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg,
header[data-testid="stHeader"] span,
div[data-testid="stToolbar"] button,
div[data-testid="stToolbar"] svg,
div[data-testid="stToolbar"] span {
    color: var(--ink) !important;
    fill: var(--ink) !important;
}
div[data-testid="stDecoration"] {
    background: var(--burgundy) !important;
    height: 2px;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* ---------------- Sidebar ---------------- */
section[data-testid="stSidebar"] {
    background-color: var(--paper) !important;
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] p {
    color: var(--ink) !important;
}
section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}

.ti-brand {
    padding-bottom: 0.95rem;
    border-bottom: 1px solid var(--line);
    margin-bottom: 1rem;
}
.ti-brand__top { display: flex; align-items: center; gap: 0.55rem; }
.ti-brand__mark {
    width: 16px; height: 16px; border: 1.5px solid var(--burgundy);
    display: inline-block; position: relative; border-radius: 2px;
}
.ti-brand__mark::after {
    content: ""; position: absolute; inset: 4px;
    background: var(--burgundy); border-radius: 50%;
}
.ti-brand__name {
    font-family: "Fraunces", Georgia, serif;
    font-size: 1.32rem; font-weight: 600; letter-spacing: -0.01em;
    color: var(--charcoal);
}
.ti-brand__sub {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.6rem; letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--muted); margin-top: 0.5rem; line-height: 1.5;
}
.ti-side-label {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.62rem; letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--muted); margin: 0.15rem 0 0.45rem;
}

section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 2px; }
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    border: none;
    border-left: 2px solid transparent;
    border-radius: 0;
    padding: 0.42rem 0.3rem 0.42rem 0.75rem;
    margin: 0;
    background: transparent;
    transition: background-color 0.18s ease, border-color 0.18s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.015em;
    color: var(--ink) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: var(--ivory) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background-color: var(--rose-tint) !important;
    border-left-color: var(--burgundy) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: var(--burgundy) !important;
    font-weight: 600 !important;
}
/* Hide the radio marker for a compact editorial index */
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {
    display: none !important;
}

section[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] p {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.6rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted) !important;
}

.ti-cohort {
    border: 1px solid var(--line);
    background: var(--ivory);
    padding: 0.72rem 0.85rem;
    margin-bottom: 0.6rem;
}
.ti-cohort__k {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.56rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 0.4rem;
}
.ti-cohort__row {
    display: flex; justify-content: space-between; align-items: baseline;
    font-size: 0.78rem; padding: 0.12rem 0; color: var(--ink);
}
.ti-cohort__row strong {
    font-family: "Fraunces", Georgia, serif;
    font-weight: 600; color: var(--charcoal);
}

/* ---------------- Widgets ---------------- */
div[data-baseweb="select"] > div {
    background-color: var(--paper) !important;
    border-color: var(--line) !important;
    border-radius: 2px !important;
    color: var(--ink) !important;
}
div[data-baseweb="select"] input,
div[data-baseweb="select"] span { color: var(--ink) !important; }
span[data-baseweb="tag"] {
    background-color: var(--rose-tint) !important;
    border: 1px solid #E4C9CF !important;
    border-radius: 2px !important;
    color: var(--burgundy) !important;
}
span[data-baseweb="tag"] span { color: var(--burgundy) !important; font-weight: 500 !important; }

/* Streamlit 1.68 renders multiselect values with react-aria + data-tag */
[data-testid="stMultiSelectTagsContainer"] span[data-tag] {
    background-color: var(--rose-tint) !important;
    border: 1px solid #E1C4CA !important;
    border-radius: 2px !important;
    color: var(--burgundy) !important;
}
[data-testid="stMultiSelectTagsContainer"] span[data-tag] span,
[data-testid="stMultiSelectTagsContainer"] span[data-tag] svg {
    color: var(--burgundy) !important;
    fill: var(--burgundy) !important;
    background-color: transparent !important;
}

div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
div[data-testid="stSlider"] div[data-testid="stTickBarMax"],
div[data-testid="stSlider"] div[data-testid="stThumbValue"] { color: var(--ink) !important; }

div[data-testid="stMainBlockContainer"] label,
div[data-testid="stMainBlockContainer"] div[data-testid="stWidgetLabel"] p,
div[data-testid="stMainBlockContainer"] div[data-testid="stCaptionContainer"] p,
div[data-testid="stMainBlockContainer"] h1,
div[data-testid="stMainBlockContainer"] h2,
div[data-testid="stMainBlockContainer"] h3,
div[data-testid="stMainBlockContainer"] h4 { color: var(--charcoal) !important; }

div[data-testid="stExpander"] {
    background-color: var(--paper) !important;
    border: 1px solid var(--line) !important;
    border-radius: 2px !important;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p { color: var(--charcoal) !important; font-weight: 600 !important; }

button[kind="secondary"], .stButton > button {
    background-color: transparent !important;
    color: var(--burgundy) !important;
    border: 1px solid var(--burgundy) !important;
    border-radius: 2px !important;
    font-family: "IBM Plex Mono", monospace !important;
    font-size: 0.64rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    transition: background-color 0.18s ease, color 0.18s ease;
}
button[kind="secondary"]:hover, .stButton > button:hover {
    background-color: var(--burgundy) !important;
    color: var(--paper) !important;
}
button[kind="secondary"] p, .stButton > button p { font-size: 0.64rem !important; }

div[data-testid="stButtonGroup"] button {
    background-color: transparent !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-radius: 2px !important;
    font-size: 0.74rem !important;
    transition: background-color 0.18s ease, color 0.18s ease, border-color 0.18s ease;
}
div[data-testid="stButtonGroup"] button[aria-checked="true"],
div[data-testid="stButtonGroup"] button[aria-pressed="true"] {
    background-color: var(--burgundy) !important;
    color: var(--paper) !important;
    border-color: var(--burgundy) !important;
    font-weight: 600 !important;
}
div[data-testid="stButtonGroup"] button[aria-checked="true"] p,
div[data-testid="stButtonGroup"] button[aria-pressed="true"] p { color: var(--paper) !important; }

div[data-testid="stAlert"] { border-radius: 2px !important; }
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 2px; }
div[data-testid="stPlotlyChart"] { border-radius: 0; }

h1, h2, h3, h4 {
    font-family: "Fraunces", Georgia, serif !important;
    color: var(--charcoal) !important;
    letter-spacing: -0.01em;
}
[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
    font-size: 0.78rem !important;
    line-height: 1.5 !important;
}
hr { border-color: var(--line) !important; }
a { color: var(--teal) !important; }

:focus-visible { outline: 2px solid var(--teal) !important; outline-offset: 2px !important; }

/* ---------------- Editorial masthead ---------------- */
@keyframes tiRise {
    from { opacity: 0; transform: translateY(9px); }
    to { opacity: 1; transform: none; }
}
.ti-reveal { animation: tiRise 0.55s cubic-bezier(0.2, 0.7, 0.2, 1) both; }

.ti-masthead {
    padding-bottom: 1.1rem;
    margin-bottom: 1.3rem;
    border-bottom: 1px solid var(--line);
}
.ti-masthead__top {
    display: flex; justify-content: space-between; align-items: baseline;
    gap: 1rem; flex-wrap: wrap;
}
.ti-eyebrow {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.63rem; letter-spacing: 0.18em; text-transform: uppercase;
    color: var(--burgundy);
}
.ti-masthead__badges {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.6rem; letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--muted);
}
.ti-masthead__title {
    font-family: "Fraunces", Georgia, serif;
    font-weight: 600;
    font-size: clamp(2rem, 4.2vw, 2.9rem);
    line-height: 1.05;
    color: var(--charcoal);
    margin: 0.55rem 0 0.35rem;
    letter-spacing: -0.022em;
}
.ti-masthead__dek {
    font-size: 0.98rem; line-height: 1.62; color: var(--ink);
    max-width: 74ch; margin: 0;
}
.ti-masthead__scope {
    margin-top: 0.85rem;
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.64rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted);
    display: flex; gap: 0.55rem; flex-wrap: wrap; align-items: center;
}
.ti-scope-dot { color: var(--rose); }

/* ---------------- Section headers ---------------- */
.ti-section { margin: 1.9rem 0 0.85rem; }
.ti-section__eyebrow {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.61rem; letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--muted);
}
.ti-section__title {
    font-family: "Fraunces", Georgia, serif;
    font-size: 1.42rem; font-weight: 600; color: var(--charcoal);
    margin: 0.2rem 0 0.18rem; letter-spacing: -0.012em;
}
.ti-section__dek {
    font-size: 0.9rem; line-height: 1.55; color: var(--muted);
    margin: 0; max-width: 82ch;
}

/* ---------------- Stat band ---------------- */
.ti-stats {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1.5px solid var(--charcoal);
    border-bottom: 1px solid var(--line);
    margin: 0.2rem 0 1.5rem;
}
.ti-stat {
    padding: 0.95rem 1.15rem 1.05rem;
    border-left: 1px solid var(--line);
    min-width: 0;
}
.ti-stat:first-child { border-left: none; padding-left: 0; }
.ti-stat__eyebrow {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.59rem; letter-spacing: 0.14em; text-transform: uppercase;
}
.ti-stat--rose .ti-stat__eyebrow { color: var(--burgundy); }
.ti-stat--teal .ti-stat__eyebrow { color: var(--teal); }
.ti-stat__value {
    font-family: "Fraunces", Georgia, serif;
    font-size: clamp(1.65rem, 3vw, 2.3rem);
    font-weight: 600; line-height: 1.1; color: var(--charcoal);
    margin: 0.35rem 0 0.22rem;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    font-feature-settings: "tnum" 1;
}
.ti-stat__label { font-size: 0.8rem; font-weight: 600; color: var(--ink); line-height: 1.35; }
.ti-stat__sub {
    font-size: 0.74rem; color: var(--muted); line-height: 1.45;
    margin-top: 0.22rem; font-variant-numeric: tabular-nums;
}
.ti-stat__slash {
    color: var(--muted); font-weight: 400; margin: 0 0.12rem; font-size: 0.72em;
}

/* ---------------- Notes & findings ---------------- */
.ti-note {
    background: var(--paper);
    border: 1px solid var(--line);
    border-left: 2px solid var(--teal);
    padding: 0.85rem 1rem;
    font-size: 0.85rem;
    line-height: 1.62;
    color: var(--ink);
    margin: 0.35rem 0 1.15rem;
}
.ti-note--rose { border-left-color: var(--burgundy); }
.ti-note__k {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.58rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--muted); display: block; margin-bottom: 0.3rem;
}

.ti-findings { border-top: 1.5px solid var(--charcoal); margin-bottom: 1rem; }
.ti-finding {
    display: grid; grid-template-columns: 2.1rem 1fr; gap: 0.85rem;
    padding: 0.85rem 0;
    border-bottom: 1px solid var(--line-soft);
}
.ti-finding__n {
    font-family: "Fraunces", Georgia, serif;
    font-size: 1.3rem; line-height: 1; color: var(--rose);
    font-weight: 500;
}
.ti-finding__t { font-size: 0.9rem; line-height: 1.62; color: var(--ink); margin: 0; }
.ti-finding__t strong { color: var(--burgundy); font-weight: 600; }
.ti-finding__t code {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.82em; background: var(--ivory-deep);
    padding: 0.05rem 0.28rem; border-radius: 2px; color: var(--burgundy-soft);
}

.ti-meta {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    border-top: 1.5px solid var(--charcoal);
    border-bottom: 1px solid var(--line);
    margin-bottom: 1.3rem;
}
.ti-meta__item { padding: 0.72rem 1rem; border-left: 1px solid var(--line); }
.ti-meta__item:first-child { border-left: none; padding-left: 0; }
.ti-meta__k {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.57rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--muted);
}
.ti-meta__v {
    font-size: 0.85rem; font-weight: 600; color: var(--ink);
    margin-top: 0.2rem; line-height: 1.4; overflow-wrap: anywhere;
}

.ti-limits { padding-left: 1.1rem; margin: 0.2rem 0 0; }
.ti-limits li { font-size: 0.87rem; line-height: 1.6; margin-bottom: 0.5rem; color: var(--ink); }
.ti-limits li strong { color: var(--charcoal); }

.ti-footer {
    margin-top: 2.4rem; padding-top: 1rem;
    border-top: 1px solid var(--line);
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.59rem; letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--muted);
    display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
}

/* ---------------- Animated metric counters (pure CSS) ---------------- */
@property --n {
    syntax: "<integer>";
    inherits: false;
    initial-value: 0;
}
.ti-count { font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1; }
.ti-digit {
    --n: var(--target);
    counter-reset: n var(--n);
    animation: tiTick 1.05s cubic-bezier(0.2, 0.7, 0.2, 1) both;
    display: inline;
}
.ti-digit::after { content: counter(n); }
.ti-digit--pad::after { content: counter(n, decimal-leading-zero); }
@keyframes tiTick {
    from { --n: 0; }
    to { --n: var(--target); }
}
.ti-sr-only {
    position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
    overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
}

/* ---------------- Responsive ---------------- */
@media (max-width: 900px) {
    .ti-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .ti-stat { border-left: 1px solid var(--line); }
    .ti-stat:nth-child(odd) { border-left: none; padding-left: 0; }
}
@media (max-width: 560px) {
    .ti-stats { grid-template-columns: 1fr; }
    .ti-stat { border-left: none; padding-left: 0; border-top: 1px solid var(--line); }
    .ti-stat:first-child { border-top: none; }
    .block-container { padding-top: 3.4rem; padding-left: 1rem; padding-right: 1rem; }
    .ti-masthead__title { font-size: 1.9rem; }
}
@media (prefers-reduced-motion: reduce) {
    .ti-reveal { animation: none !important; }
    .ti-digit { animation: none !important; --n: var(--target); }
    * { scroll-behavior: auto !important; transition-duration: 0.01ms !important; }
}
"""


def inject_custom_css() -> None:
    """Apply the warm ivory editorial system and typography."""
    css = CSS_TEMPLATE
    replacements = {
        "__IVORY__": IVORY,
        "__IVORY_DEEP__": IVORY_DEEP,
        "__PAPER__": PAPER,
        "__BURGUNDY__": BURGUNDY,
        "__BURGUNDY_SOFT__": BURGUNDY_SOFT,
        "__ROSE__": ROSE,
        "__ROSE_TINT__": ROSE_TINT,
        "__CHARCOAL__": CHARCOAL,
        "__INK__": INK,
        "__MUTED__": MUTED,
        "__TEAL__": TEAL,
        "__TEAL_SOFT__": TEAL_SOFT,
        "__LINE__": LINE,
        "__LINE_SOFT__": LINE_SOFT,
        "__AMBER__": AMBER,
    }
    for token, value in replacements.items():
        css = css.replace(token, value)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Small presentational helpers
# ---------------------------------------------------------------------------
def render_html(markup: str) -> None:
    """Render a de-indented HTML block without markdown code-block artefacts."""
    st.markdown(textwrap.dedent(markup).strip(), unsafe_allow_html=True)


def _digit_counter(target: int, pad: bool = False) -> str:
    """Return one animated counter digit (or digit pair) span."""
    cls = "ti-digit ti-digit--pad" if pad else "ti-digit"
    return f'<span class="{cls}" style="--target:{int(target)}" aria-hidden="true"></span>'


def _grouped_integer_html(value: int) -> str:
    """Render an integer as comma-grouped animated counter spans."""
    value = int(value)
    if value < 0:
        return "-" + _grouped_integer_html(-value)
    groups = f"{value:,}".split(",")
    pieces: list[str] = []
    for idx, group in enumerate(groups):
        if idx:
            pieces.append(",")
        if idx == 0:
            pieces.append(_digit_counter(int(group)))
        else:
            # Non-leading groups are always three digits wide.
            pieces.append(_digit_counter(int(group[0])))
            pieces.append(_digit_counter(int(group[1:]), pad=True))
    return "".join(pieces)


def _fraction_html(value: float, decimals: int) -> str:
    """Render the fractional part of a decimal as animated counter spans."""
    if decimals <= 0:
        return ""
    factor = 10 ** decimals
    frac = int(round(abs(value) * factor)) % factor
    frac_str = str(frac).zfill(decimals)
    if decimals == 1:
        return "." + _digit_counter(int(frac_str))
    if decimals == 2:
        return "." + _digit_counter(int(frac_str), pad=True)
    if decimals == 4:
        return "." + _digit_counter(int(frac_str[0:2]), pad=True) + _digit_counter(
            int(frac_str[2:4]), pad=True
        )
    return "." + frac_str


def counter(
    value: float,
    decimals: int = 0,
    prefix: str = "",
    suffix: str = "",
) -> str:
    """Return a pure-CSS animated metric counter with an accessible fallback."""
    value = float(value)
    factor = 10 ** decimals
    scaled = int(round(abs(value) * factor))
    integer_part = scaled // factor
    sign = "-" if value < 0 else ""
    final_text = f"{prefix}{value:,.{decimals}f}{suffix}"
    animated = sign + _grouped_integer_html(integer_part) + _fraction_html(value, decimals)
    return (
        f'<span class="ti-count">'
        f'<span aria-hidden="true">{prefix}{animated}{suffix}</span>'
        f'<span class="ti-sr-only">{final_text}</span>'
        f"</span>"
    )


def stat_grid(items: list[dict[str, str]]) -> None:
    """Render a connected editorial band of four metric blocks."""
    cells: list[str] = []
    for idx, item in enumerate(items):
        accent = item.get("accent", "teal")
        delay = min(idx, 3) * 60
        cells.append(
            f'<div class="ti-stat ti-stat--{accent} ti-reveal" '
            f'style="animation-delay:{delay}ms">'
            f'<div class="ti-stat__eyebrow">{item["unit"]}</div>'
            f'<div class="ti-stat__value">{item["value"]}</div>'
            f'<div class="ti-stat__label">{item["label"]}</div>'
            f'<div class="ti-stat__sub">{item["sub"]}</div>'
            f"</div>"
        )
    render_html(f'<div class="ti-stats">{"".join(cells)}</div>')


def section(eyebrow: str, title: str, dek: str = "") -> None:
    """Render a numbered editorial section header."""
    dek_html = f'<p class="ti-section__dek">{dek}</p>' if dek else ""
    render_html(
        f"""
        <div class="ti-section">
            <div class="ti-section__eyebrow">{eyebrow}</div>
            <h2 class="ti-section__title">{title}</h2>
            {dek_html}
        </div>
        """
    )


def note(kicker: str, body: str, accent: str = "teal") -> None:
    """Render a compact interpretive note."""
    render_html(
        f"""
        <div class="ti-note ti-note--{accent}">
            <span class="ti-note__k">{kicker}</span>
            {body}
        </div>
        """
    )


def render_page_header(
    title: str,
    subtitle: str,
    is_filtered: bool,
    benchmark_page: bool = False,
) -> None:
    """Render the editorial masthead with research-scope metadata."""
    if benchmark_page:
        scope = "Locked evaluation artifacts · No live retraining"
    elif is_filtered:
        scope = "Filtered subset active"
    else:
        scope = "Full cohort · 2,636 patients · 9,097 views"

    render_html(
        f"""
        <header class="ti-masthead ti-reveal">
            <div class="ti-masthead__top">
                <span class="ti-eyebrow">TumorInsight · Research Analytics</span>
                <span class="ti-masthead__badges">Research use only · Non-diagnostic</span>
            </div>
            <h1 class="ti-masthead__title">{title}</h1>
            <p class="ti-masthead__dek">{subtitle}</p>
            <div class="ti-masthead__scope">
                <span>{scope}</span>
                <span class="ti-scope-dot">•</span>
                <span>Image-level &amp; patient-level analyses kept distinct</span>
            </div>
        </header>
        """
    )


def render_footer() -> None:
    """Render the persistent research-only footer."""
    render_html(
        """
        <div class="ti-footer">
            <span>TumorInsight · Retrospective cohort analytics</span>
            <span>Not a clinical decision support or diagnostic device</span>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Plotly styling
# ---------------------------------------------------------------------------
def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply the editorial chart system: transparent ground, warm hairlines."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=CHART_COLORWAY,
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color=INK,
            size=12,
        ),
        margin=dict(l=52, r=22, t=56, b=52),
        legend=dict(
            bgcolor="rgba(255,253,248,0.92)",
            bordercolor=LINE,
            borderwidth=1,
            font=dict(size=11, color=INK),
        ),
        title=dict(
            font=dict(family="Fraunces, Georgia, serif", size=15, color=CHARCOAL),
            x=0,
            xanchor="left",
            y=0.97,
        ),
        hoverlabel=dict(
            bgcolor=PAPER,
            bordercolor=BURGUNDY,
            font=dict(color=CHARCOAL, size=12, family="Inter, sans-serif"),
        ),
        bargap=0.34,
        bargroupgap=0.08,
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=LINE,
        automargin=True,
        zeroline=False,
        title_font=dict(color=INK, size=11.5),
        tickfont=dict(color=MUTED, size=11),
    )
    fig.update_yaxes(
        gridcolor=LINE_SOFT,
        linecolor=LINE,
        automargin=True,
        zeroline=False,
        title_font=dict(color=INK, size=11.5),
        tickfont=dict(color=MUTED, size=11),
    )
    return fig


def render_plotly(fig: go.Figure, height: int = 380, key: str | None = None) -> None:
    """Render a Plotly chart against the Streamlit light theme."""
    st.plotly_chart(
        style_plotly(fig, height=height),
        theme=None,
        width="stretch",
        config={"displaylogo": False, "responsive": True},
        key=key,
    )


def style_plotly_scene(fig: go.Figure, height: int = 470) -> go.Figure:
    """Apply the editorial treatment to a 3D scene."""
    axis = dict(
        showgrid=True,
        gridcolor=LINE_SOFT,
        zeroline=False,
        showticklabels=False,
        showbackground=False,
        title_font=dict(size=10, color=MUTED, family="IBM Plex Mono, monospace"),
    )
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=11),
        margin=dict(l=0, r=0, t=6, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.0,
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10, color=INK),
        ),
        scene=dict(
            xaxis=dict(title="Lateral", **axis),
            yaxis=dict(title="Ant.–post.", **axis),
            zaxis=dict(title="Vertical", **axis),
            aspectmode="data",
            camera=dict(eye=dict(x=1.25, y=1.35, z=0.9), up=dict(x=0, y=0, z=1)),
            dragmode="orbit",
        ),
        hoverlabel=dict(
            bgcolor=PAPER,
            bordercolor=BURGUNDY,
            font=dict(color=CHARCOAL, size=11),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Data & artifacts
# ---------------------------------------------------------------------------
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
        recorded = saved_models.get(key)
        recorded_path = Path(recorded) if recorded else None
        # The recorded path can be stale if the project was moved; fall back to
        # the repository-local models directory in that case.
        model_path = (
            recorded_path
            if recorded_path is not None and recorded_path.exists()
            else MODELS_DIR / f"{key}.joblib"
        )
        if not model_path.exists():
            continue
        try:
            pipe = joblib.load(model_path)
            preprocessor = pipe.named_steps["preprocessor"]
            classifier = pipe.named_steps["classifier"]
        except Exception:
            continue
        feature_names = [
            name.replace("num__", "").replace("cat__", "")
            for name in preprocessor.get_feature_names_out()
        ]
        if hasattr(classifier, "coef_"):
            vals = classifier.coef_[0]
            metric_col = "Coefficient (log-odds)"
        elif hasattr(classifier, "feature_importances_"):
            vals = classifier.feature_importances_
            metric_col = "Feature importance"
        else:
            continue
        df_imp = pd.DataFrame({"Feature": feature_names, metric_col: vals})
        df_imp["AbsValue"] = df_imp[metric_col].abs()
        df_imp = df_imp.sort_values("AbsValue", ascending=True)
        extracted[key] = df_imp
    return extracted


# ---------------------------------------------------------------------------
# Cohort filters
# ---------------------------------------------------------------------------
def _reset_cohort_filters(defaults: dict[str, Any]) -> None:
    """Reset sidebar filter keys cleanly before widget instantiation."""
    for key, value in defaults.items():
        st.session_state[key] = value


def apply_sidebar_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, str, bool]:
    """Render compact navigation and cohort filters in the sidebar."""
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
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    with st.sidebar:
        render_html(
            """
            <div class="ti-brand">
                <div class="ti-brand__top">
                    <span class="ti-brand__mark" aria-hidden="true"></span>
                    <span class="ti-brand__name">TumorInsight</span>
                </div>
                <div class="ti-brand__sub">Indian Breast Cancer<br>Research Platform</div>
            </div>
            """
        )

        nav_section = st.radio(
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
        render_html('<div class="ti-side-label">Cohort filters</div>')
        st.caption("Applies to Overview, Patient & Clinical Analytics.")

        age_range = st.slider(
            "Age (years)", min_value=min_age, max_value=max_age, key="filter_age"
        )
        sel_density = st.multiselect("Breast density", densities, key="filter_density")
        sel_lat = st.multiselect("Laterality", lateralities, key="filter_lat")
        sel_type = st.multiselect("Mammography type", m_types, key="filter_type")
        sel_view = st.multiselect("Mammography view", m_views, key="filter_view")
        sel_birads = st.multiselect("BI-RADS category", birads_vals, key="filter_birads")
        sel_labels = st.multiselect("Image cancer label", labels, key="filter_labels")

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
        render_html(
            f"""
            <div class="ti-cohort">
                <div class="ti-cohort__k">Active cohort scope</div>
                <div class="ti-cohort__row"><span>Images</span>
                    <strong>{len(filtered_df):,} / {len(df):,}</strong></div>
                <div class="ti-cohort__row"><span>Patients</span>
                    <strong>{filtered_df["patient_id"].nunique():,} / {df["patient_id"].nunique():,}</strong></div>
            </div>
            """
        )
        if is_filtered:
            st.button(
                "Reset all filters",
                on_click=_reset_cohort_filters,
                args=(defaults,),
                width="stretch",
            )

    return filtered_df, nav_section, is_filtered


# ---------------------------------------------------------------------------
# Illustrative 3D projection geometry (overview only)
# ---------------------------------------------------------------------------
def _plane_corners(
    center: np.ndarray,
    normal: np.ndarray,
    half_u: float,
    half_v: float,
) -> np.ndarray:
    """Return four corners of a rectangular plane with the given normal."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    helper = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(n, helper))) > 0.95:
        helper = np.array([1.0, 0.0, 0.0])
    u = np.cross(n, helper)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    v = v / np.linalg.norm(v)
    c = np.asarray(center, dtype=float)
    return np.array(
        [
            c - half_u * u - half_v * v,
            c + half_u * u - half_v * v,
            c + half_u * u + half_v * v,
            c - half_u * u + half_v * v,
        ]
    )


def build_geometry_figure(mode: str, mlo_deg: float) -> go.Figure:
    """Build a schematic, clearly-illustrative CC/MLO acquisition geometry scene."""
    traces: list[go.BaseTraceType] = []

    # Stylised compressed-breast volume (an oblate spheroid). Purely schematic.
    u = np.linspace(0.0, 2.0 * np.pi, 40)
    v = np.linspace(0.0, np.pi, 22)
    xx = 1.28 * np.outer(np.cos(u), np.sin(v))
    yy = 0.92 * np.outer(np.sin(u), np.sin(v))
    zz = 0.40 * np.outer(np.ones_like(u), np.cos(v)) + 0.26

    i_idx: list[int] = []
    j_idx: list[int] = []
    k_idx: list[int] = []
    n_u, n_v = xx.shape
    for a in range(n_u - 1):
        for b in range(n_v - 1):
            p = a * n_v + b
            q = p + 1
            r = p + n_v
            s = r + 1
            i_idx += [p, q]
            j_idx += [q, s]
            k_idx += [r, r]

    traces.append(
        go.Mesh3d(
            x=xx.ravel(),
            y=yy.ravel(),
            z=zz.ravel(),
            i=i_idx,
            j=j_idx,
            k=k_idx,
            color=ROSE,
            opacity=0.9,
            flatshading=False,
            name="Stylised breast volume (schematic)",
            hoverinfo="skip",
            showlegend=True,
            lighting=dict(ambient=0.58, diffuse=0.72, specular=0.12, roughness=0.85),
        )
    )

    def add_projection(theta_deg: float, color: str, label: str) -> None:
        theta = np.deg2rad(theta_deg)
        n = np.array([np.sin(theta), 0.0, np.cos(theta)])
        n = n / np.linalg.norm(n)

        corners = _plane_corners(-n * 1.16, n, 1.35, 0.96)
        traces.append(
            go.Mesh3d(
                x=corners[:, 0],
                y=corners[:, 1],
                z=corners[:, 2],
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                color=color,
                opacity=0.14,
                flatshading=True,
                name=f"{label} detector plane",
                hoverinfo="skip",
                showlegend=True,
            )
        )
        loop = np.vstack([corners, corners[0]])
        traces.append(
            go.Scatter3d(
                x=loop[:, 0],
                y=loop[:, 1],
                z=loop[:, 2],
                mode="lines",
                line=dict(color=color, width=3),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        source = n * 1.72
        tip = n * 1.12
        traces.append(
            go.Scatter3d(
                x=[source[0], tip[0]],
                y=[source[1], tip[1]],
                z=[source[2], tip[2]],
                mode="lines+markers",
                line=dict(color=color, width=6),
                marker=dict(size=4, color=color),
                name=f"{label} beam",
                hovertemplate=f"{label} beam direction<extra></extra>",
            )
        )
        lab = n * 2.0
        traces.append(
            go.Scatter3d(
                x=[lab[0]],
                y=[lab[1]],
                z=[lab[2]],
                mode="text",
                text=[label],
                textfont=dict(color=color, size=13, family="Fraunces, Georgia, serif"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    if mode in ("CC", "Both"):
        add_projection(0.0, TEAL, "CC")
    if mode in ("MLO", "Both"):
        add_projection(float(mlo_deg), BURGUNDY, "MLO")

    fig = go.Figure(data=traces)
    return fig


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
def render_overview(
    df: pd.DataFrame,
    patient_df: pd.DataFrame,
    eda_summary: dict[str, Any],
    is_filtered: bool,
) -> None:
    """Render the dual-level cohort overview with an illustrative geometry scene."""
    render_page_header(
        "Cohort Overview",
        "A dual-level summary of the cohort that keeps view-level records and "
        "patient-grouped observations separate, so prevalence and composition are "
        "never read across incompatible denominators.",
        is_filtered,
    )

    img_total = len(df)
    img_cancer = int((df["is_cancer"] == 1).sum())
    img_dense = int((df["breast_density"] == "dense").sum())
    pt_total = len(patient_df)
    pt_cancer = int((patient_df["is_cancer_any"] == 1).sum())
    pt_discordant = int((patient_df["cancer_status_3class"] == "discordant_mixed").sum())
    pt_conf_dens = int((patient_df["density_status_3class"] == "conflicting_mixed").sum())

    img_rate = img_cancer / img_total * 100 if img_total else 0.0
    pt_rate = pt_cancer / pt_total * 100 if pt_total else 0.0
    pt_median_age = float(patient_df["age_years"].median())
    pt_iqr_low = float(patient_df["age_years"].quantile(0.25))
    pt_iqr_high = float(patient_df["age_years"].quantile(0.75))

    stat_grid(
        [
            {
                "unit": "Image-level",
                "label": "Mammography views",
                "value": counter(img_total),
                "sub": f"Across {pt_total:,} unique patients",
                "accent": "teal",
            },
            {
                "unit": "Image-level",
                "label": "Cancer-labeled views",
                "value": counter(img_cancer),
                "sub": f"{img_rate:.2f}% positive · {img_dense:,} dense views",
                "accent": "rose",
            },
            {
                "unit": "Patient-level",
                "label": "Patients, any cancer",
                "value": f'{counter(pt_cancer)}<span class="ti-stat__slash" aria-hidden="true">/</span>{counter(pt_total)}',
                "sub": f"{pt_rate:.2f}% prevalence · {pt_discordant} discordant",
                "accent": "rose",
            },
            {
                "unit": "Patient-level",
                "label": "Median patient age",
                "value": counter(pt_median_age, suffix=" yrs"),
                "sub": f"IQR {pt_iqr_low:.0f}–{pt_iqr_high:.0f} · {pt_conf_dens} density conflicts",
                "accent": "teal",
            },
        ]
    )

    note(
        "Reading the cohort",
        f"The current view contains <strong>{img_total:,}</strong> image records from "
        f"<strong>{pt_total:,}</strong> patients. Cancer labels cover {img_cancer:,} views "
        f"({img_rate:.2f}%) but {pt_cancer:,} patients ({pt_rate:.2f}%); the gap is shaped by "
        f"{pt_discordant} patients whose views disagree and by the fact that each patient "
        f"contributes multiple views.",
        accent="rose",
    )

    section(
        "01 — Acquisition geometry",
        "How a volume becomes a view",
        "Orbit the scene to compare the craniocaudal (CC) and mediolateral oblique (MLO) "
        "projections. This is a teaching schematic of acquisition geometry.",
    )

    geo_left, geo_right = st.columns([1.15, 1.0])
    with geo_left:
        mode = (
            st.segmented_control(
                "Projection",
                options=["CC", "MLO", "Both"],
                default="Both",
                selection_mode="single",
                required=True,
                key="geom_mode",
            )
            or "Both"
        )
    with geo_right:
        mlo_deg = st.slider(
            "MLO oblique angle (°)",
            min_value=30,
            max_value=60,
            value=45,
            step=1,
            key="geom_angle",
            disabled=mode == "CC",
        )

    fig_geo = build_geometry_figure(mode, float(mlo_deg))
    st.plotly_chart(
        style_plotly_scene(fig_geo, height=470),
        theme=None,
        width="stretch",
        config={"displaylogo": False, "responsive": True},
        key="projection_geometry",
    )
    st.caption(
        "Illustrative schematic of mammographic acquisition geometry — not derived from, "
        "and not a depiction of, any patient image or clinical finding."
    )

    section(
        "02 — Composition & age",
        "Two denominators, side by side",
        "The left panel separates image-level from patient-level diagnosis; the right "
        "panel compares the age structure of views against the age structure of patients.",
    )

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
                    "Patient:<br>discordant",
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
                "Color": [C_NOT, C_CANCER, C_NOT_DENSE, C_DISCORDANT, C_DENSE],
            }
        )
        fig_comp = go.Figure(
            go.Bar(
                x=comp_df["Group"],
                y=comp_df["Count"],
                marker_color=comp_df["Color"],
                marker_line_color=PAPER,
                marker_line_width=1,
                customdata=comp_df["Share"].round(1),
                text=[f"{c:,}<br>({s:.1f}%)" for c, s in zip(comp_df["Count"], comp_df["Share"])],
                textposition="outside",
                textfont=dict(size=10, color=INK),
                hovertemplate="%{x}<br>Count: %{y:,}<br>Share: %{customdata:.1f}%<extra></extra>",
            )
        )
        fig_comp.add_vline(x=1.5, line_dash="dot", line_color=LINE, line_width=1.5)
        fig_comp.update_layout(
            title="Diagnostic composition, image vs. patient",
            yaxis_title="Count (views or patients)",
        )
        fig_comp.update_yaxes(range=[0, max(float(comp_df["Count"].max()) * 1.22, 10)])
        render_plotly(fig_comp, height=400)
        st.caption(
            "Groups are not interchangeable: a single patient can contribute up to "
            f"{int(patient_df['image_count'].max())} views, so patient bars cannot be read "
            "as a simple fraction of image bars."
        )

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
                marker_color=C_NOT_DENSE,
                opacity=0.7,
                hovertemplate="Age %{x}y<br>Density %{y:.4f}<extra>Image-level</extra>",
            )
        )
        fig_age.add_trace(
            go.Histogram(
                x=patient_df["age_years"],
                xbins=dict(start=20, end=90, size=5),
                histnorm="probability density",
                name=f"Patient-level (n={pt_total:,}, med={pt_med:.0f}y)",
                marker_color=C_CANCER,
                opacity=0.55,
                hovertemplate="Age %{x}y<br>Density %{y:.4f}<extra>Patient-level</extra>",
            )
        )
        fig_age.add_vline(
            x=pt_med,
            line_dash="dash",
            line_color=BURGUNDY,
            line_width=1.5,
            annotation_text=f"Patient median {pt_med:.0f}y",
            annotation_position="top right",
            annotation_font_color=BURGUNDY,
        )
        fig_age.update_layout(
            barmode="overlay",
            title="Age distribution, image vs. patient",
            xaxis_title="Age (years)",
            yaxis_title="Probability density",
        )
        render_plotly(fig_age, height=400)
        st.caption(
            f"Median age is {img_med:.0f} years at image level and {pt_med:.0f} years at "
            "patient level; the patient distribution is the one to use for people-level "
            "statements."
        )

    with st.expander("Documented image-to-patient aggregation rules", expanded=False):
        rules = eda_summary["aggregation_rules"]
        rules_df = pd.DataFrame(
            [
                {
                    "Field": "Unit of analysis",
                    "Aggregation rule": f"{rules['unit_of_analysis']['image_level']} {rules['unit_of_analysis']['patient_level']}",
                },
                {"Field": "Age", "Aggregation rule": rules["age_years"]},
                {"Field": "Cancer label", "Aggregation rule": rules["cancer_label"]},
                {"Field": "Breast density", "Aggregation rule": rules["breast_density"]},
                {"Field": "BI-RADS category", "Aggregation rule": rules["birads_category"]},
                {"Field": "Laterality", "Aggregation rule": rules["laterality"]},
                {"Field": "Missingness", "Aggregation rule": rules["missingness"]},
            ]
        )
        st.dataframe(rules_df, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Patient analytics
# ---------------------------------------------------------------------------
def render_patient_analytics(
    df: pd.DataFrame,
    patient_df: pd.DataFrame,
    is_filtered: bool,
) -> None:
    """Render patient-level analytics preserving discordant and mixed observations."""
    render_page_header(
        "Patient Analytics",
        "Patient-grouped distributions that preserve discordant unilateral diagnoses "
        "and mixed density observations instead of collapsing them away.",
        is_filtered,
    )

    pt_total = len(patient_df)
    bilateral_cnt = int((patient_df["laterality_coverage"] == "bilateral_L_R").sum())
    discordant_cnt = int((patient_df["cancer_status_3class"] == "discordant_mixed").sum())
    conf_dens_cnt = int((patient_df["density_status_3class"] == "conflicting_mixed").sum())
    med_imgs = float(patient_df["image_count"].median())
    min_imgs = int(patient_df["image_count"].min())
    max_imgs = int(patient_df["image_count"].max())
    pt_cancer = int((patient_df["is_cancer_any"] == 1).sum())
    pt_rate = pt_cancer / pt_total * 100 if pt_total else 0.0

    stat_grid(
        [
            {
                "unit": "Patient-level",
                "label": "Unique patients",
                "value": counter(pt_total),
                "sub": f"Median {med_imgs:.0f} views/patient · range {min_imgs}–{max_imgs}",
                "accent": "teal",
            },
            {
                "unit": "Patient-level",
                "label": "Bilateral imaging (L & R)",
                "value": counter(bilateral_cnt),
                "sub": f"{(bilateral_cnt / pt_total * 100):.1f}% of patients",
                "accent": "teal",
            },
            {
                "unit": "Patient-level",
                "label": "Discordant cancer labels",
                "value": counter(discordant_cnt),
                "sub": "Both cancer & not_cancer views preserved",
                "accent": "rose",
            },
            {
                "unit": "Patient-level",
                "label": "Conflicting breast density",
                "value": counter(conf_dens_cnt),
                "sub": "Both dense & not_dense views preserved",
                "accent": "rose",
            },
        ]
    )

    note(
        "Why conflicts stay visible",
        f"{discordant_cnt} patients carry both cancer and not_cancer view labels and "
        f"{conf_dens_cnt} carry both dense and not_dense classifications. Folding these "
        f"into a single majority label would erase {discordant_cnt + conf_dens_cnt} "
        "observations, so the three-class fields are retained throughout.",
        accent="rose",
    )

    section(
        "01 — Age structure & prevalence",
        "Where prevalence concentrates",
        "Age brackets combine a stacked patient count with an any-cancer rate, and density "
        "groups keep the mixed-conflict patients in their own band.",
    )

    col1, col2 = st.columns(2)

    with col1:
        age_bins = pd.cut(patient_df["age_years"], bins=[20, 30, 40, 50, 60, 70, 90], right=False)
        age_ct = pd.crosstab(age_bins, patient_df["cancer_label_any"]).reindex(
            columns=["not_cancer", "cancer"], fill_value=0
        )
        age_ct["total"] = age_ct["not_cancer"] + age_ct["cancer"]
        age_ct["cancer_rate"] = np.where(
            age_ct["total"] > 0, age_ct["cancer"] / age_ct["total"] * 100, 0.0
        )
        bracket_labels = [str(idx) for idx in age_ct.index]

        fig_age = make_subplots(specs=[[{"secondary_y": True}]])
        fig_age.add_trace(
            go.Bar(
                x=bracket_labels,
                y=age_ct["not_cancer"],
                name="Not cancer",
                marker_color=C_NOT_DENSE,
                marker_line_color=PAPER,
                marker_line_width=1,
                hovertemplate="Age %{x}<br>Not cancer: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_age.add_trace(
            go.Bar(
                x=bracket_labels,
                y=age_ct["cancer"],
                name="Cancer (any view)",
                marker_color=C_CANCER,
                marker_line_color=PAPER,
                marker_line_width=1,
                hovertemplate="Age %{x}<br>Cancer: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_age.add_trace(
            go.Scatter(
                x=bracket_labels,
                y=age_ct["cancer_rate"].round(2),
                customdata=age_ct["total"],
                name="Cancer rate (%)",
                mode="lines+markers",
                line=dict(color=C_DISCORDANT, width=2.4),
                marker=dict(size=7, color=C_DISCORDANT, line=dict(width=1, color=PAPER)),
                hovertemplate="Age %{x}<br>Cancer rate %{y:.2f}% (n=%{customdata:,})<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_age.update_layout(
            barmode="stack",
            title="Patient age brackets & any-cancer rate",
            legend=dict(orientation="h", y=-0.18, x=0),
        )
        fig_age.update_xaxes(title_text="Age bracket (years)")
        fig_age.update_yaxes(title_text="Patient count", secondary_y=False)
        fig_age.update_yaxes(title_text="Cancer rate (%)", secondary_y=True, showgrid=False)
        render_plotly(fig_age, height=405)
        st.caption(
            "Small brackets produce wide rate swings; read the rate line alongside the "
            "patient counts above it."
        )

    with col2:
        dens_order = ["not_dense_only", "dense_only", "conflicting_mixed"]
        dens_grp = (
            patient_df.groupby("density_status_3class")["is_cancer_any"]
            .agg(["count", "mean"])
            .reindex(dens_order)
            .fillna(0)
        )
        dens_grp["cancer_rate"] = dens_grp["mean"] * 100
        dens_labels = ["Not dense only", "Dense only", "Conflicting (mixed)"]

        fig_dens = make_subplots(specs=[[{"secondary_y": True}]])
        fig_dens.add_trace(
            go.Bar(
                x=dens_labels,
                y=dens_grp["count"],
                name="Patient count",
                marker_color=[C_NOT_DENSE, C_DENSE, C_DISCORDANT],
                marker_line_color=PAPER,
                marker_line_width=1,
                text=[f"{int(v):,}" for v in dens_grp["count"]],
                textposition="outside",
                textfont=dict(size=10, color=INK),
                hovertemplate="%{x}<br>Patients: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_dens.add_trace(
            go.Scatter(
                x=dens_labels,
                y=dens_grp["cancer_rate"].round(2),
                name="Any-cancer rate (%)",
                mode="lines+markers",
                line=dict(color=C_CANCER, width=2.4),
                marker=dict(size=8, color=C_CANCER, line=dict(width=1, color=PAPER)),
                hovertemplate="%{x}<br>Any-cancer rate %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_dens.update_layout(
            title="Patient breast density groups",
            legend=dict(orientation="h", y=-0.18, x=0),
        )
        fig_dens.update_yaxes(
            title_text="Patient count",
            range=[0, max(float(dens_grp["count"].max()) * 1.2, 10)],
            secondary_y=False,
        )
        fig_dens.update_yaxes(
            title_text="Any-cancer rate (%)",
            range=[0, max(float(dens_grp["cancer_rate"].max()) * 1.32, 10)],
            secondary_y=True,
            showgrid=False,
        )
        render_plotly(fig_dens, height=405)
        st.caption(
            "The conflict band is kept separate rather than assigned to a majority density, "
            "so its small count is visible and not hidden inside another group."
        )

    section(
        "02 — Laterality & imaging depth",
        "Coverage versus involvement",
        "Laterality coverage describes how each patient was imaged; cancer involvement "
        "describes the side on which positive views occur. They answer different questions.",
    )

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
                x=["Left only", "Right only", "Bilateral (L & R)"],
                y=cov_all.values,
                name=f"All patients (n={pt_total:,})",
                marker_color=C_NOT,
                marker_line_color=PAPER,
                marker_line_width=1,
                text=[f"{int(v):,}" for v in cov_all.values],
                textposition="outside",
                textfont=dict(size=10, color=INK),
                hovertemplate="%{x}<br>All patients: %{y:,}<extra></extra>",
            )
        )
        fig_lat.add_trace(
            go.Bar(
                x=["Left only", "Right only", "Bilateral (L & R)"],
                y=cancer_lat.values,
                name=f"Cancer involvement (n={int(cancer_lat.sum()):,})",
                marker_color=C_CANCER,
                marker_line_color=PAPER,
                marker_line_width=1,
                text=[f"{int(v):,}" for v in cancer_lat.values],
                textposition="outside",
                textfont=dict(size=10, color=INK),
                hovertemplate="%{x}<br>Cancer patients: %{y:,}<extra></extra>",
            )
        )
        fig_lat.update_layout(
            barmode="group",
            title="Laterality coverage vs. cancer involvement",
            yaxis_title="Patient count",
            legend=dict(orientation="h", y=-0.18, x=0),
        )
        fig_lat.update_yaxes(
            range=[0, max(float(cov_all.max()), float(cancer_lat.max()), 1) * 1.18]
        )
        render_plotly(fig_lat, height=375)

    with col4:
        views_ct = pd.crosstab(patient_df["image_count"], patient_df["cancer_status_3class"])
        for col_name in ("not_cancer_only", "discordant_mixed", "cancer_only"):
            if col_name not in views_ct.columns:
                views_ct[col_name] = 0
        fig_views = go.Figure()
        for col_name, color, label in [
            ("not_cancer_only", C_NOT, "not_cancer_only"),
            ("discordant_mixed", C_DISCORDANT, "discordant_mixed"),
            ("cancer_only", C_CANCER, "cancer_only"),
        ]:
            fig_views.add_trace(
                go.Bar(
                    x=views_ct.index.astype(str),
                    y=views_ct[col_name],
                    name=label,
                    marker_color=color,
                    marker_line_color=PAPER,
                    marker_line_width=1,
                    hovertemplate="%{x} views<br>" + label + ": %{y:,}<extra></extra>",
                )
            )
        fig_views.update_layout(
            barmode="stack",
            title="Images per patient by status",
            xaxis_title="Images per patient",
            yaxis_title="Patient count",
            legend=dict(orientation="h", y=-0.18, x=0),
        )
        render_plotly(fig_views, height=375)


# ---------------------------------------------------------------------------
# Clinical analytics
# ---------------------------------------------------------------------------
def render_clinical_analytics(
    df: pd.DataFrame,
    patient_df: pd.DataFrame,
    is_filtered: bool,
) -> None:
    """Render BI-RADS, acquisition protocol, and non-random missingness analytics."""
    render_page_header(
        "Clinical Analytics",
        "BI-RADS assessment distribution, acquisition protocol patterns, and the "
        "non-random structure of ICD-11 coding in this metadata-only cohort.",
        is_filtered,
    )

    img_total = len(df)
    high_susp = int(df["birads_category"].isin([4, 5, 6]).sum())
    b56_df = df[df["birads_category"].isin([5, 6])]
    b56_rate = (b56_df["is_cancer"].mean() * 100) if len(b56_df) > 0 else 0.0
    icd_present = int(df["has_icd11_code"].sum())
    rep_missing = int((~df["has_ground_truth_report"]).sum())

    stat_grid(
        [
            {
                "unit": "Image-level",
                "label": "BI-RADS 4–6 views",
                "value": counter(high_susp),
                "sub": f"{(high_susp / img_total * 100):.2f}% of views",
                "accent": "rose",
            },
            {
                "unit": "Image-level",
                "label": "BI-RADS 5–6 malignancy",
                "value": counter(b56_rate, decimals=1, suffix="%"),
                "sub": f"Across {len(b56_df):,} views",
                "accent": "rose",
            },
            {
                "unit": "Image-level",
                "label": "ICD-11 (2C6Z) coded",
                "value": counter(icd_present),
                "sub": f"{(100 - icd_present / img_total * 100):.2f}% missing",
                "accent": "teal",
            },
            {
                "unit": "Image-level",
                "label": "Missing reports",
                "value": counter(rep_missing),
                "sub": f"{(rep_missing / img_total * 100):.3f}% of views",
                "accent": "teal",
            },
        ]
    )

    section(
        "01 — BI-RADS distribution & calibration",
        "A categorical risk gradient",
        "Switch the unit of analysis to compare per-view assessment with each patient's "
        "highest BI-RADS category. The malignancy rate is descriptive of this cohort only.",
    )

    unit_mode = (
        st.segmented_control(
            "BI-RADS unit of analysis",
            options=["Image-Level (per view)", "Patient-Level (max BI-RADS)"],
            default="Image-Level (per view)",
            selection_mode="single",
            required=True,
            key="birads_unit",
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
        title_left = "BI-RADS distribution (image-level)"
        title_right = "Malignancy rate by BI-RADS (image-level)"
        unit_label = "Views"
    else:
        ct = pd.crosstab(patient_df["birads_max"], patient_df["cancer_label_any"]).reindex(cats, fill_value=0)
        for c in ("not_cancer", "cancer"):
            if c not in ct.columns:
                ct[c] = 0
        rates = (
            patient_df.groupby("birads_max")["is_cancer_any"].mean().reindex(cats) * 100
        ).fillna(0.0)
        title_left = "Patient max BI-RADS distribution (patient-level)"
        title_right = "Any-cancer rate by max BI-RADS (patient-level)"
        unit_label = "Patients"

    with col1:
        fig_b1 = go.Figure()
        fig_b1.add_trace(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=ct["not_cancer"],
                name="not_cancer",
                marker_color=C_NOT,
                marker_line_color=PAPER,
                marker_line_width=1,
                hovertemplate="%{x}<br>not_cancer: %{y:,}<extra></extra>",
            )
        )
        fig_b1.add_trace(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=ct["cancer"],
                name="cancer",
                marker_color=C_CANCER,
                marker_line_color=PAPER,
                marker_line_width=1,
                hovertemplate="%{x}<br>cancer: %{y:,}<extra></extra>",
            )
        )
        fig_b1.update_layout(
            barmode="stack",
            title=title_left,
            yaxis_title=unit_label,
            legend=dict(orientation="h", y=-0.2, x=0),
        )
        render_plotly(fig_b1, height=385)

    with col2:
        totals = ct["not_cancer"] + ct["cancer"]
        fig_b2 = go.Figure(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=rates.round(2),
                customdata=totals.values,
                marker_color=C_CANCER,
                marker_line_color=PAPER,
                marker_line_width=1,
                text=[f"{v:.1f}%" for v in rates.values],
                textposition="outside",
                textfont=dict(size=10, color=INK),
                hovertemplate="%{x}<br>Malignancy %{y:.2f}% (n=%{customdata:,})<extra></extra>",
            )
        )
        fig_b2.update_layout(title=title_right, yaxis_title="Malignancy rate (%)")
        fig_b2.update_yaxes(range=[0, 118])
        render_plotly(fig_b2, height=385)
        st.caption(
            "Rates near 0% and 100% rest on finite category counts; hover each bar for its "
            "denominator before drawing any inference."
        )

    section(
        "02 — Acquisition & coding",
        "Protocol mix and administrative missingness",
        "Acquisition mode and view are legitimate metadata predictors. ICD-11 presence is "
        "not: it tracks diagnosis and is therefore excluded from the models.",
    )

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
                name="Image count",
                marker_color=C_NOT,
                marker_line_color=PAPER,
                marker_line_width=1,
                hovertemplate="%{x}<br>Images: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_acq.add_trace(
            go.Scatter(
                x=acq_df["Combo"],
                y=acq_df["cancer_rate"].round(2),
                name="Cancer rate (%)",
                mode="lines+markers",
                line=dict(color=C_CANCER, width=2.4),
                marker=dict(size=8, color=C_CANCER, line=dict(width=1, color=PAPER)),
                hovertemplate="%{x}<br>Cancer rate %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_acq.update_layout(
            title="Acquisition modality & view (image-level)",
            legend=dict(orientation="h", y=-0.2, x=0),
        )
        fig_acq.update_yaxes(title_text="Image count", secondary_y=False)
        fig_acq.update_yaxes(title_text="Cancer rate (%)", secondary_y=True, showgrid=False)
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
                marker_color=C_NOT,
                marker_line_color=PAPER,
                marker_line_width=1,
                hovertemplate="%{x}<br>2C6Z present: %{y:.2f}%<extra></extra>",
            )
        )
        fig_miss.add_trace(
            go.Bar(
                x=[f"BI-RADS {c}" for c in cats],
                y=pct_missing.round(2),
                name="Missing (N/A)",
                marker_color=C_DISCORDANT,
                marker_line_color=PAPER,
                marker_line_width=1,
                hovertemplate="%{x}<br>Missing: %{y:.2f}%<extra></extra>",
            )
        )
        fig_miss.update_layout(
            barmode="stack",
            title="ICD-11 missingness by BI-RADS (%)",
            yaxis_title="Share of images (%)",
            legend=dict(orientation="h", y=-0.2, x=0),
        )
        render_plotly(fig_miss, height=385)
        st.caption(
            "Missingness is not random across BI-RADS categories, which is why the coded "
            "field is treated as a leakage proxy rather than a predictor."
        )


# ---------------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------------
def render_model_performance(
    eval_summary: dict[str, Any],
    cv_table: pd.DataFrame,
    test_table: pd.DataFrame,
) -> None:
    """Render the leakage-free benchmark, fold stability, and confusion matrices."""
    render_page_header(
        "Model Performance",
        "Leakage-free baselines trained only on age, breast density, laterality, "
        "mammography type and view — with BI-RADS, ICD-11 and report text excluded.",
        is_filtered=False,
        benchmark_page=True,
    )

    split = eval_summary["split_summary"]
    best_cv = cv_table.sort_values("roc_auc_mean", ascending=False).iloc[0]
    best_test = test_table.sort_values("roc_auc", ascending=False).iloc[0]

    stat_grid(
        [
            {
                "unit": "Train split",
                "label": "Patient-grouped train",
                "value": counter(split["train_images"]),
                "sub": f"{split['train_patients']:,} patients · {split['train_positive_rate'] * 100:.2f}% positive",
                "accent": "teal",
            },
            {
                "unit": "Test split",
                "label": "Held-out test",
                "value": counter(split["test_images"]),
                "sub": f"{split['test_patients']:,} patients · {split['test_positive_rate'] * 100:.2f}% positive",
                "accent": "teal",
            },
            {
                "unit": "5-fold CV",
                "label": "Best mean ROC-AUC",
                "value": counter(best_cv["roc_auc_mean"], decimals=4),
                "sub": f"{best_cv['model']} · ±{best_cv['roc_auc_std']:.4f}",
                "accent": "rose",
            },
            {
                "unit": "Held-out test",
                "label": "Best test ROC-AUC",
                "value": counter(best_test["roc_auc"], decimals=4),
                "sub": f"{best_test['model']} · recall {best_test['recall']:.4f}",
                "accent": "rose",
            },
        ]
    )

    note(
        "Leakage guardrails",
        "Splits are patient-grouped (0 overlapping patients). Imputation, scaling, "
        "one-hot encoding and class weighting are fitted inside training folds only. "
        "The BI-RADS category, ICD-11 code and report fields are excluded because they "
        "encode the outcome.",
        accent="teal",
    )

    eval_mode = (
        st.segmented_control(
            "Evaluation regime",
            options=[
                "5-Fold Patient-Grouped CV (Training Split)",
                "Held-Out Patient-Grouped Test Set",
            ],
            default="5-Fold Patient-Grouped CV (Training Split)",
            selection_mode="single",
            required=True,
            key="eval_regime",
        )
        or "5-Fold Patient-Grouped CV (Training Split)"
    )

    section(
        "01 — Benchmark metrics",
        "Discrimination under a leakage-free setup",
        "Scores are modest by design: five metadata fields cannot substitute for pixel or "
        "radiomic evidence. Compare models on the same regime before drawing conclusions.",
    )

    col_left, col_right = st.columns([1.3, 1.0])
    metrics_list = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]

    with col_left:
        fig_bar = go.Figure()
        if eval_mode.startswith("5-Fold"):
            for _, row in cv_table.iterrows():
                fig_bar.add_trace(
                    go.Bar(
                        x=metric_labels,
                        y=[row[f"{m}_mean"] for m in metrics_list],
                        error_y=dict(
                            type="data",
                            array=[row[f"{m}_std"] for m in metrics_list],
                            visible=True,
                            thickness=1.1,
                            color=MUTED,
                        ),
                        name=row["model"],
                        marker_color=MODEL_COLORS.get(row["model"], C_MUTED),
                        marker_line_color=PAPER,
                        marker_line_width=1,
                        hovertemplate="%{x}: %{y:.4f}<extra>" + row["model"] + "</extra>",
                    )
                )
            fig_bar.update_layout(
                barmode="group",
                title="5-fold CV metrics (mean ± 1 SD)",
                yaxis_title="Score",
            )
        else:
            for _, row in test_table.iterrows():
                fig_bar.add_trace(
                    go.Bar(
                        x=metric_labels,
                        y=[row[m] for m in metrics_list],
                        name=row["model"],
                        marker_color=MODEL_COLORS.get(row["model"], C_MUTED),
                        marker_line_color=PAPER,
                        marker_line_width=1,
                        hovertemplate="%{x}: %{y:.4f}<extra>" + row["model"] + "</extra>",
                    )
                )
            fig_bar.update_layout(
                barmode="group",
                title="Held-out patient-grouped test metrics",
                yaxis_title="Score",
            )
        fig_bar.add_hline(y=0.5, line_dash="dot", line_color=LINE, line_width=1.2)
        fig_bar.update_yaxes(range=[0, 0.85])
        fig_bar.update_layout(legend=dict(orientation="h", y=-0.2, x=0))
        render_plotly(fig_bar, height=430)
        st.caption(
            "The dotted line marks chance-level discrimination (0.50). Error bars show "
            "fold-to-fold standard deviation in the CV regime."
        )

    with col_right:
        model_keys = list(eval_summary["models"].keys())
        model_display_map = {eval_summary["models"][k]["display_name"]: k for k in model_keys}
        display_options = list(model_display_map.keys())
        best_display = str(best_cv["model"])
        default_index = display_options.index(best_display) if best_display in display_options else 0
        chosen_display = st.selectbox(
            "Confusion matrix model", display_options, index=default_index
        )
        chosen_key = model_display_map[chosen_display]
        model_data = eval_summary["models"][chosen_key]

        if eval_mode.startswith("5-Fold"):
            cm = model_data["cv_5fold"]["oof_overall"]["confusion_matrix"]
            cm_title = f"{chosen_display} — OOF CV matrix"
        else:
            cm = model_data["held_out_test"]["confusion_matrix"]
            cm_title = f"{chosen_display} — held-out test matrix"

        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        total_cm = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
        specificity = cm["tn"] / (cm["tn"] + cm["fp"]) if (cm["tn"] + cm["fp"]) > 0 else 0.0
        npv = cm["tn"] / (cm["tn"] + cm["fn"]) if (cm["tn"] + cm["fn"]) > 0 else 0.0

        text_grid = [
            [
                f"TN: {cm['tn']:,}<br>({cm['tn'] / total_cm * 100:.1f}%)",
                f"FP: {cm['fp']:,}<br>({cm['fp'] / total_cm * 100:.1f}%)",
            ],
            [
                f"FN: {cm['fn']:,}<br>({cm['fn'] / total_cm * 100:.1f}%)",
                f"TP: {cm['tp']:,}<br>({cm['tp'] / total_cm * 100:.1f}%)",
            ],
        ]
        fig_cm = go.Figure(
            go.Heatmap(
                z=z,
                x=["Pred: not cancer (0)", "Pred: cancer (1)"],
                y=["Actual: not cancer (0)", "Actual: cancer (1)"],
                text=text_grid,
                texttemplate="%{text}",
                textfont=dict(size=12, color=CHARCOAL),
                xgap=3,
                ygap=3,
                colorscale=[[0.0, "#F7F1E6"], [0.5, "#E3C2C8"], [1.0, ROSE]],
                showscale=False,
                hovertemplate="%{y} vs %{x}<br>%{text}<extra></extra>",
            )
        )
        fig_cm.update_yaxes(autorange="reversed")
        fig_cm.update_layout(title=cm_title)
        render_plotly(fig_cm, height=325)
        st.caption(
            f"Specificity **{specificity:.4f}** · Negative predictive value **{npv:.4f}** · "
            "Threshold 0.50 (training-balanced)."
        )

    section(
        "02 — Stability & feature signal",
        "Fold spread and saved-model weights",
        "A single score can hide instability. The fold panel shows each patient-grouped "
        "fold; the importance panel reads coefficients directly from the saved pipelines.",
    )

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        fold_metric = (
            st.segmented_control(
                "Cross-validation fold metric",
                options=["ROC-AUC", "PR-AUC"],
                default="ROC-AUC",
                selection_mode="single",
                required=True,
                key="fold_metric",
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
            color_discrete_map=MODEL_COLORS,
            title=f"{fold_metric} across 5 patient-grouped folds",
        )
        fig_fold.update_traces(
            line=dict(width=2),
            marker=dict(size=7, line=dict(width=1, color=PAPER)),
        )
        fig_fold.update_yaxes(range=[0.05, 0.25] if fold_metric == "PR-AUC" else [0.40, 0.75])
        fig_fold.update_layout(legend=dict(orientation="h", y=-0.22, x=0))
        render_plotly(fig_fold, height=360)

    with col_f2:
        importances = load_saved_model_importances(eval_summary)
        imp_choice = st.selectbox(
            "Saved model feature signal (read-only)",
            ["random_forest", "gradient_boosting", "logistic_regression"],
            format_func=lambda k: eval_summary["models"][k]["display_name"],
            key="importance_model",
        )
        if imp_choice in importances:
            df_imp = importances[imp_choice]
            val_col = [c for c in df_imp.columns if c not in ("Feature", "AbsValue")][0]
            colors = [C_CANCER if v >= 0 else C_NOT for v in df_imp[val_col]]
            fig_imp = go.Figure(
                go.Bar(
                    x=df_imp[val_col].round(4),
                    y=df_imp["Feature"],
                    orientation="h",
                    marker_color=colors,
                    marker_line_color=PAPER,
                    marker_line_width=1,
                    hovertemplate="%{y}: %{x:.4f}<extra></extra>",
                )
            )
            fig_imp.add_vline(x=0, line_color=LINE, line_width=1.2)
            fig_imp.update_layout(
                title=f"{eval_summary['models'][imp_choice]['display_name']} — {val_col}",
                xaxis_title=val_col,
            )
            render_plotly(fig_imp, height=360)
            st.caption(
                "Read directly from the saved pipeline; no refitting is performed in the app."
            )
        else:
            st.info("Saved pipeline weights are unavailable for this model in the workspace.")

    section(
        "03 — Benchmark tables",
        "Locked evaluation artifacts",
        "The tables below are the exact CSV artifacts generated by the training pipeline. "
        "They are displayed for reproducibility, not recomputed at render time.",
    )
    cv_display = cv_table.rename(
        columns={
            "model": "Model",
            "precision_mean": "Precision mean",
            "precision_std": "Precision SD",
            "recall_mean": "Recall mean",
            "recall_std": "Recall SD",
            "f1_mean": "F1 mean",
            "f1_std": "F1 SD",
            "roc_auc_mean": "ROC-AUC mean",
            "roc_auc_std": "ROC-AUC SD",
            "pr_auc_mean": "PR-AUC mean",
            "pr_auc_std": "PR-AUC SD",
            "oof_tn": "OOF TN",
            "oof_fp": "OOF FP",
            "oof_fn": "OOF FN",
            "oof_tp": "OOF TP",
        }
    )
    test_display = test_table.rename(
        columns={
            "model": "Model",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "tn": "TN",
            "fp": "FP",
            "fn": "FN",
            "tp": "TP",
        }
    )
    st.dataframe(
        cv_display if eval_mode.startswith("5-Fold") else test_display,
        hide_index=True,
        width="stretch",
    )


# ---------------------------------------------------------------------------
# Research insights
# ---------------------------------------------------------------------------
def render_research_insights(
    eda_summary: dict[str, Any],
    cv_table: pd.DataFrame,
    test_table: pd.DataFrame,
    overview_tbl: pd.DataFrame,
    missing_tbl: pd.DataFrame,
) -> None:
    """Render empirical findings, dataset provenance, and methodological limits."""
    render_page_header(
        "Research Insights & Limitations",
        "What the cohort shows, where the numbers come from, and the boundaries that "
        "keep this a retrospective research tool rather than a diagnostic system.",
        is_filtered=False,
    )

    img = eda_summary["image_level"]
    pt = eda_summary["patient_level"]

    render_html(
        f"""
        <div class="ti-meta">
            <div class="ti-meta__item"><div class="ti-meta__k">Dataset source</div>
                <div class="ti-meta__v">imdb_metadata.csv</div></div>
            <div class="ti-meta__item"><div class="ti-meta__k">Sample type ID</div>
                <div class="ti-meta__v">MAMOSMT_10000000072</div></div>
            <div class="ti-meta__item"><div class="ti-meta__k">Cohort scale</div>
                <div class="ti-meta__v">{pt['total_patients']:,} patients · {img['total_images']:,} views</div></div>
            <div class="ti-meta__item"><div class="ti-meta__k">Modalities &amp; views</div>
                <div class="ti-meta__v">2D-Mammo / C-view · CC / MLO</div></div>
            <div class="ti-meta__item"><div class="ti-meta__k">Age range</div>
                <div class="ti-meta__v">{int(pt['age_years']['min'])}–{int(pt['age_years']['max'])} yrs (median {pt['age_years']['median']:.0f}y)</div></div>
        </div>
        """
    )

    # All figures below are read from the artifacts, not typed in as claims.
    img_rate = float(img["cancer_rate_pct"])
    pt_rate = float(pt["cancer_any_rate_pct"])
    discordant = int(pt["cancer_status_3class_counts"].get("discordant_mixed", 0))
    density_conflicts = int(pt["density_status_3class_counts"].get("conflicting_mixed", 0))
    dense_img = float(img["density_cancer_rate_pct"].get("dense", 0.0))
    not_dense_img = float(img["density_cancer_rate_pct"].get("not_dense", 0.0))
    dense_pt = float(pt["density_cancer_rate_pct"].get("dense_only", 0.0))
    not_dense_pt = float(pt["density_cancer_rate_pct"].get("not_dense_only", 0.0))

    birads = img["birads_cancer_rate_pct"]
    low_rates = [float(birads.get(c, 0.0)) for c in ("1", "2", "3")]
    birads_low = f"{min(low_rates):.2f}–{max(low_rates):.2f}%"
    birads_4 = float(birads.get("4", 0.0))
    birads_5 = float(birads.get("5", 0.0))
    birads_6 = float(birads.get("6", 0.0))
    birads_0 = float(birads.get("0", 0.0))
    birads_0_n = int(img["birads_counts"].get("0", 0))

    icd_missing = float(img["missing_columns"]["icd11_code"]["missing_pct"])
    icd_true = img["icd11_present_by_cancer_label"].get("True", {})
    icd_false = img["icd11_present_by_cancer_label"].get("False", {})
    coded_cancer = int(icd_true.get("cancer", 0))
    coded_not_cancer = int(icd_true.get("not_cancer", 0))
    uncoded_cancer = int(icd_false.get("cancer", 0))
    uncoded_not_cancer = int(icd_false.get("not_cancer", 0))

    cv_valid = cv_table[~cv_table["model"].str.contains("Dummy", case=False, na=False)]
    test_valid = test_table[~test_table["model"].str.contains("Dummy", case=False, na=False)]
    cv_lo, cv_hi = float(cv_valid["roc_auc_mean"].min()), float(cv_valid["roc_auc_mean"].max())
    test_lo, test_hi = float(test_valid["roc_auc"].min()), float(test_valid["roc_auc"].max())

    section(
        "01 — Empirical findings",
        "Five things the cohort supports",
        "Each statement is tied to a value generated by the analysis pipeline and shown "
        "elsewhere in this application.",
    )

    findings = [
        (
            "A prevalence gap between units",
            f"Cancer prevalence is <strong>{img_rate:.2f}%</strong> at image level "
            f"({img['cancer_label_counts']['cancer']:,}/{img['total_images']:,} views) versus "
            f"<strong>{pt_rate:.2f}%</strong> at patient level "
            f"({pt['cancer_any_counts']['cancer']:,}/{pt['total_patients']:,} patients), "
            f"shaped by <strong>{discordant}</strong> patients with unilateral or "
            "view-discordant labels.",
        ),
        (
            "Density and intra-patient conflict",
            f"Dense views carry a higher malignancy share (<strong>{dense_img:.2f}%</strong> vs. "
            f"{not_dense_img:.2f}% not dense), and the patient-level pattern is similar "
            f"(<strong>{dense_pt:.2f}%</strong> dense-only vs. {not_dense_pt:.2f}% not-dense-only). "
            f"<strong>{density_conflicts}</strong> patients have conflicting density across views.",
        ),
        (
            "BI-RADS behaves as a risk gradient",
            f"Malignancy runs from <strong>{birads_low}</strong> across BI-RADS 1–3 to "
            f"<strong>{birads_4:.2f}%</strong> at BI-RADS 4, <strong>{birads_5:.0f}%</strong> "
            f"at BI-RADS 5 and <strong>{birads_6:.0f}%</strong> at BI-RADS 6; BI-RADS 0 "
            f"shows {birads_0:.2f}% across {birads_0_n} views.",
        ),
        (
            "Administrative coding is not random",
            f"<code>icd11_code</code> is absent in <strong>{icd_missing:.2f}%</strong> of images, "
            f"and <code>2C6Z</code> appears on {coded_cancer:,}/{coded_cancer + uncoded_cancer:,} "
            f"cancer views versus {coded_not_cancer:,}/{coded_not_cancer + uncoded_not_cancer:,} "
            "non-cancer views — an administrative leakage proxy, not a predictor.",
        ),
        (
            "A metadata-only ceiling",
            f"Excluding BI-RADS, ICD-11 and report text, baseline models reach "
            f"<strong>ROC-AUC {cv_lo:.2f}–{cv_hi:.2f}</strong> in 5-fold patient-grouped CV and "
            f"<strong>{test_lo:.2f}–{test_hi:.2f}</strong> on the held-out test. Pixel or "
            "radiomic evidence is required for screening-level performance.",
        ),
    ]
    cells = "".join(
        f'<div class="ti-finding"><div class="ti-finding__n">{i:02d}</div>'
        f'<p class="ti-finding__t"><strong>{title}.</strong> {body}</p></div>'
        for i, (title, body) in enumerate(findings, start=1)
    )
    render_html(f'<div class="ti-findings">{cells}</div>')

    section(
        "02 — Provenance & limitations",
        "Where the data ends and interpretation begins",
        "The dataset is de-identified metadata. It does not include mammogram pixels, and "
        "not every label is biopsy-confirmed.",
    )

    col1, col2 = st.columns(2)
    with col1:
        note(
            "Dataset attribution",
            "<strong>Dataset:</strong> de-identified Indian Mammography Metadata "
            "(<code>data/raw/imdb_metadata.csv</code>).<br>"
            "<strong>Label provenance:</strong> combined radiological BI-RADS assessments "
            "and partial histopathology annotations (explicit <code>Histopath:</code> text "
            "appears in 700 reports; 55 of those state no record or no follow-up).",
            accent="rose",
        )
    with col2:
        note(
            "Reading caution",
            "Rates describe this retrospective cohort, not a screening population. "
            "Small subgroups can move sharply with a handful of records, so denominators are "
            "shown wherever a rate is reported.",
            accent="teal",
        )

    render_html(
        """
        <div class="ti-note ti-note--rose">
            <span class="ti-note__k">Methodological &amp; clinical limitations</span>
            <ul class="ti-limits">
                <li><strong>No pixel or radiomic inputs.</strong> Models use five tabular
                    demographic and acquisition attributes; mammogram pixel arrays are not in
                    this repository.</li>
                <li><strong>Incomplete histopathology confirmation.</strong> Not every record
                    has biopsy-verified pathology; benign and negative BI-RADS 1–3 labels rely
                    primarily on radiological assessment.</li>
                <li><strong>Small-subgroup variance.</strong> Sparse age brackets produce wide
                    rate swings; read them with their patient counts.</li>
                <li><strong>Research boundary.</strong> This application is strictly for
                    retrospective cohort analysis and benchmark reproducibility — <strong>not</strong>
                    a clinical decision support or diagnostic tool.</li>
            </ul>
        </div>
        """
    )

    section(
        "03 — Reference tables",
        "Supporting artifacts",
        "Long-form counts behind the overview. These tables are loaded directly from the "
        "analysis outputs.",
    )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Image vs. patient overview")
        overview_display = overview_tbl.copy()
        overview_display["level"] = overview_display["level"].replace(
            {"image_level": "Image-level", "patient_level": "Patient-level"}
        )
        overview_display["metric"] = (
            overview_display["metric"].str.replace("_", " ", regex=False).str.capitalize()
        )
        st.dataframe(
            overview_display.rename(
                columns={"level": "Unit of analysis", "metric": "Metric", "value": "Value"}
            ),
            hide_index=True,
            width="stretch",
        )
    with t2:
        st.markdown("#### Column missingness")
        st.dataframe(
            missing_tbl.rename(
                columns={
                    "column": "Column",
                    "missing_count": "Missing count",
                    "missing_pct": "Missing (%)",
                }
            ),
            hide_index=True,
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Setup guide for missing local artifacts
# ---------------------------------------------------------------------------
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
        "Local datasets and generated pipeline artifacts are excluded from Git for patient "
        "data privacy.",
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
        "Follow these steps from the repository root to prepare the dataset and launch "
        "the dashboard:"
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


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Entrypoint for the TumorInsight Streamlit research platform."""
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
    overview_tbl = load_csv_artifact(
        str(PROJECT_ROOT / "outputs" / "tables" / "image_vs_patient_overview.csv")
    )
    missing_tbl = load_csv_artifact(
        str(PROJECT_ROOT / "outputs" / "tables" / "missingness_summary.csv")
    )

    filtered_df, nav_section, is_filtered = apply_sidebar_filters(df)

    if len(filtered_df) == 0 and nav_section in (
        "Overview",
        "Patient Analytics",
        "Clinical Analytics",
    ):
        st.warning(
            "No records match the current sidebar selection. Adjust the cohort filters "
            "to view cohort analytics."
        )
        render_footer()
        return

    patient_df = build_patient_table(filtered_df) if len(filtered_df) > 0 else pd.DataFrame()

    if nav_section == "Overview":
        render_overview(filtered_df, patient_df, eda_summary, is_filtered)
    elif nav_section == "Patient Analytics":
        render_patient_analytics(filtered_df, patient_df, is_filtered)
    elif nav_section == "Clinical Analytics":
        render_clinical_analytics(filtered_df, patient_df, is_filtered)
    elif nav_section == "Model Performance":
        render_model_performance(eval_summary, cv_table, test_table)
    elif nav_section == "Research Insights":
        render_research_insights(eda_summary, cv_table, test_table, overview_tbl, missing_tbl)

    render_footer()


if __name__ == "__main__":
    main()