"""Streamlit dashboard for exploring account scores, coordination evidence, and benchmark results."""

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

pio.templates.default = "plotly_dark"

ROOT_DIR = Path(__file__).resolve().parents[2]

CRESCI_OUTPUT_DIR = ROOT_DIR / "outputs" / "cresci" / "final"

from coordinated_influence_detector.config import COSINE_THRESHOLD, REDDIT_COLLECTION, TIERS
from coordinated_influence_detector.pipeline.composite_score import (
    COMPOSITE_WEIGHTS,
    MIN_VALID_SIGNALS_FOR_TIER,
    SIGNAL_COVERAGE_FACTORS,
)
from coordinated_influence_detector.db import get_conn, query_dataframe

st.set_page_config(
    page_title="Coordinated Influence Detector",
    page_icon="\U0001F50E",
    layout="wide",
    initial_sidebar_state="expanded",
)

TIER_COLORS = {
    "organic": "#5FBE8D",
    "suspicious": "#E3A548",
    "coordinated": "#E56A65",
    "insufficient_data": "#667085",
}

SIGNAL_COLORS = {
    "Anomaly": "#E56A65",
    "Coordination": "#D4B073",
    "Temporal": "#7AA2F7",
    "Duplication": "#7FC2C0",
    "Network": "#A896D4",
}

EVIDENCE_COLORS = {
    "strong_support": "#E56A65",
    "supported": "#E3A548",
    "weak_support": "#7AA2F7",
    "no_direct_evidence": "#98A2B0",
    "insufficient_data": "#667085",
}

ASSESSMENT_LABELS = {
    "insufficient_data": "Insufficient Data",
    "likely_organic": "Likely Organic",
    "organic_with_coordination_pattern": "Organic + Coordination Pattern",
    "suspicious": "Suspicious",
    "suspicious_with_coordination_evidence": "Suspicious + Coordination Evidence",
    "high_priority_coordinated_pattern": "High-Priority Coordinated Pattern",
    "likely_coordinated_influence": "Likely Coordinated Influence",
}

PLOT_BG = "#0F141A"
PLOT_PAPER = "#0B1016"
GRID = "#28323D"
TEXT = "#EEF2F6"
MUTED = "#9BA7B4"
ACCENT = "#7AA2F7"

st.markdown(
    """
    <style>
    :root {
        --bg:#091018; --card:#121922; --card2:#0F151D; --border:#27313C;
        --text:#EEF2F6; --muted:#9BA7B4; --blue:#7AA2F7;
        --green:#5FBE8D; --amber:#E3A548; --red:#E56A65;
    }
    html, body, .stApp { background: var(--bg); color: var(--text); }
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem;
        max-width: 1700px;
    }

    /* Hide Streamlit's top toolbar/deploy bar */
    [data-testid="stToolbar"] {
        visibility: hidden;
        height: 0;
    }

    [data-testid="stDecoration"] {
        visibility: hidden;
        height: 0;
    }
    h1, h2, h3 { font-family: Inter, ui-sans-serif, system-ui, sans-serif !important; letter-spacing: -.025em; }
    body, [data-testid="stMarkdownContainer"], [data-testid="stText"] { font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
    section[data-testid="stSidebar"] { background: #0E151D; border-right: 1px solid var(--border); }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label { color: var(--text); }
    .sidebar-brand { color:var(--text); font-size:1.1rem; font-weight:750; letter-spacing:-.03em; margin:.25rem 0 .15rem; }
    .sidebar-kicker { color:var(--blue); text-transform:uppercase; letter-spacing:.13em; font-size:.66rem; font-weight:700; }
    .sidebar-note { color:var(--muted); font-size:.78rem; line-height:1.55; }
    .flow-step { height:100%; min-height:115px; padding:1rem; border:1px solid var(--border); border-radius:12px; background:var(--card); }
    .flow-step .flow-index { color:var(--blue); font-size:.68rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
    .flow-step .flow-title { color:var(--text); font-size:1rem; font-weight:700; margin:.35rem 0; }
    .flow-step .flow-copy { color:var(--muted); font-size:.8rem; line-height:1.5; }
    .flow-arrow { color:var(--blue); font-size:1.6rem; text-align:center; padding-top:2rem; }

    .hero {
        background: radial-gradient(ellipse at 85% 0%, rgba(122,162,247,.14), transparent 38%),
                    linear-gradient(135deg, #121B27 0%, #0E151E 60%, #10151D 100%);
        border: 1px solid var(--border); border-radius: 18px; padding: 1.55rem 1.7rem;
        margin-bottom: 1rem; box-shadow: 0 16px 42px rgba(0,0,0,.20);
    }
    .hero-kicker { color: var(--blue); font-size: .74rem; text-transform: uppercase; letter-spacing: .14em; font-weight: 700; }
    .hero-title { color: var(--text); font-size: 2.15rem; font-weight: 750; letter-spacing:-.04em; margin: .25rem 0 .35rem; }
    .hero-sub { color: var(--muted); font-size: .94rem; line-height:1.65; max-width: 900px; }

    .kpi {
        background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: .9rem 1rem;
        min-height: 98px; box-shadow: 0 10px 24px rgba(0,0,0,.15);
    }
    .kpi-label { color: var(--muted); text-transform: uppercase; letter-spacing:.08em; font-size:.66rem; font-weight:700; }
    .kpi-value { color:var(--text); font-family:Inter,ui-sans-serif,system-ui,sans-serif; font-size:1.7rem; font-weight:700; margin-top:.2rem; }
    .kpi-sub { color:var(--muted); font-size:.7rem; margin-top:.2rem; }

    .section-label { color:var(--muted); text-transform:uppercase; letter-spacing:.1em; font-size:.7rem; font-weight:700; margin: .7rem 0 .5rem; }
    .algo-header {
        border-left: 3px solid var(--blue); background: var(--card2);
        padding: .7rem 1rem; border-radius: 4px; margin-bottom: .9rem;
    }
    .algo-header .tag { font-family: monospace; font-size: .68rem; letter-spacing: .1em; text-transform: uppercase; color: var(--blue); }
    .algo-header .desc { color: var(--muted); font-size: .85rem; margin-top: .25rem; }

    .callout {
        border-left: 3px solid var(--border); background: var(--card2);
        padding: .65rem .95rem; border-radius: 4px; margin: .6rem 0; font-size: .84rem; color: var(--text);
    }
    .callout .tag { display:block; font-family:monospace; font-size:.65rem; letter-spacing:.1em; text-transform:uppercase; margin-bottom:.25rem; color: var(--muted); }
    .callout.note { border-color: var(--blue); } .callout.note .tag { color: var(--blue); }
    .callout.limit { border-color: var(--amber); } .callout.limit .tag { color: var(--amber); }
    .callout.good { border-color: var(--green); } .callout.good .tag { color: var(--green); }

    [data-testid="stPlotlyChart"] { background: var(--card); border:1px solid var(--border); border-radius:14px; padding:8px; box-shadow:0 10px 28px rgba(0,0,0,.16); }
    .stTabs [data-baseweb="tab"] { font-weight:700; }
    .stTabs [aria-selected="true"] { color: var(--blue) !important; }
    [data-testid="stMetricValue"] { font-family:Inter,ui-sans-serif,system-ui,sans-serif; }
    div[data-testid="stExpander"] { border:1px solid var(--border); border-radius:12px; background:var(--card2); }
    div[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:12px; overflow:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30)
def read_df(query: str, params: tuple = ()) -> pd.DataFrame:
    conn = get_conn()
    try:
        return query_dataframe(conn, query, params)
    finally:
        conn.close()

@st.cache_data(ttl=30)
def load_scores() -> pd.DataFrame:
    return read_df(
    """
        SELECT
            s.account_id, s.anomaly_score, s.coord_score, s.temporal_score,
            s.dup_score, s.network_score, s.network_score_topic_scoped,
            s.influence_score, s.tier, s.cluster_id, s.confidence_level,
            s.evidence_status, s.assessment, s.scored_at,
            f.age_days, f.posts_per_day, f.comments_per_day, f.comment_ratio,
            f.hour_entropy, f.subreddit_count, f.active_days,
            f.duplicate_ratio, f.avg_post_interval, f.avg_comment_interval,
            f.night_activity_ratio, f.burstiness_score, f.engagement_rate
        FROM scores s
        LEFT JOIN features f ON s.account_id = f.account_id
    """
    )

@st.cache_data(ttl=30)
def load_collection_stats() -> dict:
    counts = {}
    for key, table in [("posts", "posts"), ("comments", "comments"), ("accounts", "accounts")]:
        d = read_df(f"SELECT COUNT(*) AS n FROM {table}")
        counts[key] = int(d.iloc[0]["n"]) if not d.empty else 0
    for key, table in [("relevant_posts", "posts"), ("relevant_comments", "comments")]:
        d = read_df(f"SELECT COUNT(*) AS n FROM {table} WHERE is_relevant=1")
        counts[key] = int(d.iloc[0]["n"]) if not d.empty else 0
    counts["relevant_records"] = counts["relevant_posts"] + counts["relevant_comments"]
    sub_d = read_df("SELECT COUNT(DISTINCT subreddit) AS n FROM posts WHERE subreddit IS NOT NULL")
    counts["subreddits"] = int(sub_d.iloc[0]["n"]) if not sub_d.empty else 0
    topic_d = read_df(
        "SELECT topic, COUNT(*) AS n FROM posts WHERE is_relevant=1 AND topic IS NOT NULL GROUP BY topic ORDER BY n DESC"
    )
    subreddit_d = read_df(
        "SELECT subreddit, COUNT(*) AS n FROM posts WHERE subreddit IS NOT NULL GROUP BY subreddit ORDER BY n DESC LIMIT 12"
    )
    return {**counts, "topics": topic_d, "subreddit_breakdown": subreddit_d}

@st.cache_data(ttl=30)
def load_edges() -> pd.DataFrame:
    return read_df(
    """
        SELECT source_account_id, target_account_id, edge_type, SUM(weight) AS weight
        FROM edges GROUP BY source_account_id, target_account_id, edge_type
    """
    )

@st.cache_data(ttl=30)
def load_hdbscan_clusters() -> pd.DataFrame:
    return read_df(
    """
        SELECT cluster_id, COUNT(*) AS accounts,
               AVG(influence_score) AS avg_influence,
               AVG(coord_score) AS avg_coord_score
        FROM scores
        WHERE cluster_id IS NOT NULL AND cluster_id != -1
        GROUP BY cluster_id
        ORDER BY avg_coord_score DESC
    """
    )

@st.cache_data(ttl=30)
def load_temporal_pairs() -> pd.DataFrame:
    return read_df(
        "SELECT source_account_id, target_account_id, similarity, avg_time_diff FROM temporal_similarity ORDER BY similarity DESC"
    )

@st.cache_data(ttl=30)
def load_content_similarity() -> pd.DataFrame:
    return read_df("SELECT * FROM content_similarity")

@st.cache_data(ttl=30)
def load_duplicate_events() -> pd.DataFrame:
    return read_df(
    """
        SELECT source_account_id, target_account_id, similarity, event_time
        FROM coordination_events WHERE event_type='near_duplicate_content'
        ORDER BY similarity DESC
    """
    )

@st.cache_data(ttl=30)
def load_pair_scores() -> pd.DataFrame:
    return read_df(
    """
        SELECT source_account_id, target_account_id, content_score,
               temporal_score, network_score, final_score, coordination_type
        FROM account_pairs ORDER BY final_score DESC
    """
    )

@st.cache_data(ttl=30)
def load_account_pairs(account_id: str) -> pd.DataFrame:
    return read_df(
    """
        SELECT source_account_id, target_account_id, content_score,
               temporal_score, network_score, final_score, coordination_type
        FROM account_pairs
        WHERE source_account_id = ? OR target_account_id = ?
        ORDER BY final_score DESC
        """,
        (account_id, account_id),
    )

@st.cache_data(ttl=30)
def load_account_events(account_id: str) -> pd.DataFrame:
    return read_df(
    """
        SELECT source_account_id, target_account_id, event_type, similarity, event_time
        FROM coordination_events
        WHERE source_account_id = ? OR target_account_id = ?
        ORDER BY similarity DESC
        """,
        (account_id, account_id),
    )

@st.cache_data(ttl=60)
def load_json_output(filename: str) -> dict:
    path = CRESCI_OUTPUT_DIR / filename
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

@st.cache_data(ttl=60)
def load_csv_output(filename: str) -> pd.DataFrame:
    path = CRESCI_OUTPUT_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()

def _safe_num(x, default=0.0):
    try:
        return float(x) if pd.notna(x) else default
    except Exception:
        return default

def _display_score(value, digits=2):
    if value is None or pd.isna(value):
        return "Not available"
    return f"{float(value):.{digits}f}"

def render_kpi(label, value, sub=""):
    st.markdown(
        f"<div class='kpi'><div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div><div class='kpi-sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )

def algo_header(tag, desc):
    st.markdown(
        f"<div class='algo-header'><span class='tag'>{tag}</span>"
        f"<div class='desc'>{desc}</div></div>",
        unsafe_allow_html=True,
    )

def callout(kind, tag, text):
    st.markdown(
        f"<div class='callout {kind}'><span class='tag'>{tag}</span>{text}</div>",
        unsafe_allow_html=True,
    )

def style_plot(fig, height=480, title=None, legend=True):
    fig.update_layout(
        height=height, autosize=True, paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_BG,
        font=dict(family="Inter, Arial, sans-serif", size=13, color=TEXT),
        title=dict(text=title or "", x=.02, xanchor="left", font=dict(family="Inter, Arial, sans-serif", size=17, color=TEXT)),
        margin=dict(l=50, r=30, t=52 if title else 20, b=44),
        showlegend=legend, legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(bgcolor="#0A0F15", bordercolor="#4C5967", font=dict(size=12, color=TEXT)),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, tickfont=dict(size=11, color="#B7C2CD"))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, tickfont=dict(size=11, color="#B7C2CD"))
    return fig

def tier_counts(df):
    if df.empty or "tier" not in df.columns:
        return pd.Series(dtype="int64")
    order = list(TIERS.keys()) + ["insufficient_data"]
    return df["tier"].value_counts().reindex(order, fill_value=0)

def render_overview(df, stats):
    scored = df.copy()
    st.subheader("At a glance")
    st.caption(
        "A screening view of collected Reddit activity. Scores prioritize accounts for "
        "review; they are not proof of coordinated or inauthentic behavior."
    )
    with st.expander("How the analysis works"):
        flow = st.columns([1, .12, 1, .12, 1])
        flow[0].markdown(
            "<div class='flow-step'><div class='flow-index'>Step 1 · Collect</div>"
            "<div class='flow-title'>Reddit activity</div><div class='flow-copy'>Posts "
            "and comments are stored against pseudonymous account IDs.</div></div>",
            unsafe_allow_html=True,
        )
        flow[1].markdown("<div class='flow-arrow' aria-hidden='true'>→</div>", unsafe_allow_html=True)
        flow[2].markdown(
            "<div class='flow-step'><div class='flow-index'>Step 2 · Analyze</div>"
            "<div class='flow-title'>Five independent signals</div><div class='flow-copy'>"
            "Behavior, clustering, timing, repeated text, and interaction networks are "
            "evaluated; pair evidence checks for corroboration.</div></div>",
            unsafe_allow_html=True,
        )
        flow[3].markdown("<div class='flow-arrow' aria-hidden='true'>→</div>", unsafe_allow_html=True)
        flow[4].markdown(
            "<div class='flow-step'><div class='flow-index'>Step 3 · Review</div>"
            "<div class='flow-title'>Score with context</div><div class='flow-copy'>"
            "The composite score prioritizes review. Check signal coverage and evidence; "
            "the score is not proof of intent.</div></div>",
            unsafe_allow_html=True,
        )
        st.caption("Arrows show process order; they do not represent data volume.")
    with st.expander("How to read the Influence Score"):
        st.markdown(
            "**Influence Score (0–100)** combines five normalized signals: behavioral "
            "anomaly, clustering-based coordination, repeated timing, near-duplicate "
            "content, and network influence. The tier labels are score bands, not "
            "probabilities or findings of intent."
        )
        guide = st.columns(3)
        guide[0].markdown("**0–30 · Organic**  \nLower combined signal")
        guide[1].markdown("**31–60 · Suspicious**  \nElevated combined signal")
        guide[2].markdown("**61–100 · Coordinated**  \nHighest combined signal")
        st.caption(
            "Accounts with too few valid signal values are marked `insufficient_data`. "
            "Always review the underlying evidence and data coverage before drawing conclusions."
        )

    if scored.empty:
        st.info(
            "No account scores are available yet. Collect Reddit data, then run the "
            "analysis pipeline to populate this overview."
        )
        st.metric("Collected posts", f"{stats.get('posts', 0):,}")
        st.metric("Collected accounts", f"{stats.get('accounts', 0):,}")
        return

    counts = tier_counts(scored)
    direct_evidence = scored[scored["evidence_status"].isin(["supported", "strong_support"])] if "evidence_status" in scored else scored.iloc[0:0]

    cols = st.columns(5)
    with cols[0]: render_kpi("Accounts scored", f"{len(scored):,}", f"of {stats.get('accounts',0):,} collected")
    with cols[1]: render_kpi("Organic", f"{counts.get('organic',0):,}", f"{100*counts.get('organic',0)/max(len(scored),1):.1f}% \u00b7 score 0\u201330")
    with cols[2]: render_kpi("Suspicious", f"{counts.get('suspicious',0):,}", f"{100*counts.get('suspicious',0)/max(len(scored),1):.1f}% \u00b7 score 31\u201360")
    with cols[3]: render_kpi("Coordinated", f"{counts.get('coordinated',0):,}", f"{100*counts.get('coordinated',0)/max(len(scored),1):.1f}% \u00b7 score 61\u2013100")
    with cols[4]: render_kpi("Direct evidence", f"{len(direct_evidence):,}", "supported or strong")

    c1, c2 = st.columns([1.4, 1])
    with c1:
        hist = px.histogram(
            scored, x="influence_score", color="tier", nbins=30,
            color_discrete_map=TIER_COLORS,
            category_orders={"tier": ["organic", "suspicious", "coordinated", "insufficient_data"]},
            opacity=.85,
            labels={"influence_score": "Influence Score", "tier": "Score band", "count": "Accounts"},
        )
        hist.add_vline(x=30, line_dash="dot", line_color="#5FBE8D")
        hist.add_vline(x=60, line_dash="dot", line_color="#E3A548")
        st.plotly_chart(style_plot(hist, 500, "Influence score distribution"), width="stretch", config={"displaylogo": False})
        st.caption("Each bar counts accounts. Vertical guides mark the 30/31 and 60/61 score-band boundaries.")
    with c2:
        tdf = counts.rename_axis("tier").reset_index(name="accounts")
        pie = px.pie(
            tdf,
            names="tier",
            values="accounts",
            hole=.62,
            color="tier",
            color_discrete_map=TIER_COLORS,
            labels={"tier": "Score band", "accounts": "Accounts"},
        )
        pie.update_traces(textinfo="label+percent", textfont_size=11)
        st.plotly_chart(style_plot(pie, 500, "Tier breakdown"), width="stretch", config={"displayModeBar": False})
        st.caption("Shares use scored accounts only; `insufficient_data` is shown separately.")

    st.markdown("<div class='section-label'>How the five signals combine</div>", unsafe_allow_html=True)
    c3, c4 = st.columns([1, 1.3])
    with c3:
        w = pd.DataFrame({
            "Signal": ["Anomaly", "Coordination", "Temporal", "Duplication", "Network"],
            "Weight": [COMPOSITE_WEIGHTS[k] for k in ["anomaly", "coordination", "temporal", "duplication", "network"]],
        })
        wf = px.bar(
            w,
            x="Weight",
            y="Signal",
            orientation="h",
            color="Signal",
            color_discrete_map=SIGNAL_COLORS,
            text="Weight",
            labels={"Weight": "Contribution to score", "Signal": "Detection signal"},
        )
        wf.update_traces(texttemplate="%{text:.0%}", textposition="outside")
        st.plotly_chart(style_plot(wf, 420, "Current weighting", False), width="stretch", config={"displayModeBar": False})
        st.caption("Each bar is a signal's configured contribution to the composite score.")
    with c4:
        callout(
            "note", "How to interpret the weights",
            "Weights describe each signal's contribution to the composite score. They "
            "do not represent confidence, probability, or proof."
        )
        cov = scored[["anomaly_score", "coord_score", "temporal_score", "dup_score", "network_score"]].notna().sum(axis=1)
        insufficient = int((cov < MIN_VALID_SIGNALS_FOR_TIER).sum())
        callout(
            "good", f"Signal coverage · {insufficient:,} accounts lack enough data",
            f"At least {MIN_VALID_SIGNALS_FOR_TIER} valid signals are required for a tier. "
            f"Missing signals are not treated as zero; limited coverage also reduces "
            f"confidence (one valid signal: {SIGNAL_COVERAGE_FACTORS.get(1,0):.0%} multiplier)."
        )

    st.markdown("<div class='section-label'>Highest scores to review</div>", unsafe_allow_html=True)
    st.caption("A review queue, not a list of confirmed coordinated accounts.")
    top = scored[scored["tier"].isin(["suspicious", "coordinated"])].sort_values("influence_score", ascending=False).head(10)
    if top.empty:
        st.info("No suspicious or coordinated accounts at the current data volume.")
    else:
        queue = top[
            ["account_id", "influence_score", "tier", "assessment", "evidence_status", "confidence_level"]
        ].copy()
        queue["assessment"] = queue["assessment"].map(
            lambda value: ASSESSMENT_LABELS.get(value, str(value).replace("_", " ").title())
        )
        queue["tier"] = queue["tier"].str.title()
        queue["evidence_status"] = queue["evidence_status"].str.replace("_", " ").str.title()
        queue["confidence_level"] = queue["confidence_level"].str.title()
        queue = queue.rename(
            columns={
                "account_id": "Pseudonymous account ID",
                "influence_score": "Influence score",
                "tier": "Score band",
                "assessment": "Assessment",
                "evidence_status": "Evidence status",
                "confidence_level": "Confidence",
            }
        )
        st.dataframe(
            queue,
            width="stretch",
            hide_index=True,
            column_config={
                "Influence score": st.column_config.ProgressColumn(
                    "Influence score", min_value=0, max_value=100, format="%.1f"
                )
            },
        )

def render_isolation_forest(df):
    algo_header(
        "Behavioral anomaly \u00b7 Isolation Forest",
        "Finds accounts whose activity patterns differ from the wider dataset. A high "
        "anomaly score means unusual behavior, not malicious behavior; this is one input "
        "to the overall Influence Score.",
    )
    scored = df[df["anomaly_score"].notna()].copy()
    if scored.empty:
        st.info("No accounts have an anomaly_score yet.")
        return

    c1, c2, c3 = st.columns(3)
    with c1: render_kpi("Scored", f"{len(scored):,}", f"of {len(df):,} total")
    with c2: render_kpi("Mean anomaly score", f"{scored['anomaly_score'].mean():.3f}", "0 = typical, 1 = most anomalous")
    with c3: render_kpi("Top 5% threshold", f"{scored['anomaly_score'].quantile(.95):.3f}", "score at the 95th percentile")

    a, b = st.columns([1.3, 1])
    with a:
        fig = px.histogram(
            scored,
            x="anomaly_score",
            nbins=40,
            color="tier",
            color_discrete_map=TIER_COLORS,
            labels={"anomaly_score": "Anomaly score", "tier": "Score band", "count": "Accounts"},
        )
        st.plotly_chart(style_plot(fig, 480, "Anomaly score distribution"), width="stretch", config={"displaylogo": False})
    with b:
        feat_cols = [c for c in ["posts_per_day", "hour_entropy", "burstiness_score", "duplicate_ratio", "night_activity_ratio"] if c in scored.columns]
        if feat_cols:
            top20 = scored.nlargest(20, "anomaly_score")
            percentiles = scored[feat_cols].rank(method="average", pct=True).mul(100)
            feature_percentiles = percentiles.loc[top20.index].assign(account_id=top20["account_id"])
            melted = feature_percentiles.melt(
                id_vars="account_id", var_name="feature", value_name="percentile"
            )
            feature_labels = {
                "posts_per_day": "Posts per day",
                "hour_entropy": "Posting-time entropy",
                "burstiness_score": "Activity burstiness",
                "duplicate_ratio": "Duplicate-content ratio",
                "night_activity_ratio": "Night activity ratio",
            }
            melted["feature"] = melted["feature"].map(feature_labels)
            fig2 = px.strip(
                melted,
                x="feature",
                y="percentile",
                color="feature",
                range_y=[0, 100],
                labels={
                    "feature": "Behavioral feature",
                    "percentile": "Percentile among scored accounts",
                },
            )
            st.plotly_chart(
                style_plot(fig2, 480, "Feature percentiles for highest-anomaly accounts", False),
                width="stretch",
                config={"displaylogo": False},
            )
            st.caption(
                "Feature percentiles make different units comparable. A higher percentile "
                "means a higher feature value, not necessarily a more suspicious one."
            )

    st.markdown("<div class='section-label'>Top 15 most anomalous accounts</div>", unsafe_allow_html=True)
    top15 = scored.nlargest(15, "anomaly_score")[
        ["account_id", "anomaly_score", "tier", "posts_per_day", "hour_entropy", "burstiness_score", "duplicate_ratio"]
    ].rename(
        columns={
            "account_id": "Pseudonymous account ID",
            "anomaly_score": "Anomaly score",
            "tier": "Score band",
            "posts_per_day": "Posts per day",
            "hour_entropy": "Posting-time entropy",
            "burstiness_score": "Activity burstiness",
            "duplicate_ratio": "Duplicate-content ratio",
        }
    )
    top15["Score band"] = top15["Score band"].str.title()
    st.dataframe(
        top15,
        width="stretch",
        hide_index=True,
        height=420,
        column_config={
            "Anomaly score": st.column_config.ProgressColumn(
                "Anomaly score", min_value=0, max_value=1, format="%.3f"
            ),
            "Posting-time entropy": st.column_config.NumberColumn(
                "Posting-time entropy", help="Higher values indicate activity spread across more hours."
            ),
            "Activity burstiness": st.column_config.NumberColumn(
                "Activity burstiness", help="Higher values indicate more uneven posting intervals."
            ),
            "Duplicate-content ratio": st.column_config.NumberColumn(
                "Duplicate-content ratio", help="Share of content identified as similar to other posts."
            ),
        },
    )

def render_hdbscan(df):
    algo_header(
        "Behavioral groups \u00b7 HDBSCAN",
        "Groups accounts with similar activity patterns. The Coordination Score reflects "
        "cluster membership and persistence; it is separate from the other signals.",
    )
    clusters = load_hdbscan_clusters()
    eligible = df[df["coord_score"].notna()]
    ineligible = df[df["coord_score"].isna()]

    c1, c2, c3, c4 = st.columns(4)
    with c1: render_kpi("Eligible for clustering", f"{len(eligible):,}", f"of {len(df):,} accounts")
    with c2: render_kpi("Real clusters found", f"{clusters['cluster_id'].nunique() if not clusters.empty else 0}", "excluding noise")
    with c3: render_kpi("Noise (unclustered)", f"{int((eligible['coord_score']==0).sum()):,}", "eligible but not in a cluster")
    with c4: render_kpi("Not eligible", f"{len(ineligible):,}", "insufficient activity to cluster")

    callout(
        "note", "Eligibility and noise are different",
        f"{len(ineligible):,} accounts do not have enough activity for clustering and are "
        "left unscored for this signal (`coord_score` is missing). Eligible accounts not "
        "assigned to a cluster are counted as noise; neither status alone indicates coordination."
    )

    if not clusters.empty:
        a, b = st.columns([1.2, 1])
        with a:
            fig = px.scatter(
                clusters, x="accounts", y="avg_coord_score", size="accounts",
                color="avg_influence", color_continuous_scale=["#7AA2F7", "#E3A548", "#E56A65"],
                hover_name="cluster_id",
                labels={
                    "accounts": "Accounts in cluster",
                    "avg_coord_score": "Mean Coordination Score",
                    "avg_influence": "Mean Influence Score",
                },
            )
            st.plotly_chart(style_plot(fig, 460, "Cluster size vs. coordination strength"), width="stretch", config={"displaylogo": False})
            st.caption(
                "Each point is a cluster; horizontal position and marker size show member "
                "count, vertical position shows mean Coordination Score, and color shows "
                "mean Influence Score."
            )
        with b:
            top_c = clusters.sort_values("avg_coord_score", ascending=False).head(9)
            bar = px.bar(
                top_c.sort_values("avg_coord_score"),
                x="avg_coord_score",
                y="cluster_id",
                orientation="h",
                color="accounts",
                color_continuous_scale=["#7AA2F7", "#E56A65"],
                labels={
                    "avg_coord_score": "Mean Coordination Score",
                    "cluster_id": "Cluster ID",
                    "accounts": "Accounts in cluster",
                },
            )
            st.plotly_chart(style_plot(bar, 460, "Clusters ranked by coordination strength", False), width="stretch", config={"displayModeBar": False})
        cluster_table = clusters.rename(
            columns={
                "cluster_id": "Cluster ID",
                "accounts": "Accounts in cluster",
                "avg_influence": "Mean Influence Score",
                "avg_coord_score": "Mean Coordination Score",
            }
        )
        st.dataframe(cluster_table, width="stretch", hide_index=True, height=280)
    else:
        st.info("No real clusters at the current data volume \u2014 only noise-labelled accounts so far.")

def render_cosine_similarity(df, stats):
    algo_header(
        "Repeated content \u00b7 TF-IDF cosine similarity",
        f"Compares relevant posts in the same subreddit. A match must reach "
        f"{COSINE_THRESHOLD:.2f} similarity and recur independently to count as an event; "
        "similar wording alone is not proof of coordination.",
    )
    events = load_duplicate_events()
    dup_scored = df[df["dup_score"].notna()]

    c1, c2, c3 = st.columns(3)
    with c1: render_kpi("Accounts scored", f"{len(dup_scored):,}", "duplication signal computed")
    with c2: render_kpi("Near-duplicate events found", f"{len(events):,}", f"at \u2265 {COSINE_THRESHOLD:.2f} similarity, repeated")
    with c3:
        render_kpi(
            "Topic-relevant records",
            f"{stats.get('relevant_records', 0):,}",
            "posts + comments before text cleaning",
        )

    if events.empty:
        callout(
            "limit", "No qualifying duplicate events",
            f"No repeated cross-account content currently meets the {COSINE_THRESHOLD:.2f} "
            "similarity threshold. This means no qualifying events were recorded; it does "
            "not rule out coordination by other means."
        )
    else:
        a, b = st.columns([1.3, 1])
        with a:
            ev = events.copy()
            ev["similarity"] = pd.to_numeric(ev["similarity"], errors="coerce")
            fig = px.histogram(
                ev,
                x="similarity",
                nbins=20,
                labels={"similarity": "Text similarity", "count": "Matched events"},
            )
            fig.add_vline(
                x=COSINE_THRESHOLD,
                line_dash="dot",
                line_color="#E3A548",
                annotation_text="minimum similarity",
                annotation_position="top right",
            )
            st.plotly_chart(style_plot(fig, 440, "Similarity distribution of matched pairs"), width="stretch", config={"displaylogo": False})
            st.caption("The dotted guide marks the configured threshold; bars count matched events.")
        with b:
            top_ev = ev.sort_values("similarity", ascending=False).head(15).copy()
            top_ev["pair"] = top_ev["source_account_id"].astype(str).str[:8] + " \u2194 " + top_ev["target_account_id"].astype(str).str[:8]
            bar = px.bar(
                top_ev.sort_values("similarity"),
                x="similarity",
                y="pair",
                orientation="h",
                range_x=[0, 1],
                labels={"similarity": "Text similarity", "pair": "Account pair"},
            )
            st.plotly_chart(style_plot(bar, 440, "Strongest matches", False), width="stretch", config={"displayModeBar": False})
        event_table = events.rename(
            columns={
                "source_account_id": "Source account ID",
                "target_account_id": "Matched account ID",
                "similarity": "Text similarity",
                "event_time": "Event time",
            }
        )
        st.dataframe(event_table, width="stretch", hide_index=True, height=280)

def render_networkx(df):
    algo_header(
        "Interaction network \u00b7 NetworkX PageRank",
        "Models comment-to-post and reply-to-comment links as a directed graph. PageRank "
        "estimates structural influence across all interactions and, separately, within "
        "topic-relevant interactions. Influence is not the same as coordination.",
    )
    edges = load_edges()
    scored = df[df["network_score"].notna()]

    c1, c2, c3 = st.columns(3)
    with c1: render_kpi("Stored relationships", f"{len(edges):,}", "grouped by account pair and interaction type")
    with c2: render_kpi("Accounts scored", f"{len(scored):,}", "PageRank computed")
    with c3:
        has_topic = df["network_score_topic_scoped"].notna().sum() if "network_score_topic_scoped" in df else 0
        render_kpi("Topic-scoped variant", f"{has_topic:,}", "normalized within the topic graph")
    st.caption(
        "Network scores are min-max normalized separately for each graph. Compare accounts "
        "within a variant; the values are relative ranks, not probabilities or raw PageRank."
    )

    a, b = st.columns([1.3, 1])
    with a:
        top20 = scored.nlargest(20, "network_score")[["account_id", "network_score", "network_score_topic_scoped"]].copy()
        top20["account_id"] = top20["account_id"].astype(str).str[:12]
        melted = top20.melt(id_vars="account_id", var_name="variant", value_name="score")
        melted["variant"] = melted["variant"].map({"network_score": "Whole-activity", "network_score_topic_scoped": "Topic-scoped"})
        fig = px.bar(
            melted,
            x="score",
            y="account_id",
            color="variant",
            orientation="h",
            barmode="group",
            labels={
                "score": "Normalized network score",
                "account_id": "Pseudonymous account ID (first 12 characters)",
                "variant": "Network scope",
            },
        )
        st.plotly_chart(style_plot(fig, 560, "Top 20 by network influence \u2014 both variants"), width="stretch", config={"displaylogo": False})
    with b:
        if edges.empty:
            st.info("No edge data available.")
        else:
            et = edges.groupby("edge_type")["weight"].sum().reset_index().sort_values("weight", ascending=False)
            fig2 = px.bar(
                et,
                x="weight",
                y="edge_type",
                orientation="h",
                color="edge_type",
                labels={"weight": "Interactions", "edge_type": "Reply type"},
            )
            st.plotly_chart(style_plot(fig2, 560, "Interaction type volume", False), width="stretch", config={"displayModeBar": False})

    callout(
        "note", "Why two variants",
        "Whole-activity PageRank uses all modeled interactions; topic-scoped PageRank "
        "uses on-topic interactions only. Each variant is normalized against its own "
        "graph, so compare accounts within a variant rather than treating the values as "
        "absolute influence."
    )

def render_evidence(df):
    st.markdown(
        "<div class='algo-header' style='border-left-color:#D4B073'>"
        "<span class='tag' style='color:#D4A84F'>Pairwise coordination evidence</span>"
        "<div class='desc'>Evidence is combined for each account pair across repeated "
        "timing, interaction, and content signals when available. A higher pair score "
        "means more observed evidence for review, not a definitive finding.</div></div>",
        unsafe_allow_html=True,
    )
    pairs = load_pair_scores()
    temporal = load_temporal_pairs()

    c1, c2, c3, c4 = st.columns(4)
    with c1: render_kpi("Account pairs", f"{len(pairs):,}", "with at least one evidence type")
    with c2: render_kpi("Temporal-sync pairs", f"{len(temporal):,}", "repeated independent bursts")
    if not pairs.empty:
        strong = (pairs["final_score"] >= 0.5).sum()
        with c3: render_kpi("Strong pairs", f"{strong:,}", "final score \u2265 0.50")
        with c4:         render_kpi("Mean pair score", f"{pairs['final_score'].mean():.3f}", "combined evidence strength")

    if pairs.empty:
        st.info(
            "No account-pair evidence is available yet. Run the analysis pipeline to "
            "calculate pairwise timing, interaction, and content evidence."
        )
        return

    a, b = st.columns([1.3, 1])
    with a:
        p = pairs.copy()
        for c in ["content_score", "temporal_score", "network_score", "final_score"]:
            p[c] = pd.to_numeric(p[c], errors="coerce")
        fig = px.scatter(
            p, x="temporal_score", y="network_score", size="final_score", color="final_score",
            color_continuous_scale=["#7AA2F7", "#E3A548", "#E56A65"], range_x=[0, 1], range_y=[0, 1],
            hover_name="source_account_id",
            hover_data={
                "target_account_id": True,
                "content_score": ":.2f",
                "final_score": ":.2f",
            },
            labels={
                "temporal_score": "Timing evidence",
                "network_score": "Network evidence",
                "final_score": "Combined pair score",
            },
        )
        st.plotly_chart(style_plot(fig, 500, "Pair evidence convergence \u2014 temporal \u00d7 network"), width="stretch", config={"displaylogo": False})
        st.caption(
            "Each point is an account pair; x/y show timing and network evidence, "
            "color and size show the combined pair score."
        )
    with b:
        et = pairs["coordination_type"].fillna("unknown").value_counts().rename_axis("type").reset_index(name="pairs")
        fig2 = px.bar(
            et,
            x="pairs",
            y="type",
            orientation="h",
            color="type",
            labels={"pairs": "Account pairs", "type": "Evidence types"},
        )
        st.plotly_chart(style_plot(fig2, 500, "Evidence-type composition", False), width="stretch", config={"displayModeBar": False})

    callout(
        "note", "Why combined evidence matters",
        "Agreement between independent signal types is more informative than one strong "
        "signal alone. Compare each component with the final pair score."
    )
    pair_table = pairs.head(100).rename(
        columns={
            "source_account_id": "Source account ID",
            "target_account_id": "Matched account ID",
            "content_score": "Content evidence",
            "temporal_score": "Timing evidence",
            "network_score": "Network evidence",
            "final_score": "Combined pair score",
            "coordination_type": "Evidence types",
        }
    )
    st.dataframe(
        pair_table,
        width="stretch",
        hide_index=True,
        height=380,
        column_config={
            column: st.column_config.ProgressColumn(
                column, min_value=0, max_value=1, format="%.2f"
            )
            for column in [
                "Content evidence",
                "Timing evidence",
                "Network evidence",
                "Combined pair score",
            ]
        },
    )

def render_investigate(df):
    st.subheader("Account investigation")
    st.caption(
        "Explore reply connections among higher-scoring accounts, then inspect the "
        "available signals and pairwise evidence for an individual pseudonymous account."
    )
    st.markdown("<div class='section-label'>Reply network</div>", unsafe_allow_html=True)
    edges = load_edges()
    scored = df[df["influence_score"].notna()]
    if scored.empty or edges.empty:
        st.info("Network data not available yet.")
    else:
        top_n = st.slider("Accounts to display", 15, 200, 50, 5)
        st.caption(
            "Nodes are accounts (larger = higher Influence Score; color = score band). "
            "Lines connect accounts with an observed interaction; link direction is omitted. "
            "The force-directed layout is for exploration, so distance has no analytical meaning."
        )
        top = scored.sort_values("influence_score", ascending=False).head(top_n)
        ids = set(top["account_id"])
        e = edges[edges["source_account_id"].isin(ids) & edges["target_account_id"].isin(ids)].copy()
        if e.empty:
            st.info("No interactions connect the selected accounts. Try increasing the count.")
        else:
            G = nx.DiGraph()
            for _, r in top.iterrows():
                G.add_node(r["account_id"], score=_safe_num(r["influence_score"]), tier=str(r["tier"]))
            for _, r in e.iterrows():
                G.add_edge(r["source_account_id"], r["target_account_id"], weight=_safe_num(r["weight"]))
            k = max(.8, 2.6 / max(len(G.nodes) ** .35, 1))
            pos = nx.spring_layout(G, seed=42, k=k, iterations=200, scale=4, weight="weight")
            ex, ey = [], []
            for u, v in G.edges():
                ex += [pos[u][0], pos[v][0], None]
                ey += [pos[u][1], pos[v][1], None]
            edge_trace = go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=1, color="#536170"), hoverinfo="none", opacity=.5)
            nxs = [pos[n][0] for n in G.nodes()]
            nys = [pos[n][1] for n in G.nodes()]
            sizes = [max(14, min(44, 14 + G.nodes[n]["score"] * .45)) for n in G.nodes()]
            colors = [TIER_COLORS.get(G.nodes[n]["tier"], "#98A2B0") for n in G.nodes()]
            labels = [f"{n}<br>Influence: {G.nodes[n]['score']:.1f}<br>Tier: {G.nodes[n]['tier']}<br>Degree: {G.degree[n]}" for n in G.nodes()]
            node_trace = go.Scatter(
                x=nxs, y=nys, mode="markers", hovertext=labels, hoverinfo="text",
                marker=dict(size=sizes, color=colors, line=dict(width=2, color="#0A0F14"), opacity=.95),
            )
            fig = go.Figure([edge_trace, node_trace])
            fig.update_layout(
                height=680, paper_bgcolor=PLOT_PAPER, plot_bgcolor=PLOT_BG, showlegend=False,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
                yaxis=dict(showgrid=False, showticklabels=False, zeroline=False, scaleanchor="x", scaleratio=1),
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": True, "scrollZoom": True, "displaylogo": False})
            c1, c2, c3 = st.columns(3)
            c1.metric("Nodes", len(G.nodes))
            c2.metric("Edges", len(G.edges))
            c3.metric(
                "Undirected density",
                f"{nx.density(G.to_undirected()):.3f}",
                help="Share of possible account pairs connected, ignoring link direction.",
            )

    st.markdown("<div class='section-label'>Inspect one account</div>", unsafe_allow_html=True)
    candidates = df[df["tier"].isin(["suspicious", "coordinated"])].sort_values("influence_score", ascending=False)
    options = candidates["account_id"].tolist() if not candidates.empty else df["account_id"].tolist()[:100]
    if not options:
        st.info("No accounts available to inspect.")
        return
    st.caption("Account IDs are pseudonymous hashes; raw Reddit usernames are not shown.")
    selected = st.selectbox("Pseudonymous account ID", options)
    row = df[df["account_id"] == selected].iloc[0]

    cols = st.columns(6)
    with cols[0]: render_kpi("Influence Score", _display_score(row.get("influence_score"), 1), str(row.get("tier", "")).title())
    with cols[1]: render_kpi("Anomaly", _display_score(row.get("anomaly_score")), f"weight {COMPOSITE_WEIGHTS['anomaly']:.0%}")
    with cols[2]: render_kpi("Coordination", _display_score(row.get("coord_score")), f"weight {COMPOSITE_WEIGHTS['coordination']:.0%}")
    with cols[3]: render_kpi("Temporal", _display_score(row.get("temporal_score")), f"weight {COMPOSITE_WEIGHTS['temporal']:.0%}")
    with cols[4]: render_kpi("Duplication", _display_score(row.get("dup_score")), f"weight {COMPOSITE_WEIGHTS['duplication']:.0%}")
    with cols[5]: render_kpi("Network", _display_score(row.get("network_score")), f"weight {COMPOSITE_WEIGHTS['network']:.0%}")

    names = ["Anomaly", "Coordination", "Temporal", "Duplication", "Network"]
    values = [
        None if pd.isna(row.get(column)) else float(row.get(column))
        for column in ["anomaly_score", "coord_score", "temporal_score", "dup_score", "network_score"]
    ]
    st.caption("Signal values use a 0–1 scale. A missing value means not computed, not zero.")
    a, b = st.columns([1, 1.3])
    with a:
        radar = go.Figure()
        radar.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=names + [names[0]],
                fill="toself",
                connectgaps=False,
                line=dict(color=ACCENT, width=2),
                fillcolor="rgba(122,162,247,.22)",
            )
        )
        radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1], gridcolor=GRID)), showlegend=False)
        st.plotly_chart(style_plot(radar, 460, "Signal fingerprint", False), width="stretch", config={"displayModeBar": False})
    with b:
        pairs = load_account_pairs(selected)
        events = load_account_events(selected)
        if pairs.empty and events.empty:
            st.info("No pairwise evidence or coordination events recorded for this account.")
        else:
            if not pairs.empty:
                p = pairs.copy()
                p["partner"] = p.apply(lambda r: r["target_account_id"] if r["source_account_id"] == selected else r["source_account_id"], axis=1)
                pair_table = p[
                    ["partner", "final_score", "coordination_type", "content_score", "temporal_score", "network_score"]
                ].sort_values("final_score", ascending=False).rename(
                    columns={
                        "partner": "Other account ID",
                        "final_score": "Combined pair score",
                        "coordination_type": "Evidence types",
                        "content_score": "Content evidence",
                        "temporal_score": "Timing evidence",
                        "network_score": "Network evidence",
                    }
                )
                st.dataframe(
                    pair_table,
                    width="stretch",
                    hide_index=True,
                    height=280,
                    column_config={
                        column: st.column_config.ProgressColumn(
                            column, min_value=0, max_value=1, format="%.2f"
                        )
                        for column in [
                            "Combined pair score",
                            "Content evidence",
                            "Timing evidence",
                            "Network evidence",
                        ]
                    },
                )
            if not events.empty:
                st.caption(f"{len(events)} direct coordination event(s) recorded for this account.")

def render_benchmark():
    algo_header(
        "External benchmark \u00b7 Cresci-2017",
        "Isolation Forest results on labeled Twitter accounts. This benchmark is separate "
        "from Reddit and does not validate scores on the unlabeled Reddit dataset.",
    )
    metrics = load_json_output("isolation_forest_metrics.json")
    if not metrics:
        st.info(
            "Benchmark output is not available. Run "
            "`coordinated_influence_detector.benchmarks.cresci.isolation_forest_evaluation` "
            "to create the report."
        )
        return

    auc = metrics.get("auc_roc")
    flipped = metrics.get("direction_flipped")
    c1, c2, c3, c4 = st.columns(4)
    with c1: render_kpi("AUC-ROC", f"{auc:.4f}" if auc is not None else "\u2014", "\u2265 0.80 project target" if auc is not None else "")
    with c2: render_kpi("Accuracy", f"{metrics.get('accuracy', 0):.3f}", "at the 90th-percentile threshold")
    with c3: render_kpi("Precision", f"{metrics.get('precision', 0):.3f}", "of flagged accounts labeled as bots")
    with c4: render_kpi("Recall", f"{metrics.get('recall', 0):.3f}", "of labeled bots flagged")

    with st.expander("What these benchmark metrics mean"):
        st.markdown(
            "- **AUC-ROC:** how well the score ranks the labeled classes across thresholds "
            "(0.5 is random ranking; 1.0 is perfect ranking).\n"
            "- **Accuracy:** share of correct labels at the selected threshold.\n"
            "- **Precision:** share of flagged accounts labeled as bots.\n"
            "- **Recall:** share of labeled bots that are flagged."
        )
        st.caption(
            "These results describe Cresci-2017 only; they do not establish accuracy on Reddit."
        )

    if auc is not None and auc < 0.80:
        callout(
            "limit", f"Below the 0.80 target \u2014 current: {auc:.4f}",
            "High precision at low recall (see above) means the model is conservative: what "
            "it flags is very likely correct, but it misses a meaningful share of true bots "
            "at this threshold. AUC and threshold-based recall measure different things \u2014 "
            "worth stating both, not AUC alone, in the final report."
        )
    elif auc is not None:
        callout("good", "Meets the \u2265 0.80 target", f"AUC-ROC of {auc:.4f} clears the proposal's Chapter 5 target.")

    if flipped is not None:
        callout(
            "limit", f"Validation caveat \u00b7 direction {'reversed' if flipped else 'unchanged'}",
            f"Both score directions were compared with held-out test labels; the better AUC "
            f"(original: {metrics.get('auc_roc_as_is', 0):.4f}, reversed: "
            f"{metrics.get('auc_roc_flipped', 0):.4f}) was retained. Because test labels "
            "informed that choice, these results are exploratory, not an independent unbiased "
            "test estimate. Choose direction and threshold on validation data, then evaluate "
            "once on a separate test set."
        )

    roc = load_csv_output("isolation_forest_roc_curve.csv")
    if not roc.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["false_positive_rate"], y=roc["true_positive_rate"], mode="lines", line=dict(color=ACCENT, width=2), name="Model"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#536170", dash="dot"), name="Random"))
        fig.update_layout(
            xaxis_title="False positive rate",
            yaxis_title="True positive rate (recall)",
        )
        st.plotly_chart(style_plot(fig, 520, "ROC curve"), width="stretch", config={"displaylogo": False})

    fc = metrics.get("feature_count")
    if fc:
        st.caption(
            f"{fc} features "
            f"({metrics.get('base_feature_count', '\u2014')} base + {metrics.get('temporal_feature_count', '\u2014')} temporal) "
            f"\u00b7 contamination = {metrics.get('contamination', 0):.4f} (measured from training data) "
            f"\u00b7 {metrics.get('train_accounts', 0):,} train / {metrics.get('test_accounts', 0):,} test accounts"
        )

def render_data_coverage(stats):
    st.subheader("Dataset coverage")
    st.caption(
        "Collection counts show the size and scope of the current dataset. Targets are "
        "project planning benchmarks, not measures of model accuracy."
    )
    posts, accounts = stats.get("posts", 0), stats.get("accounts", 0)
    post_target = REDDIT_COLLECTION["target_posts"]
    account_target = REDDIT_COLLECTION["target_accounts"]
    post_minimum = REDDIT_COLLECTION["min_posts"]
    account_minimum = REDDIT_COLLECTION["min_accounts"]
    post_coverage = 100 * posts / post_target
    account_coverage = 100 * accounts / account_target
    def target_status(count, minimum, target, coverage):
        if count >= target:
            return f"target reached · {count - target:,} above target"
        if count >= minimum:
            return f"minimum met · {coverage:.0f}% of target"
        return f"below {minimum:,} minimum · {coverage:.0f}% of target"

    post_status = target_status(posts, post_minimum, post_target, post_coverage)
    account_status = target_status(accounts, account_minimum, account_target, account_coverage)
    count_cols = st.columns(4)
    with count_cols[0]: render_kpi("Reddit posts", f"{posts:,}", "all collected posts")
    with count_cols[1]: render_kpi("Reddit comments", f"{stats.get('comments', 0):,}", "all collected comments")
    with count_cols[2]: render_kpi("Pseudonymous accounts", f"{accounts:,}", "unique accounts in database")
    with count_cols[3]: render_kpi("Subreddits", f"{stats.get('subreddits', 0):,}", "with collected posts")

    target_cols = st.columns(2)
    with target_cols[0]:
        render_kpi("Post collection target", f"{posts:,} / {post_target:,}", post_status)
        st.progress(min(post_coverage / 100, 1.0))
    with target_cols[1]:
        render_kpi("Account collection target", f"{accounts:,} / {account_target:,}", account_status)
        st.progress(min(account_coverage / 100, 1.0))

    minimum_met = posts >= post_minimum and accounts >= account_minimum
    targets_met = posts >= post_target and accounts >= account_target
    if targets_met:
        summary = "Both project collection targets are reached."
    elif minimum_met:
        summary = "Minimum acceptance counts are reached; one or both project targets remain."
    else:
        summary = "One or both minimum acceptance counts remain unmet."
    callout(
        "good" if targets_met else "note" if minimum_met else "limit",
        "Collection progress",
        f"{summary} Project targets are {post_target:,} posts and {account_target:,} "
        f"accounts; minimum acceptance is {post_minimum:,} posts and {account_minimum:,} "
        "accounts. Collection volume is not a measure of detector accuracy."
    )

    a, b = st.columns(2)
    with a:
        topics = stats.get("topics", pd.DataFrame())
        if not topics.empty:
            fig = px.bar(
                topics,
                x="n",
                y="topic",
                orientation="h",
                color="n",
                color_continuous_scale=["#7AA2F7", "#E56A65"],
                labels={"n": "Relevant posts", "topic": "Topic"},
            )
            st.plotly_chart(style_plot(fig, 420, "Relevant posts by topic", False), width="stretch", config={"displayModeBar": False})
    with b:
        subs = stats.get("subreddit_breakdown", pd.DataFrame())
        if not subs.empty:
            fig2 = px.bar(
                subs,
                x="n",
                y="subreddit",
                orientation="h",
                color="n",
                color_continuous_scale=["#7AA2F7", "#E3A548"],
                labels={"n": "Posts", "subreddit": "Subreddit"},
            )
            st.plotly_chart(style_plot(fig2, 420, "Posts by subreddit", False), width="stretch", config={"displayModeBar": False})

def main():
    df = load_scores()
    stats = load_collection_stats()

    page_descriptions = {
        "Overview": "Summary of account scores, evidence coverage, and records that may merit review.",
        "Detection signals": "Explore what each detector measures and what its output can—and cannot—tell you.",
        "Pair coordination evidence": "Review timing, content, and interaction evidence combined at the account-pair level.",
        "Investigate accounts": "Trace observed reply connections and inspect evidence for a pseudonymous account.",
        "Benchmark & dataset": "Review Cresci-2017 model validation separately from the Reddit dataset coverage.",
    }
    with st.sidebar:
        st.markdown(
            "<div class='sidebar-kicker'>Research dashboard</div>"
            "<div class='sidebar-brand'>Coordinated Influence Detector</div>",
            unsafe_allow_html=True,
        )
        st.caption("Coordinated influence detection")
        page = st.radio(
            "Dashboard sections",
            list(page_descriptions),
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Reading the results**")
        st.markdown(
            "<div class='sidebar-note'>Scores prioritize review. They are not "
            "probabilities, proof of intent, or a substitute for human assessment.</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Signal guide"):
            st.markdown(
                "- **Anomaly:** unusual activity patterns\n"
                "- **Coordination:** similar behavior groups\n"
                "- **Temporal:** repeated timing patterns\n"
                "- **Duplication:** repeated similar content\n"
                "- **Network:** influence in reply relationships"
            )
        if st.button("Refresh data", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.caption("Data is cached for up to 30 seconds.")

    st.markdown(
    """
        <div class='hero'>
          <div class='hero-kicker'>Reddit \u00b7 Nepal \u00b7 Research prototype</div>
          <h1 class='hero-title'>Coordinated Influence Detector</h1>
          <div class='hero-sub'>Explore behavioral anomaly, behavioral clustering, timing,
          repeated-content, and interaction-network signals used to prioritize accounts for
          review. Interpret scores alongside evidence coverage and dataset limitations.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.header(page)
    st.caption(page_descriptions[page])

    if page == "Overview":
        render_overview(df, stats)
    elif page == "Detection signals":
        tabs = st.tabs(["Behavioral anomaly", "Behavioral groups", "Repeated content", "Reply network"])
        with tabs[0]:
            render_isolation_forest(df)
        with tabs[1]:
            render_hdbscan(df)
        with tabs[2]:
            render_cosine_similarity(df, stats)
        with tabs[3]:
            render_networkx(df)
    elif page == "Pair coordination evidence":
        render_evidence(df)
    elif page == "Investigate accounts":
        render_investigate(df)
    else:
        tabs = st.tabs(["Cresci-2017 benchmark", "Reddit dataset"])
        with tabs[0]:
            st.caption(
                "Cresci-2017 is a labeled Twitter benchmark used to evaluate the "
                "Isolation Forest detector; it is separate from the collected Reddit data."
            )
            render_benchmark()
        with tabs[1]:
            render_data_coverage(stats)

if __name__ == "__main__":
    main()
