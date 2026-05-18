"""
ScanPort-OPS Benchmark — Interactive Dashboard
===============================================
A Streamlit digital twin dashboard for visualising port cargo operations,
zone occupancy estimation accuracy, anomaly detection results, and live
cargo movement simulation.

University of Luxembourg · ScanPort-OPS Benchmark v1.0
"""

from __future__ import annotations

import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="ScanPort OPS · Digital Twin",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------streamlit run app.py---------------------------------
# Data loading (cached for performance)
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")
EVAL_DIR = Path("evaluation")


@st.cache_data(show_spinner="Loading event data …")
def load_events() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "raw" / "scanport_noisy_events.csv", low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner="Loading occupancy estimates …")
def load_estimated_occupancy() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "processed" / "estimated_occupancy.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner="Loading merged occupancy …")
def load_merged() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "processed" / "merged_occupancy.csv")
    return df


@st.cache_data(show_spinner="Loading evaluation metrics …")
def load_global_metrics() -> pd.Series:
    return pd.read_csv(EVAL_DIR / "global_metrics_v3.csv").iloc[0]


@st.cache_data(show_spinner="Loading zone metrics …")
def load_zone_metrics() -> pd.DataFrame:
    return pd.read_csv(EVAL_DIR / "zone_metrics_v3.csv")


@st.cache_data(show_spinner="Loading anomaly labels …")
def load_anomaly_labels() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "anomaly_labels.csv")


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

PALETTE = {
    "primary": "#00BFFF",
    "accent": "#FF6B35",
    "success": "#00C49A",
    "warning": "#FFB347",
    "muted": "#8492A6",
    "bg_card": "#1A1D2E",
}


def _cluster_color(cluster: int) -> str:
    colors = ["#00BFFF", "#00C49A", "#FF6B35", "#FFB347"]
    return colors[cluster % len(colors)]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image(
        "https://img.icons8.com/color/96/000000/cargo-ship.png",
        width=72,
    )
    st.title("ScanPort OPS")
    st.caption("Digital Twin Dashboard · v1.0")
    st.divider()

    page = st.radio(
        "Navigate",
        [
            "📊 Overview",
            "🗺️ Port Map",
            "🎬 Live Simulation",
            "🕹️ Manual Control",
            "📈 Activity Analytics",
            "🌐 Flow Network",
            "🔬 Model Evaluation",
            "⚠️ Anomaly Inspector",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("University of Luxembourg")
    st.caption("ScanPort-OPS Benchmark v1.0")

# ---------------------------------------------------------------------------
# Load data (shared across all pages)
# ---------------------------------------------------------------------------

events = load_events()
est_occ = load_estimated_occupancy()
merged = load_merged()
global_metrics = load_global_metrics()
zone_metrics = load_zone_metrics()
anomaly_labels = load_anomaly_labels()

zones = sorted(events["to_zone"].dropna().unique())
gt_col = next(
    c for c in merged.columns if "occupancy" in c.lower() and "estimated" not in c.lower()
)


# ---------------------------------------------------------------------------
# Shared KPI banner
# ---------------------------------------------------------------------------

def render_kpi_banner() -> None:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Cargo Units", f"{events['cargo_id'].nunique():,}")
    k2.metric("Total Events", f"{len(events):,}")
    k3.metric("Zones Monitored", len(zones))
    k4.metric("Movement Events", f"{events.dropna(subset=['from_zone', 'to_zone']).__len__():,}")
    k5.metric("Anomaly Types", anomaly_labels["anomaly_type"].nunique() if "anomaly_type" in anomaly_labels.columns else "—")


# ===========================================================================
# PAGE: Overview
# ===========================================================================

if page == "📊 Overview":
    st.title("🚢 ScanPort-OPS · Digital Twin Dashboard")
    st.caption("Smart Port Logistics Benchmark · University of Luxembourg")

    render_kpi_banner()

    st.divider()

    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.subheader("Pipeline Architecture")
        st.markdown(
            """
            The ScanPort-OPS pipeline transforms raw RFID / barcode scan events from
            a smart port deployment into a live digital twin capable of estimating
            zone occupancy, detecting cargo anomalies, and evaluating model performance.
            """
        )

        steps = [
            ("📡", "Cargo Scan Events", "Raw RFID / barcode scans with noise & missing reads"),
            ("⚙️", "Synthetic Dataset Generator", "Configurable event synthesis with noise injection"),
            ("🔄", "Digital Twin Reconstruction", "State machine replay of cargo lifecycle"),
            ("📦", "Zone Occupancy Estimation", "Per-zone cargo count estimation over time"),
            ("📊", "Interactive Dashboard", "Live monitoring, evaluation & anomaly inspection"),
        ]

        for icon, title, desc in steps:
            with st.container():
                st.markdown(
                    f"""
                    <div style="display:flex;align-items:flex-start;margin-bottom:12px;">
                      <div style="font-size:1.6rem;margin-right:14px;">{icon}</div>
                      <div>
                        <div style="font-weight:700;font-size:1rem;">{title}</div>
                        <div style="color:{PALETTE['muted']};font-size:0.85rem;">{desc}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_right:
        st.subheader("Benchmark Configuration")
        config_rows = {
            "Simulation Period": "30 days",
            "Cargo Units": "60,000",
            "Port Zones": "20",
            "Anomaly Rate": "5 %",
            "Missing Scan Rate": "10 %",
            "Mis-scan Rate": "3 %",
            "Snapshot Interval": "30 min",
            "Random Seed": "42",
        }
        for k, v in config_rows.items():
            c1, c2 = st.columns([2, 1])
            c1.write(k)
            c2.write(f"**{v}**")

    st.divider()
    st.subheader("Global Evaluation Snapshot")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"{global_metrics['MAE']:.1f}")
    m2.metric("RMSE", f"{global_metrics['RMSE']:.1f}")
    m3.metric("SMAPE", f"{global_metrics['SMAPE']:.2f} %")
    m4.metric("R²", f"{global_metrics['R2']:.4f}")


# ===========================================================================
# PAGE: Port Map
# ===========================================================================

elif page == "🗺️ Port Map":
    st.title("🗺️ Warehouse Zone Layout")
    st.caption("Heatmap of average estimated cargo occupancy per zone.")

    zone_avg = est_occ.groupby("zone")["estimated_occupancy"].mean()
    zone_max = zone_avg.max()

    cols_n = 4
    rows_n = int(np.ceil(len(zones) / cols_n))

    fig = go.Figure()

    colorscale = px.colors.sequential.YlOrRd

    for idx, zone in enumerate(zones):
        r = idx // cols_n
        c = idx % cols_n
        val = float(zone_avg.get(zone, 0))
        norm = val / zone_max if zone_max > 0 else 0

        color_idx = int(norm * (len(colorscale) - 1))
        color = colorscale[color_idx]

        fig.add_shape(
            type="rect",
            x0=c, y0=r, x1=c + 1, y1=r + 1,
            fillcolor=color,
            line=dict(color="#0E1117", width=2),
        )
        fig.add_annotation(
            x=c + 0.5, y=r + 0.65,
            text=f"<b>{zone}</b>",
            showarrow=False, font=dict(size=12, color="white"),
        )
        fig.add_annotation(
            x=c + 0.5, y=r + 0.3,
            text=f"{val:.0f} units",
            showarrow=False, font=dict(size=10, color="rgba(255,255,255,0.8)"),
        )

    # Labels for port infrastructure
    for label, x, y in [
        ("🚢 Dock", cols_n / 2, rows_n + 0.5),
        ("🏗️ Crane", -0.6, rows_n / 2),
        ("🚛 Dispatch", cols_n / 2, -0.6),
    ]:
        fig.add_annotation(
            x=x, y=y, text=f"<b>{label}</b>",
            showarrow=False,
            font=dict(size=14, color=PALETTE["primary"]),
        )

    fig.update_layout(
        xaxis=dict(visible=False, range=[-1, cols_n + 0.5]),
        yaxis=dict(visible=False, range=[-1, rows_n + 1]),
        height=520,
        margin=dict(l=60, r=20, t=20, b=60),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Zone-level statistics"):
        st.dataframe(
            zone_avg.reset_index().rename(columns={"estimated_occupancy": "Avg Occupancy"})
                .sort_values("Avg Occupancy", ascending=False),
            use_container_width=True,
        )


# ===========================================================================
# PAGE: Live Simulation
# ===========================================================================

elif page == "🎬 Live Simulation":
    st.title("🎬 Real-Time Cargo Movement Simulator")
    st.caption("Replays historical cargo movements step-by-step across the port grid.")

    moves = events.dropna(subset=["from_zone", "to_zone"]).head(80)

    zone_positions: dict[str, tuple[int, int]] = {}
    for i, zone in enumerate(zones):
        zone_positions[zone] = (i % 4, i // 4)

    speed = st.slider("Simulation speed", min_value=1, max_value=5, value=3, step=1)
    n_events = st.slider("Events to replay", min_value=5, max_value=80, value=30, step=5)
    start_btn = st.button("▶ Start Simulation", type="primary")

    if start_btn:
        chart_placeholder = st.empty()
        info_placeholder = st.empty()

        for _, row in moves.head(n_events).iterrows():
            fz = row["from_zone"]
            tz = row["to_zone"]

            if fz not in zone_positions or tz not in zone_positions:
                continue

            x1, y1 = zone_positions[fz]
            x2, y2 = zone_positions[tz]

            steps = max(5, 15 - speed * 2)
            for s in range(steps):
                t = s / steps
                cx = x1 + (x2 - x1) * t
                cy = y1 + (y2 - y1) * t

                fig = go.Figure()

                for zone, (zx, zy) in zone_positions.items():
                    is_src = zone == fz
                    is_dst = zone == tz
                    color = (
                        PALETTE["accent"] if is_src
                        else PALETTE["success"] if is_dst
                        else "#2A2D3E"
                    )
                    fig.add_trace(go.Scatter(
                        x=[zx + 0.5], y=[zy + 0.5],
                        mode="markers+text",
                        text=zone,
                        textposition="top center",
                        marker=dict(size=55, color=color, line=dict(width=1, color="white")),
                        showlegend=False,
                    ))

                # Cargo dot
                fig.add_trace(go.Scatter(
                    x=[cx + 0.5], y=[cy + 0.5],
                    mode="markers",
                    marker=dict(
                        size=22, color=PALETTE["primary"],
                        symbol="diamond",
                        line=dict(width=2, color="white"),
                    ),
                    showlegend=False,
                ))

                fig.update_layout(
                    title=dict(
                        text=f"Cargo <b>{row['cargo_id']}</b>  ·  "
                             f"{fz} → {tz}  ·  {row.get('cargo_type', '')}",
                        font=dict(size=15),
                    ),
                    xaxis=dict(visible=False, range=[0, 4]),
                    yaxis=dict(visible=False, range=[0, len(zones) // 4 + 1]),
                    height=600,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=10, r=10, t=50, b=10),
                )

                chart_placeholder.plotly_chart(fig, use_container_width=True,key=f"cargo_chart_{row.name}_{s}")
                time.sleep(0.04 / max(speed, 1))

        info_placeholder.success("✅ Simulation complete!")


# ===========================================================================
# PAGE: Manual Control
# ===========================================================================

elif page == "🕹️ Manual Control":
    st.title("🕹️ Manual Cargo Movement")
    st.caption("Simulate a manual cargo transfer between zones and inspect the event payload.")

    with st.form("manual_move_form"):
        cargo = st.selectbox("Select Cargo ID", options=events["cargo_id"].unique()[:500])
        from_zone = st.selectbox("From Zone", options=zones)
        to_zone = st.selectbox("To Zone", options=zones)
        cargo_type = st.selectbox(
            "Cargo Type", options=["BULK", "CONTAINER", "HAZMAT", "EXPRESS"]
        )
        submitted = st.form_submit_button("🚛 Execute Move", type="primary")

    if submitted:
        if from_zone == to_zone:
            st.warning("⚠️ Source and destination zones are the same — no movement recorded.")
        else:
            st.success(f"✅ Cargo **{cargo}** successfully moved: **{from_zone}** → **{to_zone}**")

            event_payload = {
                "cargo_id": cargo,
                "cargo_type": cargo_type,
                "activity": "MOVE",
                "from_zone": from_zone,
                "to_zone": to_zone,
                "timestamp": pd.Timestamp.now().isoformat(),
            }

            st.subheader("Generated Event Payload")
            st.json(event_payload)


# ===========================================================================
# PAGE: Activity Analytics
# ===========================================================================

elif page == "📈 Activity Analytics":
    st.title("📈 Cargo Operations Analytics")

    render_kpi_banner()
    st.divider()

    # Activity distribution
    st.subheader("Activity Type Distribution")
    activity_counts = events["activity"].value_counts().reset_index()
    activity_counts.columns = ["Activity", "Count"]

    fig_act = px.bar(
        activity_counts,
        x="Activity", y="Count",
        color="Count",
        color_continuous_scale="Blues",
        text="Count",
    )
    fig_act.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig_act.update_layout(
        coloraxis_showscale=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=380,
    )
    st.plotly_chart(fig_act, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Cargo Type Mix")
        type_counts = events["cargo_type"].value_counts()
        fig_pie = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=340,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.subheader("Event Volume Over Time")
        events_daily = (
            events.set_index("timestamp")
            .resample("D")["event_id"]
            .count()
            .reset_index()
            .rename(columns={"event_id": "events", "timestamp": "date"})
        )
        fig_vol = px.area(
            events_daily, x="date", y="events",
            color_discrete_sequence=[PALETTE["primary"]],
        )
        fig_vol.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    st.subheader("Zone Activity Heatmap")
    zone_activity = (
        events.groupby(["to_zone", "activity"])
        .size()
        .reset_index(name="count")
    )
    pivot = zone_activity.pivot(index="to_zone", columns="activity", values="count").fillna(0)
    fig_heat = px.imshow(
        pivot,
        color_continuous_scale="Blues",
        aspect="auto",
        labels=dict(color="Event Count"),
    )
    fig_heat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        height=420,
    )
    st.plotly_chart(fig_heat, use_container_width=True)


# ===========================================================================
# PAGE: Flow Network
# ===========================================================================

elif page == "🌐 Flow Network":
    st.title("🌐 Cargo Movement Network")
    st.caption("Directed graph of inter-zone cargo flows — edge weight = number of movements.")

    sample_n = st.slider("Movements to include", 50, 1000, 200, step=50)

    movements = events.dropna(subset=["from_zone", "to_zone"]).head(sample_n)

    G = nx.DiGraph()
    for _, row in movements.iterrows():
        fz, tz = row["from_zone"], row["to_zone"]
        if G.has_edge(fz, tz):
            G[fz][tz]["weight"] += 1
        else:
            G.add_edge(fz, tz, weight=1)

    pos = nx.spring_layout(G, k=1.2, seed=42)

    edge_traces = []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        weight = data.get("weight", 1)
        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None], y=[y0, y1, None],
                mode="lines",
                line=dict(width=min(weight * 0.8, 6), color=PALETTE["muted"]),
                hoverinfo="none",
                showlegend=False,
            )
        )

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    degrees = [G.degree(n) for n in G.nodes()]

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=list(G.nodes()),
        textposition="top center",
        hovertext=[f"{n} · degree {d}" for n, d in zip(G.nodes(), degrees)],
        hoverinfo="text",
        marker=dict(
            size=[10 + d * 2 for d in degrees],
            color=degrees,
            colorscale="YlOrRd",
            showscale=True,
            colorbar=dict(title="Degree"),
            line=dict(width=1, color="white"),
        ),
        showlegend=False,
    )

    fig_net = go.Figure(data=edge_traces + [node_trace])
    fig_net.update_layout(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=600,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
    )

    st.plotly_chart(fig_net, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Nodes (Zones)", G.number_of_nodes())
    c2.metric("Edges (Flows)", G.number_of_edges())


# ===========================================================================
# PAGE: Model Evaluation
# ===========================================================================

elif page == "🔬 Model Evaluation":
    st.title("🔬 Model Evaluation")
    st.caption("Zone occupancy estimation accuracy vs. ground truth.")

    # Global metrics
    st.subheader("Global Performance Metrics")
    gm = global_metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAE", f"{gm['MAE']:.1f}")
    m2.metric("RMSE", f"{gm['RMSE']:.1f}")
    m3.metric("NRMSE", f"{gm['NRMSE']:.4f}")
    m4.metric("R²", f"{gm['R2']:.4f}")
    m5.metric("SMAPE", f"{gm['SMAPE']:.2f} %")

    st.divider()

    # Scatter: estimated vs ground truth
    st.subheader("Ground Truth vs. Estimated Occupancy")
    sample_merged = merged.sample(min(5000, len(merged)), random_state=42)
    fig_scatter = px.scatter(
        sample_merged,
        x=gt_col,
        y="estimated_occupancy",
        opacity=0.4,
        color_discrete_sequence=[PALETTE["primary"]],
        labels={gt_col: "Ground Truth Occupancy", "estimated_occupancy": "Estimated Occupancy"},
        trendline="ols",
        trendline_color_override=PALETTE["accent"],
    )
    max_val = max(sample_merged[gt_col].max(), sample_merged["estimated_occupancy"].max())
    fig_scatter.add_shape(
        type="line", x0=0, y0=0, x1=max_val, y1=max_val,
        line=dict(color=PALETTE["success"], width=2, dash="dash"),
    )
    fig_scatter.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=450,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Zone metrics table with cluster colouring
    st.subheader("Per-Zone Metrics")
    zm = zone_metrics.copy()

    # Highlight worst zone
    worst_zone = zm.loc[zm["MAE"].idxmax(), "zone"]
    st.info(
        f"ℹ️ Zone **{worst_zone}** has the highest MAE — it may experience unusual cargo patterns."
    )

    fig_bar = px.bar(
        zm.sort_values("R2"),
        x="zone", y="R2",
        color="cluster",
        color_continuous_scale="Viridis",
        labels={"R2": "R² Score", "zone": "Zone"},
        text_auto=".3f",
    )
    fig_bar.add_hline(y=0.9, line_dash="dot", line_color=PALETTE["success"],
                      annotation_text="R² = 0.90 target")
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        showlegend=False,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("Full zone metrics table"):
        st.dataframe(
            zm.style.background_gradient(subset=["R2"], cmap="RdYlGn")
                   .background_gradient(subset=["MAE"], cmap="RdYlGn_r"),
            use_container_width=True,
        )


# ===========================================================================
# PAGE: Anomaly Inspector
# ===========================================================================

elif page == "⚠️ Anomaly Inspector":
    st.title("⚠️ Anomaly Inspector")
    st.caption("Explore injected anomalies and their distribution across the benchmark dataset.")

    if anomaly_labels.empty:
        st.warning("No anomaly labels file found.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Anomaly Type Distribution")
            if "anomaly_type" in anomaly_labels.columns:
                atype_counts = anomaly_labels["anomaly_type"].value_counts()
            else:
                atype_counts = events["anomaly_type"].dropna().value_counts()

            fig_anom = px.bar(
                x=atype_counts.index,
                y=atype_counts.values,
                color=atype_counts.index,
                color_discrete_sequence=px.colors.qualitative.Set1,
                labels={"x": "Anomaly Type", "y": "Count"},
            )
            fig_anom.update_layout(
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=320,
            )
            st.plotly_chart(fig_anom, use_container_width=True)

        with col2:
            st.subheader("Anomaly Definitions")
            defs = {
                "STUCK": "Cargo dwell time exceeds normal threshold (2× multiplier).",
                "PINGPONG": "Cargo oscillates between the same two zones repeatedly.",
                "AFTERHOURS": "Cargo movement occurs in restricted hours (01:00–04:00).",
                "PHANTOM": "Cargo never receives a DISPATCH event — disappears silently.",
            }
            for atype, desc in defs.items():
                st.markdown(f"**{atype}** — {desc}")

        st.divider()
        st.subheader("Anomalous Events in Raw Data")
        anomalous_events = events[events["anomaly_flag"] == 1][
            ["event_id", "cargo_id", "cargo_type", "activity",
             "from_zone", "to_zone", "timestamp", "anomaly_type"]
        ]
        st.write(f"**{len(anomalous_events):,}** anomalous events found in noisy dataset.")
        st.dataframe(anomalous_events.head(200), use_container_width=True)
