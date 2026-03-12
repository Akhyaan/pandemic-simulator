"""
app.py — Streamlit Dashboard: "Debugging a Pandemic"
The full interactive UI for the disease spread simulator.

Sections:
  1. Sidebar — all simulation inputs
  2. Main Panel — real-time charts and KPI metrics
  3. Intervention Comparison — counterfactual analysis
  4. Network Inspector — graph stats

Run with: streamlit run app.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiprocessing
import time
from copy import deepcopy
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import PolicyType, SimulationConfig, TransmissionMode
from engine.model import PandemicModel
from engine.math_utils import (
    calculate_cfr,
    calculate_ifr,
    calculate_rt,
    calculate_yll,
    compute_intervention_impact,
)

# ------------------------------------------------------------------ #
#  Page Configuration                                                  #
# ------------------------------------------------------------------ #

st.set_page_config(
    page_title="Debugging a Pandemic",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ #
#  Custom CSS                                                          #
# ------------------------------------------------------------------ #

st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #e63946, #457b9d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-bottom: 0.3rem;
    }
    .subtitle {
        color: #6c757d;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        border-left: 4px solid;
        margin-bottom: 0.5rem;
    }
    .rt-above { border-left-color: #e63946; }
    .rt-below { border-left-color: #2a9d8f; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

COLOR_MAP = {
    "Susceptible": "#457b9d",
    "Exposed": "#f4a261",
    "Active Cases": "#e63946",
    "Recovered": "#2a9d8f",
    "Deaths": "#6c757d",
}


def run_simulation(config: SimulationConfig) -> tuple:
    """Run a full simulation and return (timeseries, transmission_log, death_ages, network_stats)."""
    model = PandemicModel(config)
    ts = model.run()
    return ts, model.get_transmission_log(), model.get_death_ages(), model.get_network_stats()


def run_baseline_and_intervention(base_config: SimulationConfig) -> tuple:
    """
    Run two simulations in parallel:
      1. Baseline (no policies)
      2. With user-selected policies

    Uses identical seeds for fair counterfactual comparison.
    """
    # Baseline: no policies
    baseline_config = deepcopy(base_config)
    baseline_config.active_policies = []

    # Intervention: user policies
    intervention_config = deepcopy(base_config)

    # Run both (sequential for Streamlit compatibility; multiprocessing optional)
    baseline_model = PandemicModel(baseline_config)
    baseline_ts = baseline_model.run()

    intervention_model = PandemicModel(intervention_config)
    intervention_ts = intervention_model.run()

    return baseline_ts, intervention_ts


# ------------------------------------------------------------------ #
#  Sidebar — Input Controls                                            #
# ------------------------------------------------------------------ #

def render_sidebar() -> SimulationConfig:
    """Render all input controls and return a SimulationConfig."""

    st.sidebar.markdown("## 🦠 Simulation Inputs")

    with st.sidebar.expander("📊 Core Epidemiology", expanded=True):
        r0 = st.slider(
            "Transmissibility (R₀)",
            min_value=0.5, max_value=12.0, value=2.5, step=0.1,
            help="Average people one infected person spreads to. R0 > 1 = epidemic growth.",
        )
        infectious_dose = st.slider(
            "Infectious Dose Threshold",
            min_value=0.01, max_value=1.0, value=0.3, step=0.01,
            help="Higher = harder to infect. Lower = very low-dose transmission (airborne).",
        )
        initial_infected = st.number_input(
            "Initial Infected Nodes", min_value=1, max_value=50, value=5,
        )
        population_size = st.select_slider(
            "Population Size",
            options=[200, 500, 1000, 2000, 5000],
            value=1000,
        )

    with st.sidebar.expander("🧬 Disease Timeline"):
        incubation_mean = st.slider("Incubation Period (days, mean)", 1.0, 21.0, 5.1, 0.1)
        incubation_std = st.slider("Incubation Std Dev", 0.5, 5.0, 1.5, 0.1)
        infectious_mean = st.slider("Infectious Period (days, mean)", 1.0, 21.0, 6.0, 0.1)
        infectious_std = st.slider("Infectious Period Std Dev", 0.5, 5.0, 2.0, 0.1)
        immunity_duration = st.slider("Immunity Duration (days)", 30, 730, 180, 10)

    with st.sidebar.expander("🧪 Viral Mutation"):
        mutation_rate = st.slider(
            "Mutation Rate (per step)", 0.0, 0.05, 0.001, 0.001, format="%.3f"
        )
        mutation_severity = st.slider(
            "Mutation Severity (% drift)", 0.01, 0.20, 0.05, 0.01
        )

    with st.sidebar.expander("👥 Contact & Behavior"):
        contact_rate = st.slider("Contact Rate (avg/day)", 1.0, 30.0, 8.0, 0.5)
        compliance = st.slider(
            "Compliance with Interventions",
            0.0, 1.0, 0.7, 0.05,
            help="0 = no compliance, 1 = full compliance with distancing/masks.",
        )
        superspreader_frac = st.slider(
            "Superspreader Fraction (%)", 0.0, 20.0, 5.0, 0.5
        ) / 100.0
        population_density = st.number_input(
            "Population Density (people/km²)", 50, 10000, 500
        )
        mobility = st.checkbox("Mobility & Travel Enabled", value=True)

    with st.sidebar.expander("💉 Immunity"):
        prior_immunity = st.slider(
            "Prior Immunity (fraction vaccinated/recovered)",
            0.0, 0.99, 0.0, 0.01,
        )

    with st.sidebar.expander("🏥 Healthcare System"):
        hospital_cap = st.slider(
            "Hospital Capacity (% of population)",
            0.5, 10.0, 2.0, 0.5
        ) / 100.0
        base_cfr = st.slider(
            "Base Case Fatality Rate (%)",
            0.01, 5.0, 1.0, 0.01
        ) / 100.0

    with st.sidebar.expander("📡 Transmission Mode"):
        modes_selected = st.multiselect(
            "Mode(s) of Transmission",
            options=[m.value for m in TransmissionMode],
            default=[TransmissionMode.AIRBORNE.value],
        )
        transmission_modes = [TransmissionMode(m) for m in modes_selected] or [TransmissionMode.AIRBORNE]

    with st.sidebar.expander("🏛️ Interventions (Policies)"):
        policy_start = st.slider("Policy Start Day", 1, 100, 30)
        policies_selected = st.multiselect(
            "Active Policies",
            options=[p.value for p in PolicyType if p != PolicyType.NONE],
            default=[],
            help="Policies are applied simultaneously on Policy Start Day.",
        )
        active_policies = [PolicyType(p) for p in policies_selected]

    with st.sidebar.expander("⚙️ Simulation Control"):
        sim_steps = st.slider("Simulation Duration (days)", 30, 730, 200)
        random_seed = st.number_input("Random Seed", value=42)

    return SimulationConfig(
        r0=r0,
        infectious_dose=infectious_dose,
        initial_infected=int(initial_infected),
        population_size=population_size,
        transmission_modes=transmission_modes,
        contact_rate=contact_rate,
        incubation_period_mean=incubation_mean,
        incubation_period_std=incubation_std,
        infectious_period_mean=infectious_mean,
        infectious_period_std=infectious_std,
        immunity_duration=immunity_duration,
        mutation_rate=mutation_rate,
        mutation_severity=mutation_severity,
        compliance=compliance,
        mobility_enabled=mobility,
        population_density=float(population_density),
        superspreader_fraction=superspreader_frac,
        prior_immunity=prior_immunity,
        hospital_capacity=hospital_cap,
        base_cfr=base_cfr,
        simulation_steps=sim_steps,
        active_policies=active_policies,
        policy_start_day=policy_start,
        random_seed=int(random_seed),
    )


# ------------------------------------------------------------------ #
#  Chart Builders                                                       #
# ------------------------------------------------------------------ #

def chart_seird(ts: pd.DataFrame, policy_start: Optional[int] = None) -> go.Figure:
    """Interactive SEIRD time-series area chart."""
    fig = go.Figure()

    traces = [
        ("susceptible", "Susceptible", COLOR_MAP["Susceptible"]),
        ("exposed", "Exposed", COLOR_MAP["Exposed"]),
        ("active_cases", "Active Cases", COLOR_MAP["Active Cases"]),
        ("recovered", "Recovered", COLOR_MAP["Recovered"]),
        ("cumulative_deaths", "Deaths", COLOR_MAP["Deaths"]),
    ]

    for col, name, color in traces:
        if col in ts.columns:
            fig.add_trace(go.Scatter(
                x=ts["step"], y=ts[col], name=name,
                mode="lines", line=dict(color=color, width=2),
                fill="tonexty" if name == "Active Cases" else None,
                fillcolor=f"rgba(230,57,70,0.1)" if name == "Active Cases" else None,
            ))

    if policy_start is not None:
        fig.add_vline(
            x=policy_start, line_dash="dash", line_color="#f4a261",
            annotation_text="Policy Start", annotation_position="top right",
        )

    fig.update_layout(
        title="SEIRD Population Dynamics",
        xaxis_title="Day",
        yaxis_title="Number of Individuals",
        hovermode="x unified",
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def chart_daily_infections(ts: pd.DataFrame) -> go.Figure:
    """Bar chart of new daily infections with 7-day rolling average."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ts["step"], y=ts["new_daily_infections"],
        name="Daily New Infections", marker_color="#e63946", opacity=0.5,
    ))
    rolling = ts["new_daily_infections"].rolling(7, center=True).mean()
    fig.add_trace(go.Scatter(
        x=ts["step"], y=rolling, name="7-Day Average",
        line=dict(color="#f4a261", width=2.5),
    ))
    fig.update_layout(
        title="New Daily Infections",
        xaxis_title="Day", yaxis_title="New Cases",
        template="plotly_dark",
        hovermode="x unified",
    )
    return fig


def chart_rt(rt_df: pd.DataFrame) -> go.Figure:
    """Rt over time with confidence band and R=1 threshold line."""
    if rt_df.empty:
        return go.Figure().update_layout(title="Rt (insufficient data)")

    fig = go.Figure()
    # CI band
    fig.add_trace(go.Scatter(
        x=pd.concat([rt_df["step"], rt_df["step"][::-1]]),
        y=pd.concat([rt_df["rt_upper"], rt_df["rt_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(230, 57, 70, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% CI",
    ))
    # Rt line
    fig.add_trace(go.Scatter(
        x=rt_df["step"], y=rt_df["rt"],
        name="Rt", line=dict(color="#e63946", width=2.5),
    ))
    # R=1 threshold
    fig.add_hline(y=1.0, line_dash="dash", line_color="#2a9d8f",
                  annotation_text="R=1 threshold")

    fig.update_layout(
        title="Effective Reproduction Number (Rt)",
        xaxis_title="Day", yaxis_title="Rt",
        template="plotly_dark",
        yaxis=dict(range=[0, max(3.0, rt_df["rt_upper"].max() + 0.5)]),
    )
    return fig


def chart_deaths(ts: pd.DataFrame) -> go.Figure:
    """Daily deaths with cumulative deaths on secondary axis."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ts["step"], y=ts["new_deaths"],
        name="Daily Deaths", marker_color="#6c757d", opacity=0.7,
    ))
    fig.add_trace(go.Scatter(
        x=ts["step"], y=ts["cumulative_deaths"],
        name="Cumulative Deaths", line=dict(color="#e63946", width=2),
        yaxis="y2",
    ))
    fig.update_layout(
        title="Mortality Over Time",
        xaxis_title="Day",
        yaxis=dict(title="Daily Deaths"),
        yaxis2=dict(title="Cumulative Deaths", overlaying="y", side="right"),
        template="plotly_dark",
        hovermode="x unified",
    )
    return fig


def chart_intervention_comparison(baseline: pd.DataFrame, intervention: pd.DataFrame) -> go.Figure:
    """Side-by-side active cases comparison: baseline vs intervention."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=baseline["step"], y=baseline["active_cases"],
        name="Baseline (No Policy)", line=dict(color="#e63946", width=2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=intervention["step"], y=intervention["active_cases"],
        name="With Interventions", line=dict(color="#2a9d8f", width=2),
        fill="tonexty", fillcolor="rgba(42,157,143,0.1)",
    ))
    fig.update_layout(
        title="Intervention Impact: Active Cases (Baseline vs Policy)",
        xaxis_title="Day", yaxis_title="Active Cases",
        template="plotly_dark",
        hovermode="x unified",
    )
    return fig


def chart_hospital_load(ts: pd.DataFrame, config: SimulationConfig) -> go.Figure:
    """Hospital load factor with capacity threshold."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts["step"], y=ts["hospital_load_factor"],
        name="Hospital Load", line=dict(color="#f4a261", width=2),
        fill="tozeroy", fillcolor="rgba(244,162,97,0.15)",
    ))
    fig.add_hline(y=1.0, line_dash="dash", line_color="#e63946",
                  annotation_text="Capacity Limit")
    fig.update_layout(
        title="Hospital System Load (fraction of capacity)",
        xaxis_title="Day", yaxis_title="Load Factor",
        template="plotly_dark",
    )
    return fig


# ------------------------------------------------------------------ #
#  Main Dashboard                                                       #
# ------------------------------------------------------------------ #

def main():
    # Header
    st.markdown('<div class="main-title">🦠 Debugging a Pandemic</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Agent-Based Disease Spread Simulator | '
        'Scale-Free Networks · FSM Disease Progression · Counterfactual Policy Analysis</div>',
        unsafe_allow_html=True,
    )

    # Sidebar inputs
    config = render_sidebar()

    # Run button
    col_run, col_compare = st.columns([1, 2])
    run_clicked = col_run.button("▶ Run Simulation", type="primary", use_container_width=True)
    compare_clicked = col_compare.button(
        "⚖️ Compare Baseline vs Interventions",
        use_container_width=True,
        disabled=not bool(config.active_policies),
        help="Select at least one policy in the sidebar to enable comparison.",
    )

    # ---------------------------------------------------------------- #
    #  Run Main Simulation                                               #
    # ---------------------------------------------------------------- #

    if run_clicked or "ts" not in st.session_state:
        with st.spinner("🔬 Simulating pandemic spread..."):
            t0 = time.time()
            ts, tx_log, death_ages, net_stats = run_simulation(config)
            elapsed = time.time() - t0
            st.session_state["ts"] = ts
            st.session_state["tx_log"] = tx_log
            st.session_state["death_ages"] = death_ages
            st.session_state["net_stats"] = net_stats
            st.session_state["config"] = config
            st.session_state["elapsed"] = elapsed

    ts = st.session_state["ts"]
    tx_log = st.session_state["tx_log"]
    death_ages = st.session_state["death_ages"]
    net_stats = st.session_state["net_stats"]
    cfg = st.session_state.get("config", config)
    elapsed = st.session_state.get("elapsed", 0)

    # ---------------------------------------------------------------- #
    #  KPI Metrics Row                                                   #
    # ---------------------------------------------------------------- #

    total_infections = int(ts["cumulative_infections"].iloc[-1])
    total_deaths = int(ts["cumulative_deaths"].iloc[-1])
    peak_cases = int(ts["active_cases"].max())
    peak_day = int(ts.loc[ts["active_cases"].idxmax(), "step"])
    attack_rate = total_infections / cfg.population_size
    cfr = calculate_cfr(total_deaths, total_infections)
    ifr = calculate_ifr(total_deaths, total_infections)
    yll = calculate_yll(death_ages)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Infected", f"{total_infections:,}", f"{attack_rate:.1%} attack rate")
    k2.metric("Total Deaths", f"{total_deaths:,}", f"CFR: {cfr:.2%}")
    k3.metric("Peak Active Cases", f"{peak_cases:,}", f"Day {peak_day}")
    k4.metric("IFR", f"{ifr:.3%}")
    k5.metric("Years of Life Lost", f"{int(yll):,}")
    k6.metric("Simulation Time", f"{elapsed:.1f}s", f"{len(ts)} steps")

    st.divider()

    # ---------------------------------------------------------------- #
    #  Main Charts                                                       #
    # ---------------------------------------------------------------- #

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 SEIRD Curves",
        "🔢 Daily Infections",
        "📡 Rt Tracker",
        "💀 Mortality",
        "🏥 Hospital Load",
    ])

    policy_start = cfg.policy_start_day if cfg.active_policies else None

    with tab1:
        st.plotly_chart(chart_seird(ts, policy_start), use_container_width=True)

    with tab2:
        st.plotly_chart(chart_daily_infections(ts), use_container_width=True)

    with tab3:
        with st.spinner("Calculating Rt..."):
            rt_df = calculate_rt(tx_log, window=7, min_cases=5)
        st.plotly_chart(chart_rt(rt_df), use_container_width=True)
        if not rt_df.empty:
            latest_rt = rt_df.iloc[-1]
            rt_col, rt_status = st.columns([1, 2])
            rt_col.metric(
                "Current Rt",
                f"{latest_rt['rt']:.2f}",
                f"[{latest_rt['rt_lower']:.2f}, {latest_rt['rt_upper']:.2f}] 95% CI",
            )
            if latest_rt["rt"] > 1.0:
                rt_status.error("⚠️ Rt > 1: Epidemic is GROWING")
            else:
                rt_status.success("✅ Rt < 1: Epidemic is DECLINING")

    with tab4:
        st.plotly_chart(chart_deaths(ts), use_container_width=True)

    with tab5:
        st.plotly_chart(chart_hospital_load(ts, cfg), use_container_width=True)
        overload_days = int((ts["hospital_load_factor"] > 1.0).sum())
        if overload_days > 0:
            st.warning(f"⚠️ Hospital system overloaded for **{overload_days} days**. "
                       f"Mortality rates are elevated during these periods.")

    st.divider()

    # ---------------------------------------------------------------- #
    #  Counterfactual Comparison                                         #
    # ---------------------------------------------------------------- #

    if compare_clicked and config.active_policies:
        st.markdown("### ⚖️ Intervention Effectiveness Analysis")
        st.caption(
            "Both simulations use the same random seed — only the policy differs. "
            "This isolates the causal impact of the intervention."
        )

        with st.spinner("Running counterfactual simulation (baseline + intervention)..."):
            baseline_ts, intervention_ts = run_baseline_and_intervention(config)

        impact = compute_intervention_impact(baseline_ts, intervention_ts)

        im1, im2, im3, im4 = st.columns(4)
        im1.metric("Cases Averted", f"{impact['cases_averted']:,}")
        im2.metric("Deaths Averted", f"{impact['deaths_averted']:,}")
        im3.metric("Peak Delay", f"{impact['peak_delay_days']} days",
                   help="How much later the peak occurs due to interventions.")
        im4.metric("Peak Hospital Demand Reduction",
                   f"{impact['peak_hospital_reduction']:.1%}")

        st.plotly_chart(
            chart_intervention_comparison(baseline_ts, intervention_ts),
            use_container_width=True,
        )

        # Policy cost-effectiveness (simplified)
        deaths_averted = max(1, impact["deaths_averted"])
        vsl = 10_000_000  # Value of Statistical Life (WHO standard)
        benefit = deaths_averted * vsl
        st.info(
            f"💡 **Cost-Effectiveness Estimate:** "
            f"At a standard VSL of ${vsl/1e6:.0f}M, preventing {deaths_averted:,} deaths "
            f"represents a societal benefit of **${benefit/1e9:.2f}B**."
        )

    st.divider()

    # ---------------------------------------------------------------- #
    #  Network Inspector                                                 #
    # ---------------------------------------------------------------- #

    with st.expander("🕸️ Network Inspector (Graph Statistics)"):
        col_a, col_b = st.columns(2)
        col_a.json(net_stats)
        col_b.markdown(f"""
**Graph Topology:**
- Model: Barabási–Albert Scale-Free Network
- Superspreader nodes: {net_stats.get('superspreader_count', '?')}
  *(high-degree hubs that can infect hundreds)*
- Mean degree: {net_stats.get('mean_degree', 0):.1f} contacts
- Max degree: {net_stats.get('max_degree', 0)} contacts
- Pruned edges: {net_stats.get('pruned_edges', 0)}
  *(deactivated by policies — can be restored)*
        """)

    # ---------------------------------------------------------------- #
    #  Raw Data Export                                                   #
    # ---------------------------------------------------------------- #

    with st.expander("📥 Export Raw Data"):
        st.download_button(
            "Download Time-Series CSV",
            ts.to_csv(index=False),
            file_name="pandemic_timeseries.csv",
            mime="text/csv",
        )
        if not tx_log.empty:
            st.download_button(
                "Download Transmission Log CSV",
                tx_log.to_csv(index=False),
                file_name="transmission_log.csv",
                mime="text/csv",
            )

    st.caption(
        "Debugging a Pandemic · Agent-Based SEIRD Model on Scale-Free Networks · "
        "Built with Mesa, NetworkX, NumPy, SciPy, Pandas, Plotly, Streamlit"
    )


if __name__ == "__main__":
    main()
