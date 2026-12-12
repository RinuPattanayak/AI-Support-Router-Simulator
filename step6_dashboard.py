import pandas as pd
import streamlit as st

from step3_simulate import simulate_logs
from step4_guardrails import apply_guardrails
from step5_summary_export import build_executive_summary, compute_exact_guarded_cost

st.set_page_config(page_title="AI Support Router Simulator", layout="wide")
st.title("AI Support Token-Burn & Routing Cost Simulator")
st.caption("Interactive what-if simulator for model routing, prompt caching, and SLA guardrails.")

raw_df = pd.read_csv("ai_support_logs.csv")

# Sidebar controls for live simulation
st.sidebar.header("Routing & Guardrail Levers")
route_low = st.sidebar.checkbox("Route Low-Complexity Tasks to Small Model", value=True)
cache_hit = st.sidebar.slider("Prompt Cache Hit Rate", min_value=0.0, max_value=0.90, value=0.60, step=0.05)
max_retries = st.sidebar.slider("Max Allowed Retries", min_value=0, max_value=5, value=2, step=1)
token_cap = st.sidebar.slider("Small Model Max User Tokens", min_value=80, max_value=250, value=160, step=10)
task_filter = st.sidebar.multiselect(
    "Filter Task Types",
    options=sorted(raw_df["task_type"].unique()),
    default=sorted(raw_df["task_type"].unique()),
)

# Run baseline and interactive scenario live
baseline_df = simulate_logs(raw_df, route_low_to_small=False, cache_hit_rate=0.0, max_retries=5)
sim_df = simulate_logs(raw_df, route_low_to_small=route_low, cache_hit_rate=cache_hit, max_retries=max_retries)

# Apply dynamic token cap override
import step4_guardrails as g4
g4.MAX_SMALL_USER_TOKENS = token_cap
guarded_df, audit_df = apply_guardrails(sim_df)
guarded_df["exact_guarded_total_cost"] = compute_exact_guarded_cost(
    guarded_df, max_retries=max_retries, cache_hit_rate=cache_hit
)

exec_df = build_executive_summary(raw_df, baseline_df, sim_df, guarded_df)

# Top KPI Cards
base_row = exec_df.iloc[0]
guard_row = exec_df.iloc[2]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Guarded Total Cost", f"${guard_row['total_cost_$']:,.2f}", f"-${guard_row['savings_vs_baseline_$']:,.2f} vs Baseline")
c2.metric("Cost Savings (%)", f"{guard_row['savings_vs_baseline_%']:.1f}%")
c3.metric("Avg Guarded Quality", f"{guard_row['avg_quality']:.3f}", f"{guard_row['avg_quality'] - base_row['avg_quality']:+.3f} vs Baseline")
c4.metric("Rows Blocked by Token Cap", f"{int(guarded_df['blocked_by_token_cap'].sum()):,}")

st.subheader("Stage Comparison: Baseline vs. Unattended Routing vs. Guarded Routing")
st.dataframe(exec_df, use_container_width=True)

filtered_df = guarded_df[guarded_df["task_type"].isin(task_filter)]
task_chart_df = (
    filtered_df.groupby("task_type", as_index=False)
    .agg(
        exact_cost=("exact_guarded_total_cost", "sum"),
        avg_quality=("sim_quality", "mean"),
        small_share_pct=("routed_model", lambda s: (s == "small").mean() * 100),
    )
)

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Total Guarded Cost ($) by Task")
    st.bar_chart(task_chart_df.set_index("task_type")["exact_cost"])

with col_right:
    st.subheader("Average Quality Score by Task")
    st.bar_chart(task_chart_df.set_index("task_type")["avg_quality"])

st.subheader("SLA Audit Table")
st.dataframe(audit_df[audit_df["task_type"].isin(task_filter)], use_container_width=True)