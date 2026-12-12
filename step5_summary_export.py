import numpy as np
import pandas as pd

from step3_simulate import PRICING, HUMAN_HANDOFF_COST, simulate_logs
from step4_guardrails import apply_guardrails


def compute_exact_guarded_cost(guarded_df: pd.DataFrame, max_retries: int = 2, cache_hit_rate: float = 0.60) -> pd.Series:
    """Recompute token + handoff cost using each row's final routed_model after guardrails."""
    use_small = guarded_df["routed_model"] == "small"

    p_in = np.where(use_small, PRICING["small"]["in"], PRICING["large"]["in"])
    p_out = np.where(use_small, PRICING["small"]["out"], PRICING["large"]["out"])
    c_mult = np.where(use_small, PRICING["small"]["cache_mult"], PRICING["large"]["cache_mult"])

    eff_retries = np.minimum(guarded_df["retry_count"], max_retries)
    passes = 1 + eff_retries

    sys_cached = guarded_df["system_prompt_tokens"] * cache_hit_rate
    sys_uncached = guarded_df["system_prompt_tokens"] - sys_cached

    in_tokens_eff = passes * (sys_uncached + guarded_df["user_tokens"])
    cached_tokens_eff = passes * sys_cached
    out_tokens_eff = passes * guarded_df["output_tokens"]

    token_cost = (
        in_tokens_eff * p_in
        + cached_tokens_eff * (p_in * c_mult)
        + out_tokens_eff * p_out
    )
    handoff_cost = np.where(guarded_df["sim_escalated"], HUMAN_HANDOFF_COST, 0.0)
    return pd.Series(token_cost + handoff_cost, index=guarded_df.index)


def build_executive_summary(
    raw_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    guarded_df: pd.DataFrame,
) -> pd.DataFrame:
    exact_guarded_cost = compute_exact_guarded_cost(guarded_df)
    baseline_cost = baseline_df["sim_total_cost"].sum()
    sim_cost = sim_df["sim_total_cost"].sum()
    guarded_cost = exact_guarded_cost.sum()

    summary_rows = [
        {
            "stage": "1_baseline_large_only",
            "requests": len(raw_df),
            "small_model_share_%": round((baseline_df["routed_model"] == "small").mean() * 100, 2),
            "avg_quality": round(baseline_df["sim_quality"].mean(), 4),
            "escalation_rate_%": round(baseline_df["sim_escalated"].mean() * 100, 2),
            "avg_latency_ms": round(baseline_df["sim_latency_ms"].mean(), 1),
            "total_cost_$": round(baseline_cost, 2),
            "savings_vs_baseline_$": 0.0,
            "savings_vs_baseline_%": 0.0,
        },
        {
            "stage": "2_routed_unattended",
            "requests": len(raw_df),
            "small_model_share_%": round((sim_df["routed_model"] == "small").mean() * 100, 2),
            "avg_quality": round(sim_df["sim_quality"].mean(), 4),
            "escalation_rate_%": round(sim_df["sim_escalated"].mean() * 100, 2),
            "avg_latency_ms": round(sim_df["sim_latency_ms"].mean(), 1),
            "total_cost_$": round(sim_cost, 2),
            "savings_vs_baseline_$": round(baseline_cost - sim_cost, 2),
            "savings_vs_baseline_%": round((baseline_cost - sim_cost) / baseline_cost * 100, 2),
        },
        {
            "stage": "3_guarded_routing",
            "requests": len(raw_df),
            "small_model_share_%": round((guarded_df["routed_model"] == "small").mean() * 100, 2),
            "avg_quality": round(guarded_df["sim_quality"].mean(), 4),
            "escalation_rate_%": round(guarded_df["sim_escalated"].mean() * 100, 2),
            "avg_latency_ms": round(guarded_df["sim_latency_ms"].mean(), 1),
            "total_cost_$": round(guarded_cost, 2),
            "savings_vs_baseline_$": round(baseline_cost - guarded_cost, 2),
            "savings_vs_baseline_%": round((baseline_cost - guarded_cost) / baseline_cost * 100, 2),
        },
    ]
    return pd.DataFrame(summary_rows)


if __name__ == "__main__":
    raw_df = pd.read_csv("ai_support_logs.csv")

    baseline_df = simulate_logs(
        raw_df,
        route_low_to_small=False,
        cache_hit_rate=0.0,
        max_retries=5,
    )
    sim_df = pd.read_csv("simulated_output.csv")
    guarded_df, audit_df = apply_guardrails(sim_df)
    guarded_df["exact_guarded_total_cost"] = compute_exact_guarded_cost(guarded_df)

    exec_summary_df = build_executive_summary(raw_df, baseline_df, sim_df, guarded_df)

    # Per-task breakdown for dashboarding or reporting
    task_breakdown_df = (
        guarded_df.groupby(["task_type", "complexity"], as_index=False)
        .agg(
            requests=("request_id", "count"),
            small_routed_pct=("routed_model", lambda s: round((s == "small").mean() * 100, 2)),
            token_cap_blocks=("blocked_by_token_cap", "sum"),
            avg_quality=("sim_quality", lambda s: round(s.mean(), 4)),
            escalation_rate_pct=("sim_escalated", lambda s: round(s.mean() * 100, 2)),
            exact_cost=("exact_guarded_total_cost", lambda s: round(s.sum(), 2)),
        )
        .merge(audit_df[["task_type", "sla_floor", "max_esc", "sla_status"]], on="task_type", how="left")
    )

    exec_summary_df.to_csv("executive_summary.csv", index=False)
    task_breakdown_df.to_csv("task_breakdown_summary.csv", index=False)
    guarded_df.to_csv("guarded_output_final.csv", index=False)

    print("--- EXECUTIVE STAGE COMPARISON ---")
    print(exec_summary_df.to_string(index=False))

    print("\n--- TASK BREAKDOWN SUMMARY ---")
    print(task_breakdown_df.to_string(index=False))

    print("\nExported: executive_summary.csv, task_breakdown_summary.csv, guarded_output_final.csv")