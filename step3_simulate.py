import numpy as np
import pandas as pd

# Price per 1 token (converted from standard per-1M-token rates)
PRICING = {
    "large": {
        "in": 3.00 / 1_000_000,
        "out": 15.00 / 1_000_000,
        "cache_mult": 0.10,   # Cached input tokens cost 10% of normal input price
        "base_ms": 450.0,
    },
    "small": {
        "in": 0.15 / 1_000_000,
        "out": 0.60 / 1_000_000,
        "cache_mult": 0.10,
        "base_ms": 140.0,
    },
}

HUMAN_HANDOFF_COST = 2.50
QUALITY_THRESHOLD = 0.75
RETRY_PENALTY_PER_CUT = 0.04


def simulate_logs(
    df: pd.DataFrame,
    route_low_to_small: bool = True,
    cache_hit_rate: float = 0.60,
    max_retries: int = 2,
) -> pd.DataFrame:
    out = df.copy()

    # Decide which tickets use the small model
    use_small = (out["complexity"] == "low") if route_low_to_small else pd.Series(False, index=out.index)
    out["routed_model"] = np.where(use_small, "small", "large")

    p_in = np.where(use_small, PRICING["small"]["in"], PRICING["large"]["in"])
    p_out = np.where(use_small, PRICING["small"]["out"], PRICING["large"]["out"])
    c_mult = np.where(use_small, PRICING["small"]["cache_mult"], PRICING["large"]["cache_mult"])
    base_ms = np.where(use_small, PRICING["small"]["base_ms"], PRICING["large"]["base_ms"])

    # Cap retries and count total model passes
    eff_retries = np.minimum(out["retry_count"], max_retries)
    passes = 1 + eff_retries

    # Split system prompt tokens into cached vs. uncached
    sys_cached = out["system_prompt_tokens"] * cache_hit_rate
    sys_uncached = out["system_prompt_tokens"] - sys_cached

    in_tokens_eff = passes * (sys_uncached + out["user_tokens"])
    cached_tokens_eff = passes * sys_cached
    out_tokens_eff = passes * out["output_tokens"]

    token_cost = (
        in_tokens_eff * p_in
        + cached_tokens_eff * (p_in * c_mult)
        + out_tokens_eff * p_out
    )

    # Pick base quality score for the chosen model, then apply penalty only for cut retries
    q_base = np.where(use_small, out["q_score_small_base"], out["q_score_large"])
    cut_retries = np.maximum(0, out["retry_count"] - max_retries)

    out["sim_quality"] = np.clip(q_base - RETRY_PENALTY_PER_CUT * cut_retries, 0.0, 1.0)
    out["sim_escalated"] = out["sim_quality"] < QUALITY_THRESHOLD
    out["sim_total_cost"] = token_cost + np.where(out["sim_escalated"], HUMAN_HANDOFF_COST, 0.0)
    out["sim_latency_ms"] = passes * base_ms + out["output_tokens"] * 2.0

    return out


def summarize(res: pd.DataFrame, label: str) -> None:
    print(f"--- {label} ---")
    print(f"Total Cost ($):       ${res['sim_total_cost'].sum():,.2f}")
    print(f"Avg Latency (ms):     {res['sim_latency_ms'].mean():,.0f} ms")
    print(f"Avg Quality Score:    {res['sim_quality'].mean():.3f}")
    print(f"Escalation Rate (%):  {res['sim_escalated'].mean() * 100:.2f}%\n")


if __name__ == "__main__":
    df = pd.read_csv("ai_support_logs.csv")

    baseline = simulate_logs(
        df,
        route_low_to_small=False,
        cache_hit_rate=0.0,
        max_retries=5,
    )

    scenario = simulate_logs(
        df,
        route_low_to_small=True,
        cache_hit_rate=0.60,
        max_retries=2,
    )

    summarize(baseline, "BASELINE")
    summarize(scenario, "SIMULATED SCENARIO")

    scenario.to_csv("simulated_output.csv", index=False)
    print("Saved row-level results to simulated_output.csv")