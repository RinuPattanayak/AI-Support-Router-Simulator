import pandas as pd

# Minimum acceptable average quality score per task type
TASK_SLA_FLOORS = {
    "order_status": 0.85,
    "faq_policy": 0.85,
    "product_troubleshooting": 0.88,
    "refund_dispute": 0.90,
    "account_security": 0.90,
}

# Maximum allowed escalation rate per task type
TASK_MAX_ESCALATION = {
    "order_status": 0.05,
    "faq_policy": 0.05,
    "product_troubleshooting": 0.08,
    "refund_dispute": 0.05,
    "account_security": 0.03,
}

# Bump small-model requests with long user prompts to the large model
MAX_SMALL_USER_TOKENS = 160


def apply_guardrails(sim_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    guarded = sim_df.copy()

    # Identify rows routed to the small model that exceed the user token limit
    long_prompt_on_small = (guarded["routed_model"] == "small") & (
        guarded["user_tokens"] > MAX_SMALL_USER_TOKENS
    )
    guarded["blocked_by_token_cap"] = long_prompt_on_small

    # Re-assign bumped rows to the large model and use their large-model quality score
    guarded.loc[long_prompt_on_small, "routed_model"] = "large"
    guarded.loc[long_prompt_on_small, "sim_quality"] = guarded.loc[
        long_prompt_on_small, "q_score_large"
    ]

    # Track per-row SLA floor compliance without overwriting Segment 3 escalation flags
    guarded["sla_floor"] = guarded["task_type"].map(TASK_SLA_FLOORS)
    guarded["sla_met"] = guarded["sim_quality"] >= guarded["sla_floor"]
    guarded["guarded_total_cost"] = guarded["sim_total_cost"]

    # Audit each task type on average quality and escalation rate
    rows = []
    for task, grp in guarded.groupby("task_type"):
        avg_q = grp["sim_quality"].mean()
        esc_rate = grp["sim_escalated"].mean()
        floor = TASK_SLA_FLOORS[task]
        max_esc = TASK_MAX_ESCALATION[task]

        passed = (avg_q >= floor) and (esc_rate <= max_esc)
        rows.append({
            "task_type": task,
            "rows": len(grp),
            "avg_quality": round(avg_q, 3),
            "sla_floor": floor,
            "escalation_rate": round(esc_rate, 3),
            "max_esc": max_esc,
            "guarded_cost_$": round(grp["guarded_total_cost"].sum(), 2),
            "sla_status": "PASS" if passed else "BREACH",
        })

    audit_df = pd.DataFrame(rows).sort_values("task_type").reset_index(drop=True)
    return guarded, audit_df


if __name__ == "__main__":
    sim_df = pd.read_csv("simulated_output.csv")
    guarded_df, audit_df = apply_guardrails(sim_df)

    print("--- GUARDRAIL SLA AUDIT BY TASK ---")
    print(audit_df.to_string(index=False))
    print(f"\nTotal Guarded Cost ($):      ${guarded_df['guarded_total_cost'].sum():,.2f}")
    print(f"Overall Guarded Quality:       {guarded_df['sim_quality'].mean():.3f}")
    print(f"Overall Escalation Rate:       {guarded_df['sim_escalated'].mean() * 100:.2f}%")
    print(f"Rows Blocked by Token Cap:     {int(guarded_df['blocked_by_token_cap'].sum())}")

    guarded_df.to_csv("guarded_output.csv", index=False)
    print("\nSaved guardrail results to guarded_output.csv")
    