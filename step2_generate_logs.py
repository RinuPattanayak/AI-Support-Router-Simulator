import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N_ROWS = 10_000

# (task_type, complexity, traffic_share, sys_tokens, q_large_mean, q_small_mean)
TASK_SPECS = [
    ("order_status", "low", 0.40, 1200, 0.96, 0.90),
    ("faq_policy", "low", 0.30, 1500, 0.95, 0.88),
    ("product_troubleshooting", "medium", 0.15, 1800, 0.92, 0.78),
    ("refund_dispute", "high", 0.10, 2400, 0.91, 0.64),
    ("account_security", "high", 0.05, 2400, 0.94, 0.58),
]

shares = [t[2] for t in TASK_SPECS]
chosen_idx = rng.choice(len(TASK_SPECS), size=N_ROWS, p=shares)

rows = []
for i, idx in enumerate(chosen_idx):
    t_name, comp, _, sys_tok, q_l_mean, q_s_mean = TASK_SPECS[idx]

    user_tok = int(rng.integers(25, 220) if comp == "low" else rng.integers(60, 420))
    out_tok = int(rng.integers(50, 180) if comp == "low" else rng.integers(100, 320))
    retries = int(rng.choice([0, 1, 2, 3], p=[0.65, 0.22, 0.09, 0.04]))

    q_large = float(np.clip(rng.normal(q_l_mean, 0.03), 0.50, 1.00))
    q_small_base = float(np.clip(rng.normal(q_s_mean, 0.04), 0.30, 1.00))
    human_esc = 1 if q_large < 0.80 else 0

    rows.append({
        "request_id": f"req_{i:05d}",
        "task_type": t_name,
        "complexity": comp,
        "system_prompt_tokens": sys_tok,
        "user_tokens": user_tok,
        "output_tokens": out_tok,
        "retry_count": retries,
        "q_score_large": round(q_large, 3),
        "q_score_small_base": round(q_small_base, 3),
        "human_escalation": human_esc,
    })

df = pd.DataFrame(rows)
df.to_csv("ai_support_logs.csv", index=False)

print("SUCCESS: Generated ai_support_logs.csv with shape:", df.shape)
print("\nMEAN QUALITY BY TASK:")
print(df.groupby("task_type")[["q_score_large", "q_score_small_base"]].mean().round(3))