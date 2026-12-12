# AI Support Model Router & Guardrail Simulator

An end-to-end Python simulation modeling cost, latency, quality, and SLA guardrails for routing customer support requests between a cost-efficient small model and a frontier large model across **10,000** simulated tickets.

## Project Structure

- `step1_inspect.py` - Inspects benchmark columns, sample rows, and task counts (`routerbench_0shot.pkl` when available).
- `step2_generate_logs.py` - Generates `ai_support_logs.csv` (10,000 rows across five support tasks: `order_status`, `faq_policy`, `product_troubleshooting`, `refund_dispute`, and `account_security`) with calibrated quality priors, prompt/output token counts, and retry distributions.
- `step3_simulate.py` - Compares a large-model baseline (no prompt caching, up to 5 retries) against a routed scenario (small model on low-complexity requests, 60% prompt cache hit rate at a 10% cached-input cost multiplier, max 2 retries, and a $2.50 human-handoff penalty) and saves `simulated_output.csv`.
- `step4_guardrails.py` - Applies a 160-token user-prompt cap on small-model routing, audits per-task quality floors and escalation caps, and saves `guarded_output.csv`.
- `step5_summary_export.py` - Recomputes exact post-guardrail costs and exports `executive_summary.csv`, `task_breakdown_summary.csv`, and `guarded_output_final.csv`.
- `step6_dashboard.py` - Launches an interactive Streamlit dashboard to visualize cost savings, quality lift, task-level breakdowns, and guardrail trade-offs.

## Quick Start

1. Install dependencies:
```bash
pip install pandas numpy streamlit
```
2. Run the simulation pipeline (optional, pre-generated CSVs are included):
```bash
python step2_generate_logs.py
python step3_simulate.py
python step4_guardrails.py
python step5_summary_export.py
```
3. Launch the interactive dashboard:
```bash
streamlit run step6_dashboard.py
```