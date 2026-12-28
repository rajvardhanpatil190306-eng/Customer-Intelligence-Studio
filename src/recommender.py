"""AI-assisted retention playbooks, outreach drafts, and executive report builder."""

from __future__ import annotations

from datetime import datetime
import pandas as pd

from src.analytics import format_currency_short

PLAYBOOK_LIBRARY = {
    "Declining health score": {
        "title": "Health Recovery Sprint (14-Day)",
        "channel": "Executive Outreach + CSM Call",
        "owner": "Senior CSM + Solutions Architect",
        "impact": "Reduces churn odds by ~18–26%",
        "steps": [
            "Audit top 3 blocked customer workflows within 48 hours.",
            "Host a 30-minute recovery review with the account champion.",
            "Set 2 measurable 30-day value milestones and track weekly.",
        ],
    },
    "Low nps": {
        "title": "Detractor Close-the-Loop",
        "channel": "Direct VP Email + Phone",
        "owner": "VP Customer Success",
        "impact": "Recovers ~22% of detractor renewals",
        "steps": [
            "Send personal acknowledgment referencing recent NPS feedback.",
            "Escalate open product friction items directly to Product Ops.",
            "Deliver a concise 'You Said, We Did' update within 10 days.",
        ],
    },
    "Poor seat utilization": {
        "title": "Seat Adoption Accelerator",
        "channel": "In-App Guide + Training Workshop",
        "owner": "Customer Enablement",
        "impact": "Lifts active seats by +20–35%",
        "steps": [
            "Identify inactive licensed teams from monthly login telemetry.",
            "Schedule a role-specific 45-minute enablement clinic.",
            "Enable weekly automated adoption digest for the team admin.",
        ],
    },
    "Falling usage trend": {
        "title": "Re-Engagement Workflow Campaign",
        "channel": "Automated Email + In-App Nudge",
        "owner": "Lifecycle Marketing / CSM",
        "impact": "Restores ~15% weekly active usage",
        "steps": [
            "Compare feature drop-off against prior 60-day baseline.",
            "Share a tailored quick-win template highlighting underused features.",
            "Offer a guided workflow refresh session before renewal.",
        ],
    },
    "Elevated support tickets": {
        "title": "Dedicated Support Triage",
        "channel": "Slack Connect + Support Lead",
        "owner": "Technical Support Manager",
        "impact": "Cuts ticket backlog by ~40%",
        "steps": [
            "Assign a named escalation engineer for open P1/P2 tickets.",
            "Publish a root-cause summary and ETA timeline to stakeholders.",
            "Add proactive monitoring alerts to prevent repeat incidents.",
        ],
    },
    "Imminent renewal window": {
        "title": "Renewal Save Offer",
        "channel": "Executive Outreach",
        "owner": "Account Executive + CSM",
        "impact": "Protects up to 30% of near-term ARR",
        "steps": [
            "Compile a quantified ROI one-pager covering past 12 months.",
            "Propose a flexible multi-quarter milestone ramp or ramp-up discount.",
            "Lock decision-maker alignment 45 days ahead of renewal date.",
        ],
    },
}

DEFAULT_PLAYBOOK = {
    "title": "Proactive Value Check-In",
    "channel": "CSM Email + QBR",
    "owner": "Customer Success Manager",
    "impact": "Strengthens retention confidence +10%",
    "steps": [
        "Share latest usage benchmarks versus industry peers.",
        "Confirm executive sponsor priorities for the next quarter.",
        "Identify 1 automation or expansion quick-win for the team.",
    ],
}


def get_playbook_for_driver(driver_text: str) -> dict:
    """Match an account's primary ML risk driver to the best retention playbook."""
    normalized = (driver_text or "").strip().capitalize()
    for key, pb in PLAYBOOK_LIBRARY.items():
        if key.lower() in normalized.lower():
            return pb
    return DEFAULT_PLAYBOOK


def build_recommendations_table(scored_df: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    """Build prioritized account-level AI recommendations."""
    target = scored_df[scored_df["risk_level"].isin(["High", "Medium"])].head(top_n)
    if target.empty:
        target = scored_df.head(top_n)

    rows = []
    for _, row in target.iterrows():
        pb = get_playbook_for_driver(str(row.get("top_driver", "")))
        est_saved = float(row.get("arr_at_risk", 0.0)) * 0.45
        rows.append(
            {
                "Account": row.get("account_name", ""),
                "Segment": row.get("segment", ""),
                "Risk Level": row.get("risk_level", ""),
                "Churn Prob (%)": row.get("churn_probability", 0.0),
                "Top Driver": row.get("top_driver", ""),
                "Recommended Playbook": pb["title"],
                "Channel": pb["channel"],
                "Est. ARR Recoverable": round(est_saved, 0),
                "Owner": row.get("csm_owner", pb["owner"]),
            }
        )
    return pd.DataFrame(rows)


def draft_outreach_email(account_row: pd.Series) -> str:
    """Generate a ready-to-send personalized retention email draft."""
    name = account_row.get("account_name", "there")
    owner = account_row.get("csm_owner", "Customer Success Team")
    driver = str(account_row.get("top_driver", "platform adoption"))
    health = account_row.get("health_score", "N/A")
    util = account_row.get("seat_utilization_pct", "N/A")
    days = account_row.get("days_to_renewal", "upcoming")
    pb = get_playbook_for_driver(driver)

    return f"""Subject: Quick check-in to help {name} unlock more value before renewal

Hi {name} Team,

I was reviewing your workspace metrics this week and noticed a signal we want to proactively address together ({driver.lower()}). Right now, your account health score stands at {health}/100 with {util}% seat utilization, and your renewal window is {days} days out.

To make sure your team gets the full ROI from the platform, we recommend our **{pb['title']}**:
1. {pb['steps'][0]}
2. {pb['steps'][1]}
3. {pb['steps'][2]}

Do you have 20 minutes this Tuesday or Thursday for a brief working session? I'll bring a customized usage snapshot and quick-win checklist tailored to your team.

Best regards,
{owner}
Customer Intelligence Team
"""


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Pure-Python Markdown table renderer (no tabulate dependency)."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def build_executive_report_markdown(
    kpis: dict,
    metrics: dict,
    drivers_df: pd.DataFrame,
    insights: list[dict[str, str]],
    seg_summary_df: pd.DataFrame,
    user_name: str,
    dataset_name: str,
) -> str:
    """Generate a downloadable Markdown executive intelligence report."""
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    driver_lines = "\n".join(
        f"- **{r['label']}**: Logistic coef `{r['lr_coefficient']:+.2f}` | RF importance `{r['rf_importance']:.2f}` ({r['direction']})"
        for _, r in drivers_df.head(5).iterrows()
    )
    insight_lines = "\n".join(
        f"### {i['tag']}: {i['title']}\n{i['body']}\n"
        for i in insights
    )
    seg_table = _df_to_markdown(seg_summary_df) if len(seg_summary_df) > 0 else "_No segmentation run yet._"

    return f"""# Customer Intelligence Studio — Executive Report

**Generated:** {generated}  
**Prepared by:** {user_name}  
**Dataset:** {dataset_name}

---

## 1. Portfolio Snapshot

| Metric | Value |
| :--- | :--- |
| Accounts Monitored | {kpis['accounts_monitored']:,} |
| % High-Risk Accounts | {kpis['pct_at_risk']:.1f}% ({kpis['at_risk_count']} accounts) |
| Total ARR | {format_currency_short(kpis['total_arr'])} |
| ARR at Risk | {format_currency_short(kpis['arr_at_risk'])} |
| Predicted Churn Rate | {kpis['predicted_churn_rate']:.1f}% |
| Avg Retention Probability | {kpis['retention_probability']:.1f}% |
| Avg Health Score / NPS | {kpis['avg_health']:.1f} / {kpis['avg_nps']:.0f} |

---

## 2. Sentinel Model Performance (Hybrid LR + Random Forest)

- **ROC-AUC:** `{metrics.get('roc_auc', 0):.3f}` (Logistic Regression: `{metrics.get('lr_auc', 0):.3f}`, Random Forest: `{metrics.get('rf_auc', 0):.3f}`)
- **Accuracy:** `{metrics.get('accuracy', 0):.3f}` | **Precision:** `{metrics.get('precision', 0):.3f}` | **Recall:** `{metrics.get('recall', 0):.3f}` | **F1:** `{metrics.get('f1', 0):.3f}`

### Top Churn Risk Drivers
{driver_lines}

---

## 3. Key Business Insights

{insight_lines}

---

## 4. Behavioral Customer Segments (K-Means)

{seg_table}

---

## 5. Immediate Next Actions

1. Launch **Executive Alignment** outreach for high-risk Enterprise accounts renewing within 90 days.
2. Trigger **Seat Adoption Accelerator** workshops for Mid-Market accounts under 60% utilization.
3. Track weekly churn probability trend and update campaign KPIs inside Customer Intelligence Studio.
"""
