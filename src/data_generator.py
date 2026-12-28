"""Realistic B2B SaaS sample customer dataset generator."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

COMPANY_PREFIXES = [
    "Apex", "Aether", "Altiq", "Bright", "Caliber", "Catalyst", "Clear", "Cloud",
    "Core", "Crest", "Datapulse", "Delta", "Elevate", "Evergreen", "FinStack",
    "FlowGrid", "Flux", "Frontier", "Harbor", "Helios", "Horizon", "Insight",
    "Kinetix", "Lattice", "Lumen", "Meridian", "Metric", "Momentum", "Nimbus",
    "Northstar", "Nova", "Octane", "Orbit", "Pinnacle", "Pivot", "Polaris",
    "Pulse", "Quantum", "Radiant", "Redwood", "Relay", "Ripple", "ScaleUp",
    "Signal", "Skyline", "Solstice", "Spark", "Strata", "Summit", "Synergy",
    "Tempo", "Terra", "Titan", "Traction", "Vector", "Velocity", "Vanguard",
    "Verge", "Vertex", "Vista", "Wave", "Zenith",
]

COMPANY_SUFFIXES = [
    "Systems", "Labs", "Analytics", "Cloud", "Technologies", "Digital",
    "Solutions", "Software", "Health", "Logistics", "Commerce", "Finance",
    "Networks", "AI", "Group", "Works", "Dynamics", "Platforms", "Corp", "HQ",
]

INDUSTRIES = [
    "FinTech", "HealthTech", "E-Commerce", "Cybersecurity", "Supply Chain",
    "HR Tech", "MarTech", "EdTech", "DevTools", "Insurance", "Manufacturing",
    "Clean Energy",
]

OWNERS = [
    "Elena Rostova", "Marcus Chen", "Priya Nair", "Daniel Brooks",
    "Sofia Martinez", "Liam O'Connor", "Aisha Patel", "Noah Kim",
]

REGIONS = ["North America", "EMEA", "APAC", "LATAM"]


def generate_sample_customers(n_accounts: int = 285, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic, realistic B2B SaaS customer dataset."""
    rng = np.random.default_rng(seed)

    segments = rng.choice(
        ["Enterprise", "Mid-Market", "SMB"],
        size=n_accounts,
        p=[0.24, 0.36, 0.40],
    )

    tier_map = {
        "Enterprise": (["Platinum", "Gold"], [0.55, 0.45]),
        "Mid-Market": (["Gold", "Silver"], [0.42, 0.58]),
        "SMB": (["Silver", "Starter"], [0.35, 0.65]),
    }

    arr_bounds = {
        "Enterprise": (68000, 195000),
        "Mid-Market": (26000, 67000),
        "SMB": (6500, 25000),
    }

    cohorts = [
        "2024-01", "2024-04", "2024-07", "2024-10",
        "2025-01", "2025-04", "2025-07", "2025-10",
        "2026-01", "2026-04", "2026-07",
    ]
    cohort_probs = [0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.11, 0.10, 0.10, 0.09, 0.09]

    used_names: set[str] = set()
    rows = []

    for idx in range(n_accounts):
        seg = segments[idx]
        tiers, t_probs = tier_map[seg]
        tier = str(rng.choice(tiers, p=t_probs))

        # Unique company name
        for _ in range(50):
            name = f"{rng.choice(COMPANY_PREFIXES)} {rng.choice(COMPANY_SUFFIXES)}"
            if name not in used_names:
                used_names.add(name)
                break
        else:
            name = f"Account {idx + 101}"

        # Latent customer engagement profile (drives realistic correlations)
        latent_risk = rng.choice([0, 1, 2], p=[0.57, 0.23, 0.20])  # healthy, watch, at-risk

        if latent_risk == 2:  # At-risk
            health_score = float(np.clip(rng.normal(41, 11), 18, 65))
            usage_trend = float(np.clip(rng.normal(-19, 10), -46, 2))
            nps_score = int(np.clip(rng.normal(-18, 22), -85, 25))
            seat_util = float(np.clip(rng.normal(43, 13), 15, 72))
            tickets = int(np.clip(rng.poisson(10.5), 2, 26))
            days_renewal = int(np.clip(rng.integers(10, 135), 7, 180))
            adoption = float(np.clip(rng.normal(40, 12), 16, 68))
            exec_sponsor = int(rng.choice([0, 1], p=[0.68, 0.32]))
            qbr_days_ago = int(rng.integers(75, 210))
        elif latent_risk == 1:  # Moderate / Watch
            health_score = float(np.clip(rng.normal(64, 9), 46, 82))
            usage_trend = float(np.clip(rng.normal(-2, 7.5), -18, 12))
            nps_score = int(np.clip(rng.normal(24, 18), -15, 60))
            seat_util = float(np.clip(rng.normal(66, 10), 42, 85))
            tickets = int(np.clip(rng.poisson(5.2), 0, 14))
            days_renewal = int(rng.integers(30, 260))
            adoption = float(np.clip(rng.normal(63, 10), 40, 84))
            exec_sponsor = int(rng.choice([0, 1], p=[0.35, 0.65]))
            qbr_days_ago = int(rng.integers(35, 135))
        else:  # Healthy
            health_score = float(np.clip(rng.normal(84, 7), 66, 99))
            usage_trend = float(np.clip(rng.normal(14, 9), -2, 40))
            nps_score = int(np.clip(rng.normal(62, 16), 25, 100))
            seat_util = float(np.clip(rng.normal(85, 8), 64, 99))
            tickets = int(np.clip(rng.poisson(2.1), 0, 9))
            days_renewal = int(rng.integers(60, 360))
            adoption = float(np.clip(rng.normal(83, 8), 60, 99))
            exec_sponsor = int(rng.choice([0, 1], p=[0.10, 0.90]))
            qbr_days_ago = int(rng.integers(5, 75))

        lo, hi = arr_bounds[seg]
        arr = round(float(rng.uniform(lo, hi)) / 100) * 100
        tenure_months = int(rng.integers(3, 46))
        seats_purchased = int(
            rng.integers(120, 650)
            if seg == "Enterprise"
            else rng.integers(35, 150)
            if seg == "Mid-Market"
            else rng.integers(8, 45)
        )
        seats_active = max(1, int(round(seats_purchased * seat_util / 100)))
        monthly_logins = max(
            12,
            int(seats_active * rng.uniform(5.5, 18.0) * (0.65 + health_score / 180.0)),
        )
        cohort_month = str(rng.choice(cohorts, p=cohort_probs))

        # Probabilistic ground-truth churn label with realistic noise
        logit = (
            -0.065 * (health_score - 60)
            - 0.042 * usage_trend
            - 0.028 * nps_score
            - 0.032 * (seat_util - 62)
            + 0.145 * (tickets - 4.5)
            - 0.030 * (adoption - 60)
            - 0.45 * exec_sponsor
            - 0.004 * (days_renewal - 120)
            - 0.35
            + rng.normal(0, 0.85)
        )
        churn_prob_true = 1.0 / (1.0 + np.exp(-logit))
        churned = int(rng.random() < churn_prob_true)

        rows.append(
            {
                "account_id": f"ACC-{1001 + idx}",
                "account_name": name,
                "segment": seg,
                "tier": tier,
                "industry": str(rng.choice(INDUSTRIES)),
                "region": str(rng.choice(REGIONS, p=[0.48, 0.27, 0.17, 0.08])),
                "csm_owner": str(rng.choice(OWNERS)),
                "cohort_month": cohort_month,
                "arr": float(arr),
                "tenure_months": tenure_months,
                "seats_purchased": seats_purchased,
                "seats_active": seats_active,
                "seat_utilization_pct": round(seat_util, 1),
                "health_score": round(health_score, 1),
                "usage_trend_pct": round(usage_trend, 1),
                "feature_adoption_score": round(adoption, 1),
                "nps_score": nps_score,
                "support_tickets_90d": tickets,
                "monthly_logins": monthly_logins,
                "days_to_renewal": days_renewal,
                "exec_sponsor_active": exec_sponsor,
                "days_since_last_qbr": qbr_days_ago,
                "churned": churned,
            }
        )

    return pd.DataFrame(rows)


def generate_monthly_churn_trend(base_churn_pct: float = 12.8, seed: int = 42) -> pd.DataFrame:
    """Create May-Dec monthly churn probability trend with actuals and forecast."""
    rng = np.random.default_rng(seed + 7)
    months = ["May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # Matches the crisp rise May->Sep then improving retention forecast Sep->Dec
    offsets = [-3.4, -2.2, 0.3, 2.2, 3.6, 0.1, -1.6, -2.3]
    rows = []
    for i, m in enumerate(months):
        val = round(float(np.clip(base_churn_pct + offsets[i] + rng.normal(0, 0.15), 4.0, 28.0)), 1)
        if i <= 4:
            rows.append({"month": m, "month_order": i + 1, "rate": val, "series": "Actual"})
        if i >= 4:
            forecast_val = val if i == 4 else round(float(np.clip(base_churn_pct + offsets[i] - 0.1, 4.0, 28.0)), 1)
            rows.append({"month": m, "month_order": i + 1, "rate": forecast_val, "series": "Forecast"})
    return pd.DataFrame(rows)


def ensure_sample_csv(csv_path: str | Path, n_accounts: int = 285) -> pd.DataFrame:
    """Load sample CSV if it exists, otherwise generate and save it."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return pd.read_csv(path)
    df = generate_sample_customers(n_accounts=n_accounts)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "sample_customers.csv"
    df = generate_sample_customers()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Generated {len(df)} accounts -> {out}")
