"""Business analytics, KPIs, cohort retention, forecasting, and schema mapping."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def format_currency_short(value: float) -> str:
    """Format dollar values compactly (e.g. $3.4M, $420K)."""
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:.1f}M"
    if abs_val >= 1_000:
        return f"{sign}${abs_val / 1_000:.0f}K"
    return f"{sign}${abs_val:,.0f}"


def compute_dashboard_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute the 5 executive KPI cards shown across the Churn Detector & Dashboard."""
    total_accounts = int(len(df))
    if total_accounts == 0:
        return {
            "accounts_monitored": 0,
            "at_risk_count": 0,
            "pct_at_risk": 0.0,
            "wow_delta": 0.0,
            "arr_at_risk": 0.0,
            "total_arr": 0.0,
            "predicted_churn_rate": 0.0,
            "retention_probability": 100.0,
            "avg_health": 0.0,
            "avg_nps": 0.0,
        }

    at_risk_mask = df["risk_level"].isin(["High", "Medium"]) if "risk_level" in df.columns else (df["churn_probability"] >= 45)
    high_risk_mask = df["risk_level"] == "High" if "risk_level" in df.columns else (df["churn_probability"] >= 62)

    at_risk_count = int(high_risk_mask.sum())
    pct_at_risk = float(high_risk_mask.mean() * 100)
    total_arr = float(df["arr"].sum()) if "arr" in df.columns else 0.0
    arr_at_risk = float(df.loc[at_risk_mask, "arr_at_risk"].sum()) if "arr_at_risk" in df.columns else 0.0
    predicted_churn = float(df["churn_probability"].mean()) if "churn_probability" in df.columns else 0.0
    retention_prob = max(0.0, min(100.0, 100.0 - predicted_churn))
    avg_health = float(df["health_score"].mean()) if "health_score" in df.columns else 0.0
    avg_nps = float(df["nps_score"].mean()) if "nps_score" in df.columns else 0.0

    # Derive realistic WoW improvement signal from avg usage trend
    trend_mean = float(df["usage_trend_pct"].mean()) if "usage_trend_pct" in df.columns else 2.0
    wow_delta = round(float(np.clip(-trend_mean * 0.45 - 1.5, -8.0, 6.0)), 1)

    return {
        "accounts_monitored": total_accounts,
        "at_risk_count": at_risk_count,
        "pct_at_risk": round(pct_at_risk, 1),
        "wow_delta": wow_delta,
        "arr_at_risk": arr_at_risk,
        "total_arr": total_arr,
        "predicted_churn_rate": round(predicted_churn, 1),
        "retention_probability": round(retention_prob, 1),
        "avg_health": round(avg_health, 1),
        "avg_nps": round(avg_nps, 1),
    }


def compute_cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Build a cohort retention matrix (long format) anchored to cohort health & churn prob."""
    if "cohort_month" not in df.columns or len(df) == 0:
        return pd.DataFrame(columns=["cohort_month", "period", "period_num", "retention_pct", "accounts"])

    rows = []
    cohorts = sorted(df["cohort_month"].dropna().unique())
    periods = 6  # M0..M5

    for idx, cohort in enumerate(cohorts):
        sub = df[df["cohort_month"] == cohort]
        churn_m = float(sub["churn_probability"].mean()) / 100.0 if "churn_probability" in sub else 0.12
        # Slightly smoother decay curve proportional to cohort risk
        base_decay = 0.025 + churn_m * 0.14
        max_p = min(periods, max(2, periods - max(0, idx - (len(cohorts) - periods))))
        for p in range(max_p):
            ret = 100.0 if p == 0 else max(42.0, 100.0 * ((1.0 - base_decay) ** p))
            rows.append(
                {
                    "cohort_month": str(cohort),
                    "period": f"M{p}",
                    "period_num": p,
                    "retention_pct": round(ret, 1),
                    "accounts": int(len(sub)),
                }
            )
    return pd.DataFrame(rows)


def compute_forecast_by_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate Net Revenue Retention (NRR) and 3-year CLV by customer segment."""
    if "segment" not in df.columns or len(df) == 0:
        return pd.DataFrame()

    rows = []
    for seg in ["Enterprise", "Mid-Market", "SMB"]:
        sub = df[df["segment"] == seg]
        if len(sub) == 0:
            continue
        arr_sum = float(sub["arr"].sum())
        avg_arr = float(sub["arr"].mean())
        churn_rate = float(sub["churn_probability"].mean()) / 100.0
        health_bonus = max(0.0, (float(sub["health_score"].mean()) - 60.0) / 100.0) if "health_score" in sub else 0.08
        expansion_rate = 0.08 + health_bonus * 0.32
        nrr_pct = (1.0 - churn_rate * 0.65 + expansion_rate) * 100.0
        expected_lifespan_yrs = min(6.0, 1.0 / max(churn_rate * 0.85, 0.08))
        clv = avg_arr * expected_lifespan_yrs * 0.78  # 78% gross margin assumption
        rows.append(
            {
                "segment": seg,
                "accounts": int(len(sub)),
                "current_arr": round(arr_sum, 0),
                "projected_nrr_pct": round(nrr_pct, 1),
                "avg_clv": round(clv, 0),
                "expansion_upside": round(arr_sum * expansion_rate, 0),
                "churn_exposure": round(float(sub["arr_at_risk"].sum()), 0),
            }
        )
    return pd.DataFrame(rows)


def generate_business_insights(df: pd.DataFrame, drivers_df: pd.DataFrame) -> list[dict[str, str]]:
    """Generate structured, data-backed executive business insights."""
    insights: list[dict[str, str]] = []
    if len(df) == 0:
        return insights

    # 1. Highest ARR risk segment
    if "segment" in df.columns and "arr_at_risk" in df.columns:
        seg_risk = df.groupby("segment")["arr_at_risk"].sum().sort_values(ascending=False)
        top_seg = str(seg_risk.index[0])
        top_val = float(seg_risk.iloc[0])
        share = top_val / (float(seg_risk.sum()) + 1e-9) * 100
        insights.append(
            {
                "tag": "Revenue Exposure",
                "title": f"{top_seg} holds {share:.0f}% of total ARR at risk",
                "body": f"{format_currency_short(top_val)} of weighted churn exposure is concentrated in {top_seg} accounts. Prioritizing executive outreach here maximizes revenue protected per CSM hour.",
                "severity": "high",
            }
        )

    # 2. Urgent renewal window
    if "days_to_renewal" in df.columns and "risk_level" in df.columns:
        urgent = df[(df["days_to_renewal"] <= 90) & (df["risk_level"] == "High")]
        if len(urgent) > 0:
            insights.append(
                {
                    "tag": "Urgent Renewal",
                    "title": f"{len(urgent)} high-risk accounts renew within 90 days",
                    "body": f"Combined ARR up for immediate renewal risk is {format_currency_short(float(urgent['arr'].sum()))}. Trigger save playbooks and exec alignment immediately.",
                    "severity": "high",
                }
            )

    # 3. Top statistical driver
    if len(drivers_df) > 0:
        top_d = drivers_df.iloc[0]
        insights.append(
            {
                "tag": "ML Driver",
                "title": f"{top_d['label']} is the strongest churn predictor",
                "body": f"Model coefficient {top_d['lr_coefficient']:+.2f} and feature importance {top_d['rf_importance']:.2f}. Teams improving this metric early reduce renewal churn noticeably.",
                "severity": "medium",
            }
        )

    # 4. Expansion opportunity
    if "health_score" in df.columns and "nps_score" in df.columns:
        champions = df[(df["health_score"] >= 82) & (df["nps_score"] >= 50)]
        if len(champions) > 0:
            insights.append(
                {
                    "tag": "Expansion Signal",
                    "title": f"{len(champions)} healthy champion accounts ready for upsell",
                    "body": f"Representing {format_currency_short(float(champions['arr'].sum()))} in current ARR with high NPS (avg {champions['nps_score'].mean():.0f}). Ideal targets for multi-year upgrades.",
                    "severity": "positive",
                }
            )

    return insights


def normalize_uploaded_dataset(
    raw_df: pd.DataFrame,
    column_map: dict[str, str],
) -> pd.DataFrame:
    """Map an arbitrary uploaded CSV into the standard Customer Intelligence schema."""
    df = pd.DataFrame()
    n = len(raw_df)

    def _pick(target: str, default: Any) -> pd.Series:
        src = column_map.get(target, "<None>")
        if src and src != "<None>" and src in raw_df.columns:
            return raw_df[src]
        return pd.Series([default] * n)

    df["account_id"] = _pick("account_id", None)
    if df["account_id"].isna().all():
        df["account_id"] = [f"UPL-{1001 + i}" for i in range(n)]
    else:
        df["account_id"] = df["account_id"].astype(str)

    df["account_name"] = _pick("account_name", None)
    if df["account_name"].isna().all():
        df["account_name"] = [f"Customer {i + 1}" for i in range(n)]
    else:
        df["account_name"] = df["account_name"].astype(str)

    df["segment"] = _pick("segment", "Mid-Market").astype(str).replace({"nan": "Mid-Market"})
    df["tier"] = _pick("tier", "Gold").astype(str).replace({"nan": "Gold"})
    df["industry"] = _pick("industry", "SaaS").astype(str)
    df["region"] = _pick("region", "North America").astype(str)
    df["csm_owner"] = _pick("csm_owner", "Unassigned").astype(str)
    df["cohort_month"] = _pick("cohort_month", "2025-07").astype(str)

    df["arr"] = pd.to_numeric(_pick("arr", 35000.0), errors="coerce").fillna(35000.0).clip(lower=0)
    df["tenure_months"] = pd.to_numeric(_pick("tenure_months", 12), errors="coerce").fillna(12).astype(int)
    df["seat_utilization_pct"] = pd.to_numeric(_pick("seat_utilization_pct", 68.0), errors="coerce").fillna(68.0).clip(0, 100)
    df["health_score"] = pd.to_numeric(_pick("health_score", 70.0), errors="coerce").fillna(70.0).clip(0, 100)
    df["usage_trend_pct"] = pd.to_numeric(_pick("usage_trend_pct", 2.0), errors="coerce").fillna(2.0)
    df["feature_adoption_score"] = pd.to_numeric(_pick("feature_adoption_score", 65.0), errors="coerce").fillna(65.0).clip(0, 100)
    df["nps_score"] = pd.to_numeric(_pick("nps_score", 30), errors="coerce").fillna(30).clip(-100, 100).astype(int)
    df["support_tickets_90d"] = pd.to_numeric(_pick("support_tickets_90d", 3), errors="coerce").fillna(3).clip(lower=0).astype(int)
    df["days_to_renewal"] = pd.to_numeric(_pick("days_to_renewal", 120), errors="coerce").fillna(120).clip(lower=1).astype(int)
    df["exec_sponsor_active"] = pd.to_numeric(_pick("exec_sponsor_active", 1), errors="coerce").fillna(1).clip(0, 1).astype(int)
    df["days_since_last_qbr"] = pd.to_numeric(_pick("days_since_last_qbr", 45), errors="coerce").fillna(45).clip(lower=0).astype(int)
    df["seats_purchased"] = pd.to_numeric(_pick("seats_purchased", 50), errors="coerce").fillna(50).astype(int)
    df["seats_active"] = (df["seats_purchased"] * df["seat_utilization_pct"] / 100).round().clip(lower=1).astype(int)
    df["monthly_logins"] = pd.to_numeric(_pick("monthly_logins", 420), errors="coerce").fillna(420).astype(int)

    churn_col = column_map.get("churned", "<None>")
    if churn_col and churn_col != "<None>" and churn_col in raw_df.columns:
        raw_y = raw_df[churn_col]
        if raw_y.dtype == object:
            mapped = raw_y.astype(str).str.strip().str.lower().map(
                {"yes": 1, "true": 1, "1": 1, "churn": 1, "churned": 1, "no": 0, "false": 0, "0": 0, "retained": 0}
            )
            df["churned"] = mapped.fillna(0).astype(int)
        else:
            df["churned"] = pd.to_numeric(raw_y, errors="coerce").fillna(0).clip(0, 1).astype(int)

    return df
