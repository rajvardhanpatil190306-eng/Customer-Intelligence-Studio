"""Altair interactive visualizations styled to match Customer Intelligence Studio."""

from __future__ import annotations

import altair as alt
import pandas as pd

# Shared SaaS palette matching the reference dashboard
CORAL = "#EF4444"
AMBER = "#EAB308"
EMERALD = "#22C55E"
BLUE = "#2563EB"
INDIGO = "#6366F1"
PURPLE = "#7C3AED"
SLATE_TEXT = "#0F172A"
MUTED = "#64748B"
GRID = "#E2E8F0"


def _base_config(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            labelColor=MUTED,
            titleColor=MUTED,
            labelFontSize=11,
            titleFontSize=11,
            gridColor=GRID,
            gridDash=[3, 3],
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
        )
        .configure_legend(labelColor=SLATE_TEXT, titleColor=MUTED, labelFontSize=11)
        .configure(background="transparent", font="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif")
    )


def chart_risk_distribution(df: pd.DataFrame) -> alt.Chart:
    """Crisp pie chart with outside numeric labels matching the reference screenshot."""
    order = ["High", "Medium", "Low"]
    counts = (
        df["risk_level"].value_counts().reindex(order, fill_value=0).reset_index()
        if "risk_level" in df.columns and len(df) > 0
        else pd.DataFrame({"risk_level": order, "count": [0, 0, 0]})
    )
    counts.columns = ["risk_level", "count"]
    total = max(1, int(counts["count"].sum()))
    counts["share"] = (counts["count"] / total * 100).round(1)
    counts = counts[counts["count"] > 0] if counts["count"].sum() > 0 else counts

    color_scale = alt.Scale(domain=["High", "Medium", "Low"], range=[CORAL, AMBER, EMERALD])

    base = alt.Chart(counts).encode(
        theta=alt.Theta(field="count", type="quantitative", stack=True),
        color=alt.Color(
            field="risk_level",
            type="nominal",
            scale=color_scale,
            legend=alt.Legend(title=None, orient="bottom", direction="horizontal", symbolType="circle"),
        ),
        tooltip=[
            alt.Tooltip("risk_level:N", title="Risk Level"),
            alt.Tooltip("count:Q", title="Accounts"),
            alt.Tooltip("share:Q", title="Share (%)", format=".1f"),
        ],
    )

    pie = base.mark_arc(outerRadius=76, stroke="#FFFFFF", strokeWidth=2.5)
    labels = base.mark_text(radius=95, fontSize=13, fontWeight=600).encode(
        text=alt.Text("count:Q"),
        color=alt.Color(field="risk_level", type="nominal", scale=color_scale, legend=None),
    )

    return _base_config((pie + labels).properties(height=230))


def chart_arr_at_risk_by_segment(df: pd.DataFrame) -> alt.Chart:
    """Rounded-top coral red vertical bar chart for ARR at Risk by segment."""
    seg_order = ["Enterprise", "Mid-Market", "SMB"]
    if "segment" in df.columns and "arr_at_risk" in df.columns and len(df) > 0:
        grouped = df.groupby("segment", as_index=False)["arr_at_risk"].sum()
        # Keep standard order first, then any custom uploaded segments
        extras = [s for s in grouped["segment"].tolist() if s not in seg_order]
        final_order = [s for s in seg_order if s in grouped["segment"].tolist()] + extras
    else:
        grouped = pd.DataFrame({"segment": seg_order, "arr_at_risk": [0, 0, 0]})
        final_order = seg_order

    grouped["arr_formatted"] = grouped["arr_at_risk"].apply(lambda v: f"${v:,.0f}")

    chart = (
        alt.Chart(grouped)
        .mark_bar(color=CORAL, cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=56)
        .encode(
            x=alt.X("segment:N", sort=final_order, title=None, axis=alt.Axis(labelAngle=0, labelColor=SLATE_TEXT, labelFontSize=11)),
            y=alt.Y(
                "arr_at_risk:Q",
                title=None,
                axis=alt.Axis(format="$,.0f", tickCount=5),
            ),
            tooltip=[
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("arr_formatted:N", title="ARR at Risk"),
            ],
        )
        .properties(height=230)
    )
    return _base_config(chart)


def chart_churn_trend(trend_df: pd.DataFrame) -> alt.Chart:
    """Dual solid coral red (Actual) + dashed amber (Forecast) line chart May-Dec."""
    month_order = ["May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    actual_df = trend_df[trend_df["series"] == "Actual"].copy()
    forecast_df = trend_df[trend_df["series"] == "Forecast"].copy()

    y_min = max(0, int(trend_df["rate"].min() - 4)) if len(trend_df) > 0 else 0
    y_max = int(trend_df["rate"].max() + 4) if len(trend_df) > 0 else 25

    x_enc = alt.X("month:N", sort=month_order, title=None, axis=alt.Axis(labelAngle=0, labelColor=MUTED))
    y_enc = alt.Y("rate:Q", title=None, scale=alt.Scale(domain=[y_min, y_max]), axis=alt.Axis(tickCount=5))

    actual_line = (
        alt.Chart(actual_df)
        .mark_line(color=CORAL, strokeWidth=2.6, interpolate="monotone")
        .encode(x=x_enc, y=y_enc)
    )
    actual_pts = (
        alt.Chart(actual_df)
        .mark_point(filled=True, size=56, color=AMBER, stroke=CORAL, strokeWidth=1.8)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("rate:Q", title="Actual Churn (%)", format=".1f"),
            ],
        )
    )

    forecast_line = (
        alt.Chart(forecast_df)
        .mark_line(color=AMBER, strokeWidth=2.4, strokeDash=[5, 4], interpolate="monotone")
        .encode(x=x_enc, y=y_enc)
    )
    forecast_pts = (
        alt.Chart(forecast_df)
        .mark_point(filled=True, size=48, color=AMBER, stroke="#FFFFFF", strokeWidth=1)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("rate:Q", title="Forecast Churn (%)", format=".1f"),
            ],
        )
    )

    return _base_config((actual_line + actual_pts + forecast_line + forecast_pts).properties(height=230))


def chart_feature_drivers(drivers_df: pd.DataFrame) -> alt.Chart:
    """Horizontal bar chart visualizing Logistic Regression standardized coefficients."""
    chart = (
        alt.Chart(drivers_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("label:N", sort=alt.EncodingSortField(field="lr_coefficient", order="descending"), title=None),
            x=alt.X("lr_coefficient:Q", title="Standardized Impact on Churn Odds"),
            color=alt.condition(
                alt.datum.lr_coefficient > 0,
                alt.value(CORAL),
                alt.value(BLUE),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Feature"),
                alt.Tooltip("lr_coefficient:Q", title="LR Coefficient", format="+.3f"),
                alt.Tooltip("rf_importance:Q", title="RF Importance", format=".3f"),
                alt.Tooltip("direction:N", title="Effect"),
            ],
        )
        .properties(height=280)
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#94A3B8", strokeDash=[3, 3]).encode(x="x:Q")
    return _base_config(chart + zero_rule)


def chart_rf_importance(drivers_df: pd.DataFrame) -> alt.Chart:
    """Horizontal bar chart of Random Forest feature importances."""
    chart = (
        alt.Chart(drivers_df)
        .mark_bar(color=PURPLE, cornerRadiusEnd=4)
        .encode(
            y=alt.Y("label:N", sort="-x", title=None),
            x=alt.X("rf_importance:Q", title="Relative Importance", axis=alt.Axis(format=".0%")),
            tooltip=[
                alt.Tooltip("label:N", title="Feature"),
                alt.Tooltip("rf_importance:Q", title="RF Importance", format=".1%"),
            ],
        )
        .properties(height=280)
    )
    return _base_config(chart)


def chart_pca_segments(seg_df: pd.DataFrame) -> alt.Chart:
    """Interactive K-Means customer segmentation scatter plot projected via PCA."""
    palette = [EMERALD, BLUE, AMBER, CORAL, PURPLE, "#0EA5E9"]
    unique_segs = seg_df["predicted_segment"].unique().tolist()
    chart = (
        alt.Chart(seg_df)
        .mark_circle(size=85, opacity=0.82, stroke="#FFFFFF", strokeWidth=0.8)
        .encode(
            x=alt.X("pca_x:Q", title="Behavior Dimension 1 (PCA)"),
            y=alt.Y("pca_y:Q", title="Behavior Dimension 2 (PCA)"),
            color=alt.Color(
                "predicted_segment:N",
                title="Customer Persona",
                scale=alt.Scale(domain=unique_segs, range=palette[: len(unique_segs)]),
            ),
            size=alt.Size("arr:Q", title="ARR", scale=alt.Scale(range=[45, 360]), legend=None),
            tooltip=[
                alt.Tooltip("account_name:N", title="Account"),
                alt.Tooltip("predicted_segment:N", title="Persona"),
                alt.Tooltip("segment:N", title="Tier Segment"),
                alt.Tooltip("arr:Q", title="ARR", format="$,.0f"),
                alt.Tooltip("health_score:Q", title="Health Score", format=".1f"),
                alt.Tooltip("churn_probability:Q", title="Churn Prob (%)", format=".1f"),
            ],
        )
        .interactive()
        .properties(height=360)
    )
    return _base_config(chart)


def chart_cohort_heatmap(cohort_df: pd.DataFrame) -> alt.Chart:
    """Clean cohort retention heatmap."""
    base = alt.Chart(cohort_df).encode(
        x=alt.X("period:N", title="Lifecycle Period", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("cohort_month:N", title="Signup Cohort", sort="ascending"),
    )
    rects = base.mark_rect(cornerRadius=4, stroke="#FFFFFF", strokeWidth=2).encode(
        color=alt.Color(
            "retention_pct:Q",
            title="Retention %",
            scale=alt.Scale(domain=[50, 100], scheme="blues"),
        ),
        tooltip=[
            alt.Tooltip("cohort_month:N", title="Cohort"),
            alt.Tooltip("period:N", title="Period"),
            alt.Tooltip("retention_pct:Q", title="Retention (%)", format=".1f"),
            alt.Tooltip("accounts:Q", title="Accounts"),
        ],
    )
    texts = base.mark_text(fontSize=11, fontWeight=600).encode(
        text=alt.Text("retention_pct:Q", format=".0f"),
        color=alt.condition(alt.datum.retention_pct >= 80, alt.value("#FFFFFF"), alt.value(SLATE_TEXT)),
    )
    return _base_config((rects + texts).properties(height=350))


def chart_nrr_forecast(forecast_df: pd.DataFrame) -> alt.Chart:
    """Projected Net Revenue Retention (NRR %) by segment."""
    chart = (
        alt.Chart(forecast_df)
        .mark_bar(color=BLUE, cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=60)
        .encode(
            x=alt.X("segment:N", sort=["Enterprise", "Mid-Market", "SMB"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("projected_nrr_pct:Q", title="Projected NRR (%)", scale=alt.Scale(domain=[0, 140])),
            tooltip=[
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("projected_nrr_pct:Q", title="Projected NRR (%)", format=".1f"),
                alt.Tooltip("avg_clv:Q", title="Avg 3Y CLV", format="$,.0f"),
            ],
        )
        .properties(height=280)
    )
    ref_line = alt.Chart(pd.DataFrame({"y": [100]})).mark_rule(color=EMERALD, strokeDash=[4, 4], strokeWidth=2).encode(y="y:Q")
    return _base_config(chart + ref_line)


def chart_nps_breakdown(df: pd.DataFrame) -> alt.Chart:
    """NPS Promoter / Passive / Detractor breakdown by segment."""
    if "nps_score" not in df.columns or len(df) == 0:
        return _base_config(alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_bar())
    work = df.copy()
    work["nps_bucket"] = work["nps_score"].apply(
        lambda s: "Promoter (50+)" if s >= 50 else ("Passive (0–49)" if s >= 0 else "Detractor (<0)")
    )
    agg = work.groupby(["segment", "nps_bucket"], as_index=False).size()
    agg.columns = ["segment", "nps_bucket", "count"]

    scale = alt.Scale(
        domain=["Promoter (50+)", "Passive (0–49)", "Detractor (<0)"],
        range=[EMERALD, AMBER, CORAL],
    )
    chart = (
        alt.Chart(agg)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("segment:N", sort=["Enterprise", "Mid-Market", "SMB"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title="Accounts"),
            color=alt.Color("nps_bucket:N", scale=scale, title=None, legend=alt.Legend(orient="bottom")),
            tooltip=[
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("nps_bucket:N", title="Category"),
                alt.Tooltip("count:Q", title="Accounts"),
            ],
        )
        .properties(height=270)
    )
    return _base_config(chart)


def chart_health_vs_churn(df: pd.DataFrame) -> alt.Chart:
    """Scatter plot showing relationship between health score and churn probability."""
    scale = alt.Scale(domain=["High", "Medium", "Low"], range=[CORAL, AMBER, EMERALD])
    chart = (
        alt.Chart(df)
        .mark_circle(size=65, opacity=0.78)
        .encode(
            x=alt.X("health_score:Q", title="Account Health Score"),
            y=alt.Y("churn_probability:Q", title="Predicted Churn Probability (%)"),
            color=alt.Color("risk_level:N", scale=scale, title="Risk Level", legend=alt.Legend(orient="bottom")),
            tooltip=[
                alt.Tooltip("account_name:N", title="Account"),
                alt.Tooltip("health_score:Q", title="Health Score", format=".1f"),
                alt.Tooltip("churn_probability:Q", title="Churn Prob (%)", format=".1f"),
                alt.Tooltip("nps_score:Q", title="NPS"),
                alt.Tooltip("arr:Q", title="ARR", format="$,.0f"),
            ],
        )
        .interactive()
        .properties(height=270)
    )
    return _base_config(chart)
