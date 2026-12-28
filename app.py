"""Customer Intelligence Studio — AI-Powered Analytics & Prediction Platform."""

from __future__ import annotations

import streamlit as st
import pandas as pd

from src.analytics import (
    compute_cohort_retention,
    compute_dashboard_kpis,
    compute_forecast_by_segment,
    format_currency_short,
    generate_business_insights,
    normalize_uploaded_dataset,
)
from src.auth import authenticate_user, register_user
from src.charts import (
    chart_arr_at_risk_by_segment,
    chart_churn_trend,
    chart_cohort_heatmap,
    chart_feature_drivers,
    chart_health_vs_churn,
    chart_nps_breakdown,
    chart_nrr_forecast,
    chart_pca_segments,
    chart_rf_importance,
    chart_risk_distribution,
)
from src.data_generator import ensure_sample_csv
from src.database import (
    DEMO_EMAIL,
    DEMO_PASSWORD,
    SAMPLE_CSV_PATH,
    create_campaign,
    get_active_dataset_meta,
    get_sql_schema_summary,
    init_db,
    load_campaigns_df,
    load_customers_df,
    load_monthly_metrics,
    run_safe_sql,
    save_customers_df,
    save_predictions_df,
)
from src.ml_engine import ModelBundle, run_churn_pipeline, run_customer_segmentation
from src.recommender import (
    build_executive_report_markdown,
    build_recommendations_table,
    draft_outreach_email,
    get_playbook_for_driver,
)
from src.ui_styles import GLOBAL_CSS, LOGO_SVG, SHIELD_SVG

st.set_page_config(
    page_title="CustomerIQ — Customer Intelligence Studio",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize database & seed sample dataset + demo user once
init_db()


def render_html(html: str) -> None:
    """Render raw HTML without CommonMark turning indented lines into code blocks."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


st.markdown(GLOBAL_CSS.strip(), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached ML & Data loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_and_score_data(dataset_stamp: str) -> tuple[ModelBundle, pd.DataFrame, dict]:
    """Load active customers from SQLite, train hybrid ML model, and persist predictions."""
    raw_df = load_customers_df()
    bundle = run_churn_pipeline(raw_df)
    seg_df, seg_summary, seg_meta = run_customer_segmentation(bundle.scored_df, n_clusters=4)
    # Persist predictions into SQLite for SQL Studio
    save_predictions_df(seg_df)
    bundle.scored_df = seg_df
    return bundle, seg_summary, seg_meta


def get_dataset_stamp() -> str:
    meta = get_active_dataset_meta()
    return f"{meta.get('id', 0)}-{meta.get('row_count', 0)}-{meta.get('uploaded_at', '')}"


def init_session_state() -> None:
    defaults = {
        "authenticated": False,
        "user": None,
        "active_page": "Churn Detector",
        "show_drivers": False,
        "show_campaign_form": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ---------------------------------------------------------------------------
# Reusable UI helpers
# ---------------------------------------------------------------------------


def render_page_header(breadcrumb: list[str], title: str, subtitle: str, badge: str | None = None, icon_html: str = "") -> None:
    bc_parts = []
    for i, part in enumerate(breadcrumb):
        if i == len(breadcrumb) - 1:
            bc_parts.append(f'<span class="current">{part}</span>')
        else:
            bc_parts.append(f"<span>{part}</span>")
    bc_html = ' <span style="color:#CBD5E1;margin:0 4px;">→</span> '.join(bc_parts)
    badge_html = f'<span class="cis-agent-badge">○ {badge}</span>' if badge else ""

    render_html(
        f"""
        <div class="cis-breadcrumb">{bc_html}</div>
        <div class="cis-title-row">
            {icon_html}
            <h1 class="cis-page-title">{title}</h1>
            {badge_html}
        </div>
        <div class="cis-subtitle">{subtitle}</div>
        """
    )


def render_kpi_card(label: str, value: str, sub: str, icon: str = "", delta_html: str = "") -> None:
    footer = delta_html if delta_html else f'<div class="kpi-sub">{sub}</div>'
    render_html(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-icon">{icon}</span>
            </div>
            <div class="kpi-value">{value}</div>
            {footer}
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Authentication Gate (Email + Password)
# ---------------------------------------------------------------------------


def render_auth_screen() -> None:
    """Clean, high-trust SaaS email + password login screen."""
    render_html(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #FFF1F2 0%, #F8FAFC 45%, #EEF2FF 100%) !important;
        }
        .block-container {
            padding-top: 3.5rem !important;
            max-width: 1020px !important;
        }
        </style>
        """
    )

    left, spacer, right = st.columns([1.08, 0.08, 1.0])

    with left:
        render_html(
            f"""
            <div style="padding: 1.5rem 0.5rem;">
                <div style="display:flex;align-items:center;gap:12px;margin-bottom:1.3rem;">
                    {LOGO_SVG}
                    <div>
                        <div style="font-size:1.55rem;font-weight:800;color:#0F172A;letter-spacing:-0.03em;line-height:1;">CustomerIQ</div>
                        <div style="font-size:0.78rem;color:#64748B;font-weight:500;margin-top:3px;">Customer Intelligence Studio</div>
                    </div>
                </div>
                <h1 style="font-size:2.1rem;font-weight:800;color:#0F172A;line-height:1.18;letter-spacing:-0.03em;margin-bottom:0.8rem;">
                    Turn customer data into<br/>
                    <span style="background:linear-gradient(90deg,#2563EB,#7C3AED);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">predictive retention growth.</span>
                </h1>
                <p style="font-size:0.95rem;color:#475569;line-height:1.55;margin-bottom:1rem;">
                    An AI-powered analytics & ML platform built with Python, Pandas, NumPy, Scikit-learn, SQL, and Streamlit.
                </p>
                <div class="login-feature-list">
                    <div class="login-feature-item"><span class="login-dot">01</span> Upload & map any business customer CSV dataset</div>
                    <div class="login-feature-item"><span class="login-dot">02</span> Hybrid Logistic Regression + Random Forest churn model</div>
                    <div class="login-feature-item"><span class="login-dot">03</span> K-Means behavioral segmentation & PCA cluster explorer</div>
                    <div class="login-feature-item"><span class="login-dot">04</span> Live SQL Studio, AI playbooks & executive reports</div>
                </div>
                <div style="display:flex;gap:14px;margin-top:1.8rem;flex-wrap:wrap;">
                    <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:0.65rem 0.95rem;">
                        <div style="font-size:1.15rem;font-weight:700;color:#0F172A;">285+</div>
                        <div style="font-size:0.7rem;color:#64748B;">Preloaded SaaS accounts</div>
                    </div>
                    <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:0.65rem 0.95rem;">
                        <div style="font-size:1.15rem;font-weight:700;color:#2563EB;">Hybrid ML</div>
                        <div style="font-size:0.7rem;color:#64748B;">LR + RF ensemble</div>
                    </div>
                    <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:0.65rem 0.95rem;">
                        <div style="font-size:1.15rem;font-weight:700;color:#7C3AED;">SQL + AI</div>
                        <div style="font-size:0.7rem;color:#64748B;">Built-in analytics studio</div>
                    </div>
                </div>
            </div>
            """
        )

    with right:
        with st.container(border=True):
            render_html(
                """
                <div style="padding: 0.4rem 0.2rem 0.2rem 0.2rem;">
                    <div style="font-size:1.25rem;font-weight:700;color:#0F172A;letter-spacing:-0.02em;">Access your workspace</div>
                    <div style="font-size:0.83rem;color:#64748B;margin-bottom:0.8rem;">Sign in with your email & password or create a new account.</div>
                </div>
                """
            )
            tab_signin, tab_signup = st.tabs(["Sign In", "Create Account"])

            with tab_signin:
                with st.form("signin_form", clear_on_submit=False):
                    email = st.text_input("Work Email", placeholder="name@company.com")
                    password = st.text_input("Password", type="password", placeholder="Enter your password")
                    submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submitted:
                    ok, user, msg = authenticate_user(email, password)
                    if ok and user:
                        st.session_state.authenticated = True
                        st.session_state.user = user
                        st.session_state.active_page = "Churn Detector"
                        st.rerun()
                    else:
                        st.error(msg)

                render_html(
                    f"""
                    <div class="demo-cred-box">
                        <strong>Recruiter / Demo Credentials</strong><br/>
                        Email: <code>{DEMO_EMAIL}</code> &nbsp;|&nbsp; Password: <code>{DEMO_PASSWORD}</code>
                    </div>
                    """
                )
                st.write("")
                if st.button("Quick Login with Demo Account", use_container_width=True):
                    ok, user, _ = authenticate_user(DEMO_EMAIL, DEMO_PASSWORD)
                    if ok and user:
                        st.session_state.authenticated = True
                        st.session_state.user = user
                        st.session_state.active_page = "Churn Detector"
                        st.rerun()

            with tab_signup:
                with st.form("signup_form", clear_on_submit=False):
                    full_name = st.text_input("Full Name", placeholder="Jordan Lee")
                    company = st.text_input("Company / Organization", placeholder="Acme Analytics")
                    new_email = st.text_input("Email Address", placeholder="jordan@company.com")
                    new_pw = st.text_input("Password", type="password", placeholder="Min 6 chars, letter + number")
                    confirm_pw = st.text_input("Confirm Password", type="password", placeholder="Repeat password")
                    reg_btn = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                if reg_btn:
                    if new_pw != confirm_pw:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = register_user(new_email, new_pw, full_name, company)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)

    render_html(
        """
        <div style="text-align:center;color:#94A3B8;font-size:0.74rem;margin-top:2.2rem;">
            Secured with bcrypt password hashing &amp; SQLite workspace persistence • Built for Data Analytics &amp; ML portfolios
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation (matching reference SaaS layout)
# ---------------------------------------------------------------------------


def render_sidebar(user: dict) -> str:
    with st.sidebar:
        render_html(
            f"""
            <div class="brand-header">
                {LOGO_SVG}
                <div>
                    <div class="brand-wordmark">CustomerIQ</div>
                    <div class="brand-sub">Intelligence Studio</div>
                </div>
            </div>
            """
        )

        def nav_item(label: str, page_key: str) -> None:
            is_active = st.session_state.active_page == page_key
            if st.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_page = page_key
                st.rerun()

        nav_item("⊞  Dashboard", "Dashboard")

        st.markdown('<div class="nav-section-label">👥  Customers</div>', unsafe_allow_html=True)
        nav_item("Customer 360", "Customer 360")
        nav_item("Segmentation", "Segmentation")

        st.markdown('<div class="nav-section-label">📈  Intelligence</div>', unsafe_allow_html=True)
        nav_item("NRR & CLV Forecast", "NRR & CLV Forecast")
        nav_item("Cohort Analysis", "Cohort Analysis")
        nav_item("NPS & Health", "NPS & Health")
        nav_item("SQL Studio", "SQL Studio")

        st.markdown('<div class="nav-section-label">🤖  Agent Hub</div>', unsafe_allow_html=True)
        nav_item("Churn Detector", "Churn Detector")
        nav_item("Playbook Recommender", "Playbook Recommender")
        nav_item("Campaign Builder", "Campaign Builder")
        nav_item("Executive Report", "Executive Report")
        nav_item("Upload Dataset", "Upload Dataset")

        meta = get_active_dataset_meta()
        render_html(
            f"""
            <div class="user-chip">
                <div class="user-chip-name">{user.get('full_name', 'User')}</div>
                <div class="user-chip-email">{user.get('email', '')}</div>
                <div style="font-size:0.68rem;color:#2563EB;font-weight:600;margin-top:4px;">
                    Active: {meta.get('row_count', 0):,} accounts
                </div>
            </div>
            """
        )
        if st.button("Sign Out", key="btn_signout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.user = None
            st.rerun()

    return st.session_state.active_page


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def page_churn_detector(bundle: ModelBundle, trend_df: pd.DataFrame, user: dict) -> None:
    """Default landing view mirroring the uploaded Churn Detector dashboard."""
    hdr_left, hdr_right = st.columns([4.2, 1.1])
    with hdr_left:
        render_page_header(
            breadcrumb=["Dashboard", "Agent Hub", "Churn Detector"],
            title="Churn Detector",
            subtitle="Hybrid AI + logistic regression model predicting churn probability with confidence scores and top risk drivers",
            badge="Sentinel Agent",
            icon_html=SHIELD_SVG,
        )
    with hdr_right:
        st.write("")
        st.write("")
        if st.button("✦ Explain Drivers", key="btn_explain_drivers", use_container_width=True):
            st.session_state.show_drivers = not st.session_state.show_drivers

    df = bundle.scored_df.copy()

    # Filter & Action Toolbar (matches screenshot row!)
    with st.container(border=True):
        c_search, c_seg, c_tier, c_risk, c_exp, c_wf, c_camp = st.columns(
            [1.8, 1.18, 0.92, 1.24, 0.85, 1.0, 1.28]
        )
        with c_search:
            search_q = st.text_input(
                "Search",
                placeholder="🔍  Search accounts at risk...",
                label_visibility="collapsed",
            )
        with c_seg:
            seg_opts = ["All Segments"] + sorted(df["segment"].dropna().unique().tolist())
            sel_seg = st.selectbox("Segment", seg_opts, label_visibility="collapsed")
        with c_tier:
            tier_opts = ["All Tiers"] + sorted(df["tier"].dropna().unique().tolist())
            sel_tier = st.selectbox("Tier", tier_opts, label_visibility="collapsed")
        with c_risk:
            risk_opts = ["All Risk Levels", "High", "Medium", "Low"]
            sel_risk = st.selectbox("Risk", risk_opts, label_visibility="collapsed")

        # Apply filters
        filtered = df.copy()
        if search_q.strip():
            q = search_q.strip().lower()
            mask = (
                filtered["account_name"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["account_id"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["top_driver"].astype(str).str.lower().str.contains(q, na=False)
            )
            filtered = filtered[mask]
        if sel_seg != "All Segments":
            filtered = filtered[filtered["segment"] == sel_seg]
        if sel_tier != "All Tiers":
            filtered = filtered[filtered["tier"] == sel_tier]
        if sel_risk != "All Risk Levels":
            filtered = filtered[filtered["risk_level"] == sel_risk]

        with c_exp:
            csv_bytes = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Export",
                data=csv_bytes,
                file_name="churn_detector_accounts.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c_wf:
            if st.button("↗ To Workflow", use_container_width=True):
                st.session_state.active_page = "Playbook Recommender"
                st.rerun()
        with c_camp:
            if st.button("+ Create Campaign", key="btn_create_campaign", use_container_width=True):
                st.session_state.show_campaign_form = not st.session_state.show_campaign_form

    # Optional inline Quick Campaign creator
    if st.session_state.show_campaign_form:
        with st.container(border=True):
            st.markdown("**Launch Retention Campaign from Filtered Accounts**")
            with st.form("quick_campaign_form"):
                fc1, fc2, fc3 = st.columns([2, 1, 1])
                camp_name = fc1.text_input("Campaign Name", value=f"{sel_seg} Churn Save Sprint")
                camp_channel = fc2.selectbox("Channel", ["Executive Outreach", "Automated Email", "In-App + Email", "Slack Connect"])
                camp_status = fc3.selectbox("Status", ["Active", "Scheduled", "Draft"])
                camp_note = st.text_input("Playbook Action", value="Exec check-in + tailored adoption workshop for at-risk renewals")
                sub1, sub2 = st.columns([1, 5])
                save_btn = sub1.form_submit_button("Save Campaign", type="primary")
                if save_btn and camp_name.strip():
                    create_campaign(
                        name=camp_name.strip(),
                        segment=sel_seg if sel_seg != "All Segments" else "All",
                        risk_level=sel_risk if sel_risk != "All Risk Levels" else "High",
                        channel=camp_channel,
                        target_accounts=len(filtered),
                        arr_protected=float(filtered["arr_at_risk"].sum()),
                        playbook=camp_note.strip(),
                        created_by=user["email"],
                        status=camp_status,
                    )
                    st.session_state.show_campaign_form = False
                    st.success(f"Saved campaign '{camp_name}' targeting {len(filtered)} accounts!")

    # Rose Sentinel AI Banner (exact visual cue from screenshot!)
    mode_label = (
        "Hybrid model combining Random Forest + logistic regression"
        if bundle.mode == "supervised"
        else "Explainable health-weighted churn model"
    )
    render_html(
        f"""
        <div class="sentinel-banner">
            <span class="icon">⚠</span>
            <div>
                <strong>Sentinel AI:</strong> {mode_label} analyzing health score, usage trends, NPS, seat utilization, and renewal timing.
                Top drivers: {bundle.top_drivers_summary}.
            </div>
        </div>
        """
    )

    # Expandable Explain Drivers Panel (when user clicks purple button)
    if st.session_state.show_drivers:
        with st.container(border=True):
            st.markdown("#### ✦ Sentinel Model Explainability & Evaluation")
            m = bundle.metrics
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("ROC-AUC (Hybrid)", f"{m['roc_auc']:.3f}", f"LR {m['lr_auc']:.2f} / RF {m['rf_auc']:.2f}")
            mc2.metric("Accuracy", f"{m['accuracy']:.1%}")
            mc3.metric("Precision", f"{m['precision']:.1%}")
            mc4.metric("Recall", f"{m['recall']:.1%}")
            mc5.metric("F1 Score", f"{m['f1']:.3f}")

            dc1, dc2 = st.columns(2)
            with dc1:
                st.caption("Logistic Regression Standardized Coefficients (Red = increases churn)")
                st.altair_chart(chart_feature_drivers(bundle.drivers_df), use_container_width=True)
            with dc2:
                st.caption("Random Forest Feature Importance")
                st.altair_chart(chart_rf_importance(bundle.drivers_df), use_container_width=True)

    # 5 KPI Cards Row
    kpis = compute_dashboard_kpis(filtered)
    delta_arrow = "↓" if kpis["wow_delta"] <= 0 else "↑"
    delta_cls = "kpi-delta-good" if kpis["wow_delta"] <= 0 else "kpi-delta-bad"
    delta_html = f'<div class="{delta_cls}">{delta_arrow} {kpis["wow_delta"]:+.1f}% WoW</div>'

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Accounts Monitored", f"{kpis['accounts_monitored']:,}", "Total customer base", icon="👥")
    with k2:
        render_kpi_card("% At Risk", f"{kpis['pct_at_risk']:.0f}%", "", icon="⚠", delta_html=delta_html)
    with k3:
        render_kpi_card("ARR at Risk", format_currency_short(kpis["arr_at_risk"]), "Potential revenue loss", icon="$")
    with k4:
        render_kpi_card("Predicted Churn Rate", f"{kpis['predicted_churn_rate']:.1f}%", "Next quarter forecast", icon="↘")
    with k5:
        render_kpi_card("Retention Probability", f"{kpis['retention_probability']:.1f}%", "AI confidence average", icon="🛡")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # 3-Column Chart Row (matching screenshot!)
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Risk Distribution</div>', unsafe_allow_html=True)
            st.altair_chart(chart_risk_distribution(filtered), use_container_width=True)
    with ch2:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">ARR at Risk by Segment</div>', unsafe_allow_html=True)
            st.altair_chart(chart_arr_at_risk_by_segment(filtered), use_container_width=True)
    with ch3:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Churn Probability Trend</div>', unsafe_allow_html=True)
            st.altair_chart(chart_churn_trend(trend_df), use_container_width=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Accounts at Risk interactive table
    with st.container(border=True):
        t_head, t_count = st.columns([4, 1])
        t_head.markdown('<div class="chart-card-title">Prioritized Accounts Watchlist</div>', unsafe_allow_html=True)
        t_count.markdown(
            f'<div style="text-align:right;font-size:0.8rem;color:#64748B;padding-top:4px;">Showing {len(filtered):,} accounts</div>',
            unsafe_allow_html=True,
        )

        display_cols = [
            "account_id", "account_name", "segment", "tier", "arr", "arr_at_risk",
            "churn_probability", "confidence_score", "risk_level", "health_score",
            "nps_score", "days_to_renewal", "top_driver",
        ]
        avail = [c for c in display_cols if c in filtered.columns]
        st.dataframe(
            filtered[avail],
            use_container_width=True,
            hide_index=True,
            height=340,
            column_config={
                "account_id": "ID",
                "account_name": "Account",
                "segment": "Segment",
                "tier": "Tier",
                "arr": st.column_config.NumberColumn("ARR", format="$%,.0f"),
                "arr_at_risk": st.column_config.NumberColumn("ARR at Risk", format="$%,.0f"),
                "churn_probability": st.column_config.ProgressColumn(
                    "Churn Prob (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
                "confidence_score": st.column_config.NumberColumn("Confidence", format="%.1f%%"),
                "risk_level": "Risk",
                "health_score": st.column_config.NumberColumn("Health", format="%.0f"),
                "nps_score": "NPS",
                "days_to_renewal": "Renewal (d)",
                "top_driver": "Top Risk Driver",
            },
        )


def page_dashboard(bundle: ModelBundle, seg_summary: pd.DataFrame, trend_df: pd.DataFrame) -> None:
    render_page_header(
        breadcrumb=["Workspace", "Dashboard"],
        title="Executive Dashboard",
        subtitle="Unified customer health, revenue exposure, and AI-generated business insights",
    )

    df = bundle.scored_df
    kpis = compute_dashboard_kpis(df)
    insights = generate_business_insights(df, bundle.drivers_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total ARR", format_currency_short(kpis["total_arr"]), f"{kpis['accounts_monitored']} active accounts", icon="💰")
    with c2:
        render_kpi_card("ARR at Risk", format_currency_short(kpis["arr_at_risk"]), "Churn-weighted exposure", icon="⚠")
    with c3:
        render_kpi_card("Avg Health Score", f"{kpis['avg_health']:.1f}", "Out of 100", icon="💚")
    with c4:
        render_kpi_card("Avg NPS", f"{kpis['avg_nps']:+.0f}", "Net Promoter Score", icon="★")
    with c5:
        render_kpi_card("Model ROC-AUC", f"{bundle.metrics['roc_auc']:.3f}", "Hybrid LR + RF", icon="🧠")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.4, 1.0])
    with col_left:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Churn Probability Trend & Forecast</div>', unsafe_allow_html=True)
            st.altair_chart(chart_churn_trend(trend_df), use_container_width=True)
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Behavioral Segment Summary</div>', unsafe_allow_html=True)
            st.dataframe(
                seg_summary,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Total ARR": st.column_config.NumberColumn("Total ARR", format="$%,.0f"),
                },
            )
    with col_right:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">AI Business Insights</div>', unsafe_allow_html=True)
            for ins in insights:
                render_html(
                    f"""
                    <div class="insight-card {ins['severity']}">
                        <div class="insight-tag">{ins['tag']}</div>
                        <div class="insight-title">{ins['title']}</div>
                        <div class="insight-body">{ins['body']}</div>
                    </div>
                    """
                )


def page_customer_360(bundle: ModelBundle) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Customers", "Customer 360"],
        title="Customer 360",
        subtitle="Inspect individual account health, ML churn drivers, and AI-drafted outreach",
    )
    df = bundle.scored_df
    names = df["account_name"].tolist()
    sel_name = st.selectbox("Select Customer Account", names, index=0)
    row = df[df["account_name"] == sel_name].iloc[0]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Annual Recurring Rev.", format_currency_short(float(row["arr"])), f"{row['segment']} • {row['tier']}", icon="$")
    with k2:
        render_kpi_card("Churn Probability", f"{row['churn_probability']:.1f}%", f"Risk Level: {row['risk_level']}", icon="⚠")
    with k3:
        render_kpi_card("Health Score", f"{row['health_score']:.0f}/100", f"Usage trend {row['usage_trend_pct']:+.1f}%", icon="💚")
    with k4:
        render_kpi_card("NPS Score", f"{int(row['nps_score']):+d}", f"Seats active: {int(row['seats_active'])}/{int(row['seats_purchased'])}", icon="★")
    with k5:
        render_kpi_card("Days to Renewal", f"{int(row['days_to_renewal'])}", f"Owner: {row['csm_owner']}", icon="📅")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.0, 1.15])
    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Account Profile & Risk Signals</div>', unsafe_allow_html=True)
            pb = get_playbook_for_driver(str(row["top_driver"]))
            st.markdown(
                f"""
                - **Account ID:** `{row['account_id']}`
                - **Industry / Region:** {row.get('industry', 'SaaS')} / {row.get('region', 'Global')}
                - **Behavioral Persona:** `{row.get('predicted_segment', 'Core')}`
                - **Top Risk Driver:** **{row['top_driver']}**
                - **Seat Utilization:** `{row['seat_utilization_pct']:.1f}%`
                - **Support Tickets (90d):** `{int(row['support_tickets_90d'])}`
                - **Exec Sponsor Active:** `{'Yes' if int(row.get('exec_sponsor_active', 1)) == 1 else 'No'}`
                - **Recommended Playbook:** **{pb['title']}** ({pb['impact']})
                """
            )
    with c2:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">AI-Drafted Retention Outreach</div>', unsafe_allow_html=True)
            email_text = draft_outreach_email(row)
            st.text_area("Personalized Email Draft", value=email_text, height=265)
            st.download_button(
                "Download Email Draft (.txt)",
                data=email_text.encode("utf-8"),
                file_name=f"outreach_{row['account_id']}.txt",
                mime="text/plain",
            )


def page_segmentation(bundle: ModelBundle) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Customers", "Segmentation"],
        title="Customer Segmentation",
        subtitle="Unsupervised K-Means clustering with PCA projection to discover actionable customer personas",
        badge="K-Means + PCA",
    )

    with st.container(border=True):
        s_col, info_col = st.columns([1.4, 2.6])
        with s_col:
            k = st.slider("Number of Behavioral Segments (K)", min_value=2, max_value=6, value=4)
        seg_df, seg_summary, meta = run_customer_segmentation(bundle.scored_df, n_clusters=k)
        with info_col:
            m1, m2, m3 = st.columns(3)
            m1.metric("Silhouette Score", f"{meta['silhouette_score']:.3f}")
            m2.metric("PCA Variance Explained", f"{meta['pca_variance_pct']:.1f}%")
            m3.metric("Features Clustered", str(len(meta["features"])))

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Customer Clusters (2D PCA Projection)</div>', unsafe_allow_html=True)
            st.altair_chart(chart_pca_segments(seg_df), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Persona Profiles</div>', unsafe_allow_html=True)
            st.dataframe(
                seg_summary,
                use_container_width=True,
                hide_index=True,
                height=340,
                column_config={
                    "Total ARR": st.column_config.NumberColumn("Total ARR", format="$%,.0f"),
                },
            )


def page_forecast(bundle: ModelBundle) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Intelligence", "NRR & CLV Forecast"],
        title="NRR & CLV Forecast",
        subtitle="Projected Net Revenue Retention and 3-year Customer Lifetime Value modeled per segment",
    )
    forecast_df = compute_forecast_by_segment(bundle.scored_df)
    if forecast_df.empty:
        st.info("No segment data available for forecasting.")
        return

    k1, k2, k3, k4 = st.columns(4)
    avg_nrr = float(forecast_df["projected_nrr_pct"].mean())
    avg_clv = float(forecast_df["avg_clv"].mean())
    with k1:
        render_kpi_card("Portfolio Est. NRR", f"{avg_nrr:.1f}%", "Target benchmark: ≥100%", icon="📈")
    with k2:
        render_kpi_card("Avg 3Y CLV", format_currency_short(avg_clv), "78% gross margin basis", icon="💎")
    with k3:
        render_kpi_card("Expansion Upside", format_currency_short(float(forecast_df["expansion_upside"].sum())), "Healthy upsell pipeline", icon="🚀")
    with k4:
        render_kpi_card("Churn Exposure", format_currency_short(float(forecast_df["churn_exposure"].sum())), "Weighted risk across segments", icon="⚠")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.0, 1.2])
    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Projected NRR (%) by Segment</div>', unsafe_allow_html=True)
            st.altair_chart(chart_nrr_forecast(forecast_df), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Segment Forecast Breakdown</div>', unsafe_allow_html=True)
            st.dataframe(
                forecast_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "current_arr": st.column_config.NumberColumn("Current ARR", format="$%,.0f"),
                    "projected_nrr_pct": st.column_config.NumberColumn("Est. NRR", format="%.1f%%"),
                    "avg_clv": st.column_config.NumberColumn("Avg CLV", format="$%,.0f"),
                    "expansion_upside": st.column_config.NumberColumn("Expansion", format="$%,.0f"),
                    "churn_exposure": st.column_config.NumberColumn("Churn Exposure", format="$%,.0f"),
                },
            )


def page_cohorts(bundle: ModelBundle) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Intelligence", "Cohort Analysis"],
        title="Cohort Analysis",
        subtitle="Track customer retention curves across signup cohorts to identify onboarding drop-offs",
    )
    cohort_df = compute_cohort_retention(bundle.scored_df)
    if cohort_df.empty:
        st.info("Add a `cohort_month` column in your dataset to view cohort heatmaps.")
        return

    with st.container(border=True):
        st.markdown('<div class="chart-card-title">Retention Heatmap (%) by Cohort Month</div>', unsafe_allow_html=True)
        st.altair_chart(chart_cohort_heatmap(cohort_df), use_container_width=True)

    with st.container(border=True):
        st.markdown('<div class="chart-card-title">Cohort Pivot Table</div>', unsafe_allow_html=True)
        pivot = cohort_df.pivot(index="cohort_month", columns="period", values="retention_pct")
        st.dataframe(pivot, use_container_width=True)


def page_nps_health(bundle: ModelBundle) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Intelligence", "NPS & Health"],
        title="NPS & Health Analysis",
        subtitle="Understand customer sentiment distribution and how health score correlates with predicted churn",
    )
    df = bundle.scored_df
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">NPS Sentiment by Segment</div>', unsafe_allow_html=True)
            st.altair_chart(chart_nps_breakdown(df), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Health Score vs Churn Probability</div>', unsafe_allow_html=True)
            st.altair_chart(chart_health_vs_churn(df), use_container_width=True)


def page_sql_studio() -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Intelligence", "SQL Studio"],
        title="SQL Studio",
        subtitle="Run live read-only SQL queries directly against the SQLite analytics warehouse",
        badge="SQLite Engine",
    )

    templates = {
        "High-Risk Enterprise Accounts": """SELECT account_id, account_name, tier, arr, churn_probability, arr_at_risk, top_driver
FROM predictions
WHERE segment = 'Enterprise' AND risk_level = 'High'
ORDER BY arr_at_risk DESC
LIMIT 15;""",
        "Revenue Concentration by Segment": """SELECT segment,
       COUNT(*) AS accounts,
       ROUND(SUM(arr), 0) AS total_arr,
       ROUND(SUM(arr_at_risk), 0) AS weighted_arr_at_risk,
       ROUND(AVG(churn_probability), 1) AS avg_churn_prob
FROM predictions
GROUP BY segment
ORDER BY weighted_arr_at_risk DESC;""",
        "Persona & Health Breakdown": """SELECT predicted_segment,
       COUNT(*) AS accounts,
       ROUND(AVG(health_score), 1) AS avg_health,
       ROUND(AVG(nps_score), 1) AS avg_nps,
       ROUND(SUM(arr), 0) AS total_arr
FROM predictions
GROUP BY predicted_segment
ORDER BY avg_health DESC;""",
        "Active Retention Campaigns": """SELECT name, segment, risk_level, channel, target_accounts, arr_protected, status
FROM campaigns
ORDER BY arr_protected DESC;""",
    }

    col_editor, col_schema = st.columns([2.2, 1.0])
    with col_schema:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Database Schema</div>', unsafe_allow_html=True)
            schema = get_sql_schema_summary()
            for tbl, cols in schema.items():
                with st.expander(f"📋 {tbl}", expanded=(tbl == "predictions")):
                    st.markdown("\n".join(f"- `{c}`" for c in cols))

    with col_editor:
        with st.container(border=True):
            sel_tpl = st.selectbox("Quick Query Template", list(templates.keys()))
            query = st.text_area("SQL Query (read-only SELECT / WITH)", value=templates[sel_tpl], height=165)
            run_clicked = st.button("▶ Run Query", type="primary")
            if run_clicked or True:
                try:
                    res = run_safe_sql(query)
                    st.success(f"Returned {len(res):,} rows × {len(res.columns)} columns")
                    st.dataframe(res, use_container_width=True, hide_index=True, height=290)
                    st.download_button(
                        "Export Query Results (.csv)",
                        data=res.to_csv(index=False).encode("utf-8"),
                        file_name="sql_studio_results.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(str(exc))


def page_playbooks(bundle: ModelBundle) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Agent Hub", "Playbook Recommender"],
        title="AI Playbook Recommender",
        subtitle="Actionable retention playbooks automatically matched to each account's top ML risk driver",
        badge="AI Assisted",
    )
    recs_df = build_recommendations_table(bundle.scored_df, top_n=30)
    with st.container(border=True):
        st.markdown('<div class="chart-card-title">Prioritized Retention Actions</div>', unsafe_allow_html=True)
        st.dataframe(
            recs_df,
            use_container_width=True,
            hide_index=True,
            height=330,
            column_config={
                "Churn Prob (%)": st.column_config.ProgressColumn("Churn Prob", min_value=0, max_value=100, format="%.1f%%"),
                "Est. ARR Recoverable": st.column_config.NumberColumn("Est. Saved ARR", format="$%,.0f"),
            },
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="chart-card-title">Generate Outreach Email Draft</div>', unsafe_allow_html=True)
        high_df = bundle.scored_df.head(25)
        picked = st.selectbox("Choose Account", high_df["account_name"].tolist())
        acc_row = high_df[high_df["account_name"] == picked].iloc[0]
        st.code(draft_outreach_email(acc_row), language="markdown")


def page_campaigns(bundle: ModelBundle, user: dict) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Agent Hub", "Campaign Builder"],
        title="Campaign Builder",
        subtitle="Create, track, and persist customer retention campaigns in SQLite",
    )
    c1, c2 = st.columns([1.0, 1.5])
    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Create New Campaign</div>', unsafe_allow_html=True)
            with st.form("create_campaign_page_form"):
                name = st.text_input("Campaign Name", placeholder="Q4 Enterprise Save Sprint")
                seg = st.selectbox("Target Segment", ["All", "Enterprise", "Mid-Market", "SMB"])
                risk = st.selectbox("Risk Level", ["High", "Medium", "Low"])
                channel = st.selectbox("Channel", ["Executive Outreach", "Automated Email", "In-App + Email", "Slack Connect"])
                status = st.selectbox("Status", ["Active", "Scheduled", "Draft"])
                playbook = st.text_area("Playbook Summary", value="Exec alignment + 30-day adoption workshop")
                if st.form_submit_button("Launch Campaign", type="primary", use_container_width=True):
                    df = bundle.scored_df
                    sub = df if seg == "All" else df[df["segment"] == seg]
                    sub = sub[sub["risk_level"] == risk]
                    create_campaign(
                        name=name.strip() or f"{seg} {risk}-Risk Campaign",
                        segment=seg,
                        risk_level=risk,
                        channel=channel,
                        target_accounts=len(sub),
                        arr_protected=float(sub["arr_at_risk"].sum()),
                        playbook=playbook.strip(),
                        created_by=user["email"],
                        status=status,
                    )
                    st.success("Campaign saved to SQLite!")
                    st.rerun()

    with c2:
        with st.container(border=True):
            st.markdown('<div class="chart-card-title">Saved Campaigns Pipeline</div>', unsafe_allow_html=True)
            cdf = load_campaigns_df()
            if len(cdf) > 0:
                st.dataframe(
                    cdf[["name", "segment", "risk_level", "channel", "target_accounts", "arr_protected", "status", "created_at"]],
                    use_container_width=True,
                    hide_index=True,
                    height=350,
                    column_config={
                        "arr_protected": st.column_config.NumberColumn("ARR Protected", format="$%,.0f"),
                    },
                )
            else:
                st.info("No campaigns created yet.")


def page_executive_report(bundle: ModelBundle, seg_summary: pd.DataFrame, user: dict) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Agent Hub", "Executive Report"],
        title="Executive Report",
        subtitle="Auto-compiled stakeholder summary combining KPIs, ML metrics, insights, and recommendations",
    )
    meta = get_active_dataset_meta()
    kpis = compute_dashboard_kpis(bundle.scored_df)
    insights = generate_business_insights(bundle.scored_df, bundle.drivers_df)
    md_report = build_executive_report_markdown(
        kpis=kpis,
        metrics=bundle.metrics,
        drivers_df=bundle.drivers_df,
        insights=insights,
        seg_summary_df=seg_summary,
        user_name=user.get("full_name", "Analyst"),
        dataset_name=meta.get("dataset_name", "Portfolio Dataset"),
    )
    st.download_button(
        "⬇ Download Executive Report (.md)",
        data=md_report.encode("utf-8"),
        file_name="customer_intelligence_executive_report.md",
        mime="text/markdown",
        type="primary",
    )
    with st.container(border=True):
        st.markdown(md_report)


def page_upload_dataset(user: dict) -> None:
    render_page_header(
        breadcrumb=["Dashboard", "Agent Hub", "Upload Dataset"],
        title="Upload Customer Dataset",
        subtitle="Import any CSV or Excel customer table, map columns, persist to SQLite, and retrain ML models instantly",
    )

    meta = get_active_dataset_meta()
    st.info(
        f"**Active Dataset:** {meta.get('dataset_name')} • **{meta.get('row_count', 0):,} rows** • Uploaded by `{meta.get('uploaded_by')}`"
    )

    c_up, c_reset = st.columns([2.2, 1.0])
    with c_up:
        uploaded = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])
    with c_reset:
        st.write("")
        if st.button("↺ Reset to Sample Dataset (285)", use_container_width=True):
            sample = ensure_sample_csv(SAMPLE_CSV_PATH, n_accounts=285)
            save_customers_df(sample, "Sample B2B SaaS Portfolio (285 accounts)", user["email"])
            st.cache_data.clear()
            st.success("Restored default 285-account sample dataset!")
            st.rerun()

    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                raw = pd.read_csv(uploaded)
            else:
                raw = pd.read_excel(uploaded)
        except Exception as exc:
            st.error(f"Could not read file: {exc}")
            return

        with st.container(border=True):
            st.markdown(f"**Preview: {uploaded.name}** ({len(raw):,} rows × {len(raw.columns)} columns)")
            st.dataframe(raw.head(8), use_container_width=True)

        cols = ["<None>"] + raw.columns.tolist()

        def _auto_match(candidates: list[str]) -> int:
            lower_cols = [c.lower() for c in raw.columns]
            for cand in candidates:
                for i, lc in enumerate(lower_cols):
                    if cand in lc:
                        return i + 1
            return 0

        with st.container(border=True):
            st.markdown("**Smart Column Mapping** (auto-detected where possible — adjust if needed)")
            m1, m2, m3 = st.columns(3)
            cmap = {}
            with m1:
                cmap["account_id"] = st.selectbox("Account ID", cols, index=_auto_match(["account_id", "customer_id", "id"]))
                cmap["account_name"] = st.selectbox("Account Name", cols, index=_auto_match(["account_name", "company", "name"]))
                cmap["segment"] = st.selectbox("Segment", cols, index=_auto_match(["segment", "type", "size"]))
                cmap["tier"] = st.selectbox("Tier / Plan", cols, index=_auto_match(["tier", "plan"]))
                cmap["arr"] = st.selectbox("ARR / Revenue", cols, index=_auto_match(["arr", "revenue", "mrr", "value"]))
            with m2:
                cmap["health_score"] = st.selectbox("Health Score (0-100)", cols, index=_auto_match(["health", "score"]))
                cmap["usage_trend_pct"] = st.selectbox("Usage Trend (%)", cols, index=_auto_match(["usage_trend", "trend", "growth"]))
                cmap["nps_score"] = st.selectbox("NPS Score", cols, index=_auto_match(["nps", "satisfaction"]))
                cmap["seat_utilization_pct"] = st.selectbox("Seat Utilization (%)", cols, index=_auto_match(["utilization", "seat"]))
                cmap["feature_adoption_score"] = st.selectbox("Feature Adoption", cols, index=_auto_match(["adoption"]))
            with m3:
                cmap["support_tickets_90d"] = st.selectbox("Support Tickets", cols, index=_auto_match(["ticket", "support"]))
                cmap["days_to_renewal"] = st.selectbox("Days to Renewal", cols, index=_auto_match(["renewal", "days"]))
                cmap["tenure_months"] = st.selectbox("Tenure (Months)", cols, index=_auto_match(["tenure", "month"]))
                cmap["cohort_month"] = st.selectbox("Cohort Month", cols, index=_auto_match(["cohort"]))
                cmap["churned"] = st.selectbox("Target: Churned (0/1 or Yes/No)", cols, index=_auto_match(["churn", "attrition"]))

            if st.button("🚀 Ingest Dataset & Retrain Models", type="primary"):
                normalized = normalize_uploaded_dataset(raw, cmap)
                save_customers_df(normalized, uploaded.name, user["email"])
                st.cache_data.clear()
                st.success(f"Loaded {len(normalized):,} accounts into SQLite and retrained Sentinel ML models!")
                st.rerun()


# ---------------------------------------------------------------------------
# App Router
# ---------------------------------------------------------------------------


def main() -> None:
    if not st.session_state.authenticated or not st.session_state.user:
        render_auth_screen()
        return

    user = st.session_state.user
    page = render_sidebar(user)

    stamp = get_dataset_stamp()
    bundle, seg_summary, _ = load_and_score_data(stamp)
    trend_df = load_monthly_metrics()

    if page == "Churn Detector":
        page_churn_detector(bundle, trend_df, user)
    elif page == "Dashboard":
        page_dashboard(bundle, seg_summary, trend_df)
    elif page == "Customer 360":
        page_customer_360(bundle)
    elif page == "Segmentation":
        page_segmentation(bundle)
    elif page == "NRR & CLV Forecast":
        page_forecast(bundle)
    elif page == "Cohort Analysis":
        page_cohorts(bundle)
    elif page == "NPS & Health":
        page_nps_health(bundle)
    elif page == "SQL Studio":
        page_sql_studio()
    elif page == "Playbook Recommender":
        page_playbooks(bundle)
    elif page == "Campaign Builder":
        page_campaigns(bundle, user)
    elif page == "Executive Report":
        page_executive_report(bundle, seg_summary, user)
    elif page == "Upload Dataset":
        page_upload_dataset(user)
    else:
        page_churn_detector(bundle, trend_df, user)


if __name__ == "__main__":
    main()
