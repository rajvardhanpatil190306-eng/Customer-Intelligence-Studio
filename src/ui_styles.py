"""Modern B2B SaaS CSS styles inspired by the uploaded reference dashboard."""

from __future__ import annotations

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg-main: #FFFFFF;
    --bg-canvas: #F8FAFC;
    --border-light: #E5E7EB;
    --border-subtle: #EDF2F7;
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;
    --brand-blue: #2563EB;
    --brand-blue-soft: #EFF6FF;
    --brand-purple: #7C3AED;
    --brand-indigo: #4F46E5;
    --danger-bg: #FEF2F2;
    --danger-border: #FECACA;
    --danger-text: #7F1D1D;
    --success: #16A34A;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* Main workspace background */
.stApp {
    background-color: #FFFFFF;
}

/* Hide default Streamlit chrome neatly */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(255,255,255,0.85);
    border-bottom: 1px solid #F1F5F9;
    height: 2.6rem;
}

.block-container {
    padding-top: 3.2rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
}

/* Crisp White Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E5E7EB !important;
    width: 248px !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.1rem;
    padding-left: 0.75rem;
    padding-right: 0.75rem;
}

/* Sidebar group labels */
.nav-section-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 0.55rem 0.55rem 0.18rem 0.55rem;
    display: flex;
    align-items: center;
    gap: 6px;
}

/* Style sidebar nav buttons like crisp SaaS menu items */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left !important;
    justify-content: flex-start !important;
    background: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.26rem 0.62rem !important;
    margin-bottom: 0px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    color: #334155 !important;
    box-shadow: none !important;
    min-height: 2rem !important;
    transition: all 0.15s ease !important;
}

/* Tighten Streamlit element vertical gap inside sidebar */
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.22rem !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: #F1F5F9 !important;
    color: #0F172A !important;
}

/* Active sidebar item (rendered via primary type) */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #EBF3FE !important;
    color: #1E40AF !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}

/* Breadcrumb trail */
.cis-breadcrumb {
    font-size: 0.78rem;
    color: #64748B;
    margin-bottom: 0.3rem;
    font-weight: 500;
}
.cis-breadcrumb span.current {
    color: #334155;
    font-weight: 600;
}

/* Page header */
.cis-title-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 0.15rem;
}
.cis-page-title {
    font-size: 1.7rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.2;
}
.cis-agent-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.72rem;
    font-weight: 600;
    color: #475569;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    padding: 2px 9px;
    border-radius: 999px;
}
.cis-subtitle {
    font-size: 0.87rem;
    color: #64748B;
    margin-bottom: 1.0rem;
}

/* Primary action buttons inside main canvas (targeted via Streamlit .st-key-* classes) */
.st-key-btn_explain_drivers button {
    background: linear-gradient(90deg, #7C3AED 0%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    padding: 0.5rem 1.05rem !important;
    box-shadow: 0 2px 6px rgba(124, 58, 237, 0.25) !important;
}
.st-key-btn_explain_drivers button:hover {
    opacity: 0.94 !important;
    transform: translateY(-1px);
}

.st-key-btn_create_campaign button {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    padding: 0.45rem 0.9rem !important;
    box-shadow: 0 1px 3px rgba(37, 99, 235, 0.25) !important;
}
.st-key-btn_create_campaign button:hover {
    background: #1D4ED8 !important;
}

/* Secondary outline buttons */
.toolbar-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 0.6rem 0.8rem 0.2rem 0.8rem;
    margin-bottom: 0.95rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}

/* Rose Sentinel AI Banner */
.sentinel-banner {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-radius: 10px;
    padding: 0.82rem 1.05rem;
    margin: 0.8rem 0 1.1rem 0;
    font-size: 0.84rem;
    line-height: 1.5;
    color: #1E293B;
    display: flex;
    align-items: flex-start;
    gap: 10px;
}
.sentinel-banner .icon {
    color: #475569;
    font-size: 1rem;
    margin-top: 1px;
    flex-shrink: 0;
}
.sentinel-banner strong {
    color: #0F172A;
    font-weight: 600;
}

/* KPI Metric Cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    height: 100%;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.kpi-card:hover {
    border-color: #CBD5E1;
    box-shadow: 0 4px 10px rgba(15, 23, 42, 0.05);
}
.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.55rem;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: #475569;
}
.kpi-icon {
    color: #94A3B8;
    font-size: 0.95rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.025em;
    line-height: 1.15;
    margin-bottom: 0.3rem;
}
.kpi-sub {
    font-size: 0.74rem;
    color: #94A3B8;
    font-weight: 500;
}
.kpi-delta-good {
    font-size: 0.74rem;
    color: #16A34A;
    font-weight: 600;
}
.kpi-delta-bad {
    font-size: 0.74rem;
    color: #DC2626;
    font-weight: 600;
}

/* Chart container card title */
.chart-card-title {
    font-size: 1.05rem;
    font-weight: 650;
    color: #0F172A;
    margin-bottom: 0.35rem;
    letter-spacing: -0.01em;
}

/* Bordered Streamlit container cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #E5E7EB !important;
    border-radius: 12px !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}

/* Sidebar logo header */
.brand-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.25rem 0.5rem 0.95rem 0.5rem;
    border-bottom: 1px solid #F1F5F9;
    margin-bottom: 0.5rem;
}
.brand-wordmark {
    font-size: 1.18rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.03em;
    line-height: 1;
}
.brand-sub {
    font-size: 0.66rem;
    color: #64748B;
    font-weight: 500;
    margin-top: 2px;
}

/* Sidebar user card */
.user-chip {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.6rem 0.7rem;
    margin-top: 0.8rem;
    margin-bottom: 0.45rem;
}
.user-chip-name {
    font-size: 0.82rem;
    font-weight: 600;
    color: #0F172A;
}
.user-chip-email {
    font-size: 0.71rem;
    color: #64748B;
    word-break: break-all;
}

/* Pill badges */
.insight-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-left: 4px solid #2563EB;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.75rem;
}
.insight-card.high { border-left-color: #EF4444; }
.insight-card.medium { border-left-color: #EAB308; }
.insight-card.positive { border-left-color: #22C55E; }
.insight-tag {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 0.25rem;
}
.insight-title {
    font-size: 0.95rem;
    font-weight: 650;
    color: #0F172A;
    margin-bottom: 0.25rem;
}
.insight-body {
    font-size: 0.82rem;
    color: #475569;
    line-height: 1.45;
}

/* Login screen styling */
.login-shell-bg {
    background: linear-gradient(135deg, #FF5F6D 0%, #FFC371 100%);
    padding: 28px;
    border-radius: 22px;
    box-shadow: 0 20px 45px rgba(15, 23, 42, 0.14);
}
.login-feature-list {
    margin-top: 1.4rem;
    display: flex;
    flex-direction: column;
    gap: 0.72rem;
}
.login-feature-item {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 0.86rem;
    color: #334155;
    font-weight: 500;
}
.login-dot {
    width: 24px;
    height: 24px;
    border-radius: 7px;
    background: #EFF6FF;
    color: #2563EB;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.78rem;
    font-weight: 700;
    flex-shrink: 0;
}
.demo-cred-box {
    background: #F8FAFC;
    border: 1px dashed #CBD5E1;
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
    font-size: 0.78rem;
    color: #334155;
    margin-top: 0.75rem;
}
.demo-cred-box code {
    background: #E2E8F0;
    color: #0F172A;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 0.76rem;
}
</style>
"""

LOGO_SVG = '<svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;"><defs><linearGradient id="cisDiamond1" x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#38BDF8"/><stop offset="50%" stop-color="#2563EB"/><stop offset="100%" stop-color="#1E3A8A"/></linearGradient><linearGradient id="cisDiamond2" x1="32" y1="0" x2="0" y2="32" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#60A5FA"/><stop offset="100%" stop-color="#4F46E5"/></linearGradient></defs><polygon points="16,2 30,16 16,30 2,16" fill="url(#cisDiamond1)"/><polygon points="16,2 24,16 16,30 8,16" fill="url(#cisDiamond2)" opacity="0.65"/><polygon points="16,8 22,16 16,24 10,16" fill="#FFFFFF" opacity="0.22"/></svg>'

SHIELD_SVG = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#1E3A8A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;flex-shrink:0;"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" fill="#EFF6FF"/></svg>'
