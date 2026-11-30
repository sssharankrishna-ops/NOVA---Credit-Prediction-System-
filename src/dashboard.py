"""Customer portal for NOVA credit-risk assessments."""

from __future__ import annotations

import os
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import httpx
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
API_URL = os.getenv("NOVA_API_URL", "http://127.0.0.1:8002").rstrip("/")

st.set_page_config(
    page_title="NOVA | Customer Credit Portal",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --navy:#102a43; --blue:#1769aa; --cyan:#32b8b2; --ink:#243b53; --muted:#627d98; --line:#d9e2ec; --surface:#f4f8fb; }
    html, body, [class*="css"] { font-family:'Segoe UI',Arial,sans-serif; color:var(--ink); }
    h1,h2,h3 { font-family:'Segoe UI',Arial,sans-serif; color:var(--navy); letter-spacing:-.025em; }
    .stApp { background:linear-gradient(180deg,#f5f9fc 0%,#ffffff 280px); }
    [data-testid="stSidebar"] { background:#102a43; }
    [data-testid="stSidebar"] * { color:#f0f4f8 !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:.55rem .65rem; border-radius:.6rem; }
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:1rem 1.15rem; border-radius:14px; box-shadow:0 6px 20px #102a4309; }
    [data-testid="stMetricLabel"] { color:var(--muted); font-weight:600; }
    [data-testid="stMetricValue"] { color:var(--navy); font-family:'Manrope',sans-serif; }
    div[data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1.2rem; }
    .nova-brand { font-family:'Segoe UI',Arial,sans-serif; font-size:1.15rem; font-weight:800; letter-spacing:.12em; color:#fff; }
    .nova-kicker { text-transform:uppercase; font-weight:700; font-size:.72rem; color:#1769aa; letter-spacing:.15em; }
    .nova-card { background:#fff; border:1px solid #d9e2ec; border-radius:16px; padding:1.2rem 1.35rem; box-shadow:0 8px 24px #102a4308; height:100%; }
    .nova-card h3 { margin:.15rem 0 .45rem; font-size:1.03rem; }
    .nova-card p { color:#627d98; margin:.2rem 0; line-height:1.55; }
    .nova-banner { background:linear-gradient(120deg,#102a43 0%,#1769aa 68%,#1b8c99 100%); color:#fff; border-radius:20px; padding:1.8rem 2rem; margin:.4rem 0 1.3rem; }
    .nova-banner h1 { color:#fff; font-size:2rem; margin:.35rem 0; }
    .nova-banner p { color:#d9eafd; font-size:1rem; margin:.2rem 0; }
    .nova-pill { display:inline-block; padding:.25rem .65rem; border-radius:99px; background:#e6f6f5; color:#087e79; font-size:.78rem; font-weight:700; }
    .login-wrap { max-width:980px; margin:4vh auto 0; }
    .login-panel { background:#fff; border:1px solid var(--line); border-radius:22px; padding:2rem; box-shadow:0 22px 65px #102a4314; }
    .login-brand { font-family:'Segoe UI',Arial,sans-serif; font-weight:800; color:var(--navy); font-size:1.1rem; letter-spacing:.14em; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_request(
    method: str,
    endpoint: str,
    *,
    payload: dict[str, Any] | None = None,
    authenticated: bool = True,
) -> dict[str, Any]:
    headers = {}
    if authenticated:
        token = st.session_state.get("customer_token")
        if not token:
            raise RuntimeError("Your session has expired. Please sign in again.")
        headers["Authorization"] = f"Bearer {token}"
    response = httpx.request(
        method,
        f"{API_URL}{endpoint}",
        json=payload,
        headers=headers,
        timeout=30.0,
    )
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"{detail} (HTTP {response.status_code})")
    return response.json()


def login_view() -> None:
    st.markdown('<div class="login-wrap">', unsafe_allow_html=True)
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown(
            """
            <div class="nova-banner" style="min-height:410px;display:flex;flex-direction:column;justify-content:center">
              <div class="nova-kicker" style="color:#a7f3ed">Your financial picture, clearly</div>
              <h1>Credit insights built around you.</h1>
              <p>Review your assessment, understand what the model considered, and keep track of your history in one secure customer space.</p>
              <p style="margin-top:1.4rem"><span class="nova-pill">Private customer portal</span></p>
            </div>
            <div class="nova-card"><h3>Decision support, not a decision</h3><p>NOVA provides an estimated risk indicator for information only. It does not approve, decline, or offer credit.</p></div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown('<div class="login-panel">', unsafe_allow_html=True)
        st.markdown('<div class="login-brand">NOVA <span style="color:#32b8b2">/</span> CUSTOMER</div>', unsafe_allow_html=True)
        st.markdown("### Welcome")
        st.caption("Sign in to your account or create a customer profile.")
        customer_sign_in, admin_sign_in, create_account = st.tabs(
            ["Customer sign in", "Administrator", "Create account"]
        )

        with customer_sign_in:
            with st.form("customer_sign_in"):
                email = st.text_input("Email address", autocomplete="email")
                password = st.text_input("Password", type="password", autocomplete="current-password")
                submitted = st.form_submit_button("Sign in securely", use_container_width=True)
            if submitted:
                authenticate(email, password, "customer")

        with admin_sign_in:
            st.caption("Administrator access is restricted to configured operator accounts.")
            with st.form("admin_sign_in"):
                admin_email = st.text_input("Administrator email", autocomplete="username")
                admin_password = st.text_input(
                    "Administrator password",
                    type="password",
                    autocomplete="current-password",
                )
                admin_submitted = st.form_submit_button(
                    "Open administrator console",
                    use_container_width=True,
                )
            if admin_submitted:
                authenticate(admin_email, admin_password, "admin")

        with create_account:
            with st.form("customer_registration"):
                display_name = st.text_input("Full name", autocomplete="name")
                new_email = st.text_input("Email address", autocomplete="email", key="register_email")
                new_password = st.text_input("Create password", type="password", autocomplete="new-password")
                confirm_password = st.text_input("Confirm password", type="password", autocomplete="new-password")
                accepted = st.checkbox("I understand this is a decision-support prototype.")
                registered = st.form_submit_button("Create customer account", use_container_width=True)
            if registered:
                if new_password != confirm_password:
                    st.error("The passwords do not match.")
                elif not accepted:
                    st.error("Please acknowledge the prototype disclosure to continue.")
                else:
                    try:
                        result = api_request(
                            "POST",
                            "/auth/register",
                            payload={
                                "display_name": display_name,
                                "email": new_email,
                                "password": new_password,
                            },
                            authenticated=False,
                        )
                    except (httpx.HTTPError, RuntimeError) as error:
                        st.error(f"Could not create account: {error}")
                    else:
                        st.session_state.customer_token = result["access_token"]
                        st.session_state.customer = result["customer"]
                        st.rerun()

        st.caption("Passwords are stored as one-way hashes. Use a unique password for this portal.")
        st.markdown("</div></div>", unsafe_allow_html=True)


def authenticate(email: str, password: str, expected_role: str) -> None:
    try:
        result = api_request(
            "POST",
            "/auth/login",
            payload={"email": email, "password": password},
            authenticated=False,
        )
    except (httpx.HTTPError, RuntimeError) as error:
        st.error(f"Could not sign in: {error}")
        return
    if result["customer"]["role"] != expected_role:
        st.error(f"This account is not authorized for {expected_role} sign-in.")
        return
    st.session_state.customer_token = result["access_token"]
    st.session_state.customer = result["customer"]
    st.rerun()


if "customer_token" not in st.session_state:
    login_view()
    st.stop()

customer = st.session_state.customer
try:
    verified_customer = api_request("GET", "/auth/me")
    st.session_state.customer = verified_customer
    customer = verified_customer
except (httpx.HTTPError, RuntimeError):
    st.session_state.pop("customer_token", None)
    st.session_state.pop("customer", None)
    st.warning("Your sign-in session expired. Please sign in again.")
    st.rerun()

safe_first_name = escape(customer["display_name"].split()[0])
with st.sidebar:
    st.markdown('<div class="nova-brand">NOVA</div>', unsafe_allow_html=True)
    st.caption("ADMIN CONSOLE" if customer["role"] == "admin" else "CUSTOMER CREDIT PORTAL")
    st.divider()
    st.markdown(f"**{customer['display_name']}**")
    st.caption(customer["email"])
    menu = (
        ["Admin overview", "All assessments", "Model performance"]
        if customer["role"] == "admin"
        else ["My overview", "New assessment", "My history", "About your score"]
    )
    section = st.radio("Portal menu", menu, label_visibility="collapsed")
    st.divider()
    st.caption(
        "Cross-customer data access is audited by role."
        if customer["role"] == "admin"
        else "Your assessment information is associated with this account."
    )
    if st.button("Sign out", use_container_width=True):
        st.session_state.pop("customer_token", None)
        st.session_state.pop("customer", None)
        st.rerun()

if customer["role"] == "admin":
    page_heading = "Administrator console"
    page_description = "Portfolio-wide model and customer assessment oversight."
else:
    page_heading = f"Good to see you, {safe_first_name}."
    page_description = "Your private space for credit-risk assessments and clear, understandable results."

st.markdown(
    f"""
    <div class="nova-banner">
      <div class="nova-kicker" style="color:#a7f3ed">{'ADMINISTRATOR CONSOLE' if customer['role'] == 'admin' else 'CUSTOMER CREDIT PORTAL'}</div>
      <h1>{page_heading}</h1>
      <p>{page_description}</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def load_history() -> list[dict[str, Any]]:
    try:
        return api_request("GET", "/risk-history?limit=100").get("records", [])
    except (httpx.HTTPError, RuntimeError) as error:
        st.error(f"Could not load your assessment history: {error}")
        return []


if section == "Admin overview":
    st.markdown('<div class="nova-kicker">PORTFOLIO MONITORING</div>', unsafe_allow_html=True)
    st.header("Administrator overview")
    try:
        overview = api_request("GET", "/admin/overview")
    except (httpx.HTTPError, RuntimeError) as error:
        st.error(f"Could not load portfolio overview: {error}")
    else:
        counts = overview["risk_distribution"]
        metrics = overview.get("model", {}).get("test_metrics", {})
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Customer accounts", f"{overview['total_customers']:,}")
        k2.metric("Saved assessments", f"{overview['total_assessments']:,}")
        avg_pd = overview["average_probability_of_default"]
        k3.metric("Portfolio average PD", f"{avg_pd:.1%}" if avg_pd is not None else "—")
        k4.metric("Selected model", overview.get("model", {}).get("selected_model", "Unavailable").replace("_", " ").title())

        left, right = st.columns([1, 1.4])
        with left:
            st.markdown("#### Risk band distribution")
            if counts:
                chart = px.pie(
                    names=list(counts.keys()),
                    values=list(counts.values()),
                    hole=0.58,
                    color=list(counts.keys()),
                    color_discrete_map={"Low": "#32b8b2", "Medium": "#f0a202", "High": "#d64545"},
                )
                chart.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=340, showlegend=True)
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info("No assessments have been saved.")
        with right:
            st.markdown("#### Holdout model quality")
            q1, q2, q3 = st.columns(3)
            q1.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}" if metrics else "—")
            q2.metric("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}" if metrics else "—")
            q3.metric("Recall", f"{metrics.get('recall', 0):.1%}" if metrics else "—")
            chart_path = ROOT / "models" / "model_evaluation.png"
            if chart_path.exists():
                st.image(str(chart_path), caption="Historical holdout evaluation")
        st.caption("Risk estimates are decision-support outputs. Do not use this prototype as an automated credit decision.")

elif section == "All assessments":
    st.markdown('<div class="nova-kicker">CROSS-CUSTOMER ASSESSMENT REGISTER</div>', unsafe_allow_html=True)
    st.header("All assessments")
    page_size = 100
    total = st.session_state.get("admin_assessment_total", 0)
    max_offset = max(total - 1, 0)
    current_offset = min(st.session_state.get("admin_offset", 0), max_offset)
    try:
        page_data = api_request(
            "GET",
            f"/admin/assessments?limit={page_size}&offset={current_offset}",
        )
    except (httpx.HTTPError, RuntimeError) as error:
        st.error(f"Could not load assessments: {error}")
    else:
        total = page_data["total"]
        st.session_state.admin_assessment_total = total
        st.caption(f"{total:,} total records · Showing {current_offset + 1 if total else 0}–{min(current_offset + page_size, total)}")
        records = page_data["records"]
        if records:
            st.dataframe(
                [
                    {
                        "Date": row["predicted_at"].replace("T", " ")[:16],
                        "Customer": row["customer_name"],
                        "Email": row["customer_email"],
                        "Requested amount": f"${row['loan_amount']:,.0f}" if row["loan_amount"] is not None else "—",
                        "Purpose": row["loan_purpose"] or "—",
                        "Default probability": f"{row['predicted_probability']:.1%}",
                        "Risk": row["risk_category"],
                        "Illustrative ECL": f"${row['ecl']:,.2f}" if row["ecl"] is not None else "—",
                        "Model": row["model_version"],
                    }
                    for row in records
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No assessment records yet.")
        back, forward, _ = st.columns([1, 1, 4])
        if back.button("← Previous", disabled=current_offset == 0):
            st.session_state.admin_offset = max(0, current_offset - page_size)
            st.rerun()
        if forward.button("Next →", disabled=current_offset + page_size >= total):
            st.session_state.admin_offset = current_offset + page_size
            st.rerun()

elif section == "Model performance":
    st.markdown('<div class="nova-kicker">MODEL GOVERNANCE</div>', unsafe_allow_html=True)
    st.header("Model performance")
    try:
        performance = api_request("GET", "/model-performance")
    except (httpx.HTTPError, RuntimeError) as error:
        st.error(f"Could not load model performance: {error}")
    else:
        selected_metrics = performance["test_metrics"]
        a, b, c, d = st.columns(4)
        a.metric("Selected model", performance["selected_model"].replace("_", " ").title())
        b.metric("Holdout ROC-AUC", f"{selected_metrics['roc_auc']:.3f}")
        c.metric("Holdout PR-AUC", f"{selected_metrics['pr_auc']:.3f}")
        d.metric("Holdout recall", f"{selected_metrics['recall']:.1%}")
        comparison = performance.get("validation_results", {})
        if comparison:
            st.markdown("#### Validation comparison")
            st.dataframe(
                [
                    {"Model": name.replace("_", " ").title(), **{key: round(value, 4) for key, value in metrics.items() if key != "training_seconds"}}
                    for name, metrics in comparison.items()
                ],
                use_container_width=True,
                hide_index=True,
            )
        chart_path = ROOT / "models" / "model_evaluation.png"
        if chart_path.exists():
            st.image(str(chart_path), caption="ROC, precision-recall and calibration")
        st.caption("Metrics summarize a historical holdout sample; they are not guarantees for future applications.")

elif section == "My overview":
    st.markdown('<div class="nova-kicker">ACCOUNT SUMMARY</div>', unsafe_allow_html=True)
    st.header("Your overview")
    history = load_history()
    total_assessments = len(history)
    latest = history[0] if history else None
    col1, col2, col3 = st.columns(3)
    col1.metric("Assessments completed", total_assessments)
    col2.metric(
        "Latest estimated default probability",
        f"{latest['predicted_probability']:.1%}" if latest else "Not available",
    )
    col3.metric("Latest risk band", latest["risk_category"] if latest else "No assessments yet")

    st.markdown("### Your recent activity")
    if history:
        activity = history[:5]
        for item in activity:
            date_text = item["predicted_at"].replace("T", " ")[:16]
            st.markdown(
                f"""
                <div class="nova-card" style="margin:.5rem 0;padding:.85rem 1.1rem">
                  <span class="nova-pill">{item['risk_category']} risk</span>
                  <strong style="margin-left:.55rem">{item['predicted_probability']:.1%} estimated PD</strong>
                  <span style="float:right;color:#627d98">{date_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("You do not have any saved assessments yet. Start with **New assessment**.")

    a, b = st.columns(2)
    with a:
        st.markdown(
            '<div class="nova-card"><h3>Understand your result</h3><p>Your probability estimate is grouped into a Low, Medium, or High risk band. It is an informational model output, not a lending decision.</p></div>',
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            '<div class="nova-card"><h3>Information protection</h3><p>Your assessment history is returned only for the customer account currently signed in. Do not enter real personal or financial information into this demonstration.</p></div>',
            unsafe_allow_html=True,
        )

elif section == "New assessment":
    st.markdown('<div class="nova-kicker">PERSONALIZED REVIEW</div>', unsafe_allow_html=True)
    st.header("Start a credit assessment")
    st.write("Enter the information requested below. Fields are used only to generate an estimated risk profile.")
    with st.form("customer_credit_application"):
        st.markdown("#### Loan request")
        c1, c2, c3 = st.columns(3)
        loan_amnt = c1.number_input("Requested amount ($)", min_value=1000.0, value=15000.0, step=500.0)
        term = c1.selectbox("Requested term", ["36 months", "60 months"])
        purpose = c1.selectbox("Loan purpose", ["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "medical", "other"])
        annual_inc = c2.number_input("Annual income ($)", min_value=1000.0, value=60000.0, step=1000.0)
        int_rate = c2.number_input("Interest rate (%)", min_value=0.0, value=12.5, step=0.1)
        installment = c2.number_input("Estimated monthly installment ($)", min_value=0.0, value=416.67, step=10.0)
        dti = c3.number_input("Debt-to-income (%)", min_value=0.0, value=18.0, step=0.5)
        grade = c3.selectbox("Loan grade (if known)", list("ABCDEFG"), index=1)
        verification = c3.selectbox("Income verification", ["Not Verified", "Verified", "Source Verified"])

        st.markdown("#### Credit profile")
        c4, c5, c6 = st.columns(3)
        fico = c4.number_input("FICO range low", min_value=300, max_value=850, value=700)
        emp_length = c4.selectbox("Employment length", ["< 1 year", "1 year", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "8 years", "9 years", "10+ years"])
        home_ownership = c5.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "ANY"])
        revol_util = c5.number_input("Revolving utilization (%)", min_value=0.0, max_value=200.0, value=45.0, step=1.0)
        revol_bal = c6.number_input("Revolving balance ($)", min_value=0.0, value=12000.0, step=500.0)
        open_acc = c6.number_input("Open credit accounts", min_value=0.0, value=10.0, step=1.0)

        st.markdown("#### Credit history")
        c7, c8, c9 = st.columns(3)
        delinq_2yrs = c7.number_input("Delinquencies in past 2 years", min_value=0.0, value=0.0, step=1.0)
        pub_rec = c7.number_input("Public records", min_value=0.0, value=0.0, step=1.0)
        inq_last_6mths = c8.number_input("Credit inquiries in past 6 months", min_value=0.0, value=1.0, step=1.0)
        total_acc = c8.number_input("Total credit accounts", min_value=0.0, value=20.0, step=1.0)
        earliest_cr_line = c9.text_input("Earliest credit line (e.g. Jan-2010)", "Jan-2010")
        state = c9.text_input("State / region code", "CA", max_chars=2)
        issue_d = datetime.now().strftime("%b-%Y")
        submitted = st.form_submit_button("Generate my risk estimate", type="primary", use_container_width=True)

    if submitted:
        application = {
            "loan_amnt": loan_amnt,
            "term": term,
            "int_rate": int_rate,
            "installment": installment,
            "grade": grade,
            "sub_grade": f"{grade}1",
            "emp_length": emp_length,
            "home_ownership": home_ownership,
            "annual_inc": annual_inc,
            "verification_status": verification,
            "issue_d": issue_d,
            "purpose": purpose,
            "addr_state": state.strip().upper(),
            "dti": dti,
            "delinq_2yrs": delinq_2yrs,
            "earliest_cr_line": earliest_cr_line,
            "fico_range_low": fico,
            "fico_range_high": min(fico + 4, 850),
            "inq_last_6mths": inq_last_6mths,
            "open_acc": open_acc,
            "pub_rec": pub_rec,
            "revol_bal": revol_bal,
            "revol_util": revol_util,
            "total_acc": total_acc,
        }
        try:
            result = api_request("POST", "/predict", payload=application)
        except (httpx.HTTPError, RuntimeError) as error:
            st.error(f"We could not complete the assessment: {error}")
        else:
            st.session_state.last_result = result
            st.session_state.last_application = application
            st.success("Your assessment is complete and has been saved to your account.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Estimated probability of default", f"{result['probability_of_default']:.1%}")
            m2.metric("Risk band", result["risk_category"])
            m3.metric("Illustrative expected loss", f"${result['ecl']:,.2f}")
            st.markdown("#### What this result means")
            st.info(result["explanation"])
            st.caption("Expected loss uses an illustrative 45% LGD assumption and is not a quote or confirmed loss estimate.")
            with st.expander("Review the information submitted"):
                st.json(application)

elif section == "My history":
    st.markdown('<div class="nova-kicker">PRIVATE ACCOUNT RECORD</div>', unsafe_allow_html=True)
    st.header("Your assessment history")
    history = load_history()
    if history:
        chart_data = [
            {
                "Date": item["predicted_at"][:10],
                "Estimated PD": item["predicted_probability"],
                "Risk band": item["risk_category"],
            }
            for item in reversed(history)
        ]
        st.plotly_chart(
            px.line(
                chart_data,
                x="Date",
                y="Estimated PD",
                color="Risk band",
                markers=True,
                title="Your assessment trend",
                color_discrete_map={"Low": "#32b8b2", "Medium": "#f0a202", "High": "#d64545"},
            ).update_layout(yaxis_tickformat=".0%", height=350, plot_bgcolor="white"),
            use_container_width=True,
        )
        table_data = [
            {
                "Assessment date": item["predicted_at"].replace("T", " ")[:16],
                "Requested amount": f"${item['loan_amount']:,.0f}" if item.get("loan_amount") is not None else "—",
                "Purpose": item.get("loan_purpose") or "—",
                "Estimated PD": f"{item['predicted_probability']:.1%}",
                "Risk band": item["risk_category"],
                "Illustrative ECL": f"${item['ecl']:,.2f}" if item["ecl"] is not None else "—",
                "Model version": item["model_version"],
            }
            for item in history
        ]
        st.dataframe(table_data, use_container_width=True, hide_index=True)
    else:
        st.info("No assessments are associated with your account yet.")

elif section == "About your score":
    st.markdown('<div class="nova-kicker">TRANSPARENCY & DISCLOSURES</div>', unsafe_allow_html=True)
    st.header("About your score")
    cards = st.columns(3)
    cards[0].markdown('<div class="nova-card"><h3>Probability of default</h3><p>A model-estimated probability of a terminal default outcome based on application information. It is not a guarantee of future performance.</p></div>', unsafe_allow_html=True)
    cards[1].markdown('<div class="nova-card"><h3>Risk bands</h3><p>Low: below 20%. Medium: 20% to below 50%. High: 50% or above. Bands summarize model output; they are not eligibility rules.</p></div>', unsafe_allow_html=True)
    cards[2].markdown('<div class="nova-card"><h3>Expected credit loss</h3><p>The displayed amount is PD × assumed 45% LGD × requested loan amount. It is illustrative, not a regulated accounting estimate or lender quote.</p></div>', unsafe_allow_html=True)

    try:
        performance = api_request("GET", "/model-performance")
        metrics = performance["test_metrics"]
        st.markdown("### Model validation snapshot")
        st.caption("Historical holdout evaluation; it does not guarantee performance on an individual application or future portfolio.")
        p1, p2, p3 = st.columns(3)
        p1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        p2.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
        p3.metric("Recall at 0.5 threshold", f"{metrics['recall']:.1%}")
    except (httpx.HTTPError, RuntimeError, KeyError) as error:
        st.warning(f"Model validation details are temporarily unavailable: {error}")

    st.warning(
        "NOVA is a demonstration decision-support tool, not a lender, credit bureau, "
        "financial adviser, or automated approval/decline system. The model was trained "
        "on historical Lending Club records and may not represent current lending conditions."
    )
