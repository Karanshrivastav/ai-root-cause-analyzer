"""
dashboard/app.py
-----------------
Streamlit-based dashboard for the AI Root Cause Analyzer.

Features:
  - Paste raw log text and submit for analysis
  - Add optional metric data points
  - Display structured analysis results
  - Browse the past incident knowledge base
  - Run pre-built failure scenario demos
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import httpx
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_URL = f"{API_BASE}/api/v1"

st.set_page_config(
    page_title="AI Root Cause Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_data(ttl=30)
def get_health() -> dict:
    try:
        resp = httpx.get(f"{API_URL}/health", timeout=5)
        return resp.json()
    except Exception as e:
        return {"status": "unreachable", "error": str(e)}


@st.cache_data(ttl=60)
def get_scenarios() -> dict:
    try:
        resp = httpx.get(f"{API_URL}/scenarios", timeout=5)
        return resp.json().get("scenarios", {})
    except Exception:
        return {}


def run_analysis(payload: dict) -> dict | None:
    try:
        with st.spinner("🤖  Analysing logs with AI…"):
            resp = httpx.post(f"{API_URL}/analyze", json=payload, timeout=120)
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"API Error {resp.status_code}: {resp.text}")
            return None
    except httpx.ConnectError:
        st.error(f"Cannot connect to API at {API_URL}. Is the server running?")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def run_demo_analysis(scenario: str) -> dict | None:
    try:
        with st.spinner(f"🤖  Running demo: {scenario}…"):
            resp = httpx.post(
                f"{API_URL}/analyze/demo",
                params={"scenario": scenario},
                timeout=120,
            )
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"API Error {resp.status_code}: {resp.text}")
            return None
    except httpx.ConnectError:
        st.error(f"Cannot connect to API at {API_URL}.")
        return None
    except Exception as e:
        st.error(f"Error: {e}")
        return None


def get_incidents() -> list:
    try:
        resp = httpx.get(f"{API_URL}/incidents", timeout=10)
        return resp.json().get("incidents", [])
    except Exception:
        return []


def severity_color(sev: str) -> str:
    return {
        "CRITICAL": "🔴",
        "HIGH": "🟠",
        "MEDIUM": "🟡",
        "LOW": "🟢",
    }.get(sev.upper(), "⚪")


def confidence_badge(conf: str) -> str:
    return {"HIGH": "✅ HIGH", "MEDIUM": "⚠️ MEDIUM", "LOW": "❓ LOW"}.get(
        conf.upper(), conf
    )


# ---------------------------------------------------------------------------
# Sidebar — health status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🔍 AI Root Cause Analyzer")
    st.markdown("---")

    health = get_health()
    status = health.get("status", "unknown")

    if status == "ok":
        st.success(f"API: ✅ Online (v{health.get('version', '?')})")
    else:
        st.error(f"API: ❌ {status}")

    es_ok = health.get("elasticsearch_reachable", False)
    chroma_ok = health.get("chromadb_reachable", False)

    st.markdown(f"{'✅' if es_ok else '❌'} Elasticsearch")
    st.markdown(f"{'✅' if chroma_ok else '❌'} ChromaDB (RAG)")

    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio(
        "",
        ["🔎 Analyze Logs", "🎭 Demo Scenarios", "📚 Knowledge Base"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(f"API: `{API_URL}`")
    if st.button("🔄 Refresh"):
        st.cache_data.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Page: Analyze Logs
# ---------------------------------------------------------------------------

if page == "🔎 Analyze Logs":
    st.title("🔎 Root Cause Analysis")
    st.markdown(
        "Paste your log output below, optionally add metric data, "
        "and let the AI identify the root cause and suggest fixes."
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        logs = st.text_area(
            "📋 Log Output",
            height=300,
            placeholder=(
                "2024-05-01T10:03:00 ERROR [payment] DB connection timeout\n"
                "2024-05-01T10:03:01 CRITICAL [payment] Max retries exceeded\n"
                "2024-05-01T10:03:02 EXCEPTION [payment] java.lang.RuntimeException"
            ),
            help="Paste raw log lines. The system will filter to relevant ERROR/CRITICAL lines.",
        )

    with col2:
        service = st.text_input(
            "🏷️ Service Name",
            placeholder="payment-service",
            help="Optional service / application name for context.",
        )
        time_window = st.slider(
            "⏱️ Time Window (minutes)",
            min_value=5,
            max_value=1440,
            value=60,
            step=5,
            help="How far back the logs were collected from.",
        )
        use_mock = st.checkbox(
            "Add Mock ES Logs",
            value=False,
            help="Supplement with synthetic Elasticsearch logs for richer analysis.",
        )

    # Optional metrics
    with st.expander("📊 Add Metric Anomalies (optional)"):
        st.markdown(
            "Add metric data points to supplement the log analysis. "
            "Format: one metric per line as `name=value`"
        )
        metrics_text = st.text_area(
            "Metrics",
            placeholder="cpu_usage_percent=95.0\nmemory_used_percent=88.5\nerror_rate_percent=12.3",
            height=120,
        )

    # Build metrics list
    metrics = []
    if metrics_text.strip():
        for line in metrics_text.strip().splitlines():
            if "=" in line:
                try:
                    name, val = line.strip().split("=", 1)
                    metrics.append({
                        "name": name.strip(),
                        "value": float(val.strip()),
                        "timestamp": datetime.utcnow().isoformat(),
                    })
                except ValueError:
                    st.warning(f"Skipping invalid metric line: `{line}`")

    analyze_btn = st.button("🚀 Analyze", type="primary", disabled=not logs.strip())

    if analyze_btn and logs.strip():
        payload = {
            "logs": logs,
            "metrics": metrics,
            "service": service or None,
            "time_window_minutes": time_window,
            "use_mock_es": use_mock,
        }

        result = run_analysis(payload)

        if result:
            st.markdown("---")
            st.markdown("## 📊 Analysis Results")

            analysis = result.get("analysis", {})

            # ── Key metrics row ───────────────────────────────────────────────
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Confidence", confidence_badge(analysis.get("confidence", "?")))
            m2.metric("Log Lines Analysed", result.get("filtered_log_lines", 0))
            m3.metric("Anomalies Detected", len(result.get("anomalies_detected", [])))
            m4.metric("Similar Incidents", len(result.get("similar_incidents", [])))

            # ── Root Cause ────────────────────────────────────────────────────
            st.markdown("### 🎯 Root Cause")
            st.error(analysis.get("root_cause", "Unknown"))

            # ── Evidence ──────────────────────────────────────────────────────
            st.markdown("### 🔍 Supporting Evidence")
            st.info(analysis.get("evidence", "No evidence provided"))

            # ── Suggested Fixes ───────────────────────────────────────────────
            st.markdown("### 🛠️ Suggested Fixes")
            fixes = analysis.get("suggested_fixes", [])
            for i, fix in enumerate(fixes, 1):
                st.markdown(f"**{i}.** {fix}")

            # ── Anomalies ─────────────────────────────────────────────────────
            anomalies = result.get("anomalies_detected", [])
            if anomalies:
                st.markdown("### 📈 Metric Anomalies")
                for a in anomalies:
                    badge = severity_color(a.get("severity", ""))
                    st.markdown(
                        f"{badge} **{a['metric_name']}**: {a['description']}"
                    )

            # ── Similar Incidents ─────────────────────────────────────────────
            similar = result.get("similar_incidents", [])
            if similar:
                st.markdown("### 🗂️ Similar Past Incidents")
                for si in similar:
                    inc = si.get("incident", {})
                    score = si.get("similarity_score", 0)
                    with st.expander(
                        f"{severity_color(inc.get('severity', 'LOW'))} "
                        f"{inc.get('title', 'Unknown')} — {score:.0%} match"
                    ):
                        st.markdown(f"**Root Cause:** {inc.get('root_cause', '')}")
                        st.markdown(f"**Fix Applied:** {inc.get('fix_applied', '')}")
                        tags = inc.get("tags", [])
                        if tags:
                            st.markdown(f"**Tags:** {', '.join(tags)}")

            # ── Raw JSON ──────────────────────────────────────────────────────
            with st.expander("📄 Raw JSON Response"):
                st.json(result)

            # ── Performance ───────────────────────────────────────────────────
            ms = result.get("processing_time_ms")
            model = result.get("model_used")
            if ms or model:
                st.caption(
                    f"⚡ Processed in {ms:.0f}ms using {model}"
                    if ms and model
                    else f"Model: {model or '?'}"
                )


# ---------------------------------------------------------------------------
# Page: Demo Scenarios
# ---------------------------------------------------------------------------

elif page == "🎭 Demo Scenarios":
    st.title("🎭 Demo Failure Scenarios")
    st.markdown(
        "Run the analysis pipeline on built-in failure scenarios without needing real logs. "
        "Each scenario simulates a realistic production incident."
    )

    scenarios = get_scenarios()
    if not scenarios:
        st.warning("Could not load scenarios. Is the API running?")
    else:
        cols = st.columns(min(len(scenarios), 3))
        selected_scenario = st.selectbox(
            "Choose a failure scenario:",
            list(scenarios.keys()),
            format_func=lambda k: f"{k} — {scenarios[k]}",
        )

        st.markdown(f"**Scenario:** `{selected_scenario}`")
        st.markdown(f"**Description:** {scenarios[selected_scenario]}")

        if st.button("▶️ Run Demo Analysis", type="primary"):
            result = run_demo_analysis(selected_scenario)
            if result:
                analysis = result.get("analysis", {})
                st.markdown("---")
                st.markdown("## 📊 Demo Analysis Results")

                st.error(f"**Root Cause:** {analysis.get('root_cause', 'Unknown')}")
                st.info(f"**Evidence:** {analysis.get('evidence', '')}")

                st.markdown("### 🛠️ Suggested Fixes")
                for i, fix in enumerate(analysis.get("suggested_fixes", []), 1):
                    st.markdown(f"**{i}.** {fix}")

                with st.expander("📄 Full JSON Response"):
                    st.json(result)


# ---------------------------------------------------------------------------
# Page: Knowledge Base
# ---------------------------------------------------------------------------

elif page == "📚 Knowledge Base":
    st.title("📚 Incident Knowledge Base")
    st.markdown(
        "Past incidents stored in ChromaDB, used for RAG-based context in analyses."
    )

    incidents = get_incidents()

    if not incidents:
        st.info(
            "No incidents in the knowledge base yet. "
            "Run `python scripts/ingest_incidents.py` to populate it."
        )
    else:
        st.metric("Total Incidents", len(incidents))
        st.markdown("---")

        # Filter
        services = sorted({inc.get("service", "") for inc in incidents if inc.get("service")})
        if services:
            filter_service = st.selectbox(
                "Filter by service:", ["All"] + services
            )
        else:
            filter_service = "All"

        severities = ["All", "CRITICAL", "HIGH", "MEDIUM", "LOW"]
        filter_severity = st.selectbox("Filter by severity:", severities)

        filtered = incidents
        if filter_service != "All":
            filtered = [i for i in filtered if i.get("service") == filter_service]
        if filter_severity != "All":
            filtered = [i for i in filtered if i.get("severity") == filter_severity]

        st.markdown(f"Showing **{len(filtered)}** of {len(incidents)} incidents")

        for inc in filtered:
            sev = inc.get("severity", "MEDIUM")
            badge = severity_color(sev)
            with st.expander(f"{badge} [{sev}] {inc.get('title', 'Unknown')}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**Service:** {inc.get('service', 'N/A')}")
                    st.markdown(f"**Root Cause:** {inc.get('root_cause', 'N/A')}")
                    st.markdown(f"**Fix Applied:** {inc.get('fix_applied', 'N/A')}")
                with col2:
                    st.markdown(f"**Description:** {inc.get('description', 'N/A')}")
                    tags = inc.get("tags", [])
                    if tags:
                        tag_str = " ".join([f"`{t}`" for t in tags])
                        st.markdown(f"**Tags:** {tag_str}")