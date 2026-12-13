import os
import streamlit as st
from workflow import execute_agent, get_available_models

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="AI Travel Workflow Visualizer",
    page_icon="✈️",
    layout="wide",
)

# --- SESSION STATE INITIALIZATION ---
DEFAULT_STATE = {
    "stage": 0,  # 0: Idle, 2: Review Ready, 4: Completed
    "trip_input": "",
    "scout_res": None,
    "architect_res": None,
    "logistics_res": None,
    "approved_itinerary": "",
}
for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_workflow():
    for k, v in DEFAULT_STATE.items():
        st.session_state[k] = v


# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Workflow Config")
    default_key = ""
    try:
        if "GROQ_API_KEY" in st.secrets:
            default_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", default_key),
        help="Get a free key from https://console.groq.com",
    )

    available_models = (
        get_available_models(api_key)
        if api_key.strip()
        else ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"]
    )
    model = st.selectbox("Groq Model (Live from your key)", available_models, index=0)
    temperature = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.4, 0.1)

    st.divider()
    if st.button("🔄 Reset Pipeline", use_container_width=True):
        reset_workflow()
        st.rerun()

    st.caption(
        "**Architecture:**\n"
        "• `app.py`: UI & State Machine\n"
        "• `workflow.py`: Groq Agent Chain\n"
        "• `requirements.txt`: Dependencies"
    )

# --- HEADER & VISUAL PIPELINE TRACKER ---
st.title("✈️ Multi-Agent AI Travel Workflow")
st.caption("Transparent Chained Groq Pipeline: Constraint Scout → Route Architect → Human Gate → Logistics Specialist")

stage = st.session_state.stage
p1, p2, p3, p4 = st.columns(4)
with p1:
    st.info("✅ **1. Constraint Scout**" if stage >= 2 else "⏳ **1. Constraint Scout**")
with p2:
    st.info("✅ **2. Route Architect**" if stage >= 2 else "⏳ **2. Route Architect**")
with p3:
    if stage == 2:
        st.warning("✍️ **3. Human Review (Active)**")
    elif stage >= 4:
        st.info("✅ **3. Human Approved**")
    else:
        st.info("⏸️ **3. Human Gate**")
with p4:
    st.success("✅ **4. Logistics Pack**" if stage >= 4 else "⏳ **4. Logistics Pack**")

st.divider()

if not api_key.strip():
    st.warning("👈 Please enter your **Groq API Key** in the sidebar to activate the pipeline.")
    st.stop()

# --- STEP 0: USER INPUT ---
trip_query = st.text_area(
    "Step 0: Describe your trip idea",
    value=st.session_state.trip_input,
    placeholder="Example: 5-day autumn trip to Skardu and Hunza for 2 friends on a mid-range budget, focused on scenic landscapes, photography, and local food.",
    height=90,
)

if st.button("🚀 Run AI Workflow (Agents 1 & 2)", type="primary", disabled=not trip_query.strip()):
    st.session_state.trip_input = trip_query
    st.session_state.logistics_res = None

    try:
        with st.status("Executing Multi-Agent Travel Pipeline...", expanded=True) as status:
            st.write("🧭 **Agent 1 (Constraint Scout)** analyzing destination, budget, and season...")
            scout_res = execute_agent(api_key, model, "scout", trip_query, temperature)
            st.session_state.scout_res = scout_res

            st.write("🗺️ **Agent 2 (Route Architect)** building a non-backtracking day-by-day route...")
            architect_res = execute_agent(
                api_key,
                model,
                "architect",
                f"Original Request: {trip_query}\n\nExtracted Constraints:\n{scout_res.output}",
                temperature,
            )
            st.session_state.architect_res = architect_res
            st.session_state.approved_itinerary = architect_res.output
            st.session_state.stage = 2

            status.update(label="Agents 1 & 2 Complete — Paused at Human Review Gate", state="complete")
        st.rerun()
    except RuntimeError as err:
        st.error(str(err))

# --- DISPLAY AGENTS 1 & 2 OUTPUTS ---
if st.session_state.stage >= 2 and st.session_state.scout_res and st.session_state.architect_res:
    s_res = st.session_state.scout_res
    a_res = st.session_state.architect_res

    col1, col2 = st.columns([1, 1.35])

    with col1:
        st.subheader("🧭 Agent 1: Constraint Scout")
        st.caption(f"⏱️ {s_res.latency_sec}s  |  🪙 {s_res.tokens_used} tokens")
        st.info(s_res.output)

    with col2:
        st.subheader("🗺️ Agent 2: Route Architect")
        st.caption(f"⏱️ {a_res.latency_sec}s  |  🪙 {a_res.tokens_used} tokens")
        st.success(a_res.output)

    # --- STEP 3: HUMAN-IN-THE-LOOP CHECKPOINT ---
    st.divider()
    st.subheader("✍️ Step 3: Human-in-the-Loop Checkpoint")
    st.write("Inspect or edit the itinerary below before passing it to **Agent 3 (Logistics & Budget Specialist)**.")

    edited_plan = st.text_area(
        "Editable Draft Itinerary:",
        value=st.session_state.approved_itinerary,
        height=220,
    )

    if st.button("✅ Approve Itinerary & Run Agent 3", type="primary"):
        st.session_state.approved_itinerary = edited_plan
        try:
            with st.spinner("🎒 Agent 3 calculating packing list, local transit tips & daily budget..."):
                l_res = execute_agent(
                    api_key,
                    model,
                    "logistics",
                    f"Original Trip Goal: {st.session_state.trip_input}\n\nHuman-Approved Itinerary:\n{edited_plan}",
                    temperature,
                )
                st.session_state.logistics_res = l_res
                st.session_state.stage = 4
            st.rerun()
        except RuntimeError as err:
            st.error(str(err))

# --- STEP 4: FINAL DELIVERABLE & EXPORT ---
if st.session_state.stage == 4 and st.session_state.logistics_res:
    l_res = st.session_state.logistics_res
    s_res = st.session_state.scout_res
    a_res = st.session_state.architect_res

    st.divider()
    st.subheader("🎒 Agent 3: Final Logistics & Budget Pack")

    total_time = round(s_res.latency_sec + a_res.latency_sec + l_res.latency_sec, 2)
    total_tokens = s_res.tokens_used + a_res.tokens_used + l_res.tokens_used

    m1, m2, m3 = st.columns(3)
    m1.metric("Agent 3 Latency", f"{l_res.latency_sec}s")
    m2.metric("Total Pipeline Time", f"{total_time}s")
    m3.metric("Total Groq Tokens", f"{total_tokens}")

    st.markdown(l_res.output)

    full_markdown = (
        f"# ✈️ AI-Generated Travel Plan\n\n"
        f"**Prompt:** {st.session_state.trip_input}\n\n"
        f"## 1. Trip Constraints (Agent 1)\n{s_res.output}\n\n"
        f"## 2. Approved Itinerary (Agent 2 + Human Review)\n{st.session_state.approved_itinerary}\n\n"
        f"## 3. Packing, Transit & Budget (Agent 3)\n{l_res.output}\n"
    )

    st.download_button(
        label="📥 Download Complete Travel Plan (.md)",
        data=full_markdown,
        file_name="ai_travel_workflow_plan.md",
        mime="text/markdown",
    )
