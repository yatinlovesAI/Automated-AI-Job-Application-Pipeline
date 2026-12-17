import os
import uuid
import asyncio
import tempfile
import pandas as pd
import streamlit as st
from main import app as langgraph_app


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AutoJob AI | Career Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F8FAFC;
    color: #1E293B;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

.hero {
    background: linear-gradient(120deg, #EFF6FF, #F5F3FF);
    border: 1px solid #DBEAFE;
    border-radius: 18px;
    padding: 32px;
    margin-bottom: 28px;
}

.hero h1 {
    color: #1E293B;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #64748B;
    font-size: 16px;
}

.section-heading {
    font-size: 22px;
    font-weight: 700;
    color: #1E293B;
    margin-top: 20px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E8F0;
    padding: 18px;
    border-radius: 14px;
}

div.stButton > button,
div.stDownloadButton > button {
    background: #2563EB;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 44px;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: #1D4ED8;
    color: white;
}

.job-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #2563EB;
    border-radius: 12px;
    padding: 22px;
    margin: 15px 0;
}

.info-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 20px;
}

hr {
    border-color: #E2E8F0;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# ⚡ AutoJob AI")
    st.caption("Your Intelligent Career Assistant")

    st.divider()

    st.markdown("### Workflow")

    workflow_steps = [
        "📄 Profile Review",
        "🔍 Live Job Search",
        "🎯 ATS Score Analysis",
        "⏸️ Human Approval",
        "✍️ Resume Generation",
        "📬 Application Status",
        "📊 Application Tracking"
    ]

    for step in workflow_steps:
        st.markdown(f"- {step}")

    st.divider()

    st.info(
        "Upload your resume or enter your skills "
        "to find matching job opportunities."
    )

    st.caption("Built with LangGraph · Groq · Tavily")


# ==========================================
# HERO
# ==========================================

st.markdown("""
<div class="hero">
    <h1>Automated AI Job Application Pipeline ⚡</h1>
    <p>
        Discover relevant jobs, analyze ATS compatibility,
        and generate tailored resumes using a multi-agent AI workflow.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# INPUT SECTION
# ==========================================

st.markdown("## Get Started")
st.write("Provide your resume or manually enter your skills and experience.")

col1, col2 = st.columns(2, gap="large")

with col1:

    with st.container(border=True):

        st.markdown("### 📄 Upload Resume")

        uploaded_file = st.file_uploader(
            "Choose your resume",
            type=["pdf"],
            help="Upload a text-based PDF resume."
        )

        if uploaded_file:
            st.success(f"Uploaded: {uploaded_file.name}")


with col2:

    with st.container(border=True):

        st.markdown("### 💻 Skills & Experience")

        manual_skills = st.text_area(
            "Your professional profile",
            placeholder=(
                "Example: Python, Machine Learning, "
                "LangChain, LangGraph, FastAPI..."
            ),
            height=150
        )


if uploaded_file and manual_skills.strip():
    st.caption(
        "Your current backend prioritizes the uploaded PDF "
        "when both inputs are provided."
    )


# ==========================================
# PIPELINE EXECUTION
# ==========================================

st.markdown("")

run_pipeline = st.button(
    "🚀 Launch AI Job Pipeline",
    type="primary",
    use_container_width=True
)


if run_pipeline:

    if not uploaded_file and not manual_skills.strip():

        st.warning("Please upload a resume or enter your skills.")
        st.stop()

    pdf_path = None

    try:

        # Save uploaded PDF temporarily
        if uploaded_file:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                pdf_path = temp_file.name

        # Unique thread_id so LangGraph can pause & resume
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        # Initial LangGraph state
        initial_state = {
            "user_input": manual_skills.strip() or None,
            "resume_pdf_path": pdf_path,
            "retry_count": 0
        }

        st.markdown("## AI Pipeline Execution")

        with st.status(
            "AI agents are processing your profile...",
            expanded=True
        ) as status:

            st.write("📄 Reviewing candidate profile...")
            st.write("🔍 Searching for relevant job opportunities...")
            st.write("🎯 Evaluating ATS compatibility...")

            result = asyncio.run(
                langgraph_app.ainvoke(initial_state, config=config)
            )

            snapshot = langgraph_app.get_state(config)
            paused_at_approval = "build_resume" in snapshot.next

            status.update(
                label="⏸️ Waiting for your approval!" if paused_at_approval else "Pipeline execution finished!",
                state="complete",
                expanded=False
            )

        # Store results & approval state
        st.session_state["thread_id"] = thread_id
        st.session_state["pipeline_result"] = result
        st.session_state["awaiting_approval"] = paused_at_approval

    except Exception as e:

        st.error(f"Pipeline execution failed: {str(e)}")

    finally:

        # Remove temporary uploaded PDF
        if pdf_path and os.path.exists(pdf_path):
            os.remove(pdf_path)


# ==========================================
# RESULTS & HUMAN-IN-THE-LOOP APPROVAL
# ==========================================

if "pipeline_result" in st.session_state:

    result = st.session_state["pipeline_result"]

    job = result.get("job_details") or {}
    scores = result.get("agent_scores") or {}

    score = scores.get("match_score", 0)
    resume_path = result.get("resume_status")
    app_status = result.get("application_status", "Not Processed")
    tracking_id = result.get("tracking_id", "N/A")
    review_summary = result.get("review_summary", "")
    retry_count = result.get("retry_count", 0)

    st.divider()

    # Human Approval Gate
    if st.session_state.get("awaiting_approval"):
        st.warning(
            "⏸️ **Human Approval Required:** The job below passed the ATS threshold. "
            "Do you want to generate a tailored resume and log this application?"
        )

        approve_col, reject_col = st.columns(2)

        with approve_col:
            if st.button("✅ Approve & Generate Resume", use_container_width=True):
                config = {"configurable": {"thread_id": st.session_state["thread_id"]}}
                with st.spinner("Generating tailored ATS resume and logging application..."):
                    final_result = asyncio.run(langgraph_app.ainvoke(None, config=config))

                st.session_state["pipeline_result"] = final_result
                st.session_state["awaiting_approval"] = False
                st.rerun()

        with reject_col:
            if st.button("❌ Reject & Stop", use_container_width=True):
                st.session_state["awaiting_approval"] = False
                st.info("Resume generation cancelled by user.")
                st.rerun()

    st.markdown("## 📊 Pipeline Results")

    # KPI metrics
    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "ATS Match Score",
        f"{score:.1f}%" if isinstance(score, (int, float)) else str(score)
    )

    metric2.metric(
        "Application Status",
        app_status
    )

    metric3.metric(
        "Search Attempts",
        retry_count
    )

    # Job details
    st.markdown("### 🎯 Matched Job")

    if job and job.get("title") != "No Job Found":

        st.markdown(
            f"""
            <div class="job-card">
                <h3>{job.get('title', 'Job Title Not Available')}</h3>
                <p><b>Company:</b> {job.get('company', 'Not Available')}</p>
                <p><b>ATS Match:</b> {score}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        job_url = job.get("url")

        if job_url and str(job_url).startswith(("https://", "http://")):
            st.link_button(
                "View Original Job Posting ↗",
                job_url
            )

    else:

        st.warning("No suitable job was found in this run.")

    # Results tabs
    st.markdown("### Detailed Results")

    tab1, tab2, tab3 = st.tabs([
        "📄 Tailored Resume",
        "👤 Candidate Profile",
        "💼 Job Description"
    ])

    with tab1:

        if resume_path and os.path.exists(resume_path):

            st.success("Your tailored resume is ready!")

            with open(resume_path, "rb") as file:
                resume_bytes = file.read()

            st.download_button(
                label="⬇️ Download Tailored Resume",
                data=resume_bytes,
                file_name="tailored_resume.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        elif st.session_state.get("awaiting_approval"):

            st.info("Waiting for your approval above to generate the tailored resume.")

        else:

            st.warning(
                "Resume was not generated. "
                "The ATS score may not have reached the required threshold or it was rejected."
            )

    with tab2:

        if review_summary:
            st.markdown(review_summary)
        else:
            st.info("Candidate profile is not available.")

    with tab3:

        description = job.get("description") or job.get("content", "")

        if description:
            st.write(description)
        else:
            st.info("Job description is not available.")

    # Application tracking
    st.divider()

    st.markdown("### 📬 Application Tracking")

    if "Submitted" in str(app_status) or "Verified" in str(app_status):

        st.success("The workflow's submission and tracking steps completed.")
        st.write(f"**Tracking ID:** {tracking_id}")

    else:

        st.warning(f"Application status: {app_status}")

    st.caption(
        "Note: Search results, ATS scores and resume generation "
        "depend on the output returned by your agents."
    )


# ==========================================
# APPLICATION HISTORY (CSV TRACKER)
# ==========================================

st.divider()
st.markdown("## 📁 Application History Log")

if os.path.exists("applications.csv"):
    history_df = pd.read_csv("applications.csv")
    st.dataframe(
        history_df.iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

    with open("applications.csv", "rb") as csv_file:
        st.download_button(
            label="📥 Download Application History (CSV)",
            data=csv_file,
            file_name="applications.csv",
            mime="text/csv"
        )
else:
    st.info("No applications logged yet. Run the pipeline above to generate your first tracked entry.")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center style='color:#94A3B8;'>"
    "AutoJob AI · Intelligent Multi-Agent Career Assistant"
    "</center>",
    unsafe_allow_html=True
)