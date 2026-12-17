import os
from dotenv import load_dotenv
from pypdf import PdfReader
from fpdf import FPDF
from pydantic import BaseModel, Field
from tavily import TavilyClient
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from state import JobApplicationState

load_dotenv()

# Hybrid LLM Setup: तेज़ कामों के लिए 20b और भारी रीज़निंग के लिए 120b
fast_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)
smart_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


class MatchEvaluation(BaseModel):
    score: float = Field(description="Match score between 0 and 100")
    reason: str = Field(description="Brief 1-sentence reason for the score")


def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def save_text_as_pdf(content: str, filename: str = "tailored_resume.pdf") -> str:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", size=11)

    clean_text = content.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 7, txt=clean_text)

    output_path = os.path.abspath(filename)
    pdf.output(output_path)
    return output_path


# Agent 1: Profile & Resume Review (uses fast_llm)
async def review_agent(state: JobApplicationState) -> dict:
    pdf_path = state.get("resume_pdf_path")
    raw_text = state.get("user_input", "")

    if pdf_path and os.path.exists(pdf_path):
        raw_text = extract_text_from_pdf(pdf_path)

    if not raw_text.strip():
        return {"review_summary": "No resume or skills provided."}

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert technical recruiter. Extract the candidate's core skills, "
            "years of experience, tech stack, and ideal job roles in a concise, structured summary."
        ),
        ("user", "Candidate Data:\n{text}")
    ])

    chain = prompt | fast_llm
    response = await chain.ainvoke({"text": raw_text})

    return {"review_summary": response.content}


# Agent 2: Real-Time Job Search via Tavily (uses fast_llm)
async def search_agent(state: JobApplicationState) -> dict:
    profile_summary = state.get("review_summary") or state.get("user_input", "")
    retry_idx = state.get("retry_count", 0)

    query_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Generate a concise 5-7 word web search query to find active job postings "
            "(like on LinkedIn, Greenhouse, or Lever) matching this candidate profile. "
            "Output ONLY the search query string, nothing else."
        ),
        ("user", "Profile:\n{profile}")
    ])
    query_chain = query_prompt | fast_llm
    query_resp = await query_chain.ainvoke({"profile": profile_summary})
    search_query = query_resp.content.strip().strip('"')

    print(f"Searching jobs with query: '{search_query}' (Attempt #{retry_idx + 1})")

    search_response = tavily_client.search(
        query=search_query,
        search_depth="basic",
        max_results=5,
        include_domains=[
            "boards.greenhouse.io",
            "jobs.lever.co",
            "jobs.ashbyhq.com",
            "linkedin.com/jobs",
            "wellfound.com",
        ],
    )
    results = search_response.get("results", [])

    if not results:
        return {
            "job_details": {
                "title": "No Job Found",
                "company": "N/A",
                "url": "",
                "description": ""
            }
        }

    selected_job = results[retry_idx % len(results)]

    job_data = {
        "title": selected_job.get("title", "AI / ML Role"),
        "company": "Fetched via Web Search",
        "url": selected_job.get("url", ""),
        "description": selected_job.get("content", "")
    }

    print(f"Found Job: {job_data['title']} | URL: {job_data['url']}")
    return {"job_details": job_data}


# Agent 3: ATS Match Scoring (uses smart_llm)
async def score_agent(state: JobApplicationState) -> dict:
    profile_summary = state.get("review_summary") or state.get("user_input", "")
    job_desc = state.get("job_details", {}).get("description", "")
    current_retries = state.get("retry_count", 0)

    structured_llm = smart_llm.with_structured_output(MatchEvaluation, method="json_mode")
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an ATS evaluator. Compare the candidate's profile with the job description. "
            "Respond ONLY in valid JSON with two keys: 'score' (a numeric float between 0 and 100, "
            "e.g., 75.5 — NEVER write numbers as words) and 'reason' (a brief 1-sentence explanation)."
        ),
        ("user", "Candidate Profile:\n{profile}\n\nJob Description:\n{job_desc}")
    ])

    chain = prompt | structured_llm
    try:
        evaluation = await chain.ainvoke({
            "profile": profile_summary,
            "job_desc": job_desc
        })
        score = float(evaluation.score)
        reason = evaluation.reason
    except Exception as e:
        print(f"Scoring parse glitch, defaulting to 0: {e}")
        score = 0.0
        reason = "Evaluation parsing failed."

    print(f"Match Score: {score}% | Reason: {reason}")

    return {
        "agent_scores": {"match_score": score},
        "retry_count": current_retries + 1
    }


# Agent 4: Tailored ATS Resume Builder (uses smart_llm)
async def resume_builder_agent(state: JobApplicationState) -> dict:
    profile = state.get("review_summary") or state.get("user_input", "")
    job_details = state.get("job_details", {})
    job_title = job_details.get("title", "Target Role")
    job_desc = job_details.get("description", "")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert ATS Resume Writer. Rewrite and tailor the candidate's profile "
            "to match the target job description using strong action verbs and relevant keywords. "
            "Keep it plain text without markdown symbols like ** or ## so it formats cleanly in PDF."
        ),
        (
            "user",
            "Candidate Profile:\n{profile}\n\nTarget Role: {title}\nJob Description:\n{desc}"
        )
    ])

    chain = prompt | smart_llm
    response = await chain.ainvoke({
        "profile": profile,
        "title": job_title,
        "desc": job_desc
    })

    pdf_path = save_text_as_pdf(response.content, "tailored_resume.pdf")
    print(f"ATS Resume generated at: {pdf_path}")

    return {"resume_status": pdf_path}


# Agent 5: Submit Application
async def submit_agent(state: JobApplicationState) -> dict:
    resume_path = state.get("resume_status", "")
    job_title = state.get("job_details", {}).get("title", "Unknown Role")
    print(f"Submitting application for {job_title} with resume: {resume_path}")
    return {"application_status": "Submitted"}


# Agent 6: Track Status
async def track_agent(state: JobApplicationState) -> dict:
    status = state.get("application_status", "Pending")
    print(f"Tracking status: {status}")
    return {"tracking_id": "APP-1001"}