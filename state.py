from typing import TypedDict, Dict, Optional

class JobApplicationState(TypedDict):
    user_input: Optional[str]
    resume_pdf_path: Optional[str]
    review_summary: Optional[str]
    job_details: Optional[Dict]
    agent_scores: Optional[Dict[str, float]]
    retry_count: Optional[int]
    resume_status: Optional[str]
    application_status: Optional[str]
    tracking_id: Optional[str]