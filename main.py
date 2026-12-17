import asyncio
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from state import JobApplicationState
from agents import (
    review_agent,
    search_agent,
    score_agent,
    resume_builder_agent,
    submit_agent,
    track_agent,
)

def should_continue(state: JobApplicationState):
    scores = state.get("agent_scores", {})
    retries = state.get("retry_count", 0)

    if scores.get("match_score", 0) >= 60:  # lowered threshold for Tavily snippets
        return "build_resume"
    if retries >= 3:
        print("Max retries reached. Stopping search.")
        return END
    return "search_job"

workflow = StateGraph(JobApplicationState)

workflow.add_node("review", review_agent)
workflow.add_node("search_job", search_agent)
workflow.add_node("score", score_agent)
workflow.add_node("build_resume", resume_builder_agent)
workflow.add_node("submit", submit_agent)
workflow.add_node("track", track_agent)

workflow.add_edge(START, "review")
workflow.add_edge("review", "search_job")
workflow.add_edge("search_job", "score")

workflow.add_conditional_edges(
    "score",
    should_continue,
    {
        "build_resume": "build_resume",
        "search_job": "search_job",
        END: END,
    },
)

workflow.add_edge("build_resume", "submit")
workflow.add_edge("submit", "track")
workflow.add_edge("track", END)

# MemorySaver stores the paused state; interrupt_before pauses before build_resume
memory = MemorySaver()
app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["build_resume"],
)