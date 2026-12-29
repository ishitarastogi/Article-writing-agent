from typing import Annotated, TypedDict
from operator import add
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END

load_dotenv()  # reads ANTHROPIC_API_KEY from .env

MAX_REWRITES = 2

model = ChatAnthropic(model="claude-haiku-5-5", max_tokens=16000)


class State(TypedDict):
    topic: str
    outline: str
    draft: str
    feedback: Annotated[list[str], add]
    rewrites: int
    approved: bool


def make_outline(state: State):
    prompt = (
        f"Write a short outline for an article about: {state['topic']}\n"
        "Use 3 to 5 sections. For each one, give a heading and one line on what it covers.\n"
        "Return only the outline."
    )
    response = model.invoke(prompt)
    return {"outline": str(response.text)}  # plain text, not the response object


def write_draft(state: State):
    if state["feedback"]:  # Review sent it back, so this is a rewrite
        rewrites = state["rewrites"] + 1
        latest = state["feedback"][-1]
        return {"draft": f"Version {rewrites + 1}, fixing: {latest}", "rewrites": rewrites}
    return {"draft": "Version 1"}


def review_draft(state: State):
    # Fake review: always reject the first draft, approve the rewrite
    if state["rewrites"] == 0:
        return {"feedback": ["Intro is unclear"], "approved": False}
    return {"feedback": ["Looks good"], "approved": True}


def after_review(state: State):
    if state["approved"] or state["rewrites"] >= MAX_REWRITES:
        return END
    return "write_draft"


graph = StateGraph(State)

graph.add_node("make_outline", make_outline)
graph.add_node("write_draft", write_draft)
graph.add_node("review_draft", review_draft)

graph.add_edge(START, "make_outline")
graph.add_edge("make_outline", "write_draft")
graph.add_edge("write_draft", "review_draft")
graph.add_conditional_edges("review_draft", after_review, ["write_draft", END])

app = graph.compile()
start = {"topic": "What is LangGraph", "rewrites": 0}

for step in app.stream(start, stream_mode="values"):
    print(step)
    print("---")
