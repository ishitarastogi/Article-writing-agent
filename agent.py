from typing import Annotated, TypedDict
from operator import add
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

load_dotenv()  # reads ANTHROPIC_API_KEY from .env

MAX_REWRITES = 3

model = ChatAnthropic(model="claude-haiku-5-5", max_tokens=16000)
strong_model = ChatAnthropic(model="claude-sonnet-5-6", max_tokens=16000)  # reviews, and the last rewrite


class Review(BaseModel):
    approved: bool = Field(description="True only if all five checks are met")
    feedback: str = Field(description="If rejecting: each exact problem and where it is. If approving: 'Looks good'")


# The reviewer always answers in the Review shape, not free text
reviewer = strong_model.with_structured_output(Review, method="json_schema")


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
    print("Outline: ready")
    return {"outline": str(response.text)}  # plain text, not the response object


def write_draft(state: State):
    if not state["feedback"]:  # First draft
        rewrites = 0
        writer = model
        prompt = (
            f"Write an article of about 400 words on: {state['topic']}\n\n"
            f"Follow this outline:\n{state['outline']}\n\n"
            "Return only the article."
        )
    else:  # Review sent it back, so this is a rewrite
        rewrites = state["rewrites"] + 1
        if rewrites < MAX_REWRITES:
            writer = model
            prompt = (
                "Fix this draft using the feedback. Keep what works, don't start over. "
                "Keep it to about 400 words.\n\n"
                f"Feedback: {state['feedback'][-1]}\n\n"
                f"Draft:\n{state['draft']}\n\n"
                "Return only the article."
            )
        else:  # Last try: stronger model, and all the feedback so far
            writer = strong_model
            all_feedback = "\n".join(f"- {comment}" for comment in state["feedback"])
            prompt = (
                "Earlier rewrites of this draft were not approved. "
                "Fix it using all the feedback. Keep it to about 400 words.\n\n"
                f"Topic: {state['topic']}\n\n"
                f"Outline:\n{state['outline']}\n\n"
                f"All feedback, oldest first:\n{all_feedback}\n\n"
                f"Latest draft:\n{state['draft']}\n\n"
                "Return only the article."
            )

    response = writer.invoke(prompt)
    print(f"Write: version {rewrites + 1} by {writer.model}")
    return {"draft": str(response.text), "rewrites": rewrites}


def review_draft(state: State):
    word_count = len(state["draft"].split())  # plain code counts better than a model
    prompt = (
        "Review this article draft against the checklist.\n\n"
        "Checklist:\n"
        "1. The first paragraph says clearly what the topic is\n"
        "2. It covers every section in the outline\n"
        "3. No repeated points\n"
        "4. Plain words, no hype or filler\n"
        f"5. About 400 words (this draft has {word_count})\n\n"
        "Approve if all five are met. Don't reject for small matters of taste.\n"
        "If you reject, name the exact problem and where it is, so the writer can fix it.\n\n"
        f"Topic: {state['topic']}\n\n"
        f"Outline:\n{state['outline']}\n\n"
        f"Draft:\n{state['draft']}"
    )
    review = reviewer.invoke(prompt)
    print(f"Review: approved={review.approved} | {review.feedback}")
    return {"feedback": [review.feedback], "approved": review.approved}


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

final = app.invoke(start)  # runs the whole graph and returns the final state

if final["approved"]:
    print(f"\nFINAL ARTICLE\n\n{final['draft']}")
    with open("article.md", "w", encoding="utf-8") as file:
        file.write(final["draft"])
    print("\nSaved to article.md")
else:
    print("\nNEEDS A HUMAN LOOK: not approved after the last rewrite")
    print(f"Last feedback: {final['feedback'][-1]}")
    print(f"Draft:\n{final['draft']}")
