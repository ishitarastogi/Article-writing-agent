from typing import Annotated, TypedDict
from operator import add
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

load_dotenv()  # reads ANTHROPIC_API_KEY from .env

MAX_REWRITES = 3

# Shared by the writer and the reviewer
RULES = """1. The first paragraph says clearly what the topic is
2. It covers every section in the outline
3. No repeated points
4. Plain words, no hype or filler
5. About 400 words"""

APPROVE_WORDS = ["approve", "approved", "yes", "ok"]

model = ChatAnthropic(model="claude-haiku-5-5", max_tokens=16000)
strong_model = ChatAnthropic(model="claude-sonnet-5-6", max_tokens=16000)  # reviews, and the last rewrite


class Review(BaseModel):
    approved: bool = Field(description="True only if every check is met")
    feedback: str = Field(description="If a check fails: each exact problem and where it is. If all are met: 'Looks good'")
    serious_issues: list[str] = Field(description="Important problems, each quoting the exact sentence and saying what is wrong. Empty if none")
    suggestions: list[str] = Field(description="Smaller improvements that never cause a rejection. Empty if none")


# The reviewer always answers in the Review shape, not free text
reviewer = strong_model.with_structured_output(Review, method="json_schema")


class State(TypedDict):
    topic: str
    outline: str
    draft: str
    feedback: Annotated[list[str], add]
    human_notes: Annotated[list[str], add]  # only your comments
    suggestions: list[str]  # replaced by each review
    rewrites: int
    approved: bool


def notes_text(state: State):
    if not state["human_notes"]:
        return ""
    notes = "\n".join(f"- {note}" for note in state["human_notes"])
    return (
        f"The person's notes, oldest first:\n{notes}\n"
        "The person's notes come first. If they conflict with the rules, follow the notes. "
        "If two notes disagree, follow the latest one.\n\n"
    )


def make_outline(state: State):
    if state["outline"]:  # You gave one, so no AI call
        print("Outline: using yours")
        return {"outline": state["outline"]}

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
            f"Write an article on: {state['topic']}\n\n"
            f"Outline:\n{state['outline']}\n\n"
            f"Rules:\n{RULES}\n\n"
            "Return only the article."
        )
    else:  # Review sent it back, so this is a rewrite
        rewrites = state["rewrites"] + 1
        if rewrites < MAX_REWRITES:
            writer = model
            prompt = (
                "Fix this draft using the feedback. Keep what works, don't start over.\n\n"
                f"Feedback: {state['feedback'][-1]}\n\n"
                f"Rules:\n{RULES}\n\n"
                f"{notes_text(state)}"
                f"Outline:\n{state['outline']}\n\n"
                f"Draft:\n{state['draft']}\n\n"
                "Return only the article."
            )
        else:  # Rewrite 3 and later: stronger model, and all the feedback so far
            writer = strong_model
            all_feedback = "\n".join(f"- {comment}" for comment in state["feedback"])
            prompt = (
                "Earlier rewrites of this draft were not approved. "
                "Fix it using all the feedback.\n\n"
                f"Rules:\n{RULES}\n\n"
                f"{notes_text(state)}"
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
        f"Checklist:\n{RULES}\n"
        "6. The person's notes, if there are any, were followed\n\n"
        f"{notes_text(state)}"
        f"This draft has {word_count} words.\n\n"
        "Is anything else important wrong, even if no rule covers it?\n"
        "- serious_issues: only claims that look wrong or unsupported, contradictions, "
        "sentences that make no sense, or a missing point the reader needs. Quote the exact sentence and say what is wrong. "
        "For a missing point, quote the sentence it should follow.\n"
        "- suggestions: smaller improvements. These must never cause a rejection. "
        "A weak or vague example belongs here. Don't count it as filler.\n"
        "- If the person's notes asked for something, it is never a serious issue. Use suggestions instead.\n\n"
        "Set approved and feedback from the checklist only. Put each problem in one place, don't repeat it.\n"
        "Approve if every check is met. Don't reject for small matters of taste.\n"
        "If you reject, name the exact problem and where it is, so the writer can fix it.\n\n"
        f"Topic: {state['topic']}\n\n"
        f"Outline:\n{state['outline']}\n\n"
        f"Draft:\n{state['draft']}"
    )
    review = reviewer.invoke(prompt)
    approved = review.approved
    feedback = review.feedback
    if review.serious_issues:  # Python decides here, not the model
        issues = "\n".join(f"- {issue}" for issue in review.serious_issues)
        if approved:
            feedback = "The checklist is met, but there are serious issues."
        approved = False
        feedback = f"{feedback}\nSerious issues to fix:\n{issues}"

    print(f"Review: approved={approved} | {feedback}")
    return {"feedback": [feedback], "approved": approved, "suggestions": review.suggestions}


def after_review(state: State):
    if state["approved"] or state["rewrites"] >= MAX_REWRITES:
        return "human_review"
    return "write_draft"


def human_review(state: State):
    # The graph pauses here. What you type comes back as the answer.
    answer = interrupt({
        "draft": state["draft"],
        "ai_approved": state["approved"],
        "ai_feedback": state["feedback"][-1],
        "suggestions": state["suggestions"],
    })
    if answer.lower() in APPROVE_WORDS:
        return {"approved": True}
    return {"feedback": [answer], "human_notes": [answer], "approved": False}


def after_human(state: State):
    if state["approved"]:
        return END
    return "write_draft"


graph = StateGraph(State)

graph.add_node("make_outline", make_outline)
graph.add_node("write_draft", write_draft)
graph.add_node("review_draft", review_draft)
graph.add_node("human_review", human_review)

graph.add_edge(START, "make_outline")
graph.add_edge("make_outline", "write_draft")
graph.add_edge("write_draft", "review_draft")
graph.add_conditional_edges("review_draft", after_review, ["write_draft", "human_review"])
graph.add_conditional_edges("human_review", after_human, ["write_draft", END])

# The checkpointer saves the state, so the graph can pause and pick up again
app = graph.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "article-1"}}  # which saved run to continue


def ask(question):
    answer = ""
    while not answer:  # ask again if you just press Enter
        answer = input(question).strip()
    return answer


topic = ask("Topic: ")

print("Paste your outline, then type done on its own line. To skip, just type done.")
lines = []
while (line := input()).strip().lower() != "done":
    lines.append(line)
outline = "\n".join(lines).strip()

result = app.invoke({"topic": topic, "outline": outline, "rewrites": 0}, config)

while "__interrupt__" in result:  # paused at human_review
    review = result["__interrupt__"][0].value
    print(f"\nDRAFT\n\n{review['draft']}\n")
    if not review["ai_approved"]:
        print("The AI did not approve this draft, and the rewrite limit was reached.")
    print(f"AI feedback: {review['ai_feedback']}")
    if review["suggestions"]:
        print("Suggestions (optional):")
        for suggestion in review["suggestions"]:
            print(f"- {suggestion}")
    answer = ask("\nType approve, quit, or your feedback on one line: ")
    if answer.lower() == "quit":
        print("\nStopped. Nothing was saved.")
        raise SystemExit
    result = app.invoke(Command(resume=answer), config)

# We only get here after you approve
with open("article.md", "w", encoding="utf-8") as file:
    file.write(result["draft"])
print("\nApproved. Saved to article.md")
