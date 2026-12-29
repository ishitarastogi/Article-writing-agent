# Article Writing Agent

An AI agent that plans an article, writes it, reviews its own draft and rewrites it if it's weak. Built with **LangGraph**.

> **Status:** learning LangGraph first, then building. This README is my notes on how it works.

## What is LangGraph?

An open-source framework for building AI apps as **connected steps that you control**. Think of a flowchart that runs, where some of the boxes call an AI model.

The AI does the thinking. LangGraph decides which step runs next, what gets remembered and when to stop.

## Where is it used?

In multi-step jobs, where the next step depends on what just happened.

| Use case | What the agent does | Who uses it |
|---|---|---|
| Customer support | Sends each request down the right path | Klarna |
| Hiring | Finds candidates, matches them, drafts messages | LinkedIn |
| Coding | Writes code and helps developers build faster | Replit, Uber |
| Security | Runs several agents to detect threats | Elastic |
| Research | Splits a big question into smaller searches | Exa |

**Do you need it?**

| Your app | Use |
|---|---|
| One prompt, one answer | A plain AI call |
| Fixed steps, A → B → C | Plain Python |
| Loops, branches, approvals or long runs | LangGraph |

## The components

| Part | What it is | In this project |
|---|---|---|
| **Task** | The work to be done | "Write the draft" |
| **Node** | The step that does the work (a Python function) | `write_draft` |
| **Edge** | The arrow that picks the next step | Outline → Write |
| **State** | The memory all steps share | topic, outline, draft, feedback |
| **Graph** | All of it joined together | The whole agent |

## How it works

<img width="1000" alt="Graph: Start, Outline, Write, Review, End, with a loop from Review back to Write" src="https://github.com/user-attachments/assets/78b44234-d0a3-48ae-a7ba-84b7e2e5e103" />

1. You give it a topic.
2. **Outline** plans the sections.
3. **Write** drafts the article.
4. **Review** checks the draft.
5. A good draft ends the run. A weak one goes back to Write.

## Nodes and edges

**Nodes do the work.** Each one reads the state, does one job and returns what changed. Inside a node there can be:

- plain code (count the rewrites)
- one AI call (write the draft)
- a full agent that picks its own tools

**Edges choose the path.**

- **Normal edge:** always goes to the same node
- **Conditional edge:** checks something first, then picks the node

```python
def after_review(state):
    if state["approved"] or state["rewrites"] >= 3:
        return END
    return "write_draft"
```

## What does "stateful" mean?

Every node works from the same shared notebook, so nodes don't have to message each other.

<img width="1000" alt="State: Outline, Write and Review read from and write to topic, outline, draft and feedback" src="https://github.com/user-attachments/assets/48a013fd-f518-4640-833e-b1a36c070c85" />

## How the feedback loop works

<img width="1000" alt="Feedback loop: version 1 is reviewed, sent back, rewritten as version 2 and approved" src="https://github.com/user-attachments/assets/67e0705a-2be9-476c-9f3f-01075698cdb4" />

Review saves its comment in the state, and Write reads it before trying again. A limit of 3 rewrites stops the loop from running forever and using up tokens.

## Retries

Not every LangGraph project needs a loop. Add one only when you can check the result and trying again could make it better.

| Type | Why it repeats | Example | How to add it |
|---|---|---|---|
| **Rewrite loop** | The step worked, but the result was weak | Review says the intro is unclear | A conditional edge |
| **Error retry** | The step failed | The model's API timed out | LangGraph's built-in retry policy on a node |

### Which projects need a loop?

**Usually no loop:**

- routing a support message
- searching several sources in parallel
- waiting for human approval

**Loop:**

- write and review
- code and test
- agents that keep choosing tools

### How to pick the limit

- **Always set one.** Review may never approve, and each round costs time and money.
- **Test it.** Run a mix of real topics with a high limit, see where quality stops improving, and set the limit there.
- **3 is a starting guess.** This project hasn't tested that number yet.
- **Decide what happens at the limit.** Here the run ends with `approved = False`, so the draft should be marked as needing a human look.

### Adding an error retry

This is for later, when a real model is connected.

```python
from langgraph.types import RetryPolicy

graph.add_node(
    "write_draft",
    write_draft,
    retry_policy=RetryPolicy(max_attempts=3),  # 3 tries in total, including the first
)
```

## What to save, and what not to

When a node returns a new value, LangGraph **replaces** the old one. To keep the history, you tell it to **add** instead. That rule is called a reducer.

<img width="1000" alt="Draft is replaced by the latest version, while feedback comments are added to a list" src="https://github.com/user-attachments/assets/842e840c-cd1a-45c5-a784-8eb194c0e361" />

| Item | Rule | Why |
|---|---|---|
| `topic` | Set once | It doesn't change |
| `outline` | Replace | Only the current plan matters |
| `draft` | Replace | Only the latest version matters |
| `feedback` | Add | Write shouldn't repeat a fixed mistake |
| `rewrites` | Replace | Just a counter for the limit |
| `approved` | Replace | Only the latest decision matters |

**Keep out of the state:** API keys, full prompts, and anything you can work out from what's already there (like word count).

```python
from typing import Annotated, TypedDict
from operator import add

class State(TypedDict):
    topic: str
    outline: str
    draft: str
    feedback: Annotated[list[str], add]  # add, don't replace
    rewrites: int
    approved: bool
```

### Remembering after the run ends

State lasts for one run by default. A **checkpointer** saves it after each step, so the agent can:

- continue after a crash without redoing finished steps
- pause for a person to approve the outline
- pick up the same article later

## Easy to mix up

- **More nodes doesn't mean more agents.** One model can do all three jobs with different instructions.
- **LangGraph doesn't make the AI smarter.** It gives the AI a chance to check and fix its work.
- **Not every step needs AI.** Plain code is cheaper, faster and gives the same result every time.

## Build plan

- [ ] Run a graph with fake text, no AI
- [ ] Connect a real model to Outline and Write
- [ ] Add Review and the rewrite loop
- [ ] Add a checkpointer
- [ ] Pause for my approval after the outline
