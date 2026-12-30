# The backend: lets a website use the article agent.
# Run it with: python api.py
import threading
from typing import Literal
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from langgraph.types import Command
from pydantic import BaseModel

import agent

PORT = 8000
FRONTEND = "http://localhost:3000"
# The /docs page is served by this backend, so its own address is allowed too
ALLOWED_ORIGINS = [FRONTEND, f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"]

app = FastAPI(title="Article agent")

# One item per article: {"topic", "status", "steps", "error", "node_start"}
# node_start = how many steps there were before the current node, so a retry can redo that node's steps
# The outline, draft and sources live in LangGraph's saved state, not here.
articles = {}
lock = threading.Lock()  # stops two requests from changing an article at the same moment


# ---------- Who may use this backend ----------


@app.middleware("http")
async def check_origin(request: Request, call_next):
    # Browsers say which site a request comes from. Turn away every other site.
    origin = request.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        return JSONResponse({"detail": "This site can't use the article agent."}, status_code=403)
    try:
        return await call_next(request)
    except Exception as error:
        print(f"Request failed: {type(error).__name__}")
        return JSONResponse({"detail": "Something went wrong. Please try again."}, status_code=500)


app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.add_middleware(CORSMiddleware, allow_origins=[FRONTEND], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


# ---------- Friendly errors ----------


@app.exception_handler(RequestValidationError)
async def bad_request(request, error):
    return JSONResponse({"detail": "Something is missing or wrong in that request."}, status_code=422)


def friendly_error(error):
    # Never show the raw error, it could contain private details
    if isinstance(error, agent.StopRun):  # our own message, written for you
        return str(error)
    code = getattr(error, "status_code", None)
    if code in (401, 403):
        return "Claude didn't accept the API key. Check it in .env, restart the backend and start again."
    if code == 429:
        return "Claude is busy right now. Wait a minute, then try again."
    if "Connection" in type(error).__name__ or "Timeout" in type(error).__name__:
        return "Couldn't reach Claude. Check your internet, then try again."
    return "Something went wrong while writing. Please try again."


# ---------- Live steps ----------

# Research is missing here, because it reports its own smaller steps
WORKING_TEXT = {
    "make_outline": "Planning the outline",
    "extra_research": "Checking if your note needs a new search",
    "write_draft": "Writing the article",
    "review_draft": "Checking the facts",
    "save": "Finishing the article",
}


def done_text(node, before, result):
    # before = the state when the step started, result = what the step returned
    if node == "make_outline":
        return "Outline ready"
    if node == "extra_research":
        new = len(result.get("evidence", before["evidence"])) - len(before["evidence"])
        return f"Added {new} new sources for your note" if new else "No new sources added for your note"
    if node == "write_draft":
        return f"Wrote version {result['rewrites'] + 1}, {agent.count_words(result['draft'])} words"
    if node == "review_draft":
        problems = len(result["problems"])
        return f"Checked {result['facts_checked']} facts, " + (f"{problems} to fix" if problems else "all good")
    return "Final article ready"


# ---------- Running the agent ----------


def config_for(article_id):
    return {"configurable": {"thread_id": article_id}}  # the id is LangGraph's thread_id


def run_agent(article_id, graph_input):
    # Runs in its own thread until the agent pauses, finishes or fails
    article = articles[article_id]
    before = {}
    try:
        # "tasks" tells us when each node starts and finishes. "custom" is the live news from inside research.
        for kind, event in agent.app.stream(graph_input, config_for(article_id), stream_mode=["tasks", "custom"]):
            if kind == "custom":
                if event["done"]:
                    article["steps"][-1] = event
                else:
                    article["steps"].append(event)
                continue
            node = event["name"]
            if "input" in event:
                article["node_start"] = len(article["steps"])
            if node not in WORKING_TEXT:  # the two pauses aren't steps
                continue
            if "input" in event:  # started
                before = event["input"]
                article["steps"].append({"text": WORKING_TEXT[node], "done": False})
            elif not event["error"]:  # finished
                article["steps"][-1] = {"text": done_text(node, before, event["result"]), "done": True}

        saved = agent.app.get_state(config_for(article_id))
        article["status"] = saved.interrupts[0].value["type"] if saved.interrupts else "done"
    except Exception as error:
        print(f"Article {article_id} failed: {type(error).__name__}")  # only the type, never the details
        article["error"] = friendly_error(error)
        article["status"] = "error"


def start_thread(article_id, graph_input):
    threading.Thread(target=run_agent, args=(article_id, graph_input), daemon=True).start()


def find_article(article_id):
    if article_id not in articles:
        raise HTTPException(404, "Can't find that article. It is lost if the backend was restarted.")
    return articles[article_id]


# ---------- What the website sends ----------


class NewArticle(BaseModel):
    topic: str


class Reply(BaseModel):
    action: Literal["approve", "note"]
    text: str = ""


# ---------- Endpoints ----------


@app.post("/articles", status_code=201)
def create_article(new: NewArticle):
    topic = new.topic.strip()
    if not topic:
        raise HTTPException(400, "Please type a topic.")
    article_id = str(uuid4())
    articles[article_id] = {"topic": topic, "status": "working", "steps": [], "error": None, "node_start": 0}
    start_thread(article_id, {"topic": topic, "outline": "", "draft": "", "rewrites": 0})
    return {"id": article_id}


@app.get("/articles/{article_id}")
def get_article(article_id: str):
    article = find_article(article_id)
    answer = {key: article[key] for key in ("topic", "status", "steps", "error")}
    answer.update({"id": article_id, "outline": None, "article": None})

    if answer["status"] in ("outline", "article", "done"):
        state = agent.app.get_state(config_for(article_id)).values
        if answer["status"] == "outline":
            answer["outline"] = state["outline"]
        else:
            sources = agent.used_sources(state["draft"], state["evidence"])
            answer["article"] = {
                "text": state["draft"],
                "words": agent.count_words(state["draft"]),
                "review": {"approved": not state["problems"], "facts_checked": state["facts_checked"]},
                "suggestions": state["suggestions"],
                "not_solved": state["problems"],
                "sources": [{key: page[key] for key in ("number", "title", "url", "date")} for page in sources],
            }
    return answer


@app.post("/articles/{article_id}/reply")
def reply_to_article(article_id: str, reply: Reply):
    article = find_article(article_id)
    text = reply.text.strip()
    if reply.action == "note" and not text:
        raise HTTPException(400, "Please write a note first.")
    with lock:
        if article["status"] == "working":
            raise HTTPException(409, "The agent is still working. Please wait.")
        if article["status"] not in ("outline", "article"):
            raise HTTPException(409, "There is nothing to reply to right now.")
        article["status"] = "working"
    start_thread(article_id, Command(resume={"action": reply.action, "text": text}))
    return {"status": "working"}


@app.post("/articles/{article_id}/retry")
def retry_article(article_id: str):
    article = find_article(article_id)
    with lock:
        if article["status"] != "error":
            raise HTTPException(409, "There is no error to retry.")
        article["status"] = "working"
        article["error"] = None
        article["steps"] = article["steps"][: article["node_start"]]  # the failed node starts again
    start_thread(article_id, None)  # None means: continue from the last saved step
    return {"status": "working"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT)  # 127.0.0.1 = only this Mac can reach it
