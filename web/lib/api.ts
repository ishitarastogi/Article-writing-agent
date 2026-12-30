// All the calls to the FastAPI backend are in this file

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export type Step = { text: string; done: boolean };
export type Source = { number: number; title: string; url: string; date: string };

export type FinishedArticle = {
  text: string;
  words: number;
  review: { approved: boolean; facts_checked: number };
  suggestions: string[];
  not_solved: string[];
  sources: Source[];
};

export type Article = {
  id: string;
  topic: string;
  status: "working" | "outline" | "article" | "done" | "error";
  steps: Step[];
  error: string | null;
  outline: string | null;
  article: FinishedArticle | null;
};

// A special error, so the page knows it should keep trying
export class BackendOff extends Error {}

async function call(path: string, body?: object, method = body ? "POST" : "GET") {
  let response: Response;
  try {
    response = await fetch(API_URL + path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
  } catch {
    throw new BackendOff("The backend is off. Start it with: .venv/bin/python api.py");
  }
  const answer = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(answer.detail ?? "Something went wrong. Please try again.");
  return answer;
}

export const startArticle = (topic: string): Promise<{ id: string }> => call("/articles", { topic });
export const getArticle = (id: string): Promise<Article> => call(`/articles/${id}`);
export const sendReply = (id: string, action: "approve" | "note", text = "") =>
  call(`/articles/${id}/reply`, { action, text });
export const retryArticle = (id: string) => call(`/articles/${id}/retry`, undefined, "POST");
