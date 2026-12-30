"use client";
// Screens 2 to 5. The article's status decides which one you see.
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import Markdown from "react-markdown"; // shows formatted text and never runs raw HTML
import { Button } from "@/components/Button";
import { Message } from "@/components/Message";
import { NotesBox } from "@/components/NotesBox";
import { ReviewPanel } from "@/components/ReviewPanel";
import { Sources } from "@/components/Sources";
import { Steps } from "@/components/Steps";
import { type Article, BackendOff, getArticle, retryArticle, sendReply } from "@/lib/api";
import { downloadArticle } from "@/lib/download";

export default function ArticlePage() {
  const { id } = useParams<{ id: string }>();
  const [data, setData] = useState<Article | null>(null);
  const [problem, setProblem] = useState("");
  const [sending, setSending] = useState(false);
  const [round, setRound] = useState(0); // adding 1 starts asking for news again

  // Ask for news every 2 seconds while the agent works, or until the backend is back
  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;

    async function check() {
      let askAgain = false;
      try {
        const news = await getArticle(id);
        if (stopped) return;
        setData(news);
        setProblem("");
        askAgain = news.status === "working";
      } catch (error) {
        if (stopped) return;
        setProblem((error as Error).message);
        askAgain = error instanceof BackendOff;
      }
      if (askAgain) timer = setTimeout(check, 2000);
    }

    check();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [id, round]);

  // Used by every button that puts the agent back to work
  async function send(request: () => Promise<unknown>) {
    setSending(true);
    setProblem("");
    try {
      await request();
      setData((old) => old && { ...old, status: "working" });
      setRound((old) => old + 1);
    } catch (error) {
      setProblem((error as Error).message);
      if (error instanceof BackendOff) setRound((old) => old + 1);
    }
    setSending(false);
  }

  const notes = {
    sending,
    onNote: (text: string) => send(() => sendReply(id, "note", text)),
    onApprove: () => send(() => sendReply(id, "approve")),
  };
  const article = data?.article;

  return (
    <main className="mx-auto max-w-6xl px-6 py-8">
      <header className="mb-12 flex items-start justify-between gap-6">
        <p className="text-ink/70 wrap-anywhere">{data?.topic}</p>
        <Link href="/" className="shrink-0 font-semibold text-brand underline">New article</Link>
      </header>

      {problem && <Message text={problem} />}
      {!data && !problem && <p>Loading</p>}

      {data?.status === "working" && (
        <div className="max-w-2xl">
          <h1 className="mb-8 text-3xl font-bold">Working on it</h1>
          <Steps steps={data.steps} />
        </div>
      )}

      {data?.status === "error" && (
        <div className="max-w-2xl">
          <h1 className="mb-8 text-3xl font-bold">That didn&apos;t work</h1>
          <Message text={data.error ?? "Something went wrong."} />
          <Button disabled={sending} onClick={() => send(() => retryArticle(id))}>Try again</Button>
        </div>
      )}

      {data?.status === "outline" && (
        <div className="max-w-2xl">
          <h1 className="mb-8 text-3xl font-bold">Outline</h1>
          <div className="prose-text"><Markdown>{data.outline}</Markdown></div>
          <NotesBox approveLabel="Approve outline" {...notes} />
        </div>
      )}

      {data?.status === "article" && article && (
        <div className="grid gap-12 lg:grid-cols-[2fr_1fr]">
          <div className="prose-text"><Markdown>{article.text}</Markdown></div>
          <ReviewPanel article={article} />
          <div>
            <Sources sources={article.sources} />
            <NotesBox approveLabel="Approve" {...notes} />
          </div>
        </div>
      )}

      {data?.status === "done" && article && (
        <div className="max-w-2xl">
          <div className="mb-12 flex flex-wrap items-center gap-3">
            <Button onClick={() => downloadArticle(data.topic, article)}>Download</Button>
            <Link href="/" className="rounded-lg border border-brand px-5 py-3 font-semibold text-brand">Write another</Link>
          </div>
          <div className="prose-text"><Markdown>{article.text}</Markdown></div>
          <Sources sources={article.sources} />
        </div>
      )}
    </main>
  );
}
