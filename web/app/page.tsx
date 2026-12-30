"use client";
// Screen 1: type a topic
import { useRouter } from "next/navigation";
import { useState } from "react";
import { Button } from "@/components/Button";
import { Message } from "@/components/Message";
import { startArticle } from "@/lib/api";

export default function TopicPage() {
  const router = useRouter();
  const [topic, setTopic] = useState("");
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState("");

  async function start(event: React.FormEvent) {
    event.preventDefault(); // stop the browser from reloading the page
    setSending(true);
    setProblem("");
    try {
      const { id } = await startArticle(topic);
      router.push(`/articles/${id}`); // the id goes in the address
    } catch (error) {
      setProblem((error as Error).message);
      setSending(false);
    }
  }

  return (
    <main className="mx-auto max-w-2xl px-6 py-24 sm:py-40">
      {problem && <Message text={problem} />}
      <form onSubmit={start}>
        <label htmlFor="topic" className="text-3xl font-bold sm:text-4xl">What should I write about?</label>
        <input
          id="topic"
          value={topic}
          onChange={(event) => setTopic(event.target.value)}
          placeholder="Why do cats purr?"
          autoComplete="off"
          className="mt-8 mb-6 w-full rounded-lg border border-ink/30 p-4 text-lg"
        />
        <Button type="submit" disabled={sending || topic.trim() === ""}>Start</Button>
      </form>
    </main>
  );
}
