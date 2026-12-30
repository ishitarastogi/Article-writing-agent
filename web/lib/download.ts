// Saves the finished article as a .md file
import type { FinishedArticle } from "./api";

export function downloadArticle(topic: string, article: FinishedArticle) {
  const sources = article.sources.map((source) => `- [${source.number}] ${source.title}. ${source.url}`).join("\n");
  const file = new Blob([`${article.text}\n\n## Sources\n\n${sources}\n`], { type: "text/markdown" });

  // "Why do cats purr?" becomes why-do-cats-purr.md
  const name = topic.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "").slice(0, 60) || "article";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = `${name}.md`;
  link.click();
  URL.revokeObjectURL(link.href);
}
