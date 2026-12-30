// The facts about the article, shown next to it
import type { FinishedArticle } from "@/lib/api";

function Row({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="flex justify-between gap-4 border-b border-ink/10 py-3">
      <dt>{label}</dt>
      <dd className="font-semibold">{value}</dd>
    </div>
  );
}

function List({ title, items }: { title: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <section className="mt-8">
      <h2 className="font-bold">{title}</h2>
      <ul className="mt-2 list-disc space-y-2 pl-5 text-sm leading-relaxed wrap-anywhere">
        {items.map((item, i) => <li key={i}>{item}</li>)}
      </ul>
    </section>
  );
}

export function ReviewPanel({ article }: { article: FinishedArticle }) {
  return (
    <aside>
      <dl>
        <Row label="Words" value={article.words} />
        <Row label="AI review" value={article.review.approved ? "Approved" : "Not approved"} />
        <Row label="Facts checked" value={article.review.facts_checked} />
        <Row label="Sources" value={article.sources.length} />
      </dl>
      <List title="Not solved yet" items={article.not_solved} />
      <List title="Suggestions" items={article.suggestions} />
    </aside>
  );
}
