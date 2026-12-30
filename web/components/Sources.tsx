// The numbered, clickable list of sources
import type { Source } from "@/lib/api";

export function Sources({ sources }: { sources: Source[] }) {
  return (
    <section className="mt-10">
      <h2 className="text-xl font-bold">Sources</h2>
      <ul className="mt-3 space-y-2">
        {sources.map((source) => (
          <li key={source.number} className="wrap-anywhere">
            [{source.number}]{" "}
            <a href={source.url} target="_blank" rel="noopener noreferrer" className="text-brand underline">
              {source.title}
            </a>
          </li>
        ))}
      </ul>
    </section>
  );
}
