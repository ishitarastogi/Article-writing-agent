// The live list of what the agent is doing
import type { Step } from "@/lib/api";

export function Steps({ steps }: { steps: Step[] }) {
  return (
    <ol aria-live="polite" className="space-y-4">
      {steps.map((step, i) => (
        <li key={i} className="flex items-start gap-3">
          {step.done ? (
            <svg aria-label="Done" role="img" viewBox="0 0 20 20" className="mt-0.5 size-5 shrink-0 text-brand">
              <path d="M4 10.5l4 4 8-9" fill="none" stroke="currentColor" strokeWidth="2.5" />
            </svg>
          ) : (
            <span className="mt-0.5 size-5 shrink-0 animate-spin rounded-full border-2 border-brand border-t-transparent" />
          )}
          <span className={step.done ? "" : "font-semibold"}>{step.text}</span>
        </li>
      ))}
    </ol>
  );
}
