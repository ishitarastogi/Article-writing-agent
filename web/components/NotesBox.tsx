"use client";
// The notes box with its two buttons. Used for the outline and the article.
import { useState } from "react";
import { Button } from "./Button";

type Props = {
  approveLabel: string;
  sending: boolean; // true while a reply is on its way, so nothing is sent twice
  onNote: (text: string) => void;
  onApprove: () => void;
};

export function NotesBox({ approveLabel, sending, onNote, onApprove }: Props) {
  const [text, setText] = useState("");
  const hasNote = text.trim() !== "";

  return (
    <section className="mt-10">
      <label htmlFor="notes" className="font-semibold">Notes</label>
      <textarea
        id="notes"
        rows={4}
        value={text}
        onChange={(event) => setText(event.target.value)}
        placeholder="What should change?"
        className="mt-2 w-full rounded-lg border border-ink/30 p-3"
      />
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <Button plain disabled={sending || !hasNote} onClick={() => onNote(text.trim())}>Send notes</Button>
        {/* Approve is off while there is a note, so a note can't get lost by accident */}
        <Button disabled={sending || hasNote} onClick={onApprove}>{approveLabel}</Button>
        {hasNote && <span className="text-sm text-ink/70">Send or clear your note first</span>}
      </div>
    </section>
  );
}
