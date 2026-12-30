// A clear box for problems
export function Message({ text }: { text: string }) {
  return (
    <p role="alert" className="mb-8 rounded-lg border border-brand bg-orange-50 p-4 wrap-anywhere">
      {text}
    </p>
  );
}
