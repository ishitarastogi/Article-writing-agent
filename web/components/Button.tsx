// Orange button, or a white one with an orange border when "plain" is set
type Props = React.ButtonHTMLAttributes<HTMLButtonElement> & { plain?: boolean };

export function Button({ plain, ...props }: Props) {
  const look = plain ? "border border-brand text-brand bg-white" : "border border-brand bg-brand text-white";
  return (
    <button
      type="button"
      className={`rounded-lg px-5 py-3 font-semibold cursor-pointer hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40 ${look}`}
      {...props}
    />
  );
}
