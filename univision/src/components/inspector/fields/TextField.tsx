interface Props {
  label: string;
  value: string | number | boolean | undefined;
  onChange: (value: string) => void;
}

export function TextField({ label, value, onChange }: Props) {
  return (
    <label className="block">
      <span className="mb-2 block text-xs uppercase tracking-[0.2em] text-stone-400">{label}</span>
      <input
        className="w-full rounded-md border border-orange-200 bg-orange-50 px-3 py-2 text-sm text-stone-800 outline-none focus:ring-2 focus:ring-orange-300/20 focus:border-orange-200 transition-all placeholder:text-stone-400"
        onChange={(event) => onChange(event.target.value)}
        value={String(value ?? "")}
      />
    </label>
  );
}
