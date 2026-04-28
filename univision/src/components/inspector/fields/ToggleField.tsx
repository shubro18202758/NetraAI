interface Props {
  label: string;
  value: string | number | boolean | undefined;
  onChange: (value: boolean) => void;
}

export function ToggleField({ label, value, onChange }: Props) {
  return (
    <label className="flex items-center justify-between rounded-md border border-orange-200 bg-orange-50 px-4 py-3 hover:bg-white transition-all group cursor-pointer font-medium">
      <span className="text-sm text-stone-700 group-hover:text-stone-900 transition-colors">{label}</span>
      <input 
        checked={Boolean(value)} 
        onChange={(event) => onChange(event.target.checked)} 
        type="checkbox" 
        className="h-4 w-4 rounded border-orange-200 text-stone-500 focus:ring-orange-300/20"
      />
    </label>
  );
}
