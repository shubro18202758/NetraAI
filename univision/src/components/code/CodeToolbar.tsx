import { useCodeStore } from "../../store/codeStore";

export function CodeToolbar() {
  const code = useCodeStore((s) => s.code);

  const handleCopy = async () => {
    if (!code) return;
    await navigator.clipboard.writeText(code);
  };

  const handleDownload = () => {
    if (!code) return;
    const blob = new Blob([code], { type: "text/x-python" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "pipeline.py";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex gap-2">
      <button
        onClick={handleCopy}
        disabled={!code}
        className="rounded-md border border-orange-200 bg-white px-3 py-1.5 text-xs font-semibold text-stone-700 hover:bg-orange-50 hover:border-orange-400 transition-all focus:ring-2 focus:ring-orange-400/30 outline-none disabled:opacity-40 disabled:cursor-not-allowed"
      >
        Copy
      </button>
      <button
        onClick={handleDownload}
        disabled={!code}
        className="rounded-md border border-orange-200 bg-white px-3 py-1.5 text-xs font-semibold text-stone-700 hover:bg-orange-50 hover:border-orange-400 transition-all focus:ring-2 focus:ring-orange-400/30 outline-none disabled:opacity-40 disabled:cursor-not-allowed"
      >
        Download
      </button>
    </div>
  );
}
