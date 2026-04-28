import { Search, Zap, Camera, ScanSearch, ShieldCheck, Eye, Flame, Activity } from "lucide-react";
import { useBlockRegistry } from "../../lib/blockRegistry";
import { useUiStore } from "../../store/uiStore";
import { useGraphStore } from "../../store/graphStore";
import { BlockCategorySection } from "./BlockCategorySection";

/** Quick-start mini-pipelines the user can add in one click. */
const QUICK_SNIPPETS = [
  {
    label: "Camera → Detection",
    icon: Camera,
    types: ["rtsp-stream", "frame-sampler", "yolo-detector"],
    color: "#f5a050",
  },
  {
    label: "Anomaly Monitor",
    icon: Eye,
    types: ["yolo-detector", "anomaly-scorer", "alert-trigger"],
    color: "#f5a050",
  },
  {
    label: "Safety Pipeline",
    icon: ShieldCheck,
    types: ["motion-detector", "pose-estimator", "dispatcher"],
    color: "#fbbf24",
  },
  {
    label: "Fire Watch",
    icon: Flame,
    types: ["rtsp-stream", "fire-smoke-detector", "alert-trigger"],
    color: "#f87171",
  },
  {
    label: "Motion Intel",
    icon: Activity,
    types: ["vehicle-detector", "object-tracker", "annotator"],
    color: "#facc15",
  },
] as const;

export function BlockPalette() {
  const blocks = useBlockRegistry();
  const query = useUiStore((state) => state.paletteQuery);
  const setQuery = useUiStore((state) => state.setPaletteQuery);
  const addBlock = useGraphStore((s) => s.addBlock);
  const blockCount = useGraphStore((s) => s.blocks.length);

  const visibleBlocks = blocks.filter(
    (definition) =>
      definition.category !== "AI" &&
      !definition.type.startsWith("ai.") &&
      !definition.type.startsWith("ai-"),
  );

  const grouped = visibleBlocks.reduce<Record<string, typeof blocks>>((acc, definition) => {
    if (query && !definition.label.toLowerCase().includes(query.toLowerCase()) && !definition.type.toLowerCase().includes(query.toLowerCase())) {
      return acc;
    }
    acc[definition.category] ??= [];
    acc[definition.category].push(definition);
    return acc;
  }, {});

  const totalFiltered = Object.values(grouped).reduce((sum, arr) => sum + arr.length, 0);

  const handleQuickAdd = (types: readonly string[]) => {
    let x = 160;
    for (const type of types) {
      addBlock(type, { x, y: 220 });
      x += 260;
    }
  };

  return (
    <section className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-md border border-stone-200 bg-white">
      {/* Header with block count */}
      <div className="flex items-center justify-between px-4 pt-3 pb-1">
        <span className="text-[10px] font-bold uppercase tracking-[0.12em] text-orange-600">Block Palette</span>
        <span className="rounded-full bg-yellow-400 px-2 py-0.5 text-[10px] font-bold text-black shadow-sm shadow-yellow-400/30">
          {blockCount} on canvas
        </span>
      </div>

      {/* Quick pipeline snippets — wrap so they never push the panel wider */}
      <div className="flex flex-wrap gap-1.5 px-3 pb-2">
        {QUICK_SNIPPETS.map((snippet) => {
          const Icon = snippet.icon;
          return (
            <button
              key={snippet.label}
              onClick={() => handleQuickAdd(snippet.types)}
              className="flex min-w-0 flex-1 basis-[calc(50%-0.375rem)] items-center gap-1 rounded-md border border-orange-200 bg-orange-50 px-2 py-1.5 text-[10px] font-medium text-orange-700 hover:border-yellow-400 hover:text-yellow-800 hover:bg-yellow-50 hover:shadow-sm hover:shadow-yellow-300/30 transition-all"
              title={`Quick-add: ${snippet.types.join(" → ")}`}
            >
              <Icon size={11} style={{ color: snippet.color }} />
              <span className="truncate">{snippet.label}</span>
            </button>
          );
        })}
      </div>

      {/* Search */}
      <div className="mx-3 mb-2 flex items-center gap-2 rounded-md border border-orange-200 bg-white px-3 py-2 focus-within:ring-2 focus-within:ring-yellow-400/50 focus-within:border-yellow-400 transition-all">
        <Search size={14} className="text-orange-400" />
        <input
          className="w-full border-none bg-transparent text-sm text-stone-800 outline-none placeholder:text-stone-400"
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search blocks..."
          value={query}
        />
        {query && (
          <span className="text-[9px] text-stone-500 shrink-0">{totalFiltered}</span>
        )}
      </div>

      {/* Categories */}
      <div className="space-y-2 overflow-y-auto overflow-x-hidden px-3 pb-3">
        {Object.entries(grouped).map(([category, blocks]) => (
          <BlockCategorySection key={category} category={category} blocks={blocks} />
        ))}
        {totalFiltered === 0 && (
          <div className="flex flex-col items-center gap-2 py-8 text-center">
            <Zap size={20} className="text-stone-400" />
            <p className="text-xs text-stone-500">No blocks match "{query}"</p>
          </div>
        )}
      </div>
    </section>
  );
}
