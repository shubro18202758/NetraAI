/**
 * BackendProcessLog — real-time scrolling log of backend processes
 * during autonomous pipeline execution.
 *
 * Shows model loading, library imports, resource downloads,
 * executor initialization, and inference activity with color-coded entries.
 */

import { useRef, useEffect } from "react";
import {
  Terminal,
  Cpu,
  Package,
  Download,
  Zap,
  CheckCircle2,
  AlertTriangle,
  Loader2,
  Server,
  Cog,
} from "lucide-react";
import clsx from "clsx";
import {
  useAutonomousStore,
  type ProcessLogEntry,
} from "../../store/autonomousStore";

// ── Category visuals ─────────────────────────────────────────────

const CATEGORY_VIS: Record<
  string,
  { icon: typeof Cpu; color: string; badge: string }
> = {
  model: {
    icon: Cpu,
    color: "text-orange-600",
    badge: "bg-orange-500/20 text-orange-700",
  },
  package: {
    icon: Package,
    color: "text-yellow-600",
    badge: "bg-yellow-500/20 text-yellow-700",
  },
  resource: {
    icon: Download,
    color: "text-amber-600",
    badge: "bg-amber-500/20 text-amber-700",
  },
  inference: {
    icon: Zap,
    color: "text-amber-600",
    badge: "bg-amber-500/20 text-amber-700",
  },
  system: {
    icon: Server,
    color: "text-stone-400",
    badge: "bg-stone-200/20 text-stone-700",
  },
};

const ACTION_ICONS: Record<string, typeof Cpu> = {
  creating_executor: Cog,
  loading_model: Loader2,
  model_ready: CheckCircle2,
  fallback: AlertTriangle,
  fallback_attempt: AlertTriangle,
  opencv_fallback: AlertTriangle,
};

// ── Component ────────────────────────────────────────────────────

export default function BackendProcessLog() {
  const processLog = useAutonomousStore((s) => s.processLog);
  const currentPhase = useAutonomousStore((s) => s.currentPhase);
  const active = useAutonomousStore((s) => s.active);

  const scrollRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom on new entries
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [processLog.length]);

  return (
    <div className="rounded-lg border border-orange-200 bg-orange-100/15 overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-orange-200 px-3 py-2">
        <div className="flex items-center gap-2 text-xs font-medium text-amber-600">
          <Terminal className="h-3.5 w-3.5" />
          Backend Processes
          {active && (
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-amber-400 opacity-60" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-amber-400" />
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-[10px] text-stone-500">
          {currentPhase && (
            <span className="rounded bg-orange-100 px-1.5 py-0.5 uppercase tracking-wider">
              {currentPhase}
            </span>
          )}
          <span>{processLog.length} events</span>
        </div>
      </div>

      {/* Log entries */}
      <div
        ref={scrollRef}
        className="max-h-52 overflow-y-auto scrollbar-thin scrollbar-thumb-stone-700 px-2 py-1.5 space-y-0.5"
      >
        {processLog.length === 0 ? (
          <div className="flex items-center justify-center py-6 text-xs text-stone-400">
            <Server className="h-4 w-4 mr-2" />
            Process events will appear here during pipeline execution
          </div>
        ) : (
          processLog.map((entry, i) => (
            <ProcessEntry key={i} entry={entry} />
          ))
        )}
      </div>
    </div>
  );
}

function ProcessEntry({ entry }: { entry: ProcessLogEntry }) {
  const vis = CATEGORY_VIS[entry.category] ?? CATEGORY_VIS.system;
  const ActionIcon = ACTION_ICONS[entry.action] ?? vis.icon;

  const time = new Date(entry.ts).toLocaleTimeString("en-GB", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

  return (
    <div className="flex items-start gap-2 rounded px-1.5 py-1 hover:bg-orange-100 transition group">
      <span className="shrink-0 text-[10px] font-mono text-stone-400 pt-0.5">
        {time}
      </span>
      <ActionIcon
        className={clsx("h-3 w-3 shrink-0 mt-0.5", vis.color)}
      />
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-1.5">
          <span className={clsx("rounded px-1 py-px text-[9px] font-medium uppercase tracking-wider", vis.badge)}>
            {entry.category}
          </span>
          <span className="text-[10px] text-stone-400">{entry.action}</span>
        </div>
        <p className="text-xs text-stone-400 leading-relaxed break-all mt-0.5">
          {entry.message}
        </p>
        {entry.detail && (
          <div className="mt-0.5 text-[10px] text-stone-400 font-mono opacity-0 group-hover:opacity-100 transition-opacity">
            {Object.entries(entry.detail).map(([k, v]) => (
              <span key={k} className="mr-2">
                {k}={typeof v === "object" ? JSON.stringify(v) : String(v)}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
