/**
 * ModelRegistryPanel — Manages visibility into pre-trained models,
 * libraries, frameworks, and packages used during the pipeline.
 *
 * Shows lifecycle: download → load → active → fallback chain,
 * with real-time status from processLog events.
 */

import { useMemo } from "react";
import {
  Cpu,
  Package,
  Layers,
  CheckCircle2,
  XCircle,
  Loader2,
  ArrowRightLeft,
  BarChart3,
} from "lucide-react";
import clsx from "clsx";
import {
  useAutonomousStore,
  type ProcessLogEntry,
} from "../../store/autonomousStore";

// ── Types ────────────────────────────────────────────────────────

interface ModelEntry {
  name: string;
  status: "loading" | "ready" | "failed" | "fallback";
  executor?: string;
  framework?: string;
  events: ProcessLogEntry[];
}

// ── Component ────────────────────────────────────────────────────

export default function ModelRegistryPanel() {
  const processLog = useAutonomousStore((s) => s.processLog);
  const techStack = useAutonomousStore((s) => s.techStack);

  // Build model registry from process log events
  const modelEntries = useMemo(() => {
    const registry = new Map<string, ModelEntry>();

    for (const entry of processLog) {
      if (entry.category !== "model") continue;

      const name =
        (entry.detail?.model_name as string) ??
        (entry.detail?.executor as string) ??
        entry.action;

      if (!name) continue;

      let existing = registry.get(name);
      if (!existing) {
        existing = { name, status: "loading", events: [] };
        registry.set(name, existing);
      }

      existing.events.push(entry);

      if (entry.detail?.executor)
        existing.executor = String(entry.detail.executor);
      if (entry.detail?.framework)
        existing.framework = String(entry.detail.framework);

      switch (entry.action) {
        case "model_ready":
          existing.status = "ready";
          break;
        case "fallback":
        case "fallback_attempt":
        case "opencv_fallback":
          existing.status = "fallback";
          break;
        case "loading_model":
        case "creating_executor":
          existing.status = "loading";
          break;
      }
    }

    return Array.from(registry.values());
  }, [processLog]);

  // Count by status
  const counts = useMemo(() => {
    const c = { loading: 0, ready: 0, failed: 0, fallback: 0 };
    for (const m of modelEntries) c[m.status]++;
    return c;
  }, [modelEntries]);

  // Merge with techStack models for a full view
  const techModels = techStack.models;
  const techPackageCount = techStack.items.length;

  return (
    <div className="rounded-lg border border-orange-200 bg-orange-100/15 overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-orange-200 px-3 py-2">
        <div className="flex items-center gap-2 text-xs font-medium text-orange-600">
          <Layers className="h-3.5 w-3.5" />
          Model &amp; Library Registry
        </div>
        <div className="flex items-center gap-2">
          {counts.ready > 0 && (
            <span className="flex items-center gap-1 text-[10px] text-amber-600">
              <CheckCircle2 className="h-3 w-3" />
              {counts.ready}
            </span>
          )}
          {counts.loading > 0 && (
            <span className="flex items-center gap-1 text-[10px] text-yellow-600">
              <Loader2 className="h-3 w-3 animate-spin" />
              {counts.loading}
            </span>
          )}
          {counts.fallback > 0 && (
            <span className="flex items-center gap-1 text-[10px] text-amber-600">
              <ArrowRightLeft className="h-3 w-3" />
              {counts.fallback}
            </span>
          )}
        </div>
      </div>

      {/* Summary bar */}
      <div className="grid grid-cols-3 gap-px border-b border-orange-200 bg-orange-50">
        <SummaryStat
          label="Models"
          value={techModels.length + modelEntries.length}
          icon={<Cpu className="h-3 w-3 text-orange-600" />}
        />
        <SummaryStat
          label="Packages"
          value={techPackageCount}
          icon={<Package className="h-3 w-3 text-yellow-600" />}
        />
        <SummaryStat
          label="Events"
          value={processLog.filter((e) => e.category === "model").length}
          icon={<BarChart3 className="h-3 w-3 text-amber-600" />}
        />
      </div>

      {/* Model lifecycle cards */}
      <div className="max-h-56 overflow-y-auto scrollbar-thin scrollbar-thumb-stone-700 px-2 py-2 space-y-1.5">
        {/* Models from process log (lifecycle) */}
        {modelEntries.map((m) => (
          <ModelLifecycleCard key={m.name} model={m} />
        ))}

        {/* TechStack models if no process events yet */}
        {modelEntries.length === 0 && techModels.length > 0 && (
          <>
            {techModels.map((m, i) => (
              <div
                key={i}
                className="flex items-center gap-2 rounded border border-amber-500/20 bg-amber-500/5 px-2 py-1.5"
              >
                <Package className="h-3.5 w-3.5 text-amber-600 shrink-0" />
                <div className="min-w-0 flex-1">
                  <span className="text-xs font-medium text-amber-200 block truncate">
                    {m.name}
                  </span>
                  <span className="text-[10px] text-amber-600/60 truncate block">
                    {m.type} — {m.reason}
                  </span>
                </div>
              </div>
            ))}
          </>
        )}

        {/* Empty state */}
        {modelEntries.length === 0 && techModels.length === 0 && (
          <div className="flex items-center justify-center py-6 text-xs text-stone-400">
            <Layers className="h-4 w-4 mr-2" />
            Model activity will appear during detection
          </div>
        )}
      </div>

      {/* Active model (from techStack) */}
      {techStack.activeModel && (
        <div className="border-t border-orange-200 px-3 py-2">
          <div className="flex items-center gap-2 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1.5">
            <CheckCircle2 className="h-4 w-4 text-amber-600 shrink-0" />
            <div className="min-w-0 flex-1">
              <span className="text-xs font-semibold text-amber-700">
                Active: {techStack.activeModel.executor}
              </span>
              <span className="text-[10px] text-amber-600/60 block truncate">
                {techStack.activeModel.path}
                {techStack.activeModel.framework && ` · ${techStack.activeModel.framework}`}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Sub-components ───────────────────────────────────────────────

function SummaryStat({
  label,
  value,
  icon,
}: {
  label: string;
  value: number;
  icon: React.ReactNode;
}) {
  return (
    <div className="flex items-center justify-center gap-1.5 px-2 py-1.5">
      {icon}
      <span className="text-sm font-bold text-stone-800">{value}</span>
      <span className="text-[9px] text-stone-500 uppercase tracking-wider">{label}</span>
    </div>
  );
}

const STATUS_VIS: Record<
  string,
  { icon: typeof Cpu; color: string; border: string; label: string }
> = {
  loading: {
    icon: Loader2,
    color: "text-yellow-600",
    border: "border-yellow-500/20",
    label: "LOADING",
  },
  ready: {
    icon: CheckCircle2,
    color: "text-amber-600",
    border: "border-amber-500/20",
    label: "READY",
  },
  failed: {
    icon: XCircle,
    color: "text-red-400",
    border: "border-red-500/20",
    label: "FAILED",
  },
  fallback: {
    icon: ArrowRightLeft,
    color: "text-amber-600",
    border: "border-amber-500/20",
    label: "FALLBACK",
  },
};

function ModelLifecycleCard({ model }: { model: ModelEntry }) {
  const vis = STATUS_VIS[model.status] ?? STATUS_VIS.loading;
  const StatusIcon = vis.icon;
  const isAnimated = model.status === "loading";

  return (
    <div className={clsx("rounded border bg-orange-50 px-2 py-1.5", vis.border)}>
      <div className="flex items-center gap-2">
        <StatusIcon
          className={clsx("h-3.5 w-3.5 shrink-0", vis.color, isAnimated && "animate-spin")}
        />
        <div className="min-w-0 flex-1">
          <span className="text-xs font-medium text-stone-800 block truncate">
            {model.name}
          </span>
          <div className="flex items-center gap-2 text-[10px] text-stone-500">
            {model.executor && <span>{model.executor}</span>}
            {model.framework && (
              <span className="rounded bg-orange-100 px-1 py-px">{model.framework}</span>
            )}
            <span className={clsx("font-bold uppercase tracking-wider", vis.color)}>
              {vis.label}
            </span>
          </div>
        </div>
        <span className="shrink-0 text-[10px] text-stone-400">
          {model.events.length} event{model.events.length !== 1 && "s"}
        </span>
      </div>
    </div>
  );
}
