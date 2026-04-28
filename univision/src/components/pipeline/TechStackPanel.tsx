/**
 * TechStackPanel — Real-time transparency panel showing every
 * pre-trained model, package, library, and framework active during
 * computer vision processing.  Flushes visually when an anomaly
 * is flagged or when the cleanup phase runs.
 */

import { useMemo } from "react";
import {
  Cpu,
  Box,
  Layers,
  Brain,
  Zap,
  Server,
  Package,
  XCircle,
  CheckCircle2,
  AlertTriangle,
} from "lucide-react";
import clsx from "clsx";
import {
  useAutonomousStore,
  type TechStackItem,
  type TechStackModel,
  type ActiveModelInfo,
  type LlmInfo,
  type TechStackSnapshot,
} from "../../store/autonomousStore";

// ── Category → icon & colour mapping ────────────────────────────

const CATEGORY_META: Record<
  string,
  { icon: typeof Cpu; color: string; bg: string }
> = {
  "deep-learning-framework": {
    icon: Layers,
    color: "text-orange-600",
    bg: "bg-orange-400/10 border-orange-400/20",
  },
  "object-detection": {
    icon: Zap,
    color: "text-rose-400",
    bg: "bg-rose-400/10 border-rose-400/20",
  },
  "transformer-models": {
    icon: Brain,
    color: "text-orange-600",
    bg: "bg-orange-400/10 border-orange-400/20",
  },
  "computer-vision": {
    icon: Cpu,
    color: "text-yellow-600",
    bg: "bg-yellow-400/10 border-yellow-400/20",
  },
  "array-processing": {
    icon: Box,
    color: "text-sky-400",
    bg: "bg-sky-400/10 border-sky-400/20",
  },
  "inference-runtime": {
    icon: Server,
    color: "text-amber-600",
    bg: "bg-amber-400/10 border-amber-400/20",
  },
  "image-processing": {
    icon: Cpu,
    color: "text-amber-600",
    bg: "bg-amber-400/10 border-amber-400/20",
  },
  "model-hub": {
    icon: Package,
    color: "text-teal-400",
    bg: "bg-teal-400/10 border-teal-400/20",
  },
  "gpu-monitoring": {
    icon: Cpu,
    color: "text-lime-400",
    bg: "bg-lime-400/10 border-lime-400/20",
  },
  ocr: {
    icon: Brain,
    color: "text-pink-400",
    bg: "bg-pink-400/10 border-pink-400/20",
  },
};

const DEFAULT_CAT = {
  icon: Package,
  color: "text-stone-400",
  bg: "bg-orange-50 border-stone-400/20",
};

function catMeta(category: string) {
  return CATEGORY_META[category] ?? DEFAULT_CAT;
}

// ── Flush overlay animation ─────────────────────────────────────

function FlushOverlay({ label }: { label: string }) {
  return (
    <div className="absolute inset-0 z-10 flex items-center justify-center rounded-lg bg-red-50 border border-red-300 backdrop-blur-sm animate-pulse">
      <div className="flex items-center gap-2">
        <XCircle className="h-5 w-5 text-red-500" />
        <span className="text-sm font-bold text-red-600 tracking-wide">
          {label}
        </span>
      </div>
    </div>
  );
}

// ── Sub-components ──────────────────────────────────────────────

function LlmBadge({ llm }: { llm: LlmInfo }) {
  return (
    <div className="flex items-center gap-2 rounded-md border border-orange-500/20 bg-orange-500/10 px-2.5 py-1.5">
      <Brain className="h-4 w-4 text-orange-600 shrink-0" />
      <div className="min-w-0 flex-1">
        <p className="text-xs font-semibold text-orange-700">{llm.name}</p>
        <p className="text-[10px] text-orange-600/70 truncate">
          {llm.variant} · {llm.backend}
        </p>
      </div>
      <span className="shrink-0 rounded bg-orange-500/20 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-orange-700">
        LLM
      </span>
    </div>
  );
}

function ActiveModelBadge({ model }: { model: ActiveModelInfo }) {
  return (
    <div className="flex items-center gap-2 rounded-md border border-amber-500/20 bg-amber-500/10 px-2.5 py-1.5">
      <Zap className="h-4 w-4 text-amber-600 shrink-0" />
      <div className="min-w-0 flex-1">
        <p className="text-xs font-semibold text-amber-700">
          {model.executor}
        </p>
        <p className="text-[10px] text-amber-600/70 truncate">{model.path}</p>
      </div>
      {model.framework && (
        <span className="shrink-0 rounded bg-amber-500/20 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-amber-700">
          {model.framework}
        </span>
      )}
    </div>
  );
}

function PackageCard({ item }: { item: TechStackItem }) {
  const meta = catMeta(item.category);
  const Icon = meta.icon;
  return (
    <div
      className={clsx(
        "flex items-center gap-2 rounded-md border px-2 py-1.5 transition-all",
        meta.bg,
      )}
    >
      <Icon className={clsx("h-3.5 w-3.5 shrink-0", meta.color)} />
      <div className="min-w-0 flex-1">
        <span className="text-xs font-medium text-stone-800 truncate block">
          {item.display}
        </span>
        <span className="text-[10px] text-stone-500 truncate block">
          {item.role !== "core" ? item.role : item.category}
        </span>
      </div>
      <span className="shrink-0 rounded bg-orange-100 px-1.5 py-0.5 text-[9px] font-mono text-stone-400">
        {item.version !== "n/a" ? `v${item.version}` : "—"}
      </span>
    </div>
  );
}

function ModelCard({ model }: { model: TechStackModel }) {
  return (
    <div className="flex items-center gap-2 rounded-md border border-amber-500/20 bg-amber-500/10 px-2 py-1.5">
      <Package className="h-3.5 w-3.5 text-amber-600 shrink-0" />
      <div className="min-w-0 flex-1">
        <span className="text-xs font-medium text-amber-200 truncate block">
          {model.name}
        </span>
        <span className="text-[10px] text-amber-600/70 truncate block">
          {model.type} — {model.reason}
        </span>
      </div>
    </div>
  );
}

// ── Status indicator ────────────────────────────────────────────

function StatusIndicator({ snapshot }: { snapshot: TechStackSnapshot }) {
  if (snapshot.flushed) {
    return (
      <span className="flex items-center gap-1 text-[10px] font-medium text-red-400">
        <AlertTriangle className="h-3 w-3" />
        FLUSHED
      </span>
    );
  }
  if (snapshot.action === "model_loaded") {
    return (
      <span className="flex items-center gap-1 text-[10px] font-medium text-amber-600">
        <CheckCircle2 className="h-3 w-3" />
        ACTIVE
      </span>
    );
  }
  if (snapshot.items.length > 0) {
    return (
      <span className="flex items-center gap-1 text-[10px] font-medium text-yellow-600">
        <Cpu className="h-3 w-3" />
        LOADED
      </span>
    );
  }
  return (
    <span className="text-[10px] text-stone-500">IDLE</span>
  );
}

// ── Main panel ──────────────────────────────────────────────────

export function TechStackPanel() {
  const techStack = useAutonomousStore((s) => s.techStack);
  const active = useAutonomousStore((s) => s.active);

  const { corePackages, inferencePackages } = useMemo(() => {
    const core: TechStackItem[] = [];
    const inference: TechStackItem[] = [];
    for (const item of techStack.items) {
      if (item.role === "core") {
        core.push(item);
      } else {
        inference.push(item);
      }
    }
    return { corePackages: core, inferencePackages: inference };
  }, [techStack.items]);

  const hasContent =
    techStack.items.length > 0 ||
    techStack.models.length > 0 ||
    !!techStack.llm ||
    !!techStack.activeModel;

  if (!hasContent && !active) return null;

  const showFlush = techStack.flushed;

  return (
    <div className="relative rounded-lg border border-orange-200 bg-orange-50">
      {/* Flush overlay */}
      {showFlush && (
        <FlushOverlay
          label={
            techStack.action === "anomaly_flush"
              ? "ANOMALY DETECTED — STACK SNAPSHOT"
              : "TECH STACK FLUSHED"
          }
        />
      )}

      {/* Header */}
      <div className="flex items-center gap-2 border-b border-orange-200 px-3 py-2">
        <Cpu className="h-3.5 w-3.5 text-yellow-600" />
        <span className="text-xs font-semibold text-stone-700 tracking-wide">
          CV Tech Stack
        </span>
        <StatusIndicator snapshot={techStack} />
        <span className="ml-auto text-[9px] text-stone-400 font-mono">
          {techStack.phase ? `phase:${techStack.phase}` : ""}
        </span>
      </div>

      {/* Body */}
      <div
        className={clsx(
          "p-3 space-y-3 transition-opacity duration-500",
          showFlush && "opacity-30",
        )}
      >
        {/* LLM */}
        {techStack.llm && <LlmBadge llm={techStack.llm} />}

        {/* Active model (during detect phase) */}
        {techStack.activeModel && (
          <ActiveModelBadge model={techStack.activeModel} />
        )}

        {/* Acquired models */}
        {techStack.models.length > 0 && (
          <div>
            <div className="flex items-center gap-1.5 mb-1.5">
              <Package className="h-3 w-3 text-amber-600" />
              <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
                Pre-trained Models ({techStack.models.length})
              </span>
            </div>
            <div className="space-y-1">
              {techStack.models.map((m, i) => (
                <ModelCard key={i} model={m} />
              ))}
            </div>
          </div>
        )}

        {/* Core packages */}
        {corePackages.length > 0 && (
          <div>
            <div className="flex items-center gap-1.5 mb-1.5">
              <Box className="h-3 w-3 text-sky-400" />
              <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
                Core Libraries ({corePackages.length})
              </span>
            </div>
            <div className="space-y-1">
              {corePackages.map((item, i) => (
                <PackageCard key={i} item={item} />
              ))}
            </div>
          </div>
        )}

        {/* Inference / Optional packages */}
        {inferencePackages.length > 0 && (
          <div>
            <div className="flex items-center gap-1.5 mb-1.5">
              <Layers className="h-3 w-3 text-orange-600" />
              <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
                Inference & ML Frameworks ({inferencePackages.length})
              </span>
            </div>
            <div className="space-y-1">
              {inferencePackages.map((item, i) => (
                <PackageCard key={i} item={item} />
              ))}
            </div>
          </div>
        )}

        {/* Inventory summary (post-acquire) */}
        {techStack.inventory && (
          <div className="rounded-md border border-orange-200 bg-orange-100 p-2">
            <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
              Resource Inventory
            </span>
            <div className="mt-1 grid grid-cols-3 gap-2">
              {Object.entries(techStack.inventory).map(([key, val]) => (
                <div key={key} className="text-center">
                  <p className="text-xs font-bold text-stone-700">
                    {Array.isArray(val) ? val.length : String(val)}
                  </p>
                  <p className="text-[9px] text-stone-500">
                    {key.replace(/_/g, " ")}
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Empty state */}
        {!hasContent && active && (
          <p className="text-xs text-stone-500 italic text-center py-2">
            Waiting for pipeline to initialise tech stack…
          </p>
        )}
      </div>
    </div>
  );
}
