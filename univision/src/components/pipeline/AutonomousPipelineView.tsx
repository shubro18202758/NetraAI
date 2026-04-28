/**
 * AutonomousPipelineView — Full-transparency UI for the Qwen 3.5
 * autonomous anomaly detection pipeline.
 *
 * Shows 6-phase timeline, real-time activity, detection feed,
 * and final analysis with CoT / risk / impact.
 */

import { useState, useEffect, useRef, useCallback } from "react";
import {
  Brain,
  Eye,
  Download,
  Scan,
  FileSearch,
  Trash2,
  CheckCircle2,
  Loader2,
  AlertTriangle,
  Circle,
  Send,
  RotateCcw,
  ChevronDown,
  ChevronRight,
  Sparkles,
  Activity,
  Shield,
  Lightbulb,
  Target,
  Clock,
  Zap,
  Package,
  ArrowRight,
} from "lucide-react";
import clsx from "clsx";
import {
  useAutonomousStore,
  type ActivityLogEntry,
  type ResourceProgress,
  type FrameProgress,
} from "../../store/autonomousStore";
import { useComposeStore } from "../../store/composeStore";
import { useGraphStore } from "../../store/graphStore";
import type {
  AutonomousPhase,
  AutonomousDetection,
  AutonomousAnalysis,
  WorkflowContext,
} from "../../types/api";
import { AutonomousAnalysisModal } from "./AutonomousAnalysisModal";
import { TechStackPanel } from "./TechStackPanel";
import LiveFramePreview from "./LiveFramePreview";
import BackendProcessLog from "./BackendProcessLog";
import ModelRegistryPanel from "./ModelRegistryPanel";

// ── Phase metadata ──────────────────────────────────────────────

const PHASE_META: Record<
  AutonomousPhase,
  { label: string; icon: typeof Brain; color: string; desc: string }
> = {
  plan: {
    label: "Plan",
    icon: Brain,
    color: "text-orange-600",
    desc: "Qwen 3.5 analyses your prompt and creates a detection strategy",
  },
  scout: {
    label: "Scout",
    icon: Eye,
    color: "text-yellow-600",
    desc: "Qwen 3.5 examines a sample frame to refine the plan",
  },
  acquire: {
    label: "Acquire",
    icon: Download,
    color: "text-amber-600",
    desc: "Downloading models and packages from the internet",
  },
  detect: {
    label: "Detect",
    icon: Scan,
    color: "text-amber-600",
    desc: "Processing video frames for anomaly detection",
  },
  analyse: {
    label: "Analyse",
    icon: FileSearch,
    color: "text-rose-400",
    desc: "Qwen 3.5 produces CoT reasoning, risk and impact analysis",
  },
  cleanup: {
    label: "Cleanup",
    icon: Trash2,
    color: "text-stone-400",
    desc: "Flushing all acquired resources to free memory",
  },
  complete: {
    label: "Complete",
    icon: CheckCircle2,
    color: "text-green-400",
    desc: "Pipeline finished",
  },
};

const PHASE_ORDER: AutonomousPhase[] = [
  "plan",
  "scout",
  "acquire",
  "detect",
  "analyse",
  "cleanup",
];

// ── Risk colors ─────────────────────────────────────────────────

const RISK_COLORS: Record<string, string> = {
  LOW: "text-green-400 bg-green-400/10 border-green-400/30",
  MEDIUM: "text-amber-600 bg-amber-400/10 border-amber-400/30",
  HIGH: "text-orange-600 bg-orange-400/10 border-orange-400/30",
  CRITICAL: "text-red-400 bg-red-400/10 border-red-400/30",
};

// ── Main component ──────────────────────────────────────────────

export function AutonomousPipelineView() {
  const {
    active,
    jobId,
    prompt: currentPrompt,
    error,
    currentPhase,
    phases,
    plan,
    resources,
    frameProgress,
    detections,
    anomalyFrames,
    totalFrames,
    analysis,
    cleanupSummary,
    totalElapsedMs,
    phasesCompleted,
    log,
    start,
    reset,
    startListening,
    openAnalysisModal,
  } = useAutonomousStore();

  const [prompt, setPrompt] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [expandedPhase, setExpandedPhase] = useState<AutonomousPhase | null>(null);
  const logEndRef = useRef<HTMLDivElement>(null);

  // ── Bridge from Compose Workflow ──────────────────────────────
  const composePrompt = useComposeStore((s) => s.promptHistory[0] ?? "");
  const composeResult = useComposeStore((s) => s.result);
  const graphBlocks = useGraphStore((s) => s.blocks);
  const graphConnections = useGraphStore((s) => s.connections);

  // Pre-fill prompt and video source from the composed workflow
  const hasWorkflowContext = !!composePrompt && graphBlocks.length > 0;
  useEffect(() => {
    if (!active && !isDoneRef.current) {
      // Always inherit prompt from compose workflow when one exists
      if (composePrompt && !prompt) setPrompt(composePrompt);
      // Try to extract video source from graph blocks, or find uploaded video
      if (!sourceUrl) {
        const videoBlock = graphBlocks.find(
          (b) => b.type === "video-file" || b.type === "rtsp-stream",
        );
        const videoPath =
          (videoBlock?.config?.path as string) ??
          (videoBlock?.config?.streamUrl as string) ??
          "";
        if (videoPath) setSourceUrl(videoPath);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [composePrompt, graphBlocks]);

  // Ref for isDone to avoid stale closure in useEffect
  const isDoneRef = useRef(false);
  isDoneRef.current = !active && phasesCompleted.length > 0;

  /** Build workflow context from the compose graph to send to the backend. */
  const buildWorkflowContext = useCallback((): WorkflowContext | undefined => {
    if (!composePrompt && graphBlocks.length === 0) return undefined;
    return {
      compose_prompt: composePrompt,
      blocks: graphBlocks.map((b) => ({
        id: b.id,
        type: b.type,
        label: b.label,
        category: b.category,
        instruction: (b.config?.instruction as string) ?? "",
        config: b.config ?? {},
      })),
      connections: graphConnections.map((c) => ({
        from_block: c.source,
        to_block: c.target,
      })),
    };
  }, [composePrompt, graphBlocks, graphConnections]);

  // Subscribe to WebSocket events on mount
  useEffect(() => {
    const unsub = startListening();
    return unsub;
  }, [startListening]);

  // Auto-expand current phase
  useEffect(() => {
    if (currentPhase && currentPhase !== "complete") {
      setExpandedPhase(currentPhase);
    }
  }, [currentPhase]);

  // Auto-scroll activity log
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [log.length]);

  const handleStart = useCallback(async () => {
    // In workflow mode, prompt comes from compose; only video source is truly required
    const effectivePrompt = prompt.trim() || composePrompt.trim();
    if (!effectivePrompt || !sourceUrl.trim()) return;
    const wfCtx = buildWorkflowContext();
    await start({
      prompt: effectivePrompt,
      source_url: sourceUrl.trim(),
      ...(wfCtx ? { workflow_context: wfCtx } : {}),
    });
  }, [prompt, composePrompt, sourceUrl, start, buildWorkflowContext]);

  const isDone = !active && phasesCompleted.length > 0;

  return (
    <div className="flex h-full flex-col overflow-hidden">
      {/* Header */}
      <div className="flex items-center gap-3 border-b border-orange-200 bg-orange-50 px-4 py-3">
        {hasWorkflowContext ? (
          <Zap className="h-5 w-5 text-amber-600" />
        ) : (
          <Sparkles className="h-5 w-5 text-orange-600" />
        )}
        <h2 className="text-sm font-semibold tracking-wide text-stone-800">
          {hasWorkflowContext ? "Workflow Execution" : "Autonomous Pipeline"}
        </h2>
        {jobId && (
          <span className="ml-2 rounded bg-orange-500 px-2 py-0.5 text-xs font-mono text-stone-400">
            {jobId}
          </span>
        )}
        {active && (
          <span className="ml-auto flex items-center gap-1.5 text-xs text-amber-600">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            Running
          </span>
        )}
        {isDone && !error && (
          <span className="ml-auto flex items-center gap-1.5 text-xs text-green-400">
            <CheckCircle2 className="h-3.5 w-3.5" />
            Complete — {(totalElapsedMs / 1000).toFixed(1)}s
          </span>
        )}
        {error && (
          <span className="ml-auto flex items-center gap-1.5 text-xs text-red-400">
            <AlertTriangle className="h-3.5 w-3.5" />
            Error
          </span>
        )}
      </div>

      {/* Prompt input (when not running) */}
      {!active && !isDone && (
        <div className="border-b border-orange-200 bg-orange-100 p-4">
          {hasWorkflowContext ? (
            /* ── Workflow-driven mode: no redundant questions ── */
            <div className="space-y-3">
              <div className="flex items-center gap-2 rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2">
                <Sparkles className="h-4 w-4 text-amber-600 shrink-0" />
                <span className="text-xs text-amber-700">
                  <span className="font-semibold">Workflow-Driven Execution</span>
                  {composeResult
                    ? ` — ${composeResult.blocks.length} blocks, ${composeResult.connections.length} connections`
                    : ` — ${graphBlocks.length} blocks`}
                </span>
              </div>

              {/* Workflow intent */}
              <div className="rounded-md border border-orange-200 bg-orange-100 p-3">
                <div className="flex items-center gap-1.5 mb-1.5">
                  <Target className="h-3.5 w-3.5 text-orange-600" />
                  <span className="text-[10px] font-bold uppercase tracking-wider text-stone-400">
                    Detection Intent
                  </span>
                </div>
                <p className="text-sm text-stone-800 leading-relaxed">{composePrompt}</p>
              </div>

              {/* Workflow blocks summary */}
              <div className="rounded-md border border-orange-200 bg-orange-100 p-3">
                <div className="flex items-center gap-1.5 mb-2">
                  <Package className="h-3.5 w-3.5 text-yellow-600" />
                  <span className="text-[10px] font-bold uppercase tracking-wider text-stone-400">
                    Pipeline Blocks
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {graphBlocks.map((b, i) => (
                    <span
                      key={b.id}
                      className={clsx(
                        "inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[10px] font-medium border",
                        b.category === "detection" || b.category === "analysis"
                          ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
                          : b.category === "preprocessing"
                            ? "border-amber-500/30 bg-amber-500/10 text-amber-700"
                            : b.category === "source" || b.category === "ingest" || b.category === "ingestion"
                              ? "border-yellow-500/30 bg-yellow-500/10 text-yellow-700"
                              : "border-orange-200 bg-orange-50 text-stone-700",
                      )}
                    >
                      {i > 0 && <ArrowRight className="h-2.5 w-2.5 opacity-50" />}
                      {b.label}
                    </span>
                  ))}
                </div>
              </div>

              {/* Video source — still editable if needed */}
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-400">
                  Video source path
                </label>
                <input
                  type="text"
                  className="w-full rounded-md border border-orange-200 bg-orange-100/50 px-3 py-2 text-sm text-stone-800 placeholder-stone-500 focus:border-orange-500/50 focus:outline-none focus:ring-1 focus:ring-orange-500/30"
                  placeholder="src/data/uploads/videos/sample.mp4"
                  value={sourceUrl}
                  onChange={(e) => setSourceUrl(e.target.value)}
                />
              </div>

              <button
                className="flex items-center gap-2 rounded-md bg-amber-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-amber-500 disabled:opacity-40"
                onClick={handleStart}
                disabled={!sourceUrl.trim()}
              >
                <Zap className="h-4 w-4" />
                Execute Workflow Pipeline
              </button>
            </div>
          ) : (
            /* ── Manual mode: prompt-based detection ── */
            <div className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-400">
                  What anomaly should Qwen 3.5 detect?
                </label>
                <textarea
                  className="w-full resize-none rounded-md border border-orange-200 bg-orange-100/50 px-3 py-2 text-sm text-stone-800 placeholder-stone-500 focus:border-orange-500/50 focus:outline-none focus:ring-1 focus:ring-orange-500/30"
                  rows={2}
                  placeholder="e.g., Detect fire and smoke in the surveillance footage..."
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-400">
                  Video source path
                </label>
                <input
                  type="text"
                  className="w-full rounded-md border border-orange-200 bg-orange-100/50 px-3 py-2 text-sm text-stone-800 placeholder-stone-500 focus:border-orange-500/50 focus:outline-none focus:ring-1 focus:ring-orange-500/30"
                  placeholder="src/data/uploads/videos/sample.mp4"
                  value={sourceUrl}
                  onChange={(e) => setSourceUrl(e.target.value)}
                />
              </div>
              <button
                className="flex items-center gap-2 rounded-md bg-orange-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-orange-500 disabled:opacity-40"
                onClick={handleStart}
                disabled={!prompt.trim() || !sourceUrl.trim()}
              >
                <Send className="h-4 w-4" />
                Start Autonomous Detection
              </button>
            </div>
          )}
        </div>
      )}

      {/* Reset bar (when done) */}
      {isDone && (
        <div className="flex items-center gap-2 border-b border-orange-200 bg-orange-100 px-4 py-2">
          <span className="text-xs text-stone-400 truncate flex-1">
            Prompt: <span className="text-stone-700">{currentPrompt}</span>
          </span>
          {analysis && (
            <button
              className="flex items-center gap-1.5 rounded bg-orange-600/60 px-3 py-1 text-xs font-medium text-orange-200 hover:bg-orange-500/60 transition"
              onClick={openAnalysisModal}
            >
              <FileSearch className="h-3.5 w-3.5" />
              View Full Analysis
            </button>
          )}
          <button
            className="flex items-center gap-1.5 rounded bg-orange-500 px-3 py-1 text-xs text-stone-700 hover:bg-stone-600/50 transition"
            onClick={reset}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            New Run
          </button>
        </div>
      )}

      {/* Main content area */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Left: Phase timeline + details */}
        <div className="flex flex-col w-[55%] min-w-0 border-r border-orange-200">
          {/* Phase timeline */}
          <PhaseTimeline
            currentPhase={currentPhase}
            phases={phases}
            phasesCompleted={phasesCompleted}
            expandedPhase={expandedPhase}
            onToggle={(p) =>
              setExpandedPhase((prev) => (prev === p ? null : p))
            }
          />

          {/* Phase detail: scrollable */}
          <div className="flex-1 overflow-y-auto p-3 space-y-3">
            {/* Persistent live frame preview — stays visible across all
                phases so operators never lose sight of what the pipeline
                is seeing, even once detection transitions to analyse. */}
            <LiveFramePreview />
            {currentPhase === "plan" || expandedPhase === "plan"
              ? <PlanDetail plan={plan} phase={phases.plan} />
              : null}
            {currentPhase === "scout" || expandedPhase === "scout"
              ? <ScoutDetail phase={phases.scout} />
              : null}
            {currentPhase === "acquire" || expandedPhase === "acquire"
              ? <AcquireDetail resources={resources} />
              : null}
            {(currentPhase === "detect" || expandedPhase === "detect") && (
              <DetectDetail
                frameProgress={frameProgress}
                detections={detections}
                anomalyFrames={anomalyFrames}
              />
            )}
            {(currentPhase === "analyse" ||
              expandedPhase === "analyse" ||
              isDone) &&
              analysis && <AnalysisDetail analysis={analysis} />}
            {(currentPhase === "cleanup" || expandedPhase === "cleanup") &&
              cleanupSummary && (
                <CleanupDetail summary={cleanupSummary} />
              )}
            {error && (
              <div className="rounded-lg border border-red-300 bg-red-50 p-3">
                <div className="flex items-center gap-2 text-xs font-medium text-red-600 mb-1">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  Error
                </div>
                <p className="text-xs text-red-600/80">{error}</p>
              </div>
            )}
          </div>
        </div>

        {/* Right: Tech Stack + Model Registry + Process Log + Activity log */}
        <div className="flex flex-col w-[45%] min-w-0 overflow-y-auto">
          {/* Tech Stack Panel */}
          <TechStackPanel />

          {/* Model & Library Registry */}
          <ModelRegistryPanel />

          {/* Backend Process Log */}
          <BackendProcessLog />

          <div className="flex items-center gap-2 border-b border-orange-200 px-3 py-2">
            <Activity className="h-3.5 w-3.5 text-stone-400" />
            <span className="text-xs font-medium text-stone-400">
              AI Activity Log
            </span>
            <span className="ml-auto text-[10px] text-stone-500">
              {log.length} events
            </span>
          </div>
          <div className="flex-1 min-h-0 overflow-y-auto p-2 space-y-1">
            {log.map((entry, i) => (
              <LogEntry key={i} entry={entry} />
            ))}
            <div ref={logEndRef} />
          </div>
        </div>
      </div>
      {/* Analysis results modal */}
      <AutonomousAnalysisModal />    </div>
  );
}

// ── Phase Timeline ──────────────────────────────────────────────

function PhaseTimeline({
  currentPhase,
  phases,
  phasesCompleted,
  expandedPhase,
  onToggle,
}: {
  currentPhase: AutonomousPhase | null;
  phases: Record<AutonomousPhase, { status: string }>;
  phasesCompleted: AutonomousPhase[];
  expandedPhase: AutonomousPhase | null;
  onToggle: (p: AutonomousPhase) => void;
}) {
  return (
    <div className="flex items-center gap-1 border-b border-orange-200 bg-orange-50 px-3 py-2 overflow-x-auto">
      {PHASE_ORDER.map((phase, i) => {
        const meta = PHASE_META[phase];
        const Icon = meta.icon;
        const isComplete = phasesCompleted.includes(phase);
        const isCurrent = currentPhase === phase;
        const isExpanded = expandedPhase === phase;
        const status = phases[phase]?.status ?? "idle";

        return (
          <div key={phase} className="flex items-center">
            {i > 0 && (
              <div
                className={clsx(
                  "mx-1 h-px w-4",
                  isComplete ? "bg-green-500/50" : "bg-orange-500",
                )}
              />
            )}
            <button
              className={clsx(
                "flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition",
                isExpanded && "ring-1 ring-orange-500/30",
                isComplete
                  ? "bg-green-500/10 text-green-400"
                  : isCurrent
                    ? "bg-orange-500/10 text-orange-600"
                    : "bg-orange-100 text-stone-500",
              )}
              onClick={() => onToggle(phase)}
            >
              {isComplete ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-green-400" />
              ) : isCurrent && status === "started" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Icon className={clsx("h-3.5 w-3.5", isCurrent ? meta.color : "")} />
              )}
              {meta.label}
            </button>
          </div>
        );
      })}
    </div>
  );
}

// ── Phase detail panels ─────────────────────────────────────────

function PlanDetail({
  plan,
  phase,
}: {
  plan: Record<string, unknown> | null;
  phase: { status: string; data: Record<string, unknown> };
}) {
  if (phase.status === "idle") return null;
  if (phase.status === "started") {
    return (
      <DetailCard title="Planning" icon={Brain} color="text-orange-600">
        <div className="flex items-center gap-2 text-xs text-stone-400">
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
          Qwen 3.5 is analysing your request...
        </div>
      </DetailCard>
    );
  }
  if (!plan) return null;
  return (
    <DetailCard title="Detection Plan" icon={Brain} color="text-orange-600">
      <div className="space-y-2">
        <InfoRow label="Anomaly Type" value={plan.anomaly_type as string} />
        <InfoRow label="Description" value={plan.description as string} />
        <InfoRow label="Approach" value={plan.approach as string} />
        <InfoRow
          label="Executor"
          value={`${(plan.executor as Record<string,unknown>)?.type ?? "?"}`}
        />
        <InfoRow
          label="Resources"
          value={`${(plan.resources as unknown[])?.length ?? 0} items`}
        />
        {plan.reasoning && (
          <div className="mt-2 rounded border border-orange-200 bg-orange-100 p-2">
            <span className="text-[10px] font-medium uppercase text-stone-500">
              Reasoning
            </span>
            <p className="mt-1 text-xs leading-relaxed text-stone-700/80">
              {plan.reasoning as string}
            </p>
          </div>
        )}
      </div>
    </DetailCard>
  );
}

function ScoutDetail({ phase }: { phase: { status: string; data: Record<string, unknown> } }) {
  if (phase.status === "idle") return null;
  const thumbnail = phase.data?.thumbnail as string | undefined;
  return (
    <DetailCard title="Scout" icon={Eye} color="text-yellow-600">
      {phase.status === "started" ? (
        <div className="flex items-center gap-2 text-xs text-stone-400">
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
          Examining sample frame...
        </div>
      ) : (
        <div className="space-y-2">
          {thumbnail && (
            <img
              src={`data:image/jpeg;base64,${thumbnail}`}
              alt="Sample frame"
              className="w-full max-w-xs rounded border border-orange-200"
            />
          )}
          <InfoRow
            label="Refined"
            value={phase.data?.refined ? "Yes — plan updated" : "No changes"}
          />
        </div>
      )}
    </DetailCard>
  );
}

function AcquireDetail({ resources }: { resources: ResourceProgress[] }) {
  if (!resources.length) return null;
  return (
    <DetailCard title="Resource Acquisition" icon={Download} color="text-amber-600">
      <div className="space-y-1.5">
        {resources.map((r, i) => (
          <div
            key={i}
            className="flex items-center gap-2 rounded bg-orange-100 px-2 py-1.5"
          >
            {r.status === "downloading" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-600" />
            ) : r.status === "ready" ? (
              <CheckCircle2 className="h-3.5 w-3.5 text-green-400" />
            ) : (
              <AlertTriangle className="h-3.5 w-3.5 text-red-400" />
            )}
            <div className="min-w-0 flex-1">
              <p className="text-xs font-medium text-stone-700 truncate">
                {r.identifier}
              </p>
              <p className="text-[10px] text-stone-500">{r.type}</p>
            </div>
            <span
              className={clsx(
                "text-[10px] font-medium",
                r.status === "ready"
                  ? "text-green-400"
                  : r.status === "failed"
                    ? "text-red-400"
                    : "text-amber-600",
              )}
            >
              {r.status}
            </span>
          </div>
        ))}
      </div>
    </DetailCard>
  );
}

function DetectDetail({
  frameProgress,
  detections,
  anomalyFrames,
}: {
  frameProgress: FrameProgress | null;
  detections: AutonomousDetection[];
  anomalyFrames: number;
}) {
  return (
    <DetailCard title="Detection" icon={Scan} color="text-amber-600">
      {frameProgress ? (
        <div className="space-y-3">
          {/* Progress bar */}
          <div>
            <div className="mb-1 flex items-center justify-between text-[10px] text-stone-500">
              <span>
                Frame {frameProgress.processed}/{frameProgress.maxFrames}
              </span>
              <span>{frameProgress.inferenceMs.toFixed(0)}ms/frame</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-orange-100">
              <div
                className="h-full rounded-full bg-amber-500 transition-all duration-300"
                style={{
                  width: `${Math.min(100, (frameProgress.processed / frameProgress.maxFrames) * 100)}%`,
                }}
              />
            </div>
          </div>

          {/* Stats */}
          <div className="grid grid-cols-3 gap-2">
            <StatBox label="Processed" value={frameProgress.processed} />
            <StatBox label="Anomalies" value={anomalyFrames} accent />
            <StatBox label="Detections" value={detections.length} />
          </div>

          {/* Recent detections */}
          {detections.length > 0 && (
            <div className="max-h-40 overflow-y-auto space-y-1">
              {detections.slice(-10).map((d, i) => (
                <div
                  key={i}
                  className="flex items-center gap-2 rounded bg-red-500/5 border border-red-500/10 px-2 py-1"
                >
                  <AlertTriangle className="h-3 w-3 text-red-400 shrink-0" />
                  <span className="text-xs text-stone-700 truncate">
                    {d.class_name}
                  </span>
                  <span className="ml-auto text-[10px] text-stone-500">
                    {(d.confidence * 100).toFixed(0)}% · f{d.frame_index}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : (
        <div className="flex items-center gap-2 text-xs text-stone-400">
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
          Initialising detector...
        </div>
      )}
    </DetailCard>
  );
}

function AnalysisDetail({ analysis }: { analysis: AutonomousAnalysis }) {
  const [cotOpen, setCotOpen] = useState(true);

  return (
    <DetailCard title="Analysis" icon={FileSearch} color="text-rose-400">
      <div className="space-y-3">
        {/* Risk badge */}
        <div className="flex items-center gap-3">
          <span
            className={clsx(
              "inline-flex items-center gap-1.5 rounded-md border px-3 py-1 text-sm font-bold",
              RISK_COLORS[analysis.risk_level] ?? RISK_COLORS.MEDIUM,
            )}
          >
            <Shield className="h-4 w-4" />
            {analysis.risk_level}
          </span>
          <span className="text-xs text-stone-400 flex-1">{analysis.anomaly_description}</span>
        </div>

        {/* Summary */}
        {analysis.summary && (
          <p className="text-xs leading-relaxed text-stone-700/80 italic">
            {analysis.summary}
          </p>
        )}

        {/* Chain of Thought */}
        <div>
          <button
            className="flex items-center gap-1.5 text-xs font-medium text-stone-400 hover:text-stone-700 transition"
            onClick={() => setCotOpen(!cotOpen)}
          >
            {cotOpen ? (
              <ChevronDown className="h-3 w-3" />
            ) : (
              <ChevronRight className="h-3 w-3" />
            )}
            Chain of Thought ({analysis.chain_of_thought.length} steps)
          </button>
          {cotOpen && (
            <ol className="mt-2 ml-4 space-y-1 list-decimal">
              {analysis.chain_of_thought.map((step, i) => (
                <li key={i} className="text-xs text-stone-700/80 leading-relaxed">
                  {step}
                </li>
              ))}
            </ol>
          )}
        </div>

        {/* Risk Analysis */}
        {analysis.risk_analysis && (
          <AnalysisSection title="Risk Analysis" icon={Target}>
            <InfoRow
              label="Severity"
              value={analysis.risk_analysis.impact_severity ?? "—"}
            />
            <InfoRow
              label="Escalation"
              value={analysis.risk_analysis.likelihood_of_escalation ?? "—"}
            />
            {analysis.risk_analysis.affected_areas && (
              <InfoRow
                label="Affected"
                value={analysis.risk_analysis.affected_areas.join(", ")}
              />
            )}
            {analysis.risk_analysis.escalation_potential && (
              <p className="mt-1 text-xs text-stone-400">
                {analysis.risk_analysis.escalation_potential}
              </p>
            )}
          </AnalysisSection>
        )}

        {/* Impact Analysis */}
        {analysis.impact_analysis && (
          <AnalysisSection title="Impact Analysis" icon={Lightbulb}>
            {analysis.impact_analysis.immediate_impact && (
              <InfoRow
                label="Immediate"
                value={analysis.impact_analysis.immediate_impact}
              />
            )}
            {analysis.impact_analysis.mitigation_actions &&
              analysis.impact_analysis.mitigation_actions.length > 0 && (
                <div className="mt-1.5">
                  <span className="text-[10px] font-medium uppercase text-stone-500">
                    Mitigation Actions
                  </span>
                  <ul className="mt-1 ml-3 list-disc space-y-0.5">
                    {analysis.impact_analysis.mitigation_actions.map((a, i) => (
                      <li key={i} className="text-xs text-stone-700/80">
                        {a}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            {analysis.impact_analysis.long_term_recommendations &&
              analysis.impact_analysis.long_term_recommendations.length > 0 && (
                <div className="mt-1.5">
                  <span className="text-[10px] font-medium uppercase text-stone-500">
                    Long-term Recommendations
                  </span>
                  <ul className="mt-1 ml-3 list-disc space-y-0.5">
                    {analysis.impact_analysis.long_term_recommendations.map(
                      (r, i) => (
                        <li key={i} className="text-xs text-stone-700/80">
                          {r}
                        </li>
                      ),
                    )}
                  </ul>
                </div>
              )}
          </AnalysisSection>
        )}
      </div>
    </DetailCard>
  );
}

function CleanupDetail({ summary }: { summary: Record<string, unknown> }) {
  return (
    <DetailCard title="Cleanup" icon={Trash2} color="text-stone-400">
      <div className="grid grid-cols-3 gap-2">
        <StatBox label="Models Unloaded" value={summary.models_unloaded as number ?? 0} />
        <StatBox label="Files Deleted" value={summary.files_deleted as number ?? 0} />
        <StatBox label="Pip Packages" value={summary.packages_count as number ?? 0} />
      </div>
    </DetailCard>
  );
}

// ── Reusable primitives ─────────────────────────────────────────

function DetailCard({
  title,
  icon: Icon,
  color,
  children,
}: {
  title: string;
  icon: typeof Brain;
  color: string;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-lg border border-orange-200 bg-orange-100/15 p-3">
      <div className={clsx("mb-2 flex items-center gap-2 text-xs font-medium", color)}>
        <Icon className="h-3.5 w-3.5" />
        {title}
      </div>
      {children}
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: string | number | undefined }) {
  if (value === undefined || value === "") return null;
  return (
    <div className="flex items-start gap-2 text-xs">
      <span className="shrink-0 text-stone-500 w-24">{label}</span>
      <span className="text-stone-700">{String(value)}</span>
    </div>
  );
}

function StatBox({
  label,
  value,
  accent,
}: {
  label: string;
  value: number;
  accent?: boolean;
}) {
  return (
    <div className="rounded bg-orange-100 px-2 py-1.5 text-center">
      <div
        className={clsx(
          "text-lg font-bold",
          accent ? "text-amber-600" : "text-stone-800",
        )}
      >
        {value}
      </div>
      <div className="text-[10px] text-stone-500">{label}</div>
    </div>
  );
}

function AnalysisSection({
  title,
  icon: Icon,
  children,
}: {
  title: string;
  icon: typeof Target;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded border border-orange-200 bg-orange-50 p-2">
      <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-medium uppercase text-stone-500">
        <Icon className="h-3 w-3" />
        {title}
      </div>
      <div className="space-y-1">{children}</div>
    </div>
  );
}

function LogEntry({ entry }: { entry: ActivityLogEntry }) {
  const meta = PHASE_META[entry.phase] ?? PHASE_META.plan;
  const Icon = meta.icon;
  const time = new Date(entry.ts).toLocaleTimeString("en-GB", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

  return (
    <div className="flex items-start gap-2 rounded px-2 py-1 hover:bg-orange-50 transition">
      <span className="shrink-0 text-[10px] font-mono text-stone-400 pt-0.5">
        {time}
      </span>
      <Icon className={clsx("h-3 w-3 shrink-0 mt-0.5", meta.color)} />
      <p className="text-xs text-stone-400 leading-relaxed break-all">
        {entry.message}
      </p>
    </div>
  );
}
