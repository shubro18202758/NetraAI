/**
 * Zustand store for autonomous pipeline state.
 *
 * Subscribes to the same `/ws/pipeline` WebSocket via `onPipelineEvent`
 * and filters `autonomous_*` events. Keeps full phase-by-phase state
 * for the AutonomousPipelineView transparency UI.
 */

import { create } from "zustand";
import { onPipelineEvent } from "../services/websocket";
import { startAutonomousPipeline } from "../services/api";
import type {
  AutonomousPhase,
  AutonomousPhaseStatus,
  AutonomousDetection,
  AutonomousAnalysis,
  AutonomousStartRequest,
  PipelineStageEvent,
} from "../types/api";

// ── Log entry ────────────────────────────────────────────────────

export interface ActivityLogEntry {
  ts: number;
  phase: AutonomousPhase;
  message: string;
  data?: Record<string, unknown>;
}

// ── Resource download progress ──────────────────────────────────

export interface ResourceProgress {
  index: number;
  total: number;
  type: string;
  identifier: string;
  status: "downloading" | "ready" | "failed";
}

// ── Detection progress ──────────────────────────────────────────

export interface FrameProgress {
  frameIndex: number;
  processed: number;
  maxFrames: number;
  totalVideoFrames: number;
  detectionsCount: number;
  anomaly: boolean;
  inferenceMs: number;
  thumbnail?: string;
  frameWidth?: number;
  frameHeight?: number;
}

// ── Live frame preview ring-buffer ──────────────────────────────

export interface LiveFrameEntry {
  frameIndex: number;
  thumbnail: string;
  anomaly: boolean;
  detectionsCount: number;
  inferenceMs: number;
  ts: number;
}

const MAX_LIVE_FRAMES = 16;

// ── Backend process log ─────────────────────────────────────────

export interface ProcessLogEntry {
  ts: number;
  category: string;   // "model" | "package" | "resource" | "inference"
  action: string;
  message: string;
  detail?: Record<string, unknown>;
}

// ── Tech-stack transparency ──────────────────────────────────

export interface TechStackItem {
  name: string;
  display: string;
  version: string;
  category: string;
  role: string;
}

export interface TechStackModel {
  name: string;
  type: string;
  reason: string;
}

export interface ActiveModelInfo {
  executor: string;
  path: string;
  framework?: string;
}

export interface LlmInfo {
  name: string;
  variant: string;
  backend: string;
  role: string;
}

export interface TechStackSnapshot {
  action: string;
  phase: string;
  items: TechStackItem[];
  models: TechStackModel[];
  activeModel: ActiveModelInfo | null;
  llm: LlmInfo | null;
  inventory: Record<string, unknown> | null;
  flushed: boolean;
  lastUpdate: number;
}

// ── Phase detail ────────────────────────────────────────────────

export interface PhaseState {
  status: AutonomousPhaseStatus | "idle";
  data: Record<string, unknown>;
}

// ── Store shape ─────────────────────────────────────────────────

interface AutonomousState {
  // Job status
  active: boolean;
  jobId: string | null;
  prompt: string;
  sourceUrl: string;
  error: string | null;

  // Phase tracking
  currentPhase: AutonomousPhase | null;
  phases: Record<AutonomousPhase, PhaseState>;

  // Plan
  plan: Record<string, unknown> | null;

  // Resource acquisition
  resources: ResourceProgress[];

  // Detection
  frameProgress: FrameProgress | null;
  detections: AutonomousDetection[];
  anomalyFrames: number;
  totalFrames: number;

  // Live frame preview
  liveFrames: LiveFrameEntry[];

  // Backend process log
  processLog: ProcessLogEntry[];

  // Analysis
  analysis: AutonomousAnalysis | null;

  // Cleanup
  cleanupSummary: Record<string, unknown> | null;

  // Completion
  totalElapsedMs: number;
  phasesCompleted: AutonomousPhase[];

  // Activity log
  log: ActivityLogEntry[];

  // Analysis modal
  analysisModalOpen: boolean;

  // Tech-stack transparency
  techStack: TechStackSnapshot;

  // Actions
  start: (req: AutonomousStartRequest) => Promise<string | null>;
  reset: () => void;
  startListening: () => () => void;
  openAnalysisModal: () => void;
  closeAnalysisModal: () => void;
  reset: () => void;
  startListening: () => () => void;
}

const emptyTechStack = (): TechStackSnapshot => ({
  action: "",
  phase: "",
  items: [],
  models: [],
  activeModel: null,
  llm: null,
  inventory: null,
  flushed: false,
  lastUpdate: 0,
});

const defaultPhaseState = (): PhaseState => ({ status: "idle", data: {} });

const initialPhases = (): Record<AutonomousPhase, PhaseState> => ({
  plan: defaultPhaseState(),
  scout: defaultPhaseState(),
  acquire: defaultPhaseState(),
  detect: defaultPhaseState(),
  analyse: defaultPhaseState(),
  cleanup: defaultPhaseState(),
  complete: defaultPhaseState(),
});

export const useAutonomousStore = create<AutonomousState>((set, get) => ({
  // Initial state
  active: false,
  jobId: null,
  prompt: "",
  sourceUrl: "",
  error: null,
  currentPhase: null,
  phases: initialPhases(),
  plan: null,
  resources: [],
  frameProgress: null,
  detections: [],
  anomalyFrames: 0,
  totalFrames: 0,
  liveFrames: [],
  processLog: [],
  analysis: null,
  cleanupSummary: null,
  totalElapsedMs: 0,
  phasesCompleted: [],
  log: [],
  analysisModalOpen: false,
  techStack: emptyTechStack(),

  // ── Actions ────────────────────────────────────────────────────

  start: async (req) => {
    set({
      active: true,
      prompt: req.prompt,
      sourceUrl: req.source_url,
      error: null,
      currentPhase: null,
      phases: initialPhases(),
      plan: null,
      resources: [],
      frameProgress: null,
      detections: [],
      anomalyFrames: 0,
      totalFrames: 0,
      liveFrames: [],
      processLog: [],
      analysis: null,
      cleanupSummary: null,
      totalElapsedMs: 0,
      phasesCompleted: [],
      log: [],
      analysisModalOpen: false,
      techStack: emptyTechStack(),
    });
    try {
      const resp = await startAutonomousPipeline(req);
      set({ jobId: resp.job_id });
      return resp.job_id;
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      set({ active: false, error: msg });
      return null;
    }
  },

  reset: () => {
    set({
      active: false,
      jobId: null,
      prompt: "",
      sourceUrl: "",
      error: null,
      currentPhase: null,
      phases: initialPhases(),
      plan: null,
      resources: [],
      frameProgress: null,
      detections: [],
      anomalyFrames: 0,
      totalFrames: 0,
      liveFrames: [],
      processLog: [],
      analysis: null,
      cleanupSummary: null,
      totalElapsedMs: 0,
      phasesCompleted: [],
      log: [],
      analysisModalOpen: false,
      techStack: emptyTechStack(),
    });
  },

  openAnalysisModal: () => set({ analysisModalOpen: true }),
  closeAnalysisModal: () => set({ analysisModalOpen: false }),

  startListening: () => {
    const unsub = onPipelineEvent((event: PipelineStageEvent) => {
      const type = event.type;
      if (!type.startsWith("autonomous_")) return;

      const details = (event.details ?? {}) as Record<string, unknown>;
      const jobId = (details.job_id as string) ?? event.frame_id;

      // Only process events for the active job
      const state = get();
      if (state.jobId && jobId !== state.jobId) return;

      if (type === "autonomous_phase") {
        handlePhaseEvent(set, get, details);
      } else if (type === "autonomous_resource_downloading") {
        handleResourceDownloading(set, details);
      } else if (type === "autonomous_resource_ready") {
        handleResourceReady(set, details);
      } else if (type === "autonomous_model_loaded") {
        addLog(set, "detect", `Model loaded: ${details.executor ?? "unknown"}`);
      } else if (type === "autonomous_process_log") {
        handleProcessLog(set, details);
      } else if (type === "autonomous_frame_processed") {
        handleFrameProcessed(set, details);
      } else if (type === "autonomous_anomaly_flagged") {
        handleAnomalyFlagged(set, details);
      } else if (type === "autonomous_techstack") {
        handleTechStack(set, details);
      } else if (type === "autonomous_complete") {
        handleComplete(set, details);
      }
    });
    return unsub;
  },
}));

// ── Event handlers ──────────────────────────────────────────────

function addLog(
  set: (fn: (s: AutonomousState) => Partial<AutonomousState>) => void,
  phase: AutonomousPhase,
  message: string,
  data?: Record<string, unknown>,
) {
  set((s) => ({
    log: [...s.log, { ts: Date.now(), phase, message, data }],
  }));
}

type SetFn = (fn: (s: AutonomousState) => Partial<AutonomousState>) => void;
type GetFn = () => AutonomousState;

function handlePhaseEvent(set: SetFn, get: GetFn, d: Record<string, unknown>) {
  const phase = d.phase as AutonomousPhase;
  const status = d.status as AutonomousPhaseStatus;

  if (phase === "complete") {
    // Pipeline finished — auto-open analysis modal if analysis exists
    const hasAnalysis = !!get().analysis;
    set((s) => ({
      active: false,
      currentPhase: "complete",
      totalElapsedMs: (d.total_elapsed_ms as number) ?? s.totalElapsedMs,
      phasesCompleted: (d.phases_completed as AutonomousPhase[]) ?? s.phasesCompleted,
      error: (d.error as string) ?? null,
      phases: {
        ...s.phases,
        complete: { status: "complete", data: d },
      },
      analysisModalOpen: hasAnalysis && !(d.error as string),
    }));
    addLog(set, "complete", `Pipeline complete in ${((d.total_elapsed_ms as number) / 1000).toFixed(1)}s`);
    return;
  }

  set((s) => ({
    currentPhase: phase,
    phases: {
      ...s.phases,
      [phase]: { status, data: d },
    },
  }));

  // Phase-specific handling
  if (phase === "plan" && status === "complete") {
    set(() => ({ plan: (d.plan as Record<string, unknown>) ?? d }));
    addLog(set, "plan", `Plan: ${d.anomaly_type ?? "unknown"} — ${d.description ?? ""}`);
  } else if (phase === "plan" && status === "started") {
    addLog(set, "plan", d.message as string ?? "Planning...");
  } else if (phase === "scout" && status === "started") {
    addLog(set, "scout", d.message as string ?? "Scouting...");
  } else if (phase === "scout" && status === "complete") {
    addLog(set, "scout", `Scout: ${d.refined ? "Plan refined" : "No changes"}`);
  } else if (phase === "acquire" && status === "started") {
    addLog(set, "acquire", `Acquiring ${(d.resources as unknown[])?.length ?? 0} resources...`);
  } else if (phase === "acquire" && status === "complete") {
    const failed = (d.failed_count as number) ?? 0;
    addLog(set, "acquire", failed > 0 ? `Resources acquired (${failed} failed)` : "All resources acquired");
  } else if (phase === "detect" && status === "started") {
    addLog(set, "detect", d.message as string ?? "Detecting...");
  } else if (phase === "detect" && status === "complete") {
    set(() => ({
      totalFrames: (d.total_frames as number) ?? 0,
      anomalyFrames: (d.anomaly_frames as number) ?? 0,
    }));
    addLog(set, "detect", `Detection done: ${d.anomaly_frames ?? 0} anomaly frames / ${d.total_frames ?? 0} total`);
  } else if (phase === "analyse" && status === "started") {
    addLog(set, "analyse", d.message as string ?? "Analysing...");
  } else if (phase === "analyse" && status === "complete") {
    const analysis = d.analysis as AutonomousAnalysis | undefined;
    if (analysis) set(() => ({ analysis }));
    addLog(set, "analyse", `Analysis: ${analysis?.risk_level ?? "N/A"} risk`);
  } else if (phase === "cleanup" && status === "started") {
    addLog(set, "cleanup", d.message as string ?? "Cleaning up...");
  } else if (phase === "cleanup" && status === "complete") {
    set(() => ({ cleanupSummary: (d.summary as Record<string, unknown>) ?? d }));
    addLog(set, "cleanup", "Resources flushed");
  }
}

function handleResourceDownloading(set: SetFn, d: Record<string, unknown>) {
  const entry: ResourceProgress = {
    index: (d.index as number) ?? 0,
    total: (d.total as number) ?? 0,
    type: (d.type as string) ?? "",
    identifier: (d.identifier as string) ?? "",
    status: "downloading",
  };
  set((s) => {
    const resources = [...s.resources];
    resources[entry.index] = entry;
    return { resources };
  });
  addLog(set, "acquire", `Downloading: ${entry.identifier}`);
}

function handleResourceReady(set: SetFn, d: Record<string, unknown>) {
  const index = (d.index as number) ?? 0;
  const identifier = (d.identifier as string) ?? "";
  const success = d.success as boolean;
  set((s) => {
    const resources = [...s.resources];
    if (resources[index]) {
      resources[index] = { ...resources[index], status: success ? "ready" : "failed" };
    }
    return { resources };
  });
  addLog(set, "acquire", `${success ? "Ready" : "Failed"}: ${identifier}`);
}

function handleFrameProcessed(set: SetFn, d: Record<string, unknown>) {
  const progress: FrameProgress = {
    frameIndex: (d.frame_index as number) ?? 0,
    processed: (d.processed as number) ?? 0,
    maxFrames: (d.max_frames as number) ?? 0,
    totalVideoFrames: (d.total_video_frames as number) ?? 0,
    detectionsCount: (d.detections_count as number) ?? 0,
    anomaly: (d.anomaly as boolean) ?? false,
    inferenceMs: (d.inference_ms as number) ?? 0,
    thumbnail: (d.thumbnail as string) || undefined,
    frameWidth: (d.frame_width as number) || undefined,
    frameHeight: (d.frame_height as number) || undefined,
  };

  // Build live-frame ring buffer for frame-by-frame preview
  const thumb = (d.thumbnail as string) || "";
  set((s) => {
    const liveEntry: LiveFrameEntry = {
      frameIndex: progress.frameIndex,
      thumbnail: thumb,
      anomaly: progress.anomaly,
      detectionsCount: progress.detectionsCount,
      inferenceMs: progress.inferenceMs,
      ts: Date.now(),
    };
    const next = [...s.liveFrames, liveEntry];
    if (next.length > MAX_LIVE_FRAMES) next.shift();
    return { frameProgress: progress, liveFrames: next };
  });
}

function handleAnomalyFlagged(set: SetFn, d: Record<string, unknown>) {
  const frameIndex = (d.frame_index as number) ?? 0;
  const dets = (d.detections as AutonomousDetection[]) ?? [];
  set((s) => ({
    detections: [...s.detections, ...dets],
    anomalyFrames: s.anomalyFrames + 1,
  }));
  const labels = dets.map((det) => det.class_name).join(", ");
  addLog(set, "detect", `Anomaly flagged f${frameIndex}: ${labels || "unknown"}`);
}

function handleProcessLog(set: SetFn, d: Record<string, unknown>) {
  const entry: ProcessLogEntry = {
    ts: Date.now(),
    category: (d.category as string) ?? "system",
    action: (d.action as string) ?? "",
    message: (d.message as string) ?? "",
    detail: (d.detail as Record<string, unknown>) ?? undefined,
  };
  set((s) => ({
    processLog: [...s.processLog, entry],
  }));
  // Also mirror to the activity log for completeness
  const phase = entry.category === "model" ? "detect" : "acquire";
  addLog(set, phase as AutonomousPhase, entry.message);
}

function handleComplete(set: SetFn, d: Record<string, unknown>) {
  set((s) => ({
    active: false,
    totalElapsedMs: (d.total_elapsed_ms as number) ?? s.totalElapsedMs,
    phasesCompleted: (d.phases_completed as AutonomousPhase[]) ?? s.phasesCompleted,
    error: (d.error as string) ?? null,
  }));
}

function handleTechStack(set: SetFn, d: Record<string, unknown>) {
  const action = (d.action as string) ?? "";
  const phase = (d.phase as string) ?? "";
  const items = (d.items as TechStackItem[]) ?? [];
  const models = (d.models as TechStackModel[]) ?? [];
  const activeModel = (d.active_model as ActiveModelInfo | undefined) ?? null;
  const llm = (d.llm as LlmInfo | undefined) ?? null;
  const inventory = (d.inventory as Record<string, unknown>) ?? null;
  const flushed = action === "flushed" || action === "anomaly_flush";

  set(() => ({
    techStack: {
      action,
      phase,
      items,
      models,
      activeModel,
      llm,
      inventory,
      flushed,
      lastUpdate: Date.now(),
    },
  }));

  const pkgCount = items.length;
  const modelCount = models.length;
  if (action === "flushed") {
    addLog(set, "cleanup" as AutonomousPhase, "Tech-stack flushed — all models & packages released");
  } else if (action === "anomaly_flush") {
    addLog(set, "detect" as AutonomousPhase, `Anomaly flagged — tech-stack snapshot: ${pkgCount} packages, ${modelCount} models`);
  } else if (action === "model_loaded" && activeModel) {
    addLog(set, "detect" as AutonomousPhase, `Model active: ${activeModel.executor} (${activeModel.framework ?? ""})`);
  } else if (action === "acquire_complete") {
    addLog(set, "acquire" as AutonomousPhase, `Tech-stack updated: ${pkgCount} packages, ${modelCount} models acquired`);
  } else if (action === "init") {
    addLog(set, "plan" as AutonomousPhase, `Tech-stack initialised: ${pkgCount} core packages${llm ? `, LLM: ${llm.name}` : ""}`);
  }
}
