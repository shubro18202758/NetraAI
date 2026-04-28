import { useEffect, useState, useRef, useCallback } from "react";
import {
  Activity,
  Wifi,
  WifiOff,
  Layers,
  Zap,
  Clock,
  Eye,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Circle,
  X,
  ChevronDown,
  ChevronUp,
  Gauge,
  Image as ImageIcon,
  Cpu,
  Scan,
  Focus,
  Wand2,
  Sparkles,
  Type,
  ShieldCheck,
  Package,
  Search,
  Brain,
  Maximize2,
  Minimize2,
  Play,
  ArrowRight,
} from "lucide-react";
import clsx from "clsx";
import { usePipelineMonitorStore, type StageState, type FrameProcessingState, type ModelActivity } from "../../store/pipelineMonitorStore";
import { useUiStore } from "../../store/uiStore";
import { useComposeStore } from "../../store/composeStore";
import type { WsDetectionEvent } from "../../types/api";
import { DetectionDetailModal } from "../detections/DetectionDetailModal";

// ── Stage icon map ───────────────────────────────────────────────

const STAGE_ICONS: Record<string, typeof Activity> = {
  S0_ingest: Package,
  S1_preprocess: Wand2,
  S2_scene_analysis: Eye,
  S3_anomaly_detection: AlertTriangle,
  S4_deep_analysis: Brain,
  S5_results: ShieldCheck,
};

const STAGE_COLORS: Record<string, string> = {
  S0_ingest: "#f59e42",
  S1_preprocess: "#f5a050",
  S2_scene_analysis: "#f5a050",
  S3_anomaly_detection: "#f97316",
  S4_deep_analysis: "#f5a050",
  S5_results: "#fbbf24",
};

// ── Status badge ─────────────────────────────────────────────────

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, { bg: string; text: string; label: string }> = {
    pending: { bg: "bg-orange-100", text: "text-stone-500", label: "WAITING" },
    running: { bg: "bg-amber-100/50", text: "text-amber-600", label: "RUNNING" },
    completed: { bg: "bg-amber-100/50", text: "text-amber-600", label: "DONE" },
    failed: { bg: "bg-rose-950/50", text: "text-rose-400", label: "FAILED" },
    skipped: { bg: "bg-orange-100", text: "text-stone-500", label: "SKIP" },
  };
  const s = map[status] ?? map.pending;
  return (
    <span className={clsx("px-1.5 py-0.5 rounded text-[8px] font-black uppercase tracking-widest border", s.bg, s.text, `border-current/20`)}>
      {s.label}
    </span>
  );
}

// ── Live frame hero preview ──────────────────────────────────────

function LiveFramePreview({
  frame,
  onFullscreen,
}: {
  frame: FrameProcessingState;
  onFullscreen: () => void;
}) {
  // Find the latest available thumbnail working backwards through stages
  const latestThumb =
    [...frame.stages].reverse().find((s) => s.thumbnail_b64)?.thumbnail_b64 ||
    frame.frame_thumbnail;

  const runningStage = frame.stages.find((s) => s.status === "running");
  const completedCount = frame.stages.filter((s) => s.status === "completed").length;
  const pct = (completedCount / frame.stages.length) * 100;

  if (!latestThumb) {
    return (
      <div className="relative flex h-44 items-center justify-center rounded-xl border border-dashed border-orange-200 bg-[#060d1a]">
        <div className="text-center">
          <div className="relative mx-auto mb-2">
            <Eye size={24} className="text-stone-400" />
            {frame.status === "processing" && (
              <div className="absolute -top-1 -right-1 h-2.5 w-2.5 rounded-full bg-amber-500 animate-ping" />
            )}
          </div>
          <span className="text-[10px] text-stone-500 font-semibold block">Processing frame...</span>
          {runningStage && (
            <span className="text-[9px] text-amber-600/80 mt-0.5 block">{runningStage.name}</span>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="relative rounded-xl border border-orange-200 overflow-hidden bg-black/60 group">
      {/* Main preview image — larger, prominent */}
      <img
        src={`data:image/jpeg;base64,${latestThumb}`}
        alt="Live pipeline preview"
        className="w-full h-auto min-h-[140px] max-h-[220px] object-contain bg-black"
      />

      {/* Top-left live indicator */}
      <div className="absolute top-2 left-2 flex items-center gap-1.5 rounded-md bg-black/70 backdrop-blur-sm px-2 py-1 border border-white/10">
        <div
          className={clsx(
            "h-2 w-2 rounded-full",
            frame.status === "processing" ? "bg-amber-400 animate-pulse" : frame.status === "flagged" ? "bg-rose-400 animate-pulse" : "bg-stone-400",
          )}
        />
        <span className="text-[9px] font-black text-white uppercase tracking-widest">
          {frame.status === "processing" ? "LIVE" : frame.status === "flagged" ? "ALERT" : "DONE"}
        </span>
      </div>

      {/* Top-right fullscreen toggle */}
      <button
        onClick={onFullscreen}
        className="absolute top-2 right-2 rounded-md bg-black/70 backdrop-blur-sm p-1.5 border border-white/10 text-white/60 hover:text-white hover:bg-black/80 transition-all opacity-0 group-hover:opacity-100"
        title="Fullscreen preview"
      >
        <Maximize2 size={12} />
      </button>

      {/* Bottom overlay bar */}
      <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/90 via-black/60 to-transparent pt-6 pb-2 px-3">
        <div className="flex items-center justify-between mb-1.5">
          <div className="flex items-center gap-2">
            <span className="text-[9px] font-mono text-stone-700">{frame.camera_id}</span>
            <span className="text-[8px] text-stone-500">
              {new Date(frame.started_at * 1000).toLocaleTimeString()}
            </span>
          </div>
          {runningStage && (
            <div className="flex items-center gap-1">
              <Loader2 size={9} className="text-amber-600 animate-spin" />
              <span className="text-[9px] text-amber-700 font-semibold">{runningStage.name}</span>
            </div>
          )}
        </div>
        {/* Progress bar over image */}
        <div className="h-1 rounded-full bg-white/10 overflow-hidden">
          <div
            className={clsx(
              "h-full rounded-full transition-all duration-500 ease-out",
              frame.status === "flagged" ? "bg-rose-500" : "bg-amber-400",
            )}
            style={{ width: `${pct}%` }}
          />
        </div>
      </div>

      {/* Flag badge */}
      {frame.status === "flagged" && (
        <div className="absolute top-2 left-1/2 -translate-x-1/2 flex items-center gap-1 rounded-md bg-rose-900/80 backdrop-blur-sm border border-rose-500/40 px-2.5 py-1 animate-pulse">
          <AlertTriangle size={11} className="text-rose-300" />
          <span className="text-[9px] font-black text-rose-200 uppercase tracking-wider">Anomaly Detected</span>
        </div>
      )}
    </div>
  );
}

// ── Stage filmstrip — horizontal scroll of per-stage thumbnails ──

function StageFilmstrip({ frame }: { frame: FrameProcessingState }) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stagesWithThumbs = frame.stages.filter(
    (s) => s.thumbnail_b64 || s.status === "running" || s.status === "completed",
  );

  if (stagesWithThumbs.length === 0) return null;

  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-1.5">
        <Play size={9} className="text-stone-500" />
        <span className="text-[9px] font-bold uppercase tracking-wider text-stone-500">
          Stage Preview Strip
        </span>
      </div>
      <div
        ref={scrollRef}
        className="flex gap-1.5 overflow-x-auto pb-1.5 scrollbar-thin scrollbar-track-stone-900 scrollbar-thumb-stone-700"
      >
        {frame.stages.map((stage, i) => {
          const color = STAGE_COLORS[stage.id] ?? "#8b7355";
          const isRunning = stage.status === "running";
          const isDone = stage.status === "completed";
          const Icon = STAGE_ICONS[stage.id] ?? Activity;

          return (
            <div key={stage.id} className="flex items-center gap-1">
              <div
                className={clsx(
                  "flex-shrink-0 w-[72px] rounded-lg border overflow-hidden transition-all duration-300",
                  isRunning && "border-amber-500/50 ring-1 ring-amber-500/20 shadow-md shadow-amber-200/20",
                  isDone && "border-orange-200",
                  !isRunning && !isDone && "border-orange-200 opacity-40",
                )}
              >
                {stage.thumbnail_b64 ? (
                  <div className="relative">
                    <img
                      src={`data:image/jpeg;base64,${stage.thumbnail_b64}`}
                      alt={stage.name}
                      className="w-full h-10 object-cover"
                    />
                    <div
                      className="absolute bottom-0 left-0 right-0 h-0.5"
                      style={{ backgroundColor: color }}
                    />
                  </div>
                ) : (
                  <div className="flex h-10 items-center justify-center bg-orange-50">
                    {isRunning ? (
                      <Loader2 size={12} className="text-amber-600 animate-spin" />
                    ) : (
                      <Icon size={12} className="text-stone-400" />
                    )}
                  </div>
                )}
                <div className="px-1 py-0.5 bg-white">
                  <span
                    className="text-[7px] font-bold uppercase tracking-wider block truncate"
                    style={{ color }}
                  >
                    {stage.id.split("_")[0]}
                  </span>
                  {stage.latency_ms != null && (
                    <span className="text-[7px] font-mono text-stone-500">
                      {stage.latency_ms.toFixed(0)}ms
                    </span>
                  )}
                </div>
              </div>
              {i < frame.stages.length - 1 && (
                <ArrowRight
                  size={8}
                  className={clsx(
                    "flex-shrink-0",
                    isDone ? "text-stone-500" : "text-stone-700",
                  )}
                />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ── Stage card ───────────────────────────────────────────────────

function StageCard({ stage, isActive }: { stage: StageState; isActive: boolean }) {
  const Icon = STAGE_ICONS[stage.id] ?? Activity;
  const isRunning = stage.status === "running";
  const isDone = stage.status === "completed";
  const isFailed = stage.status === "failed";
  const color = STAGE_COLORS[stage.id] ?? "#8b7355";

  return (
    <div
      className={clsx(
        "relative flex flex-col gap-1.5 rounded-lg border p-2.5 transition-all duration-300",
        isRunning && "border-amber-500/40 bg-amber-100/20 shadow-lg shadow-amber-200/10 ring-1 ring-amber-500/20",
        isDone && "border-amber-700/30 bg-amber-100/10",
        isFailed && "border-rose-700/30 bg-rose-950/10",
        !isRunning && !isDone && !isFailed && "border-orange-200 bg-white",
        isActive && isRunning && "animate-pulse",
      )}
    >
      {/* Color accent strip */}
      <div className="absolute top-0 left-0 right-0 h-0.5 rounded-t-lg" style={{ backgroundColor: color, opacity: isDone ? 1 : 0.3 }} />

      {/* Header row */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <div className={clsx(
            "flex h-5 w-5 items-center justify-center rounded",
            isRunning ? "bg-amber-500/20" : isDone ? "bg-amber-500/15" : "bg-orange-50",
          )}>
            {isRunning ? (
              <Loader2 size={11} className="text-amber-600 animate-spin" />
            ) : isDone ? (
              <CheckCircle2 size={11} className="text-amber-600" />
            ) : isFailed ? (
              <AlertTriangle size={11} className="text-rose-400" />
            ) : (
              <Icon size={11} className="text-stone-500" />
            )}
          </div>
          <span className={clsx(
            "text-[10px] font-bold uppercase tracking-wider",
            isRunning ? "text-amber-700" : isDone ? "text-amber-700" : "text-stone-500",
          )}>
            {stage.name}
          </span>
        </div>
        <StatusBadge status={stage.status} />
      </div>

      {/* Description */}
      <p className="text-[9px] text-stone-500 leading-tight">{stage.description}</p>

      {/* Latency bar */}
      {stage.latency_ms != null && (
        <div className="flex items-center gap-1.5">
          <Clock size={9} className={isDone ? "text-amber-500" : "text-stone-500"} />
          <div className="flex-1 h-1 rounded-full bg-orange-50 overflow-hidden">
            <div
              className={clsx(
                "h-full rounded-full transition-all duration-500",
                stage.latency_ms < 50 ? "bg-amber-500" : stage.latency_ms < 200 ? "bg-amber-500" : "bg-rose-500",
              )}
              style={{ width: `${Math.min((stage.latency_ms / 500) * 100, 100)}%` }}
            />
          </div>
          <span className={clsx(
            "text-[9px] font-mono font-bold tabular-nums",
            stage.latency_ms < 50 ? "text-amber-600" : stage.latency_ms < 200 ? "text-amber-600" : "text-rose-400",
          )}>
            {stage.latency_ms.toFixed(1)}ms
          </span>
        </div>
      )}

      {/* Stage details — rich rendering for nested objects */}
      {Object.keys(stage.details).length > 0 && (
        <div className="space-y-1.5">
          {/* Summary counts row */}
          <div className="flex flex-wrap gap-1">
            {Object.entries(stage.details).filter(([, v]) => typeof v !== 'object' || v === null).map(([k, v]) => (
              <span key={k} className="rounded bg-orange-100/80 px-1.5 py-0.5 text-[8px] text-stone-400 font-mono">
                {k}: <span className="text-stone-700">{String(v)}</span>
              </span>
            ))}
          </div>

          {/* Vehicles detected */}
          {Array.isArray(stage.details.vehicles) && (stage.details.vehicles as Array<Record<string, unknown>>).length > 0 && (
            <div className="space-y-1">
              <span className="text-[8px] font-bold uppercase tracking-wider text-amber-600/80">Vehicles Detected</span>
              <div className="space-y-0.5">
                {(stage.details.vehicles as Array<Record<string, unknown>>).map((v, i) => (
                  <div key={i} className="flex items-center gap-1.5 rounded bg-amber-100/30 border border-amber-800/20 px-1.5 py-0.5">
                    <span className="text-[8px] font-bold text-amber-700 uppercase w-14 truncate">{String(v.class_name)}</span>
                    <div className="flex-1 h-1 rounded-full bg-orange-50 overflow-hidden">
                      <div className="h-full rounded-full bg-amber-500 transition-all" style={{ width: `${((v.confidence as number) ?? 0) * 100}%` }} />
                    </div>
                    <span className="text-[8px] font-mono font-bold text-amber-600 tabular-nums">
                      {((v.confidence as number) * 100).toFixed(0)}%
                    </span>
                    <span className="text-[7px] font-mono text-stone-500">
                      [{String(v.x1)},{String(v.y1)}→{String(v.x2)},{String(v.y2)}]
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Plates detected */}
          {Array.isArray(stage.details.plates) && (stage.details.plates as Array<Record<string, unknown>>).length > 0 && (
            <div className="space-y-1">
              <span className="text-[8px] font-bold uppercase tracking-wider text-yellow-600/80">Plates Detected</span>
              <div className="space-y-0.5">
                {(stage.details.plates as Array<Record<string, unknown>>).map((p, i) => (
                  <div key={i} className="flex items-center gap-1.5 rounded bg-yellow-950/30 border border-yellow-800/20 px-1.5 py-0.5">
                    <Scan size={8} className="text-yellow-600 flex-shrink-0" />
                    <div className="flex-1 h-1 rounded-full bg-orange-50 overflow-hidden">
                      <div className="h-full rounded-full bg-yellow-500 transition-all" style={{ width: `${((p.confidence as number) ?? 0) * 100}%` }} />
                    </div>
                    <span className="text-[8px] font-mono font-bold text-yellow-600 tabular-nums">
                      {((p.confidence as number) * 100).toFixed(0)}%
                    </span>
                    <span className="text-[7px] font-mono text-stone-500">
                      [{String(p.x1)},{String(p.y1)}→{String(p.x2)},{String(p.y2)}]
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* OCR results */}
          {Array.isArray(stage.details.ocr_results) && (stage.details.ocr_results as Array<Record<string, unknown>>).length > 0 && (
            <div className="space-y-1">
              <span className="text-[8px] font-bold uppercase tracking-wider text-amber-600/80">OCR Extraction Results</span>
              <div className="space-y-0.5">
                {(stage.details.ocr_results as Array<Record<string, unknown>>).map((r, i) => (
                  <div key={i} className="rounded bg-amber-100/20 border border-amber-800/20 px-1.5 py-1 space-y-0.5">
                    <div className="flex items-center gap-1.5">
                      <Type size={8} className="text-amber-600 flex-shrink-0" />
                      <span className="text-[10px] font-mono font-bold text-amber-200 tracking-wider">
                        {String(r.plate_text || r.raw_text || '—')}
                      </span>
                      <span className={clsx(
                        "ml-auto text-[7px] font-bold uppercase px-1 py-0.5 rounded",
                        r.status === 'valid' ? "bg-amber-100/40 text-amber-600" :
                        r.status === 'unreadable' ? "bg-rose-900/40 text-rose-400" :
                        "bg-amber-100/40 text-amber-600"
                      )}>
                        {String(r.status)}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <div className="flex-1 h-1 rounded-full bg-orange-50 overflow-hidden">
                        <div className="h-full rounded-full bg-amber-500 transition-all" style={{ width: `${((r.confidence as number) ?? 0) * 100}%` }} />
                      </div>
                      <span className="text-[8px] font-mono text-amber-600 tabular-nums">
                        {((r.confidence as number) * 100).toFixed(0)}%
                      </span>
                      <span className="text-[7px] text-stone-500">via {String(r.engine)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Validation results */}
          {Array.isArray(stage.details.validations) && (stage.details.validations as Array<Record<string, unknown>>).length > 0 && (
            <div className="space-y-1">
              <span className="text-[8px] font-bold uppercase tracking-wider text-orange-600/80">Validation Results</span>
              <div className="space-y-0.5">
                {(stage.details.validations as Array<Record<string, unknown>>).map((v, i) => (
                  <div key={i} className="rounded bg-orange-50 border border-orange-200/20 px-1.5 py-1 space-y-0.5">
                    <div className="flex items-center gap-1.5">
                      <ShieldCheck size={8} className="text-orange-600 flex-shrink-0" />
                      <span className="text-[10px] font-mono font-bold text-orange-200 tracking-wider">
                        {String(v.plate_text)}
                      </span>
                      <span className={clsx(
                        "ml-auto text-[7px] font-bold uppercase px-1 py-0.5 rounded",
                        v.status === 'valid' ? "bg-amber-100/40 text-amber-600" :
                        v.status === 'corrected' ? "bg-amber-100/40 text-amber-600" :
                        "bg-rose-900/40 text-rose-400"
                      )}>
                        {String(v.status)}
                      </span>
                    </div>
                    {Boolean(v.raw_ocr_text) && v.raw_ocr_text !== v.plate_text && (
                      <div className="flex items-center gap-1 text-[8px]">
                        <span className="text-rose-400/80 line-through font-mono">{String(v.raw_ocr_text)}</span>
                        <ArrowRight size={8} className="text-stone-500" />
                        <span className="text-amber-600 font-mono font-bold">{String(v.plate_text)}</span>
                      </div>
                    )}
                    {Boolean(v.corrections) && typeof v.corrections === 'object' && Object.keys(v.corrections as Record<string, unknown>).length > 0 && (
                      <div className="flex flex-wrap gap-0.5">
                        {Object.entries(v.corrections as Record<string, string>).map(([from, to]) => (
                          <span key={from} className="rounded bg-orange-100 px-1 py-0.5 text-[7px] font-mono">
                            <span className="text-rose-400">{from}</span>
                            <span className="text-stone-500">→</span>
                            <span className="text-amber-600">{to}</span>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Dispatched records */}
          {Array.isArray(stage.details.dispatched) && (stage.details.dispatched as Array<Record<string, unknown>>).length > 0 && (
            <div className="space-y-1">
              <span className="text-[8px] font-bold uppercase tracking-wider text-orange-600/80">Dispatched Records</span>
              <div className="space-y-0.5">
                {(stage.details.dispatched as Array<Record<string, unknown>>).map((d, i) => (
                  <div key={i} className="flex items-center gap-1.5 rounded bg-orange-100 border border-orange-200/20 px-1.5 py-0.5">
                    <Package size={8} className="text-orange-600 flex-shrink-0" />
                    <span className="text-[9px] font-mono font-bold text-orange-200">{String(d.plate_text)}</span>
                    <span className={clsx(
                      "ml-auto text-[7px] font-bold uppercase px-1 py-0.5 rounded",
                      d.status === 'valid' ? "bg-amber-100/40 text-amber-600" : "bg-amber-100/40 text-amber-600"
                    )}>
                      {String(d.status)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Thumbnail — enhanced size */}
      {stage.thumbnail_b64 && (
        <div className="mt-1 rounded-lg border border-orange-200 overflow-hidden bg-black/30">
          <img
            src={`data:image/jpeg;base64,${stage.thumbnail_b64}`}
            alt={`${stage.name} output`}
            className="w-full h-auto max-h-36 object-contain"
          />
        </div>
      )}
    </div>
  );
}

// ── Pipeline progress visualizer ─────────────────────────────────

function PipelineProgress({ frame }: { frame: FrameProcessingState }) {
  const completedCount = frame.stages.filter((s) => s.status === "completed").length;
  const runningStage = frame.stages.find((s) => s.status === "running");
  const pct = (completedCount / frame.stages.length) * 100;

  return (
    <div className="space-y-2">
      {/* Progress bar */}
      <div className="flex items-center gap-2">
        <div className="flex-1 h-1.5 rounded-full bg-orange-50 overflow-hidden">
          <div
            className={clsx(
              "h-full rounded-full transition-all duration-700 ease-out",
              frame.status === "flagged" ? "bg-rose-500" : "bg-amber-500",
            )}
            style={{ width: `${pct}%` }}
          />
        </div>
        <span className="text-[10px] font-mono font-bold text-stone-400 tabular-nums w-10 text-right">
          {completedCount}/{frame.stages.length}
        </span>
      </div>

      {/* Stage dots */}
      <div className="flex items-center justify-between gap-0.5">
        {frame.stages.map((stage, i) => {
          const isRunning = stage.status === "running";
          const isDone = stage.status === "completed";
          const isFailed = stage.status === "failed";
          const color = STAGE_COLORS[stage.id] ?? "#8b7355";
          return (
            <div key={stage.id} className="flex items-center gap-0.5">
              <div
                className={clsx(
                  "h-2.5 w-2.5 rounded-full transition-all duration-300",
                  isRunning && "ring-2 ring-amber-400/30 animate-pulse",
                  isFailed && "bg-rose-400",
                  !isRunning && !isDone && !isFailed && "bg-stone-200",
                )}
                style={isDone || isRunning ? { backgroundColor: isRunning ? "#fbbf24" : color } : undefined}
                title={`${stage.name}: ${stage.status}${stage.latency_ms ? ` (${stage.latency_ms.toFixed(1)}ms)` : ""}`}
              />
              {i < frame.stages.length - 1 && (
                <div className={clsx(
                  "h-px w-3",
                  isDone ? "bg-amber-700" : "bg-stone-200",
                )} />
              )}
            </div>
          );
        })}
      </div>

      {/* Currently running */}
      {runningStage && (
        <div className="flex items-center gap-1.5">
          <Loader2 size={10} className="text-amber-600 animate-spin" />
          <span className="text-[10px] text-amber-700 font-semibold">{runningStage.name}</span>
        </div>
      )}
    </div>
  );
}

// ── Timing waterfall ─────────────────────────────────────────────

function TimingWaterfall({ frame }: { frame: FrameProcessingState }) {
  const completedStages = frame.stages.filter((s) => s.latency_ms != null);
  if (completedStages.length === 0) return null;

  const maxMs = Math.max(...completedStages.map((s) => s.latency_ms!), 1);

  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1.5 mb-1">
        <Gauge size={10} className="text-stone-500" />
        <span className="text-[9px] font-bold uppercase tracking-wider text-stone-500">Stage Timing Waterfall</span>
      </div>
      {completedStages.map((stage) => {
        const color = STAGE_COLORS[stage.id] ?? "#8b7355";
        return (
          <div key={stage.id} className="flex items-center gap-2">
            <span className="text-[8px] text-stone-500 w-14 truncate font-mono">{stage.id.split("_")[0]}</span>
            <div className="flex-1 h-2.5 rounded bg-orange-100/80 overflow-hidden">
              <div
                className="h-full rounded transition-all duration-500"
                style={{
                  width: `${(stage.latency_ms! / maxMs) * 100}%`,
                  backgroundColor: color,
                  opacity: 0.75,
                }}
              />
            </div>
            <span className="text-[8px] font-mono font-bold text-stone-400 tabular-nums w-14 text-right">
              {stage.latency_ms!.toFixed(1)}ms
            </span>
          </div>
        );
      })}
      {frame.total_latency_ms != null && (
        <div className="flex items-center justify-end gap-1 pt-0.5 border-t border-orange-200">
          <span className="text-[9px] font-bold text-stone-400">Total:</span>
          <span className="text-[10px] font-mono font-black text-stone-800 tabular-nums">
            {frame.total_latency_ms.toFixed(1)}ms
          </span>
        </div>
      )}
    </div>
  );
}

// ── Recent frames list ───────────────────────────────────────────

function RecentFrameRow({ frame, onClick }: { frame: FrameProcessingState; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className={clsx(
        "flex w-full items-center gap-2 rounded-md border px-2 py-1.5 text-left transition-colors",
        frame.status === "flagged"
          ? "border-rose-800/40 bg-rose-950/20 hover:bg-rose-950/30"
          : "border-orange-200 bg-white hover:bg-white",
      )}
    >
      {/* Mini thumbnail */}
      {frame.frame_thumbnail ? (
        <img
          src={`data:image/jpeg;base64,${frame.frame_thumbnail}`}
          alt=""
          className="h-6 w-9 rounded object-cover flex-shrink-0 border border-orange-200"
        />
      ) : (
        <div className={clsx(
          "h-1.5 w-1.5 rounded-full flex-shrink-0",
          frame.status === "flagged" ? "bg-rose-400" : "bg-amber-400",
        )} />
      )}
      <span className="text-[9px] font-mono text-stone-400 flex-shrink-0">{frame.frame_id.slice(0, 14)}</span>
      <span className="text-[9px] text-stone-500 flex-1 truncate">{frame.camera_id}</span>
      <span className="text-[9px] font-mono font-bold tabular-nums text-stone-400">
        {frame.total_latency_ms ? `${frame.total_latency_ms.toFixed(0)}ms` : "—"}
      </span>
      {frame.status === "flagged" && (
        <AlertTriangle size={10} className="text-rose-400 flex-shrink-0" />
      )}
    </button>
  );
}

// ── Fullscreen preview overlay ───────────────────────────────────

function FullscreenPreview({
  frame,
  onClose,
}: {
  frame: FrameProcessingState;
  onClose: () => void;
}) {
  const latestThumb =
    [...frame.stages].reverse().find((s) => s.thumbnail_b64)?.thumbnail_b64 ||
    frame.frame_thumbnail;

  if (!latestThumb) return null;

  return (
    <div
      className="fixed inset-0 z-[9999] flex flex-col items-center justify-center bg-black/90 backdrop-blur-md"
      onClick={onClose}
    >
      {/* Close button */}
      <button
        className="absolute top-4 right-4 rounded-lg bg-white/10 p-2 text-white/70 hover:text-white hover:bg-white/20 transition-all"
        onClick={onClose}
        title="Close fullscreen"
      >
        <Minimize2 size={18} />
      </button>

      {/* Large frame */}
      <img
        src={`data:image/jpeg;base64,${latestThumb}`}
        alt="Fullscreen pipeline preview"
        className="max-w-[90vw] max-h-[70vh] object-contain rounded-xl border border-white/10 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      />

      {/* Stage strip below */}
      <div
        className="flex gap-2 mt-4 px-8 overflow-x-auto max-w-[90vw]"
        onClick={(e) => e.stopPropagation()}
      >
        {frame.stages.map((stage) => {
          const color = STAGE_COLORS[stage.id] ?? "#8b7355";
          return (
            <div key={stage.id} className="flex-shrink-0 text-center">
              {stage.thumbnail_b64 ? (
                <img
                  src={`data:image/jpeg;base64,${stage.thumbnail_b64}`}
                  alt={stage.name}
                  className="h-16 w-24 object-cover rounded-lg border border-white/10"
                />
              ) : (
                <div className="h-16 w-24 rounded-lg border border-white/10 bg-white/5 flex items-center justify-center">
                  <span className="text-[9px] text-white/30">No preview</span>
                </div>
              )}
              <span className="text-[9px] font-bold mt-1 block" style={{ color }}>
                {stage.id.split("_")[0]}
              </span>
              {stage.latency_ms != null && (
                <span className="text-[8px] text-white/40 font-mono">{stage.latency_ms.toFixed(0)}ms</span>
              )}
            </div>
          );
        })}
      </div>

      {/* Frame info */}
      <div className="mt-3 flex items-center gap-4 text-white/50 text-[10px]">
        <span className="font-mono">{frame.frame_id}</span>
        <span>{frame.camera_id}</span>
        {frame.total_latency_ms && (
          <span className="font-mono font-bold text-white/70">{frame.total_latency_ms.toFixed(0)}ms total</span>
        )}
      </div>
    </div>
  );
}

// ── Manager Agent job lifecycle panel ─────────────────────────────

const PHASE_CONFIG: Record<string, { label: string; color: string; icon: typeof Activity; pulse?: boolean }> = {
  initializing: { label: "INITIALIZING", color: "text-stone-400", icon: Circle },
  discovering: { label: "DISCOVERING", color: "text-yellow-600", icon: Search, pulse: true },
  provisioning: { label: "PROVISIONING", color: "text-orange-600", icon: Package, pulse: true },
  processing: { label: "PROCESSING", color: "text-amber-600", icon: Cpu, pulse: true },
  anomaly_detected: { label: "ANOMALY FOUND", color: "text-rose-400", icon: AlertTriangle, pulse: true },
  completing: { label: "COMPLETING", color: "text-amber-600", icon: CheckCircle2 },
  flushing: { label: "FLUSHING", color: "text-orange-600", icon: Sparkles, pulse: true },
  completed: { label: "COMPLETED", color: "text-amber-600", icon: CheckCircle2 },
  error: { label: "ERROR", color: "text-rose-400", icon: AlertTriangle },
};

// ── AI Activity Feed ─────────────────────────────────────────────

const ACTIVITY_ICONS: Record<string, typeof Activity> = {
  "YOLOv8-Vehicle": Eye,
  "YOLOv8-Plate": Scan,
  "OCR-Engine": Type,
  "Validator": ShieldCheck,
  "Dispatcher": Package,
  "ImageEnhancer": Wand2,
};

const ACTIVITY_COLORS: Record<string, string> = {
  "YOLOv8-Vehicle": "text-amber-600",
  "YOLOv8-Plate": "text-yellow-600",
  "OCR-Engine": "text-amber-600",
  "Validator": "text-orange-600",
  "Dispatcher": "text-orange-600",
  "ImageEnhancer": "text-teal-400",
};

const ACTIVITY_BG: Record<string, string> = {
  "YOLOv8-Vehicle": "bg-amber-500/10 border-amber-800/30",
  "YOLOv8-Plate": "bg-yellow-500/10 border-yellow-800/30",
  "OCR-Engine": "bg-amber-500/10 border-amber-800/30",
  "Validator": "bg-orange-500/10 border-orange-200/30",
  "Dispatcher": "bg-orange-500/10 border-orange-200/30",
  "ImageEnhancer": "bg-teal-500/10 border-teal-800/30",
};

function formatActivityMessage(activity: ModelActivity): string {
  const d = activity.data;
  switch (activity.action) {
    case "detection_complete": {
      const count = d.count ?? 0;
      const dets = Array.isArray(d.detections) ? d.detections as Array<Record<string, unknown>> : [];
      if (dets.length === 0) return `No detections (${((d.latency_ms as number) ?? 0).toFixed(0)}ms)`;
      const summary = dets.map((det) => `${det.class_name} ${((det.confidence as number) * 100).toFixed(0)}%`).join(", ");
      return `Detected ${count}: ${summary} (${((d.latency_ms as number) ?? 0).toFixed(0)}ms)`;
    }
    case "text_extracted": {
      const txt = d.plate_text || d.raw_text || "—";
      return `Extracted "${txt}" conf=${((d.confidence as number) * 100).toFixed(0)}% via ${d.engine}`;
    }
    case "validation_complete": {
      const corrections = d.corrections as Record<string, string> | undefined;
      const hasCorrections = corrections && Object.keys(corrections).length > 0;
      const corrStr = hasCorrections
        ? ` [${Object.entries(corrections!).map(([f, t]) => `${f}→${t}`).join(",")}]`
        : "";
      return `${d.status}: "${d.plate_text}" conf=${((d.confidence as number) * 100).toFixed(0)}%${corrStr}`;
    }
    case "record_dispatched":
      return `Dispatched "${d.plate_text}" (${d.status})`;
    case "preprocess_complete":
      return `Enhanced=${String(d.enhanced)} (${((d.latency_ms as number) ?? 0).toFixed(0)}ms)`;
    default:
      return activity.action;
  }
}

function AiActivityFeed({ activities }: { activities: ModelActivity[] }) {
  const feedRef = useRef<HTMLDivElement>(null);
  const [expanded, setExpanded] = useState(true);

  useEffect(() => {
    if (feedRef.current && expanded) {
      feedRef.current.scrollTop = feedRef.current.scrollHeight;
    }
  }, [activities.length, expanded]);

  if (activities.length === 0) return null;

  const recent = activities.slice(-30);

  return (
    <div className="rounded-xl border border-orange-200 bg-[#180f0a] overflow-hidden">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex items-center justify-between w-full px-3 py-2 bg-orange-100 hover:bg-orange-100/50 transition-colors"
      >
        <div className="flex items-center gap-2">
          <div className="flex h-5 w-5 items-center justify-center rounded bg-orange-500/20">
            <Brain size={11} className="text-orange-600" />
          </div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-orange-700">
            AI Model Activity
          </span>
          <span className="text-[9px] text-stone-500 font-mono">
            ({activities.length} events)
          </span>
          {activities.length > 0 && (
            <span className="h-1.5 w-1.5 rounded-full bg-orange-400 animate-pulse" />
          )}
        </div>
        {expanded ? <ChevronUp size={12} className="text-stone-500" /> : <ChevronDown size={12} className="text-stone-500" />}
      </button>

      {expanded && (
        <div ref={feedRef} className="max-h-52 overflow-y-auto px-2 py-1.5 space-y-0.5 scrollbar-thin scrollbar-track-transparent scrollbar-thumb-stone-700">
          {recent.map((act) => {
            const AIcon = ACTIVITY_ICONS[act.model_name] ?? Cpu;
            const textColor = ACTIVITY_COLORS[act.model_name] ?? "text-stone-400";
            const bgClass = ACTIVITY_BG[act.model_name] ?? "bg-orange-100 border-orange-200";
            const msg = formatActivityMessage(act);

            return (
              <div
                key={act.id}
                className={clsx(
                  "flex items-start gap-1.5 rounded border px-1.5 py-1 transition-all duration-300 animate-in slide-in-from-left-2",
                  bgClass,
                )}
              >
                <AIcon size={10} className={clsx("flex-shrink-0 mt-0.5", textColor)} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <span className={clsx("text-[8px] font-bold uppercase tracking-wider", textColor)}>
                      {act.model_name}
                    </span>
                    <span className="text-[7px] font-mono text-stone-400">
                      {act.frame_id.slice(-8)}
                    </span>
                  </div>
                  <p className="text-[9px] text-stone-700 leading-tight font-mono break-all">
                    {msg}
                  </p>
                </div>
                <span className="text-[7px] font-mono text-stone-400 flex-shrink-0 tabular-nums">
                  {new Date(act.timestamp * 1000).toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

function ManagerJobPanel({ job }: { job: import("../../types/api").ManagerJobState }) {
  const cfg = PHASE_CONFIG[job.phase] ?? PHASE_CONFIG.initializing;
  const PhaseIcon = cfg.icon;

  return (
    <div className="rounded-lg border border-orange-200/30 bg-gradient-to-br from-orange-100/20 to-stone-100/40 p-2.5 space-y-2">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <Brain size={12} className="text-orange-600" />
          <span className="text-[10px] font-bold uppercase tracking-[0.15em] text-orange-700">
            Manager Agent
          </span>
        </div>
        <div className="flex items-center gap-1">
          <PhaseIcon size={10} className={clsx(cfg.color, cfg.pulse && "animate-pulse")} />
          <span className={clsx("text-[9px] font-black uppercase tracking-wider", cfg.color)}>
            {cfg.label}
          </span>
        </div>
      </div>

      {/* Metrics row */}
      <div className="grid grid-cols-3 gap-1.5">
        <div className="flex flex-col items-center rounded border border-orange-200 bg-white py-1 px-1">
          <span className="text-[10px] font-mono font-bold text-orange-700">{job.dynamicComponents.length}</span>
          <span className="text-[7px] font-bold uppercase tracking-wider text-stone-400">Components</span>
        </div>
        <div className="flex flex-col items-center rounded border border-orange-200 bg-white py-1 px-1">
          <span className="text-[10px] font-mono font-bold text-amber-700">{job.anomalyFrames}</span>
          <span className="text-[7px] font-bold uppercase tracking-wider text-stone-400">Anomalies</span>
        </div>
        <div className="flex flex-col items-center rounded border border-orange-200 bg-white py-1 px-1">
          <span className="text-[10px] font-mono font-bold text-stone-700">{job.totalFrames}</span>
          <span className="text-[7px] font-bold uppercase tracking-wider text-stone-400">Frames</span>
        </div>
      </div>

      {/* Dynamic components list */}
      {job.dynamicComponents.length > 0 && (
        <div className="space-y-0.5">
          <span className="text-[8px] font-bold uppercase tracking-wider text-stone-500">Dynamic Components</span>
          <div className="flex flex-wrap gap-1">
            {job.dynamicComponents.map((c) => (
              <span key={c} className="rounded bg-orange-100/50 border border-orange-200/30 px-1.5 py-0.5 text-[8px] text-orange-700 font-mono">
                {c}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Pip packages */}
      {job.dynamicPipPackages.length > 0 && (
        <div className="space-y-0.5">
          <span className="text-[8px] font-bold uppercase tracking-wider text-stone-500">Installed Packages</span>
          <div className="flex flex-wrap gap-1">
            {job.dynamicPipPackages.map((p) => (
              <span key={p} className="rounded bg-yellow-950/40 border border-yellow-800/30 px-1.5 py-0.5 text-[8px] text-yellow-700 font-mono">
                {p}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Flushed status */}
      {job.flushed && (
        <div className="flex items-center gap-1.5 rounded bg-amber-100/20 border border-amber-800/20 px-2 py-1">
          <CheckCircle2 size={10} className="text-amber-600" />
          <span className="text-[9px] text-amber-700 font-semibold">
            Dynamic packages flushed — system clean
          </span>
        </div>
      )}
    </div>
  );
}

// ── Pipeline Idle Display — shows real connection state ───────────

function PipelineIdleDisplay({ connected }: { connected: boolean }) {
  if (!connected) {
    return (
      <div className="flex flex-col items-center justify-center py-10 gap-2">
        <WifiOff size={28} className="text-stone-400" />
        <span className="text-[10px] text-stone-500 font-semibold">Not connected to pipeline</span>
        <span className="text-[9px] text-stone-400">Start the backend to enable pipeline monitoring</span>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {/* Status Banner */}
      <div className="rounded-lg border border-amber-200 bg-gradient-to-r from-amber-50 to-orange-50 px-3 py-2.5">
        <div className="flex items-center gap-2 mb-1.5">
          <div className="relative">
            <Wifi size={14} className="text-amber-500" />
            <div className="absolute -top-0.5 -right-0.5 h-2 w-2 rounded-full bg-amber-400 animate-pulse" />
          </div>
          <span className="text-[10px] font-bold text-amber-700 uppercase tracking-wider">
            Pipeline Connected — Awaiting Data
          </span>
        </div>
        <p className="text-[8px] text-stone-400">
          Backend WebSocket active. Upload a video or connect a camera to start real processing.
        </p>
      </div>

      {/* Real KPIs — all zero when idle */}
      <div className="grid grid-cols-3 gap-2">
        {[
          { label: "FPS", value: "0.0", color: "text-stone-400" },
          { label: "Latency", value: "0ms", color: "text-stone-400" },
          { label: "Frames", value: "0", color: "text-stone-400" },
        ].map((kpi) => (
          <div key={kpi.label} className="rounded-lg border border-orange-200 bg-white p-2 text-center">
            <p className="text-[8px] font-semibold text-stone-400 uppercase">{kpi.label}</p>
            <p className={clsx("text-sm font-bold tabular-nums", kpi.color)}>{kpi.value}</p>
          </div>
        ))}
      </div>

      {/* Pipeline Stage Status — no data yet */}
      <div className="rounded-lg border border-stone-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Layers size={10} className="text-stone-400" />
          <span className="text-[9px] font-bold uppercase tracking-wider text-stone-500">
            Stage Pipeline
          </span>
        </div>
        <div className="flex flex-col items-center justify-center py-4 text-center">
          <Package size={20} className="text-stone-300 mb-1" />
          <span className="text-[9px] text-stone-400">Awaiting pipeline data…</span>
          <span className="text-[8px] text-stone-300 mt-0.5">Stages will appear when processing begins</span>
        </div>
      </div>

      {/* Model Activity — no data yet */}
      <div className="rounded-lg border border-stone-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Brain size={10} className="text-stone-400" />
          <span className="text-[9px] font-bold uppercase tracking-wider text-stone-500">
            Model Activity
          </span>
        </div>
        <div className="flex flex-col items-center justify-center py-4 text-center">
          <Brain size={20} className="text-stone-300 mb-1" />
          <span className="text-[9px] text-stone-400">No model activity yet</span>
          <span className="text-[8px] text-stone-300 mt-0.5">Model inference times will appear during processing</span>
        </div>
      </div>

      {/* Detection Feed — no data yet */}
      <div className="rounded-lg border border-stone-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Eye size={10} className="text-stone-400" />
          <span className="text-[9px] font-bold uppercase tracking-wider text-stone-500">
            Detection Feed
          </span>
        </div>
        <div className="flex flex-col items-center justify-center py-4 text-center">
          <Eye size={20} className="text-stone-300 mb-1" />
          <span className="text-[9px] text-stone-400">No detections yet</span>
          <span className="text-[8px] text-stone-300 mt-0.5">Real detections will stream in when processing starts</span>
        </div>
      </div>
    </div>
  );
}

// ── Main PipelineMonitor component ───────────────────────────────

export function PipelineMonitor() {
  const connected = usePipelineMonitorStore((s) => s.connected);
  const currentFrame = usePipelineMonitorStore((s) => s.currentFrame);
  const recentFrames = usePipelineMonitorStore((s) => s.recentFrames);
  const queueDepth = usePipelineMonitorStore((s) => s.queueDepth);
  const throttled = usePipelineMonitorStore((s) => s.throttled);
  const totalProcessed = usePipelineMonitorStore((s) => s.totalProcessed);
  const fps = usePipelineMonitorStore((s) => s.fps);
  const lastFlag = usePipelineMonitorStore((s) => s.lastFlag);
  const flagConsumed = usePipelineMonitorStore((s) => s.flagConsumed);
  const consumeFlag = usePipelineMonitorStore((s) => s.consumeFlag);
  const managerJob = usePipelineMonitorStore((s) => s.managerJob);
  const lastCompletedFrame = usePipelineMonitorStore((s) => s.lastCompletedFrame);
  const modelActivities = usePipelineMonitorStore((s) => s.modelActivities);

  const hasWorkflow = useComposeStore((s) => (s.promptHistory.length > 0 && s.result !== null));

  const [expandStages, setExpandStages] = useState(true);
  const [expandRecent, setExpandRecent] = useState(false);
  const [selectedFrame, setSelectedFrame] = useState<FrameProcessingState | null>(null);
  const [flagModal, setFlagModal] = useState<Record<string, unknown> | null>(null);
  const [fullscreenFrame, setFullscreenFrame] = useState<FrameProcessingState | null>(null);

  // Auto-transition: when a flag is raised, show detection detail modal
  useEffect(() => {
    if (lastFlag && !flagConsumed && lastFlag.detection) {
      setFlagModal(lastFlag.detection);
      consumeFlag();
    }
  }, [lastFlag, flagConsumed, consumeFlag]);

  const activeFrame = currentFrame || lastCompletedFrame || recentFrames[0] || null;

  return (
    <div className="flex h-full flex-col gap-3 p-3 overflow-auto">
      {/* Header with connection indicator */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Activity size={14} className={clsx(connected ? "text-amber-500 animate-pulse" : "text-stone-500")} />
          <span className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400">
            Pipeline Monitor
          </span>
          {connected ? (
            <Wifi size={10} className="text-amber-500" />
          ) : (
            <WifiOff size={10} className="text-rose-400" />
          )}
        </div>
        <div className="flex items-center gap-1.5">
          {throttled && (
            <span className="rounded bg-amber-100/50 border border-amber-800/40 px-1.5 py-0.5 text-[8px] font-bold text-amber-600 uppercase tracking-wider">
              THROTTLED
            </span>
          )}
          <button
            onClick={() => useUiStore.getState().setPipelineTheater(true)}
            className="rounded bg-orange-100/40 border border-orange-700/30 px-1.5 py-0.5 text-[8px] font-bold text-orange-600 uppercase tracking-wider hover:bg-orange-100/40 hover:border-orange-600/40 transition-colors"
            title="Open Pipeline Vision Theater"
          >
            <Maximize2 size={10} className="inline mr-0.5 -mt-px" />
            Theater
          </button>
          <button
            onClick={() => useUiStore.getState().setAutonomousMode(true)}
            className={clsx(
              "rounded border px-1.5 py-0.5 text-[8px] font-bold uppercase tracking-wider transition-colors",
              hasWorkflow
                ? "bg-amber-100/40 border-amber-700/30 text-amber-600 hover:bg-amber-100/40 hover:border-amber-600/40"
                : "bg-amber-100/40 border-amber-700/30 text-amber-600 hover:bg-amber-100/40 hover:border-amber-600/40",
            )}
            title={hasWorkflow ? "Execute the composed agentic workflow" : "Open Autonomous Pipeline"}
          >
            {hasWorkflow ? (
              <>
                <Play size={10} className="inline mr-0.5 -mt-px" />
                Execute Workflow
              </>
            ) : (
              <>
                <Maximize2 size={10} className="inline mr-0.5 -mt-px" />
                Auto
              </>
            )}
          </button>
        </div>
      </div>

      {/* Live metrics strip */}
      <div className="grid grid-cols-4 gap-1.5">
        {[
          { label: "FPS", value: fps.toFixed(1), icon: Gauge, color: fps > 0 ? "text-amber-600" : "text-stone-500" },
          { label: "QUEUE", value: String(queueDepth), icon: Layers, color: queueDepth > 10 ? "text-amber-600" : "text-stone-400" },
          { label: "TOTAL", value: totalProcessed.toLocaleString(), icon: Zap, color: "text-stone-700" },
          { label: "STATUS", value: connected ? "LIVE" : "OFF", icon: Cpu, color: connected ? "text-amber-600" : "text-rose-400" },
        ].map((m) => (
          <div key={m.label} className="flex flex-col items-center rounded-md border border-orange-200 bg-white py-1.5 px-1">
            <m.icon size={10} className="text-stone-400 mb-0.5" />
            <span className={clsx("text-xs font-mono font-black tabular-nums", m.color)}>{m.value}</span>
            <span className="text-[7px] font-bold uppercase tracking-wider text-stone-400">{m.label}</span>
          </div>
        ))}
      </div>

      {/* Manager Agent job lifecycle status */}
      {managerJob && (
        <ManagerJobPanel job={managerJob} />
      )}

      {/* Current frame processing */}
      {activeFrame ? (
        <div className="space-y-2.5">
          {/* Frame banner */}
          <div className={clsx(
            "flex items-center justify-between rounded-lg border px-3 py-2",
            activeFrame.status === "flagged"
              ? "border-rose-700/40 bg-rose-950/20"
              : activeFrame.status === "processing"
              ? "border-amber-700/30 bg-amber-100/10"
              : "border-orange-200 bg-white",
          )}>
            <div className="flex items-center gap-2">
              <div className={clsx(
                "h-2 w-2 rounded-full",
                activeFrame.status === "processing" ? "bg-amber-400 animate-pulse"
                  : activeFrame.status === "flagged" ? "bg-rose-400 animate-pulse" : "bg-stone-400",
              )} />
              <div>
                <span className="text-[9px] font-mono font-bold text-stone-800 block">
                  {activeFrame.frame_id}
                </span>
                <span className="text-[8px] text-stone-500">
                  {activeFrame.camera_id} • {new Date(activeFrame.started_at * 1000).toLocaleTimeString()}
                </span>
              </div>
            </div>
            {activeFrame.status === "flagged" && (
              <span className="flex items-center gap-1 rounded bg-rose-900/50 border border-rose-700/40 px-2 py-0.5">
                <AlertTriangle size={10} className="text-rose-400" />
                <span className="text-[9px] font-bold text-rose-400 uppercase">FLAG RAISED</span>
              </span>
            )}
          </div>

          {/* Hero live preview */}
          <LiveFramePreview
            frame={activeFrame}
            onFullscreen={() => setFullscreenFrame(activeFrame)}
          />

          {/* Stage filmstrip */}
          <StageFilmstrip frame={activeFrame} />

          {/* Progress visualization */}
          <PipelineProgress frame={activeFrame} />

          {/* Timing waterfall */}
          <TimingWaterfall frame={activeFrame} />

          {/* Collapsible stage detail cards */}
          <button
            onClick={() => setExpandStages(!expandStages)}
            className="flex w-full items-center justify-between rounded border border-orange-200 bg-white px-2 py-1.5 text-[10px] font-bold uppercase tracking-wider text-stone-400 hover:bg-white transition-colors"
          >
            <span className="flex items-center gap-1.5">
              <Layers size={10} />
              Stage Details ({activeFrame.stages.length})
            </span>
            {expandStages ? <ChevronUp size={10} /> : <ChevronDown size={10} />}
          </button>

          {expandStages && (
            <div className="space-y-1.5">
              {activeFrame.stages.map((stage) => (
                <StageCard
                  key={stage.id}
                  stage={stage}
                  isActive={stage.index === activeFrame.current_stage_index}
                />
              ))}
            </div>
          )}

          {/* AI Model Activity Feed */}
          <AiActivityFeed activities={modelActivities} />
        </div>
      ) : (
        <PipelineIdleDisplay connected={connected} />
      )}

      {/* Recent frames */}
      {recentFrames.length > 0 && (
        <div className="space-y-1.5 mt-1">
          <button
            onClick={() => setExpandRecent(!expandRecent)}
            className="flex w-full items-center justify-between rounded border border-orange-200 bg-white px-2 py-1.5 text-[10px] font-bold uppercase tracking-wider text-stone-400 hover:bg-white transition-colors"
          >
            <span className="flex items-center gap-1.5">
              <Clock size={10} />
              Recent Frames ({recentFrames.length})
            </span>
            {expandRecent ? <ChevronUp size={10} /> : <ChevronDown size={10} />}
          </button>

          {expandRecent && (
            <div className="space-y-1 max-h-48 overflow-auto">
              {recentFrames.map((f) => (
                <RecentFrameRow
                  key={f.frame_id}
                  frame={f}
                  onClick={() => setSelectedFrame(f)}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {/* Fullscreen preview overlay */}
      {fullscreenFrame && (
        <FullscreenPreview
          frame={fullscreenFrame}
          onClose={() => setFullscreenFrame(null)}
        />
      )}

      {/* Selected recent frame detail overlay */}
      {selectedFrame && (
        <div className="fixed inset-0 z-[9997] flex items-center justify-center bg-black/50 backdrop-blur-sm" onClick={() => setSelectedFrame(null)}>
          <div
            className="relative w-full max-w-sm max-h-[80vh] overflow-auto rounded-2xl border border-orange-200 bg-white shadow-2xl p-4 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-stone-800">Frame: {selectedFrame.frame_id}</span>
              <button onClick={() => setSelectedFrame(null)} className="rounded p-1 hover:bg-orange-50" title="Close">
                <X size={12} className="text-stone-400" />
              </button>
            </div>
            <LiveFramePreview frame={selectedFrame} onFullscreen={() => { setFullscreenFrame(selectedFrame); setSelectedFrame(null); }} />
            <StageFilmstrip frame={selectedFrame} />
            <PipelineProgress frame={selectedFrame} />
            <TimingWaterfall frame={selectedFrame} />
            <div className="space-y-1.5">
              {selectedFrame.stages.map((stage) => (
                <StageCard key={stage.id} stage={stage} isActive={false} />
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Auto-transition detection detail modal for flagged frames */}
      {flagModal && (
        <DetectionDetailModal
          detection={{
            id: (flagModal.detection_id as string) ?? (lastFlag?.frame_id ?? "unknown"),
            camera_id: (flagModal.camera_id as string) ?? "",
            detected_at_utc: new Date().toISOString(),
            validation_status: (flagModal.risk_level as string) ?? (flagModal.validation_status as string) ?? "unknown",
            confidence: (flagModal.confidence as number) ?? 0,
            scene_description: (flagModal.scene_description as string) ?? "",
            objects_detected: (flagModal.objects_detected as Array<{label: string; location: string; condition: string}>) ?? [],
            anomaly_detected: (flagModal.anomaly_detected as boolean) ?? false,
            anomalies: (flagModal.anomalies as Array<{type: string; description: string; severity: string; location: string}>) ?? [],
            chain_of_thought: (flagModal.chain_of_thought as string) ?? "",
            risk_level: (flagModal.risk_level as string) ?? "unknown",
            risk_analysis: (flagModal.risk_analysis as string) ?? "",
            impact_analysis: (flagModal.impact_analysis as string) ?? "",
            recommendations: (flagModal.recommendations as string[]) ?? [],
          } satisfies WsDetectionEvent}
          initialTab="reasoning"
          onClose={() => setFlagModal(null)}
        />
      )}
    </div>
  );
}
