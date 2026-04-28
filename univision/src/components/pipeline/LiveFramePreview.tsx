/**
 * LiveFramePreview — real-time frame-by-frame preview during detection.
 *
 * Shows the CURRENT frame thumbnail (every frame, not just anomaly),
 * a filmstrip of recent frames, inference stats, and processing status.
 */

import { useMemo } from "react";
import {
  Camera,
  Zap,
  AlertTriangle,
  Eye,
  Activity,
  MonitorPlay,
} from "lucide-react";
import clsx from "clsx";
import { useAutonomousStore } from "../../store/autonomousStore";
import type {
  FrameProgress,
  LiveFrameEntry,
} from "../../store/autonomousStore";
import { useDisplayFrame } from "../../hooks/useDisplayFrame";

// ── Helpers ──────────────────────────────────────────────────────

function formatMs(ms: number): string {
  return ms < 1000 ? `${ms.toFixed(0)}ms` : `${(ms / 1000).toFixed(2)}s`;
}

// ── Main component ───────────────────────────────────────────────

export default function LiveFramePreview() {
  const frameProgress = useAutonomousStore((s) => s.frameProgress);
  const liveFrames = useAutonomousStore((s) => s.liveFrames);
  const currentPhase = useAutonomousStore((s) => s.currentPhase);
  const anomalyFrames = useAutonomousStore((s) => s.anomalyFrames);

  const isDetecting = currentPhase === "detect";
  const latestFrame = liveFrames.length > 0 ? liveFrames[liveFrames.length - 1] : null;
  // Hold each frame on screen for a minimum of 400 ms so the human eye
  // can register it even when inference runs at 20+ fps.  Anomaly
  // frames are held longer (700 ms) so operators always notice them.
  const displayFrame = useDisplayFrame(latestFrame, {
    minHoldMs: 400,
    anomalyHoldMs: 700,
  });

  // Compute FPS from recent frames
  const fps = useMemo(() => {
    if (liveFrames.length < 2) return 0;
    const first = liveFrames[0];
    const last = liveFrames[liveFrames.length - 1];
    const dt = (last.ts - first.ts) / 1000;
    return dt > 0 ? ((liveFrames.length - 1) / dt).toFixed(1) : "0";
  }, [liveFrames]);

  // Only show the "waiting" placeholder when no frame has EVER arrived.
  // Once we have frames (or detection is running), always render the
  // preview so the last-seen frame stays visible through analyse /
  // cleanup / complete phases.
  const hasAnyFrame = liveFrames.length > 0 || !!frameProgress;
  if (!isDetecting && !hasAnyFrame) {
    return (
      <div className="rounded-lg border border-orange-200 bg-orange-100/15 p-4">
        <div className="flex items-center gap-2 text-xs text-stone-500">
          <MonitorPlay className="h-4 w-4" />
          Live frame preview activates during detection phase
        </div>
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-orange-200 bg-orange-100/15 overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-orange-200 px-3 py-2">
        <div className="flex items-center gap-2 text-xs font-medium text-yellow-600">
          <Camera className="h-3.5 w-3.5" />
          Live Frame Preview
          {isDetecting && (
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-yellow-400 opacity-60" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-yellow-400" />
            </span>
          )}
        </div>
        {frameProgress && (
          <div className="flex items-center gap-3 text-[10px] text-stone-500">
            <span className="flex items-center gap-1">
              <Activity className="h-3 w-3" />
              {fps} fps
            </span>
            <span>
              f{frameProgress.frameIndex} / {frameProgress.totalVideoFrames}
            </span>
          </div>
        )}
      </div>

      {/* Main preview area */}
      <div className="relative">
        {displayFrame?.thumbnail ? (
          <div className="relative">
            <img
              src={`data:image/jpeg;base64,${displayFrame.thumbnail}`}
              alt={`Frame ${displayFrame.frameIndex}`}
              className={clsx(
                "w-full object-contain transition-opacity duration-200",
                displayFrame.anomaly && "ring-2 ring-amber-500/60",
              )}
              style={{ maxHeight: 280, imageRendering: "auto" }}
            />
            {/* Overlay HUD */}
            <div className="absolute top-0 left-0 right-0 flex items-center justify-between px-2 py-1 bg-gradient-to-b from-black/60 to-transparent">
              <span className="text-[10px] font-mono text-white/80">
                Frame #{displayFrame.frameIndex}
              </span>
              <span className="text-[10px] font-mono text-green-400/80">
                <Zap className="inline h-2.5 w-2.5 mr-0.5" />
                {formatMs(displayFrame.inferenceMs)}
              </span>
            </div>
            {/* Anomaly badge */}
            {displayFrame.anomaly && (
              <div className="absolute bottom-2 right-2 flex items-center gap-1 rounded bg-amber-600/90 px-2 py-0.5 text-[10px] font-bold text-white shadow-lg">
                <AlertTriangle className="h-3 w-3" />
                ANOMALY — {displayFrame.detectionsCount} detection{displayFrame.detectionsCount !== 1 && "s"}
              </div>
            )}
          </div>
        ) : (
          <div className="flex items-center justify-center h-40 text-stone-400">
            <Eye className="h-8 w-8 animate-pulse" />
          </div>
        )}
      </div>

      {/* Progress bar */}
      {frameProgress && (
        <div className="px-3 py-1.5 border-t border-orange-200">
          <div className="flex items-center justify-between text-[10px] text-stone-500 mb-1">
            <span>{frameProgress.processed} / {frameProgress.maxFrames} frames</span>
            <span>
              {frameProgress.maxFrames > 0
                ? Math.round((frameProgress.processed / frameProgress.maxFrames) * 100)
                : 0}%
            </span>
          </div>
          <div className="h-1 rounded-full bg-orange-100 overflow-hidden">
            <div
              className={clsx(
                "h-full rounded-full transition-all duration-300",
                displayFrame?.anomaly
                  ? "bg-gradient-to-r from-yellow-500 to-amber-500"
                  : "bg-gradient-to-r from-yellow-600 to-yellow-400",
              )}
              style={{
                width: `${frameProgress.maxFrames > 0
                  ? (frameProgress.processed / frameProgress.maxFrames) * 100
                  : 0}%`,
              }}
            />
          </div>
        </div>
      )}

      {/* Filmstrip */}
      {liveFrames.length > 1 && (
        <div className="border-t border-orange-200 px-2 py-2">
          <div className="flex items-center gap-1 text-[10px] text-stone-500 mb-1.5 px-1">
            <MonitorPlay className="h-3 w-3" />
            Recent Frames
          </div>
          <div className="flex gap-1 overflow-x-auto pb-1 scrollbar-thin scrollbar-thumb-stone-700">
            {liveFrames.map((f) => (
              <div
                key={f.frameIndex}
                className={clsx(
                  "relative shrink-0 rounded overflow-hidden border",
                  f.anomaly
                    ? "border-amber-500/60 shadow-sm shadow-amber-500/20"
                    : "border-orange-200",
                )}
                style={{ width: 56, height: 42 }}
              >
                {f.thumbnail ? (
                  <img
                    src={`data:image/jpeg;base64,${f.thumbnail}`}
                    alt={`f${f.frameIndex}`}
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <div className="w-full h-full bg-orange-100/40" />
                )}
                <span className="absolute bottom-0 left-0 right-0 bg-black/60 text-center text-[8px] font-mono text-stone-700">
                  {f.frameIndex}
                </span>
                {f.anomaly && (
                  <span className="absolute top-0 right-0 h-2 w-2 rounded-bl bg-amber-500" />
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Stat bar */}
      {frameProgress && (
        <div className="grid grid-cols-4 gap-px border-t border-orange-200 bg-orange-50">
          <MiniStat label="Processed" value={frameProgress.processed} />
          <MiniStat label="Anomalies" value={anomalyFrames} accent />
          <MiniStat label="Detections" value={frameProgress.detectionsCount} />
          <MiniStat label="Inference" value={formatMs(frameProgress.inferenceMs)} />
        </div>
      )}
    </div>
  );
}

function MiniStat({
  label,
  value,
  accent,
}: {
  label: string;
  value: string | number;
  accent?: boolean;
}) {
  return (
    <div className="px-2 py-1.5 text-center">
      <div className={clsx("text-sm font-bold", accent ? "text-amber-600" : "text-stone-800")}>
        {value}
      </div>
      <div className="text-[9px] text-stone-500 uppercase tracking-wider">{label}</div>
    </div>
  );
}
