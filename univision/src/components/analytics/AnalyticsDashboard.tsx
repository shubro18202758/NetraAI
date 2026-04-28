import { useEffect, useState, useRef, useMemo } from "react";
import { Activity, BarChart3, Camera, Eye, Gauge, RefreshCw, ShieldCheck, TrendingUp, Cpu, Zap, Timer, Hash, AlertTriangle, Target, Brain, Clock, Layers } from "lucide-react";
import {
  AreaChart, Area, LineChart, Line, BarChart as RBarChart, Bar,
  XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Cell,
  PieChart, Pie, RadialBarChart, RadialBar,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  ScatterChart, Scatter, ZAxis, ComposedChart,
} from "recharts";
import { fetchStats } from "../../services/api";
import { useDetectionStore } from "../../store/detectionStore";
import { useGraphStore } from "../../store/graphStore";
import { usePipelineMonitorStore } from "../../store/pipelineMonitorStore";
import { useAutonomousStore } from "../../store/autonomousStore";
import type { AutonomousPhase } from "../../types/api";
import clsx from "clsx";

interface StatsSnapshot {
  active_streams: number;
  total_detections: number;
  total_frames: number;
  raw: Record<string, number>;
}

const PIE_COLORS = ["#f59e42", "#fbbf24", "#f97316", "#ef4444", "#d97706"];

/* ── Proper SVG arc gauge ─────────────────────────────────────── */

function ArcGauge({ score, size = 140 }: { score: number; size?: number }) {
  const pct = Math.min(100, Math.max(0, score));
  const r = (size - 16) / 2;
  const cx = size / 2;
  const cy = size / 2 + 10;
  const startAngle = Math.PI;
  const endAngle = 0;
  const sweepAngle = startAngle - (pct / 100) * Math.PI;

  const x1 = cx + r * Math.cos(startAngle);
  const y1 = cy - r * Math.sin(startAngle);
  const x2 = cx + r * Math.cos(endAngle);
  const y2 = cy - r * Math.sin(endAngle);
  const xScore = cx + r * Math.cos(sweepAngle);
  const yScore = cy - r * Math.sin(sweepAngle);

  const largeArc = pct > 50 ? 1 : 0;
  const bgPath = `M ${x1} ${y1} A ${r} ${r} 0 1 1 ${x2} ${y2}`;
  const scorePath = `M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${xScore} ${yScore}`;

  const color = pct >= 80 ? "#ef4444" : pct >= 60 ? "#f97316" : pct >= 40 ? "#f59e42" : pct >= 20 ? "#fbbf24" : "#22c55e";
  const level = pct >= 80 ? "CRITICAL" : pct >= 60 ? "HIGH" : pct >= 40 ? "MEDIUM" : pct >= 20 ? "LOW" : "SAFE";

  return (
    <div className="flex flex-col items-center">
      <svg width={size} height={size * 0.6 + 10} viewBox={`0 0 ${size} ${size * 0.6 + 10}`}>
        <path d={bgPath} fill="none" stroke="#f5f0e8" strokeWidth="10" strokeLinecap="round" />
        {pct > 0 && (
          <path d={scorePath} fill="none" stroke={color} strokeWidth="10" strokeLinecap="round"
            className="transition-all duration-700" />
        )}
        {[0, 25, 50, 75, 100].map((v) => {
          const a = Math.PI - (v / 100) * Math.PI;
          const inner = r - 8;
          const outer = r + 8;
          return (
            <line key={v}
              x1={cx + inner * Math.cos(a)} y1={cy - inner * Math.sin(a)}
              x2={cx + outer * Math.cos(a)} y2={cy - outer * Math.sin(a)}
              stroke="#c4b5a0" strokeWidth="1.5" />
          );
        })}
        <text x={cx} y={cy - 8} textAnchor="middle" fontSize="28" fontWeight="900" fill={color}>
          {score.toFixed(0)}
        </text>
        <text x={cx} y={cy + 10} textAnchor="middle" fontSize="9" fontWeight="700" fill="#8B7355"
          letterSpacing="0.12em">
          {level}
        </text>
      </svg>
    </div>
  );
}

/* ── Tiny sparkline ───────────────────────────────────────────── */

function Sparkline({ data, color = "#f59e42", height = 28, width = 80 }: { data: number[]; color?: string; height?: number; width?: number }) {
  if (data.length < 2) return <div style={{ width, height }} />;
  const max = Math.max(...data, 1);
  const min = Math.min(...data, 0);
  const range = max - min || 1;
  const points = data.map((v, i) => {
    const x = (i / (data.length - 1)) * width;
    const y = height - ((v - min) / range) * (height - 4) - 2;
    return `${x},${y}`;
  });
  const linePath = `M${points.join(" L")}`;
  const areaPath = `${linePath} L${width},${height} L0,${height} Z`;
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="shrink-0">
      <defs>
        <linearGradient id={`spark-${color.replace("#", "")}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.3" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={areaPath} fill={`url(#spark-${color.replace("#", "")})`} />
      <path d={linePath} fill="none" stroke={color} strokeWidth="1.5" strokeLinecap="round" />
      <circle cx={Number(points[points.length - 1].split(",")[0])} cy={Number(points[points.length - 1].split(",")[1])} r="2" fill={color} />
    </svg>
  );
}

function useRollingHistory(value: number, maxLen = 20) {
  const ref = useRef<number[]>([]);
  ref.current = [...ref.current, value].slice(-maxLen);
  return ref.current;
}

function StatCard({ icon: Icon, label, value, sub, accent, sparkData, sparkColor }: {
  icon: typeof Activity;
  label: string;
  value: string | number;
  sub?: string;
  accent?: string;
  sparkData?: number[];
  sparkColor?: string;
}) {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-orange-200 bg-white p-3 relative overflow-hidden shadow-sm hover:shadow-md hover:border-orange-300 transition-all">
      <div className={clsx("flex h-9 w-9 items-center justify-center rounded-lg shrink-0", accent || "bg-orange-100")}>
        <Icon size={16} className={accent ? "text-white" : "text-stone-400"} />
      </div>
      <div className="min-w-0 flex-1">
        <p className="text-[10px] font-semibold uppercase tracking-wider text-stone-500">{label}</p>
        <p className="text-lg font-bold text-stone-900 leading-tight">{value}</p>
        {sub && <p className="truncate text-[10px] text-stone-500">{sub}</p>}
      </div>
      {sparkData && sparkData.length >= 2 && (
        <div className="absolute right-2 bottom-1 opacity-60">
          <Sparkline data={sparkData} color={sparkColor || "#f59e42"} width={60} height={24} />
        </div>
      )}
    </div>
  );
}

function MiniBar({ label, value, max, color }: { label: string; value: number; max: number; color?: string }) {
  const pct = max > 0 ? Math.min((value / max) * 100, 100) : 0;
  return (
    <div className="flex items-center gap-2 text-[10px]">
      <span className="w-20 truncate font-medium text-stone-400">{label}</span>
      <div className="flex-1 h-2 rounded-full bg-orange-50 overflow-hidden">
        <div className="h-full rounded-full transition-all duration-500" style={{ width: `${pct}%`, backgroundColor: color || "#ea7e30" }} />
      </div>
      <span className="w-8 text-right tabular-nums text-stone-500">{value}</span>
    </div>
  );
}

function ChartTooltip({ active, payload, label }: { active?: boolean; payload?: Array<{ name: string; value: number; color: string }>; label?: string }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-orange-200 bg-white px-2.5 py-1.5 shadow-lg text-[10px]">
      <p className="font-bold text-stone-600 mb-0.5">{label}</p>
      {payload.map((p) => (
        <p key={p.name} className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full" style={{ background: p.color }} />
          <span className="text-stone-500">{p.name}:</span>
          <span className="font-bold text-stone-800">{typeof p.value === "number" ? p.value.toFixed(1) : p.value}</span>
        </p>
      ))}
    </div>
  );
}

/* ── Empty state placeholder ──────────────────────────────────── */

function EmptyChart({ label }: { label: string }) {
  return (
    <div className="flex items-center justify-center h-20 text-[10px] text-stone-400">
      <span>Awaiting {label} data…</span>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════
   MAIN COMPONENT — ALL DATA FROM REAL STORES / BACKEND ONLY
   ═══════════════════════════════════════════════════════════════════ */

export function AnalyticsDashboard() {
  const [stats, setStats] = useState<StatsSnapshot | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const liveEvents = useDetectionStore((s) => s.liveEvents);
  const detections = liveEvents;
  const blocks = useGraphStore((s) => s.blocks);
  const executionStates = useGraphStore((s) => s.executionStates);

  // Live pipeline metrics from /ws/pipeline
  const pipelineFps = usePipelineMonitorStore((s) => s.fps);
  const pipelineTotalProcessed = usePipelineMonitorStore((s) => s.totalProcessed);
  const pipelineMetrics = usePipelineMonitorStore((s) => s.metrics);
  const pipelineConnected = usePipelineMonitorStore((s) => s.connected);
  const recentFrames = usePipelineMonitorStore((s) => s.recentFrames);
  const lastFlag = usePipelineMonitorStore((s) => s.lastFlag);
  const queueDepth = usePipelineMonitorStore((s) => s.queueDepth);
  const modelActivities = usePipelineMonitorStore((s) => s.modelActivities);

  // Autonomous pipeline state
  const autoAnalysis = useAutonomousStore((s) => s.analysis);
  const autoDetections = useAutonomousStore((s) => s.detections);
  const autoTotalFrames = useAutonomousStore((s) => s.totalFrames);
  const autoAnomalyFrames = useAutonomousStore((s) => s.anomalyFrames);
  const autoElapsedMs = useAutonomousStore((s) => s.totalElapsedMs);
  const autoPhases = useAutonomousStore((s) => s.phasesCompleted);
  const autoActive = useAutonomousStore((s) => s.active);
  const autoCurrentPhase = useAutonomousStore((s) => s.currentPhase);

  const refresh = async () => {
    setLoading(true);
    setError(null);
    try {
      const raw = await fetchStats();
      setStats({
        active_streams: raw.active_streams ?? 0,
        total_detections: raw.total_detections ?? 0,
        total_frames: raw.total_frames ?? 0,
        raw,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to fetch stats");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 10_000);
    return () => clearInterval(id);
  }, []);

  // Rolling sparkline histories — always from real data
  const detectionHistory = useRollingHistory(detections.length + pipelineMetrics.anomalyCount);
  const streamHistory = useRollingHistory(stats?.active_streams ?? 0);
  const frameHistory = useRollingHistory(stats?.total_frames ?? pipelineTotalProcessed);
  const fpsHistory = useRollingHistory(pipelineFps);
  const latencyHistory = useRollingHistory(pipelineMetrics.avgPipelineLatency);
  const queueHistory = useRollingHistory(queueDepth);

  // Time-series from real pipeline metrics
  const timeSeriesData = useMemo(() => {
    const fpsSamples = pipelineMetrics.fpsHistory;
    const latSamples = pipelineMetrics.totalLatencyHistory;
    const qSamples = pipelineMetrics.queueHistory;
    const len = Math.max(fpsSamples.length, latSamples.length, qSamples.length);
    if (len === 0) return [];
    return Array.from({ length: len }, (_, i) => ({
      time: `${i}`,
      fps: fpsSamples[i]?.fps ?? 0,
      latency: latSamples[i]?.latency_ms ?? 0,
      queue: qSamples[i]?.depth ?? 0,
    }));
  }, [pipelineMetrics.fpsHistory, pipelineMetrics.totalLatencyHistory, pipelineMetrics.queueHistory]);

  // Stage latency from real metrics
  const stageLatencyData = useMemo(() => {
    const live = Object.entries(pipelineMetrics.stageAvgLatency);
    if (live.length === 0) return [];
    return live.sort(([a], [b]) => a.localeCompare(b)).map(([stage, avg]) => ({
      stage: stage.replace(/^S\d_/, ""),
      avg: Math.round(avg),
      max: Math.round(pipelineMetrics.stageMaxLatency[stage] ?? avg),
    }));
  }, [pipelineMetrics.stageAvgLatency, pipelineMetrics.stageMaxLatency]);

  // Detection class data from real detections
  const classData = useMemo(() => {
    const all = [...autoDetections, ...detections.map((d) => ({ class_name: (d as Record<string, unknown>).class_name as string ?? "unknown", confidence: (d as Record<string, unknown>).ocr_confidence as number ?? 0 }))];
    if (all.length === 0) return [];
    const counts: Record<string, number> = {};
    all.forEach((d) => { counts[d.class_name] = (counts[d.class_name] || 0) + 1; });
    return Object.entries(counts).map(([name, value]) => ({ name, value }));
  }, [autoDetections, detections]);

  // Pipeline execution summary
  const execSummary = useMemo(() => {
    const running = Object.values(executionStates).filter((s) => s === "running").length;
    const success = Object.values(executionStates).filter((s) => s === "success").length;
    const errored = Object.values(executionStates).filter((s) => s === "error").length;
    return { running, success, errored, total: blocks.length };
  }, [blocks.length, executionStates]);

  // Camera breakdown from real detections
  const cameraBreakdown = detections.reduce<Record<string, number>>((acc, d) => {
    acc[d.camera_id] = (acc[d.camera_id] || 0) + 1;
    return acc;
  }, {});
  const cameraEntries = Object.entries(cameraBreakdown).sort(([, a], [, b]) => b - a).slice(0, 6);
  const maxCamCount = cameraEntries.length > 0 ? cameraEntries[0][1] : 0;

  // Confidence distribution from real detections
  const confBuckets = [
    { label: "90-100%", min: 0.9, max: 1.01, color: "#fbbf24" },
    { label: "70-90%", min: 0.7, max: 0.9, color: "#f59e42" },
    { label: "50-70%", min: 0.5, max: 0.7, color: "#facc15" },
    { label: "<50%", min: 0, max: 0.5, color: "#f43f5e" },
  ];
  const confCounts = confBuckets.map((b) => ({
    label: b.label,
    color: b.color,
    count: detections.filter((d) => (d.ocr_confidence ?? 0) >= b.min && (d.ocr_confidence ?? 0) < b.max).length,
  }));
  const maxConfCount = Math.max(...confCounts.map((c) => c.count), 1);

  // Validation status from real detections
  const validCount = detections.filter((d) => d.validation_status === "valid").length;
  const invalidCount = detections.filter((d) => d.validation_status === "invalid").length;
  const pendingCount = detections.length - validCount - invalidCount;
  const validationTotal = validCount + invalidCount + pendingCount || 1;

  // Radar: derive from real pipeline metrics
  const radarData = useMemo(() => {
    const fpsMax = 30;
    const latMax = 200;
    return [
      { metric: "FPS", value: Math.min((pipelineFps / fpsMax) * 100, 100), fullMark: 100 },
      { metric: "Throughput", value: Math.min((pipelineMetrics.throughput / fpsMax) * 100, 100), fullMark: 100 },
      { metric: "Latency", value: Math.min(100 - (pipelineMetrics.avgPipelineLatency / latMax) * 100, 100), fullMark: 100 },
      { metric: "Uptime", value: pipelineConnected ? 100 : 0, fullMark: 100 },
      { metric: "Queue", value: Math.max(0, 100 - queueDepth * 10), fullMark: 100 },
      { metric: "Anomalies", value: pipelineTotalProcessed > 0 ? Math.max(0, 100 - (pipelineMetrics.anomalyCount / pipelineTotalProcessed) * 1000) : 0, fullMark: 100 },
    ];
  }, [pipelineFps, pipelineMetrics.throughput, pipelineMetrics.avgPipelineLatency, pipelineConnected, queueDepth, pipelineTotalProcessed, pipelineMetrics.anomalyCount]);

  // Scatter: confidence × latency from real recent frames
  const scatterData = useMemo(() => {
    return recentFrames
      .filter((f) => f.total_latency_ms != null && f.detections.length > 0)
      .map((f) => {
        const det = f.detections[0] as Record<string, unknown>;
        return {
          confidence: Number(det.confidence ?? det.ocr_confidence ?? 0),
          latency: f.total_latency_ms ?? 0,
          count: f.detections.length,
        };
      });
  }, [recentFrames]);

  // Class trend: rolling window of detection classes from liveEvents
  const classTrendData = useMemo(() => {
    if (detections.length === 0) return [];
    const windowSize = 10;
    const bucketCount = Math.min(15, Math.ceil(detections.length / windowSize));
    const classNames = new Set<string>();
    detections.forEach((d) => classNames.add((d as Record<string, unknown>).class_name as string ?? "unknown"));
    const names = Array.from(classNames).slice(0, 4);
    return Array.from({ length: bucketCount }, (_, bi) => {
      const start = bi * windowSize;
      const slice = detections.slice(start, start + windowSize);
      const entry: Record<string, string | number> = { time: `${bi}` };
      names.forEach((n) => { entry[n] = slice.filter((d) => ((d as Record<string, unknown>).class_name as string ?? "unknown") === n).length; });
      return entry;
    });
  }, [detections]);
  const classTrendKeys = useMemo(() => {
    if (classTrendData.length === 0) return [];
    return Object.keys(classTrendData[0]).filter((k) => k !== "time");
  }, [classTrendData]);
  const classTrendColors = ["#f59e42", "#fbbf24", "#ef4444", "#a8a29e"];

  // Throughput composed: from real fpsHistory + anomaly count
  const throughputComposedData = useMemo(() => {
    if (pipelineMetrics.fpsHistory.length === 0) return [];
    return pipelineMetrics.fpsHistory.map((s, i) => ({
      time: `${i}`,
      throughput: s.fps,
      anomalies: i < pipelineMetrics.totalLatencyHistory.length ? (pipelineMetrics.totalLatencyHistory[i]?.latency_ms > 100 ? 1 : 0) : 0,
    }));
  }, [pipelineMetrics.fpsHistory, pipelineMetrics.totalLatencyHistory]);

  // Heatmap: stage latency history bucketed
  const heatmapData = useMemo(() => {
    const stageNames = Object.keys(pipelineMetrics.stageLatencyHistory);
    if (stageNames.length === 0) return [];
    return stageNames.map((stageName) => {
      const points = pipelineMetrics.stageLatencyHistory[stageName] || [];
      const bucketSize = Math.max(1, Math.ceil(points.length / 6));
      const buckets: Record<string, number> = {};
      const labels = ["B1", "B2", "B3", "B4", "B5", "B6"];
      labels.forEach((l, bi) => {
        const slice = points.slice(bi * bucketSize, (bi + 1) * bucketSize);
        buckets[l] = slice.length > 0 ? Math.round(slice.reduce((s, p) => s + p.latency_ms, 0) / slice.length) : 0;
      });
      return { stage: stageName.replace(/^S\d_/, ""), ...buckets };
    });
  }, [pipelineMetrics.stageLatencyHistory]);

  // Model inference load from real model activities
  const modelLoadData = useMemo(() => {
    if (modelActivities.length === 0) return [];
    const modelCounts: Record<string, number> = {};
    modelActivities.forEach((a) => { modelCounts[a.model_name] = (modelCounts[a.model_name] || 0) + 1; });
    const total = modelActivities.length || 1;
    const colors = ["#f59e42", "#fbbf24", "#f97316", "#d97706"];
    return Object.entries(modelCounts).slice(0, 4).map(([name, count], i) => ({
      name,
      value: Math.round((count / total) * 100),
      fill: colors[i % colors.length],
    }));
  }, [modelActivities]);

  // Resource utilization — from stats raw Prometheus metrics if available
  const gpuUtil = stats?.raw?.["gpu_memory_used_bytes"] != null && stats?.raw?.["gpu_memory_total_bytes"]
    ? Math.round((stats.raw["gpu_memory_used_bytes"] / stats.raw["gpu_memory_total_bytes"]) * 100)
    : 0;
  const cpuUtil = stats?.raw?.["process_cpu_seconds_total"] != null ? Math.min(Math.round(stats.raw["process_cpu_seconds_total"]), 100) : 0;
  const memUtil = stats?.raw?.["process_resident_memory_bytes"] != null ? Math.min(Math.round(stats.raw["process_resident_memory_bytes"] / (1024 * 1024 * 1024) * 12.5), 100) : 0;

  // Live event log — from real liveEvents + recentFrames
  const liveEventLog = useMemo(() => {
    const events: Array<{ time: string; event: string; detail: string; severity: "info" | "warn" | "error" }> = [];
    // From recent pipeline frames
    recentFrames.slice(0, 3).forEach((f, i) => {
      events.push({
        time: `${i}s`,
        event: f.status === "flagged" ? "Anomaly flagged" : "Frame processed",
        detail: `${f.frame_id.slice(0, 8)} — ${f.total_latency_ms?.toFixed(0) ?? "?"}ms`,
        severity: f.status === "flagged" ? "error" : "info",
      });
    });
    // From recent detection events
    detections.slice(0, 3).forEach((d, i) => {
      events.push({
        time: `${i + 3}s`,
        event: `Detection: ${(d as Record<string, unknown>).class_name ?? "obj"}`,
        detail: `Conf: ${((d.ocr_confidence ?? 0)).toFixed(2)}`,
        severity: (d.ocr_confidence ?? 0) < 0.5 ? "warn" : "info",
      });
    });
    return events.slice(0, 6);
  }, [recentFrames, detections]);

  // Display values — purely from real data
  const displayStreams = stats?.active_streams ?? 0;
  const displayDetections = Math.max(stats?.total_detections ?? 0, pipelineMetrics.anomalyCount);
  const displayFrames = stats?.total_frames ?? pipelineTotalProcessed;
  const displayFps = pipelineFps;

  return (
    <div className="flex h-full flex-col gap-3 overflow-auto p-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BarChart3 size={14} className="text-orange-500" />
          <span className="text-[10px] font-bold uppercase tracking-[0.2em] text-orange-600">
            Analytics
          </span>
          {pipelineConnected && <div className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" title="Pipeline connected" />}
        </div>
        <div className="flex items-center gap-1.5">
          <span className="text-[8px] text-stone-400 tabular-nums">
            {detections.length + pipelineTotalProcessed} events
          </span>
          <button onClick={refresh} className="rounded p-1 hover:bg-orange-50" title="Refresh stats">
            <RefreshCw size={12} className={clsx("text-stone-400", loading && "animate-spin")} />
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded border border-rose-200 bg-rose-50 px-2 py-1 text-[10px] text-rose-600">{error}</div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-2">
        <StatCard icon={Camera} label="Active Streams" value={displayStreams}
          sub={pipelineConnected ? "Pipeline connected" : "Disconnected"}
          sparkData={streamHistory} sparkColor="#f59e42" />
        <StatCard icon={Eye} label="Anomalies" value={displayDetections}
          sub={lastFlag ? `Last: ${lastFlag.validation_status}` : undefined}
          sparkData={detectionHistory} sparkColor="#fbbf24" />
        <StatCard icon={Gauge} label="Frames Processed" value={displayFrames}
          sub={displayFps > 0 ? `${displayFps.toFixed(1)} FPS` : undefined}
          sparkData={frameHistory} sparkColor="#f59e42" />
        <StatCard icon={TrendingUp} label="Pipeline FPS" value={displayFps.toFixed(1)}
          sub={pipelineMetrics.avgPipelineLatency > 0 ? `${pipelineMetrics.avgPipelineLatency.toFixed(0)}ms avg` : undefined}
          sparkData={fpsHistory} sparkColor="#facc15" />
      </div>

      {/* ── FPS & Throughput Area Chart ────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Activity size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            FPS & Throughput
          </span>
          {pipelineConnected && <div className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />}
        </div>
        {timeSeriesData.length > 0 ? (
          <ResponsiveContainer width="100%" height={120}>
            <AreaChart data={timeSeriesData} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
              <defs>
                <linearGradient id="fpsGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#f59e42" stopOpacity={0.35} />
                  <stop offset="100%" stopColor="#f59e42" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#f5f0e8" />
              <XAxis dataKey="time" tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Area type="monotone" dataKey="fps" stroke="#f59e42" fill="url(#fpsGrad)" strokeWidth={2} name="FPS" dot={false} />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <EmptyChart label="FPS" />
        )}
      </div>

      {/* ── Latency & Queue Line Chart ────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Timer size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Latency & Queue
          </span>
        </div>
        {timeSeriesData.length > 0 ? (
          <ResponsiveContainer width="100%" height={100}>
            <LineChart data={timeSeriesData} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f5f0e8" />
              <XAxis dataKey="time" tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Line type="monotone" dataKey="latency" stroke="#f97316" strokeWidth={2} name="Latency (ms)" dot={false} />
              <Line type="monotone" dataKey="queue" stroke="#d97706" strokeWidth={1.5} name="Queue" dot={false} strokeDasharray="4 2" />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <EmptyChart label="latency" />
        )}
      </div>

      {/* ── Stage Latency Bar Chart ───────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Zap size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Stage Latency (ms)
          </span>
        </div>
        {stageLatencyData.length > 0 ? (
          <ResponsiveContainer width="100%" height={110}>
            <RBarChart data={stageLatencyData} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f5f0e8" />
              <XAxis dataKey="stage" tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Bar dataKey="avg" fill="#f59e42" radius={[4, 4, 0, 0]} name="Avg" />
              <Bar dataKey="max" fill="#fbbf24" radius={[4, 4, 0, 0]} name="Max" opacity={0.5} />
            </RBarChart>
          </ResponsiveContainer>
        ) : (
          <EmptyChart label="stage latency" />
        )}
      </div>

      {/* ── Detection Classes Pie Chart ───────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Target size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Detection Classes
          </span>
        </div>
        {classData.length > 0 ? (
          <div className="flex items-center gap-3">
            <ResponsiveContainer width={110} height={110}>
              <PieChart>
                <Pie data={classData} dataKey="value" nameKey="name" cx="50%" cy="50%"
                  outerRadius={45} innerRadius={25} paddingAngle={3} strokeWidth={0}>
                  {classData.map((_, i) => (
                    <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip content={<ChartTooltip />} />
              </PieChart>
            </ResponsiveContainer>
            <div className="flex-1 space-y-1">
              {classData.slice(0, 5).map((d, i) => (
                <div key={d.name} className="flex items-center gap-2 text-[9px]">
                  <div className="h-2.5 w-2.5 rounded-full shrink-0" style={{ background: PIE_COLORS[i % PIE_COLORS.length] }} />
                  <span className="text-stone-500 flex-1 truncate">{d.name}</span>
                  <span className="font-bold text-stone-800 tabular-nums">{d.value}</span>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <EmptyChart label="detection" />
        )}
      </div>

      {/* ── Pipeline Telemetry ────────────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white px-3 py-2.5">
        <div className="flex items-center gap-2 mb-2">
          <Timer size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Pipeline Telemetry
          </span>
          {pipelineConnected && <div className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />}
        </div>
        <div className="grid grid-cols-3 gap-2 text-[9px]">
          <div className="flex flex-col items-center gap-0.5">
            <span className="text-stone-500">Throughput</span>
            <span className="font-bold text-stone-800 tabular-nums">{pipelineMetrics.throughput.toFixed(2)}/s</span>
          </div>
          <div className="flex flex-col items-center gap-0.5">
            <span className="text-stone-500">Avg Latency</span>
            <span className="font-bold text-stone-800 tabular-nums">{pipelineMetrics.avgPipelineLatency.toFixed(0)}ms</span>
          </div>
          <div className="flex flex-col items-center gap-0.5">
            <span className="text-stone-500">Queue Depth</span>
            <span className="font-bold text-stone-800 tabular-nums">{queueDepth}</span>
          </div>
        </div>
      </div>

      {/* ── Pipeline Health ───────────────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white px-3 py-2.5">
        <div className="flex items-center gap-2 mb-2">
          <Zap size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Pipeline Health
          </span>
        </div>
        <div className="flex items-center gap-3 mb-2">
          <div className="flex items-center gap-1.5">
            <div className="h-2 w-2 rounded-full bg-amber-400" />
            <span className="text-[9px] text-stone-400">{pipelineTotalProcessed} processed</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="h-2 w-2 rounded-full bg-amber-400" />
            <span className="text-[9px] text-stone-400">{pipelineMetrics.anomalyCount} anomalies</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="h-2 w-2 rounded-full bg-yellow-400" />
            <span className="text-[9px] text-stone-400">{recentFrames.length} recent</span>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5">
            <div className={clsx("h-2 w-2 rounded-full", execSummary.running > 0 ? "bg-orange-400 animate-pulse" : "bg-stone-300")} />
            <span className="text-[9px] text-stone-400">{execSummary.running} active</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="h-2 w-2 rounded-full bg-amber-400" />
            <span className="text-[9px] text-stone-400">{execSummary.success} done</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="h-2 w-2 rounded-full bg-red-400" />
            <span className="text-[9px] text-stone-400">{execSummary.errored} failed</span>
          </div>
          <div className="flex-1" />
          <span className="text-[8px] text-stone-400 tabular-nums">{execSummary.total} nodes</span>
        </div>
        {execSummary.total > 0 && (
          <div className="mt-2 h-1.5 w-full rounded-full bg-orange-50 overflow-hidden flex">
            <div className="h-full bg-amber-500 transition-all duration-500"
              style={{ width: `${(execSummary.success / execSummary.total) * 100}%` }} />
            <div className="h-full bg-orange-400 transition-all duration-500"
              style={{ width: `${(execSummary.running / execSummary.total) * 100}%` }} />
            <div className="h-full bg-red-500 transition-all duration-500"
              style={{ width: `${(execSummary.errored / execSummary.total) * 100}%` }} />
          </div>
        )}
      </div>

      {/* ── OCR Confidence ────────────────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Activity size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            OCR Confidence
          </span>
        </div>
        <div className="space-y-1.5">
          {confCounts.map((c) => (
            <MiniBar key={c.label} label={c.label} value={c.count} max={maxConfCount} color={c.color} />
          ))}
        </div>
      </div>

      {/* ── Validation Status ─────────────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <ShieldCheck size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Validation
          </span>
        </div>
        <div className="h-2 w-full rounded-full bg-orange-50 overflow-hidden flex mb-2">
          <div className="h-full bg-amber-500 transition-all duration-500" style={{ width: `${(validCount / validationTotal) * 100}%` }} />
          <div className="h-full bg-rose-500 transition-all duration-500" style={{ width: `${(invalidCount / validationTotal) * 100}%` }} />
          <div className="h-full bg-amber-400 transition-all duration-500" style={{ width: `${(pendingCount / validationTotal) * 100}%` }} />
        </div>
        <div className="flex gap-3 text-xs">
          <div className="flex items-center gap-1.5">
            <div className="h-2.5 w-2.5 rounded-full bg-amber-500" />
            <span className="text-stone-400">Valid</span>
            <span className="font-bold text-stone-800">{validCount}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="h-2.5 w-2.5 rounded-full bg-rose-500" />
            <span className="text-stone-400">Invalid</span>
            <span className="font-bold text-stone-800">{invalidCount}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="h-2.5 w-2.5 rounded-full bg-amber-400" />
            <span className="text-stone-400">Pending</span>
            <span className="font-bold text-stone-800">{pendingCount}</span>
          </div>
        </div>
      </div>

      {/* Camera Breakdown */}
      {cameraEntries.length > 0 && (
        <div className="rounded-xl border border-orange-200 bg-white p-3">
          <div className="flex items-center gap-2 mb-2">
            <Camera size={12} className="text-stone-400" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
              Camera Activity
            </span>
          </div>
          <div className="space-y-1.5">
            {cameraEntries.map(([cam, count]) => (
              <MiniBar key={cam} label={cam} value={count} max={maxCamCount} />
            ))}
          </div>
        </div>
      )}

      {/* ── Autonomous Pipeline Metrics / Risk Score Gauge ──── */}
      {(autoActive || autoAnalysis) && (() => {
        const autoFps = autoTotalFrames > 0 && autoElapsedMs > 0 ? (autoTotalFrames / (autoElapsedMs / 1000)) : 0;
        const autoAnomalyRate = autoTotalFrames > 0 ? (autoAnomalyFrames / autoTotalFrames) * 100 : 0;
        const autoConfidences = autoDetections.map(d => d.confidence);
        const autoAvgConf = autoConfidences.length > 0 ? (autoConfidences.reduce((a, b) => a + b, 0) / autoConfidences.length) * 100 : 0;
        const autoMaxConf = autoConfidences.length > 0 ? Math.max(...autoConfidences) * 100 : 0;
        const autoClasses = new Set(autoDetections.map(d => d.class_name));
        const riskScore = autoAnalysis?.risk_analysis?.risk_score ?? 0;

        return (
          <div className="rounded-xl border border-orange-200 bg-white p-3">
            <div className="flex items-center gap-2 mb-3">
              <Brain size={12} className="text-orange-600" />
              <span className="text-[10px] font-bold uppercase tracking-wider text-orange-600">
                Autonomous Analysis
              </span>
              {autoActive && <div className="h-1.5 w-1.5 rounded-full bg-orange-400 animate-pulse" />}
              {!autoActive && autoAnalysis && <span className="ml-auto text-[8px] text-amber-600">Complete</span>}
            </div>

            <div className="flex justify-center mb-3">
              <ArcGauge score={riskScore} size={160} />
            </div>

            <div className="grid grid-cols-2 gap-1.5 text-[9px]">
              <div className="flex items-center justify-between rounded bg-orange-100/40 px-2 py-1">
                <span className="flex items-center gap-1 text-stone-500"><Target size={10} /> Detections</span>
                <span className="font-bold text-stone-800">{autoDetections.length}</span>
              </div>
              <div className="flex items-center justify-between rounded bg-orange-100/40 px-2 py-1">
                <span className="flex items-center gap-1 text-stone-500"><AlertTriangle size={10} /> Anomaly Rate</span>
                <span className="font-bold text-orange-600">{autoAnomalyRate.toFixed(1)}%</span>
              </div>
              <div className="flex items-center justify-between rounded bg-orange-100/40 px-2 py-1">
                <span className="flex items-center gap-1 text-stone-500"><Gauge size={10} /> Avg Conf</span>
                <span className="font-bold text-orange-600">{autoAvgConf.toFixed(1)}%</span>
              </div>
              <div className="flex items-center justify-between rounded bg-orange-100/40 px-2 py-1">
                <span className="flex items-center gap-1 text-stone-500"><Gauge size={10} /> Max Conf</span>
                <span className="font-bold text-amber-600">{autoMaxConf.toFixed(1)}%</span>
              </div>
              <div className="flex items-center justify-between rounded bg-orange-100/40 px-2 py-1">
                <span className="flex items-center gap-1 text-stone-500"><Eye size={10} /> Frames</span>
                <span className="font-bold text-stone-800">{autoTotalFrames}</span>
              </div>
              <div className="flex items-center justify-between rounded bg-orange-100/40 px-2 py-1">
                <span className="flex items-center gap-1 text-stone-500"><Zap size={10} /> FPS</span>
                <span className="font-bold text-amber-600">{autoFps.toFixed(1)}</span>
              </div>
              <div className="flex items-center justify-between rounded bg-orange-100/40 px-2 py-1">
                <span className="flex items-center gap-1 text-stone-500"><Timer size={10} /> Duration</span>
                <span className="font-bold text-stone-800">{(autoElapsedMs / 1000).toFixed(1)}s</span>
              </div>
              <div className="flex items-center justify-between rounded bg-orange-100/40 px-2 py-1">
                <span className="flex items-center gap-1 text-stone-500"><Hash size={10} /> Classes</span>
                <span className="font-bold text-orange-600">{autoClasses.size}</span>
              </div>
            </div>

            {autoPhases.length > 0 && (
              <div className="mt-2">
                <p className="text-[8px] text-stone-500 mb-1">Phase Progress ({autoActive ? autoCurrentPhase : "complete"})</p>
                <div className="flex gap-1">
                  {(["plan","scout","acquire","detect","analyse","cleanup"] as AutonomousPhase[]).map((p) => (
                    <div key={p} className={clsx(
                      "flex-1 h-1.5 rounded-full transition-all duration-300",
                      autoPhases.includes(p) ? "bg-amber-500"
                        : autoCurrentPhase === p ? "bg-orange-400 animate-pulse"
                        : "bg-stone-200"
                    )} title={p} />
                  ))}
                </div>
                <div className="flex justify-between mt-0.5">
                  {(["plan","scout","acquire","detect","analyse","cleanup"] as AutonomousPhase[]).map((p) => (
                    <span key={p} className={clsx("text-[7px]", autoPhases.includes(p) ? "text-amber-600" : "text-stone-400")}>{p.charAt(0).toUpperCase()}</span>
                  ))}
                </div>
              </div>
            )}
          </div>
        );
      })()}

      {/* Anomaly Trend Mini Area Chart */}
      {pipelineMetrics.anomalyCount > 0 && timeSeriesData.length > 0 && (
        <div className="rounded-xl border border-orange-200 bg-white p-3">
          <div className="flex items-center gap-2 mb-2">
            <AlertTriangle size={12} className="text-stone-400" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
              Anomaly Trend
            </span>
          </div>
          <ResponsiveContainer width="100%" height={70}>
            <AreaChart data={timeSeriesData} margin={{ top: 2, right: 4, bottom: 0, left: -20 }}>
              <defs>
                <linearGradient id="anomGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#ef4444" stopOpacity={0.3} />
                  <stop offset="100%" stopColor="#ef4444" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="time" tick={false} axisLine={false} />
              <YAxis tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <Area type="monotone" dataKey="queue" stroke="#ef4444" fill="url(#anomGrad)" strokeWidth={1.5} name="Queue Pressure" dot={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* System Info */}
      <div className="rounded-xl border border-orange-200 bg-white p-3 space-y-2">
        <div className="flex items-center gap-2 mb-1">
          <Cpu size={12} className="text-stone-500" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-400">
            System
          </span>
        </div>
        <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[9px]">
          <div className="flex items-center justify-between">
            <span className="text-stone-500">Backend</span>
            <span className="text-stone-700 font-bold">FastAPI</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-stone-500">Detection</span>
            <span className="text-stone-700 font-bold">YOLOv8</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-stone-500">OCR Engine</span>
            <span className="text-stone-700 font-bold">PaddleOCR</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-stone-500">Pipeline</span>
            <span className="text-stone-700 font-bold">{blocks.length} nodes</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-stone-500">WS Status</span>
            <span className={clsx("font-bold", pipelineConnected ? "text-amber-600" : "text-stone-400")}>{pipelineConnected ? "Connected" : "Offline"}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-stone-500">Streams</span>
            <span className="text-stone-700 font-bold">{displayStreams}</span>
          </div>
        </div>
      </div>

      {/* ═══════════════════════════════════════════════════════════
          DEEP ANALYTICS — All from real data
          ═══════════════════════════════════════════════════════════ */}

      <div className="rounded-xl border-2 border-amber-300 bg-gradient-to-b from-amber-50 to-white px-3 pt-3 pb-1">
        <div className="flex items-center gap-2 mb-1">
          <TrendingUp size={14} className="text-amber-600" />
          <span className="text-[11px] font-black uppercase tracking-widest text-amber-700">
            Deep Analytics Suite
          </span>
          {pipelineConnected && <div className="h-2 w-2 rounded-full bg-amber-400 animate-pulse ml-auto" />}
        </div>
        <p className="text-[8px] text-stone-400 mb-2">Real-time multi-dimensional performance analysis</p>
      </div>

      {/* ── Radar Chart — Pipeline Health Profile ─────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Target size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Pipeline Health Profile
          </span>
        </div>
        {pipelineTotalProcessed > 0 ? (
          <ResponsiveContainer width="100%" height={200}>
            <RadarChart cx="50%" cy="50%" outerRadius="70%" data={radarData}>
              <PolarGrid stroke="#f5f0e8" />
              <PolarAngleAxis dataKey="metric" tick={{ fontSize: 8, fill: "#78716c" }} />
              <PolarRadiusAxis tick={{ fontSize: 7, fill: "#a8a29e" }} domain={[0, 100]} />
              <Radar name="Performance" dataKey="value" stroke="#f59e42" fill="#f59e42" fillOpacity={0.25} strokeWidth={2} />
            </RadarChart>
          </ResponsiveContainer>
        ) : (
          <EmptyChart label="pipeline health" />
        )}
      </div>

      {/* ── Detection Class Trend — Stacked Area ─────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Eye size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Detection Class Trend
          </span>
          {classTrendKeys.length > 0 && (
            <div className="ml-auto flex gap-2">
              {classTrendKeys.map((key, i) => (
                <span key={key} className="flex items-center gap-1 text-[7px] text-stone-400">
                  <span className="h-1.5 w-1.5 rounded-full" style={{ background: classTrendColors[i % classTrendColors.length] }} />
                  {key}
                </span>
              ))}
            </div>
          )}
        </div>
        {classTrendData.length > 0 ? (
          <ResponsiveContainer width="100%" height={130}>
            <AreaChart data={classTrendData} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f5f0e8" />
              <XAxis dataKey="time" tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              {classTrendKeys.map((key, i) => (
                <Area key={key} type="monotone" dataKey={key} stackId="1"
                  stroke={classTrendColors[i % classTrendColors.length]}
                  fill={classTrendColors[i % classTrendColors.length]}
                  fillOpacity={0.3} strokeWidth={1.5} />
              ))}
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <EmptyChart label="class trend" />
        )}
      </div>

      {/* ── Confidence vs Latency Scatter Plot ───────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Activity size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Confidence × Latency
          </span>
        </div>
        {scatterData.length > 0 ? (
          <ResponsiveContainer width="100%" height={150}>
            <ScatterChart margin={{ top: 4, right: 4, bottom: 4, left: -10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f5f0e8" />
              <XAxis dataKey="confidence" type="number" domain={[0, 1]} name="Confidence"
                tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false}
                tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} />
              <YAxis dataKey="latency" type="number" name="Latency (ms)"
                tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <ZAxis dataKey="count" range={[20, 120]} name="Count" />
              <Tooltip
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null;
                  const d = payload[0]?.payload as { confidence: number; latency: number; count: number } | undefined;
                  if (!d) return null;
                  return (
                    <div className="rounded-lg border border-orange-200 bg-white px-2 py-1 shadow-lg text-[9px]">
                      <p className="text-stone-500">Conf: <b className="text-stone-800">{(d.confidence * 100).toFixed(0)}%</b></p>
                      <p className="text-stone-500">Latency: <b className="text-stone-800">{d.latency}ms</b></p>
                      <p className="text-stone-500">Detections: <b className="text-stone-800">{d.count}</b></p>
                    </div>
                  );
                }}
              />
              <Scatter data={scatterData} fill="#f59e42" fillOpacity={0.6} stroke="#ea580c" strokeWidth={0.5} />
            </ScatterChart>
          </ResponsiveContainer>
        ) : (
          <EmptyChart label="scatter" />
        )}
      </div>

      {/* ── Throughput + Error Composed Chart ─────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Zap size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Throughput Analysis
          </span>
        </div>
        {throughputComposedData.length > 0 ? (
          <ResponsiveContainer width="100%" height={120}>
            <ComposedChart data={throughputComposedData} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
              <defs>
                <linearGradient id="tpBarGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#f59e42" stopOpacity={0.8} />
                  <stop offset="100%" stopColor="#fbbf24" stopOpacity={0.4} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#f5f0e8" />
              <XAxis dataKey="time" tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 8, fill: "#a8a29e" }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Bar dataKey="throughput" fill="url(#tpBarGrad)" radius={[3, 3, 0, 0]} name="Throughput/s" />
              <Line type="monotone" dataKey="anomalies" stroke="#ef4444" strokeWidth={2} dot={false} name="High Latency" />
            </ComposedChart>
          </ResponsiveContainer>
        ) : (
          <EmptyChart label="throughput" />
        )}
      </div>

      {/* ── Stage Performance Heatmap ────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Layers size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Stage Performance Heatmap
          </span>
        </div>
        {heatmapData.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-[8px]">
              <thead>
                <tr>
                  <th className="text-left py-1 px-1.5 text-stone-400 font-semibold">Stage</th>
                  {["B1", "B2", "B3", "B4", "B5", "B6"].map((h) => (
                    <th key={h} className="text-center py-1 px-1 text-stone-400 font-semibold">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {heatmapData.map((row) => (
                  <tr key={row.stage}>
                    <td className="py-0.5 px-1.5 font-medium text-stone-600">{row.stage}</td>
                    {["B1", "B2", "B3", "B4", "B5", "B6"].map((h) => {
                      const v = (row as Record<string, number | string>)[h] as number ?? 0;
                      const intensity = v > 0 ? Math.min(v / 80, 1) : 0;
                      const bg = v === 0 ? "#f5f0e8" : intensity > 0.7 ? "#f97316" : intensity > 0.5 ? "#fb923c" : intensity > 0.3 ? "#fdba74" : "#fed7aa";
                      const textCol = intensity > 0.6 ? "#fff" : "#78716c";
                      return (
                        <td key={h} className="text-center py-0.5 px-1">
                          <div className="rounded px-1 py-0.5 font-bold transition-colors duration-500"
                            style={{ backgroundColor: bg, color: textCol }}>
                            {v > 0 ? `${v}ms` : "—"}
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyChart label="heatmap" />
        )}
      </div>

      {/* ── Model Inference Distribution (Radial Bar) ────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Brain size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Model Inference Load
          </span>
        </div>
        {modelLoadData.length > 0 ? (
          <div className="flex items-center gap-3">
            <ResponsiveContainer width={130} height={130}>
              <RadialBarChart cx="50%" cy="50%" innerRadius="25%" outerRadius="90%" barSize={8}
                data={modelLoadData} startAngle={180} endAngle={0}>
                <RadialBar background dataKey="value" cornerRadius={4} />
                <Tooltip content={<ChartTooltip />} />
              </RadialBarChart>
            </ResponsiveContainer>
            <div className="flex-1 space-y-1.5">
              {modelLoadData.map((m) => (
                <div key={m.name} className="flex items-center gap-2 text-[9px]">
                  <div className="h-2 w-2 rounded-full shrink-0" style={{ background: m.fill }} />
                  <span className="text-stone-500 flex-1 truncate">{m.name}</span>
                  <span className="font-bold tabular-nums text-stone-700">{m.value}%</span>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <EmptyChart label="model activity" />
        )}
      </div>

      {/* ── Resource Utilization Gauges ───────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-3">
          <Cpu size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Resource Utilization
          </span>
        </div>
        <div className="grid grid-cols-3 gap-3">
          {[
            { label: "GPU", value: gpuUtil, color: "#f59e42" },
            { label: "CPU", value: cpuUtil, color: "#fbbf24" },
            { label: "MEM", value: memUtil, color: "#f97316" },
          ].map((r) => (
            <div key={r.label} className="flex flex-col items-center gap-1">
              <div className="relative h-12 w-12">
                <svg viewBox="0 0 48 48" className="h-full w-full -rotate-90">
                  <circle cx="24" cy="24" r="18" fill="none" stroke="#f5f0e8" strokeWidth="5" />
                  <circle cx="24" cy="24" r="18" fill="none" stroke={r.color} strokeWidth="5"
                    strokeDasharray={`${(r.value / 100) * 113} 113`}
                    strokeLinecap="round" className="transition-all duration-700" />
                </svg>
                <span className="absolute inset-0 flex items-center justify-center text-[9px] font-bold text-stone-700">
                  {r.value}%
                </span>
              </div>
              <span className="text-[8px] font-semibold text-stone-400">{r.label}</span>
            </div>
          ))}
        </div>
      </div>

      {/* ── Live Event Log ────────────────────────────────────── */}
      <div className="rounded-xl border border-orange-200 bg-white p-3">
        <div className="flex items-center gap-2 mb-2">
          <Clock size={12} className="text-stone-400" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-500">
            Live Event Log
          </span>
          {pipelineConnected && <div className="ml-auto h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />}
        </div>
        {liveEventLog.length > 0 ? (
          <div className="space-y-1 max-h-28 overflow-auto">
            {liveEventLog.map((ev, i) => (
              <div key={i} className="flex items-center gap-2 text-[8px] py-0.5 border-b border-stone-50 last:border-0">
                <span className="w-6 text-stone-400 tabular-nums">{ev.time}</span>
                <div className={clsx("h-1.5 w-1.5 rounded-full shrink-0",
                  ev.severity === "error" ? "bg-red-400" : ev.severity === "warn" ? "bg-amber-400" : "bg-emerald-400"
                )} />
                <span className="font-medium text-stone-600">{ev.event}</span>
                <span className="ml-auto text-stone-400">{ev.detail}</span>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-[9px] text-stone-400 text-center py-3">No events yet — start processing to see live activity</div>
        )}
      </div>
    </div>
  );
}
