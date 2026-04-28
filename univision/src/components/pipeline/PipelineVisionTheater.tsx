import { useState, useRef, useEffect, useCallback, useMemo } from "react";
import {
  Activity,
  Eye,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  X,
  Gauge,
  Layers,
  Zap,
  Cpu,
  Clock,
  Wifi,
  WifiOff,
  Package,
  Wand2,
  Brain,
  ShieldCheck,
  Minimize2,
  Maximize2,
  ChevronLeft,
  ChevronRight,
  Info,
  Shield,
  Target,
  TrendingUp,
  Lightbulb,
  Scan,
  ImageIcon,
  BarChart3,
  Timer,
  Flame,
  Bot,
  Sparkles,
} from "lucide-react";
import clsx from "clsx";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, RadarChart, Radar, PolarGrid, PolarAngleAxis,
  AreaChart, Area,
} from "recharts";
import {
  usePipelineMonitorStore,
  type StageState,
  type FrameProcessingState,
  type PipelineMetrics,
  type StageLatencyPoint,
  type ModelActivity,
} from "../../store/pipelineMonitorStore";
import { useUiStore } from "../../store/uiStore";

// ── Constants ────────────────────────────────────────────────────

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

const STAGE_GRADIENTS: Record<string, string> = {
  S0_ingest: "from-sky-500/20 to-sky-900/5",
  S1_preprocess: "from-orange-500/20 to-purple-100/5",
  S2_scene_analysis: "from-yellow-500/20 to-yellow-900/5",
  S3_anomaly_detection: "from-orange-500/20 to-orange-200/5",
  S4_deep_analysis: "from-orange-500/20 to-orange-200/5",
  S5_results: "from-amber-500/20 to-amber-200/5",
};

// ── Stage Spotlight — large clickable stage card with image ──────

function StageSpotlight({
  stage,
  isSelected,
  onClick,
}: {
  stage: StageState;
  isSelected: boolean;
  onClick: () => void;
}) {
  const Icon = STAGE_ICONS[stage.id] ?? Activity;
  const color = STAGE_COLORS[stage.id] ?? "#8b7355";
  const gradient = STAGE_GRADIENTS[stage.id] ?? "from-stone-200/20 to-stone-100/5";
  const isRunning = stage.status === "running";
  const isDone = stage.status === "completed";
  const isFailed = stage.status === "failed";

  return (
    <button
      onClick={onClick}
      className={clsx(
        "group relative flex-shrink-0 w-[160px] rounded-xl border overflow-hidden transition-all duration-500 ease-out text-left",
        isSelected && "ring-2 scale-[1.02] shadow-lg",
        isRunning && "border-amber-500/50 shadow-amber-200/20",
        isDone && !isSelected && "border-orange-200 hover:border-orange-200",
        isFailed && "border-rose-600/40",
        !isRunning && !isDone && !isFailed && "border-orange-200 opacity-50",
      )}
      style={isSelected ? { borderColor: color, boxShadow: `0 0 20px ${color}30` } : undefined}
    >
      {/* Thumbnail area */}
      <div className={clsx("relative h-[110px] bg-gradient-to-b", gradient)}>
        {stage.thumbnail_b64 ? (
          <img
            src={`data:image/jpeg;base64,${stage.thumbnail_b64}`}
            alt={stage.name}
            className="w-full h-full object-cover"
          />
        ) : (
          <div className="flex h-full items-center justify-center">
            {isRunning ? (
              <Loader2 size={28} className="text-amber-600 animate-spin" />
            ) : (
              <Icon size={28} style={{ color, opacity: 0.4 }} />
            )}
          </div>
        )}

        {/* Status indicator overlay */}
        <div className="absolute top-1.5 right-1.5">
          {isRunning ? (
            <div className="flex items-center gap-1 rounded-md bg-amber-100/80 backdrop-blur-sm px-1.5 py-0.5 border border-amber-600/40">
              <Loader2 size={9} className="text-amber-700 animate-spin" />
              <span className="text-[8px] font-bold text-amber-200 uppercase">Live</span>
            </div>
          ) : isDone ? (
            <CheckCircle2 size={14} style={{ color }} />
          ) : isFailed ? (
            <AlertTriangle size={14} className="text-rose-400" />
          ) : null}
        </div>

        {/* Color bar at bottom */}
        <div
          className="absolute bottom-0 left-0 right-0 h-[3px] transition-opacity"
          style={{ backgroundColor: color, opacity: isDone || isRunning ? 1 : 0.2 }}
        />

        {/* Detail count badge (vehicles / plates / OCR) */}
        {isDone && (() => {
          const count =
            (stage.details?.vehicles_count as number) ??
            (stage.details?.plates_count as number) ??
            (stage.details?.ocr_results_count as number) ??
            (stage.details?.validated_count as number) ??
            (stage.details?.dispatched_count as number) ??
            null;
          if (count == null || count === 0) return null;
          return (
            <div className="absolute bottom-1.5 left-1.5 flex items-center gap-0.5 rounded-md bg-black/70 backdrop-blur-sm px-1.5 py-0.5 border border-orange-200">
              <span className="text-[8px] font-bold tabular-nums" style={{ color }}>{count}</span>
              <span className="text-[7px] text-stone-400">detected</span>
            </div>
          );
        })()}
      </div>

      {/* Info area */}
      <div className="px-2.5 py-2 bg-orange-50">
        <div className="flex items-center gap-1.5 mb-0.5">
          <Icon size={11} style={{ color }} />
          <span className="text-[10px] font-bold uppercase tracking-wider truncate" style={{ color }}>
            {stage.name}
          </span>
        </div>
        <p className="text-[8px] text-stone-500 leading-tight line-clamp-2">{stage.description}</p>
        {stage.latency_ms != null && (
          <div className="mt-1 flex items-center gap-1">
            <Clock size={8} className="text-stone-500" />
            <span
              className={clsx(
                "text-[9px] font-mono font-bold tabular-nums",
                stage.latency_ms < 50
                  ? "text-amber-600"
                  : stage.latency_ms < 200
                  ? "text-amber-600"
                  : "text-rose-400",
              )}
            >
              {stage.latency_ms.toFixed(1)}ms
            </span>
          </div>
        )}
      </div>
    </button>
  );
}

// ── Analysis Results Panel ───────────────────────────────────────

function AnalysisResultsPanel({ frame }: { frame: FrameProcessingState }) {
  const data = frame.detection;
  if (!data) return null;

  const scene = (data.scene_description as string) ?? "";
  const objects = (data.objects_detected as Array<{ label: string; location: string; condition: string }>) ?? [];
  const anomalies = (data.anomalies as Array<{ type: string; description: string; severity: string; location: string }>) ?? [];
  const cot = (data.chain_of_thought as string) ?? "";
  const risk = (data.risk_level as string) ?? "";
  const riskAnalysis = (data.risk_analysis as string) ?? "";
  const impactAnalysis = (data.impact_analysis as string) ?? "";
  const recommendations = (data.recommendations as string[]) ?? [];
  const confidence = (data.confidence as number) ?? 0;
  const anomalyDetected = (data.anomaly_detected as boolean) ?? false;

  return (
    <div className="space-y-3 overflow-auto max-h-full pr-1">
      {/* Scene description */}
      {scene && (
        <div className="rounded-xl border border-yellow-900/30 bg-gradient-to-br from-yellow-950/30 to-transparent p-3">
          <div className="flex items-center gap-1.5 mb-1.5">
            <Eye size={12} className="text-yellow-600" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-yellow-600">Scene Analysis</span>
          </div>
          <p className="text-xs text-stone-700 leading-relaxed">{scene}</p>
        </div>
      )}

      {/* Objects grid */}
      {objects.length > 0 && (
        <div className="rounded-xl border border-orange-200 bg-white p-3">
          <div className="flex items-center gap-1.5 mb-2">
            <Scan size={12} className="text-stone-400" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-stone-400">
              Objects Detected ({objects.length})
            </span>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {objects.map((obj, i) => (
              <div
                key={i}
                className="flex items-start gap-1.5 rounded-lg bg-orange-100/50 px-2 py-1.5 border border-orange-200"
              >
                <Target size={10} className="text-yellow-600 mt-0.5 flex-shrink-0" />
                <div className="min-w-0">
                  <span className="text-[10px] font-semibold text-stone-800 block truncate">{obj.label}</span>
                  <span className="text-[8px] text-stone-500 block truncate">{obj.location}</span>
                  {obj.condition && (
                    <span
                      className={clsx(
                        "text-[8px] font-bold uppercase",
                        obj.condition === "normal" ? "text-amber-500" : "text-amber-600",
                      )}
                    >
                      {obj.condition}
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Anomalies alert */}
      {anomalyDetected && anomalies.length > 0 && (
        <div className="rounded-xl border border-rose-800/40 bg-gradient-to-br from-rose-950/40 to-transparent p-3">
          <div className="flex items-center gap-1.5 mb-2">
            <AlertTriangle size={12} className="text-rose-400" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-rose-400">
              Anomalies ({anomalies.length})
            </span>
          </div>
          <div className="space-y-1.5">
            {anomalies.map((a, i) => (
              <div key={i} className="rounded-lg bg-rose-950/30 border border-rose-800/20 px-2.5 py-2">
                <div className="flex items-center justify-between mb-0.5">
                  <span className="text-[10px] font-bold text-rose-200">{a.type}</span>
                  <span
                    className={clsx(
                      "text-[8px] font-black uppercase px-1.5 py-0.5 rounded",
                      a.severity === "critical"
                        ? "bg-rose-800/60 text-rose-200"
                        : a.severity === "high"
                        ? "bg-orange-800/60 text-orange-200"
                        : "bg-amber-800/60 text-amber-200",
                    )}
                  >
                    {a.severity}
                  </span>
                </div>
                <p className="text-[9px] text-rose-300/80 leading-relaxed">{a.description}</p>
                {a.location && (
                  <span className="text-[8px] text-rose-400/60 mt-0.5 block">Location: {a.location}</span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Risk & Confidence hud */}
      {(risk || confidence > 0) && (
        <div className="grid grid-cols-2 gap-2">
          {risk && (
            <div
              className={clsx(
                "rounded-xl border p-3 text-center",
                risk === "critical"
                  ? "border-rose-700/40 bg-rose-950/20"
                  : risk === "high"
                  ? "border-orange-700/40 bg-orange-50"
                  : risk === "medium"
                  ? "border-amber-700/40 bg-amber-100/20"
                  : "border-amber-700/40 bg-amber-100/20",
              )}
            >
              <Shield
                size={18}
                className={clsx(
                  "mx-auto mb-1",
                  risk === "critical"
                    ? "text-rose-400"
                    : risk === "high"
                    ? "text-orange-600"
                    : risk === "medium"
                    ? "text-amber-600"
                    : "text-amber-600",
                )}
              />
              <span className="text-[10px] font-black uppercase tracking-wider text-stone-700 block">
                Risk Level
              </span>
              <span
                className={clsx(
                  "text-sm font-black uppercase",
                  risk === "critical"
                    ? "text-rose-300"
                    : risk === "high"
                    ? "text-orange-700"
                    : risk === "medium"
                    ? "text-amber-700"
                    : "text-amber-700",
                )}
              >
                {risk}
              </span>
            </div>
          )}
          <div className="rounded-xl border border-orange-200 bg-white p-3 text-center">
            <Gauge size={18} className="mx-auto mb-1 text-stone-400" />
            <span className="text-[10px] font-black uppercase tracking-wider text-stone-400 block">
              Confidence
            </span>
            <span className="text-sm font-black tabular-nums text-stone-800">
              {(confidence * 100).toFixed(1)}%
            </span>
          </div>
        </div>
      )}

      {/* Chain of Thought */}
      {cot && (
        <div className="rounded-xl border border-orange-200/30 bg-gradient-to-br from-orange-100/20 to-transparent p-3">
          <div className="flex items-center gap-1.5 mb-1.5">
            <Brain size={12} className="text-orange-600" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-orange-600">
              Chain of Thought
            </span>
          </div>
          <p className="text-[10px] text-stone-700/90 leading-relaxed whitespace-pre-wrap">{cot}</p>
        </div>
      )}

      {/* Risk & Impact analysis */}
      {riskAnalysis && (
        <div className="rounded-xl border border-orange-200/30 bg-gradient-to-br from-orange-100/20 to-transparent p-3">
          <div className="flex items-center gap-1.5 mb-1.5">
            <TrendingUp size={12} className="text-orange-600" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-orange-600">
              Risk Analysis
            </span>
          </div>
          <p className="text-[10px] text-stone-700/90 leading-relaxed">{riskAnalysis}</p>
        </div>
      )}

      {impactAnalysis && (
        <div className="rounded-xl border border-amber-900/30 bg-gradient-to-br from-amber-950/20 to-transparent p-3">
          <div className="flex items-center gap-1.5 mb-1.5">
            <Info size={12} className="text-amber-600" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-amber-600">
              Impact Analysis
            </span>
          </div>
          <p className="text-[10px] text-stone-700/90 leading-relaxed">{impactAnalysis}</p>
        </div>
      )}

      {/* Recommendations */}
      {recommendations.length > 0 && (
        <div className="rounded-xl border border-amber-900/30 bg-gradient-to-br from-amber-950/20 to-transparent p-3">
          <div className="flex items-center gap-1.5 mb-1.5">
            <Lightbulb size={12} className="text-amber-600" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-amber-600">
              Recommendations
            </span>
          </div>
          <ul className="space-y-1">
            {recommendations.map((r, i) => (
              <li key={i} className="flex items-start gap-1.5">
                <span className="text-amber-500 mt-0.5 text-[9px]">&#x25B8;</span>
                <span className="text-[10px] text-stone-700/90 leading-relaxed">{r}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

// ── Recharts Color Palette ───────────────────────────────────────

const CHART_COLORS = [
  "#ea7e30", "#ea7e30", "#f59e0b", "#ef4444", "#22c55e",
  "#3b82f6", "#ec4899", "#14b8a6", "#f97316",
];

const CHART_TOOLTIP_STYLE = {
  contentStyle: {
    backgroundColor: "#FFEBD8",
    border: "1px solid #FFF8F0",
    borderRadius: "8px",
    fontSize: "10px",
    color: "#cbd5e1",
  },
  itemStyle: { color: "#e2e8f0" },
};

// ── Detection Analytics Panel (Recharts) ─────────────────────────

function DetectionAnalyticsPanel({ frame }: { frame: FrameProcessingState }) {
  // Gather detection data from stage details
  const s2 = frame.stages.find((s) => s.id === "S2_scene_analysis");
  const s3 = frame.stages.find((s) => s.id === "S3_anomaly_detection");
  const s4 = frame.stages.find((s) => s.id === "S4_deep_analysis");

  const vehicles = (s2?.details?.vehicles as Array<{ class_name: string; confidence: number }>) ?? [];
  const plates = (s2?.details?.plates as Array<{ confidence: number }>) ?? [];
  const ocrResults = (s3?.details?.ocr_results as Array<{ plate_text: string; confidence: number; engine: string; status: string }>) ?? [];
  const validations = (s4?.details?.validations as Array<{ plate_text: string; confidence: number; status: string }>) ?? [];

  // Also read from detection object if populated by the primary model
  const anomalies = (frame.detection?.anomalies as Array<{ type: string; severity: string }>) ?? [];
  const objects = (frame.detection?.objects_detected as Array<{ label: string; condition: string }>) ?? [];

  // Build chart data
  const hasDetections = vehicles.length > 0 || plates.length > 0 || ocrResults.length > 0;
  const hasAnomalyData = anomalies.length > 0 || objects.length > 0;

  if (!hasDetections && !hasAnomalyData) return null;

  // 1) Confidence distribution bar chart (vehicles + plates + OCR)
  const confidenceData: Array<{ name: string; confidence: number; fill: string }> = [];
  vehicles.forEach((v, i) => {
    confidenceData.push({
      name: v.class_name || `Vehicle ${i + 1}`,
      confidence: Math.round(v.confidence * 100),
      fill: "#ea7e30",
    });
  });
  plates.forEach((_, i) => {
    confidenceData.push({
      name: `Plate ${i + 1}`,
      confidence: Math.round(_.confidence * 100),
      fill: "#ea7e30",
    });
  });
  ocrResults.forEach((r) => {
    confidenceData.push({
      name: r.plate_text || "OCR",
      confidence: Math.round(r.confidence * 100),
      fill: "#22c55e",
    });
  });

  // 2) Stage latency bar chart (recharts version of waterfall)
  const stageLatencyData = frame.stages
    .filter((s) => s.latency_ms != null)
    .map((s) => ({
      name: s.name,
      latency: Math.round(s.latency_ms! * 10) / 10,
      fill: STAGE_COLORS[s.id] ?? "#8b7355",
    }));

  // 3) Anomaly severity breakdown (pie chart)
  const severityCounts: Record<string, number> = {};
  anomalies.forEach((a) => {
    const sev = a.severity || "unknown";
    severityCounts[sev] = (severityCounts[sev] || 0) + 1;
  });
  const severityData = Object.entries(severityCounts).map(([name, value]) => ({ name, value }));
  const SEVERITY_COLORS: Record<string, string> = {
    critical: "#ef4444",
    high: "#f97316",
    medium: "#f59e0b",
    low: "#22c55e",
    unknown: "#8b7355",
  };

  // 4) Object condition breakdown
  const conditionCounts: Record<string, number> = {};
  objects.forEach((o) => {
    const cond = o.condition || "unknown";
    conditionCounts[cond] = (conditionCounts[cond] || 0) + 1;
  });
  const conditionData = Object.entries(conditionCounts).map(([name, value]) => ({ name, value }));

  // 5) Radar chart for validation confidence vs OCR confidence
  const radarData = ocrResults.map((r, i) => {
    const v = validations[i];
    return {
      subject: r.plate_text || `Plate ${i + 1}`,
      ocr: Math.round(r.confidence * 100),
      validated: v ? Math.round(v.confidence * 100) : 0,
    };
  });

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-1.5 px-1">
        <BarChart3 size={12} className="text-yellow-600" />
        <span className="text-[10px] font-bold uppercase tracking-wider text-yellow-600">
          Detection Analytics
        </span>
      </div>

      {/* Confidence distribution */}
      {confidenceData.length > 0 && (
        <div className="rounded-xl border border-orange-200 bg-orange-50 p-3">
          <span className="text-[9px] font-bold uppercase tracking-wider text-stone-400 block mb-2">
            Detection Confidence (%)
          </span>
          <ResponsiveContainer width="100%" height={confidenceData.length * 28 + 20}>
            <BarChart data={confidenceData} layout="vertical" margin={{ left: 0, right: 8, top: 0, bottom: 0 }}>
              <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 9, fill: "#8b7355" }} axisLine={false} tickLine={false} />
              <YAxis type="category" dataKey="name" tick={{ fontSize: 9, fill: "#8B7355" }} width={70} axisLine={false} tickLine={false} />
              <Tooltip {...CHART_TOOLTIP_STYLE} formatter={(v: any) => [`${v}%`, "Confidence"]} />
              <Bar dataKey="confidence" radius={[0, 4, 4, 0]} barSize={14}>
                {confidenceData.map((entry, i) => (
                  <Cell key={i} fill={entry.fill} fillOpacity={0.8} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Stage latency breakdown */}
      {stageLatencyData.length > 0 && (
        <div className="rounded-xl border border-orange-200 bg-orange-50 p-3">
          <span className="text-[9px] font-bold uppercase tracking-wider text-stone-400 block mb-2">
            Pipeline Stage Latency (ms)
          </span>
          <ResponsiveContainer width="100%" height={140}>
            <BarChart data={stageLatencyData} margin={{ left: 0, right: 8, top: 4, bottom: 0 }}>
              <XAxis dataKey="name" tick={{ fontSize: 8, fill: "#8b7355" }} axisLine={false} tickLine={false} interval={0} angle={-20} textAnchor="end" height={40} />
              <YAxis tick={{ fontSize: 9, fill: "#8b7355" }} axisLine={false} tickLine={false} width={35} />
              <Tooltip {...CHART_TOOLTIP_STYLE} formatter={(v: any) => [`${v}ms`, "Latency"]} />
              <Bar dataKey="latency" radius={[4, 4, 0, 0]} barSize={24}>
                {stageLatencyData.map((entry, i) => (
                  <Cell key={i} fill={entry.fill} fillOpacity={0.75} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Anomaly severity pie chart */}
      {severityData.length > 0 && (
        <div className="rounded-xl border border-rose-900/30 bg-gradient-to-br from-rose-950/20 to-transparent p-3">
          <span className="text-[9px] font-bold uppercase tracking-wider text-rose-400 block mb-2">
            Anomaly Severity Distribution
          </span>
          <ResponsiveContainer width="100%" height={130}>
            <PieChart>
              <Pie
                data={severityData}
                cx="50%"
                cy="50%"
                innerRadius={28}
                outerRadius={50}
                paddingAngle={3}
                dataKey="value"
                label={({ name, value }) => `${name}: ${value}`}
              >
                {severityData.map((entry, i) => (
                  <Cell key={i} fill={SEVERITY_COLORS[entry.name] ?? CHART_COLORS[i % CHART_COLORS.length]} />
                ))}
              </Pie>
              <Tooltip {...CHART_TOOLTIP_STYLE} />
            </PieChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Object conditions pie */}
      {conditionData.length > 0 && (
        <div className="rounded-xl border border-orange-200 bg-orange-50 p-3">
          <span className="text-[9px] font-bold uppercase tracking-wider text-stone-400 block mb-2">
            Object Condition Breakdown
          </span>
          <ResponsiveContainer width="100%" height={120}>
            <PieChart>
              <Pie
                data={conditionData}
                cx="50%"
                cy="50%"
                innerRadius={24}
                outerRadius={44}
                paddingAngle={3}
                dataKey="value"
                label={({ name, value }) => `${name}: ${value}`}
              >
                {conditionData.map((_, i) => (
                  <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                ))}
              </Pie>
              <Tooltip {...CHART_TOOLTIP_STYLE} />
            </PieChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* OCR vs Validation radar */}
      {radarData.length > 0 && (
        <div className="rounded-xl border border-orange-200/30 bg-gradient-to-br from-orange-100/20 to-transparent p-3">
          <span className="text-[9px] font-bold uppercase tracking-wider text-orange-600 block mb-2">
            OCR vs Validation Confidence
          </span>
          <ResponsiveContainer width="100%" height={160}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#FFF8F0" />
              <PolarAngleAxis dataKey="subject" tick={{ fontSize: 8, fill: "#8B7355" }} />
              <Radar name="OCR" dataKey="ocr" stroke="#ea7e30" fill="#ea7e30" fillOpacity={0.2} />
              <Radar name="Validated" dataKey="validated" stroke="#ea7e30" fill="#ea7e30" fillOpacity={0.2} />
              <Tooltip {...CHART_TOOLTIP_STYLE} />
            </RadarChart>
          </ResponsiveContainer>
          <div className="flex items-center justify-center gap-3 mt-1">
            <div className="flex items-center gap-1">
              <div className="w-2 h-2 rounded-full bg-yellow-500" />
              <span className="text-[8px] text-stone-400">OCR</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-2 h-2 rounded-full bg-orange-500" />
              <span className="text-[8px] text-stone-400">Validated</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Model Activity Feed (shows AI processing transparency) ───────

function ModelActivityFeed({ activities, frameId }: { activities: ModelActivity[]; frameId: string | null }) {
  const scopedActivities = useMemo(
    () => activities.filter((a) => !frameId || a.frame_id === frameId),
    [activities, frameId],
  );
  const usingFallback = Boolean(frameId) && scopedActivities.length === 0 && activities.length > 0;
  const frameActivities = useMemo(
    () => (usingFallback ? activities : scopedActivities).slice(-20).reverse(),
    [activities, scopedActivities, usingFallback],
  );

  if (frameActivities.length === 0) {
    return (
      <div className="rounded-xl border border-orange-200 bg-orange-50 p-3 text-center">
        <Bot size={16} className="mx-auto mb-1 text-stone-400" />
        <span className="text-[9px] text-stone-500 block">No backend activity emitted yet</span>
      </div>
    );
  }

  const modelColors: Record<string, string> = {
    "ManagerAgent": "#f5a050",
    "HeuristicDetector": "#f97316",
    "RiskSynthesizer": "#22c55e",
    "ResultsDispatcher": "#ec4899",
    "ImageEnhancer": "#ea7e30",
    "YOLOv8-Vehicle": "#f59e0b",
    "YOLOv8-Plate": "#ea7e30",
    "OCR-Engine": "#22c55e",
    "Validator": "#3b82f6",
    "Dispatcher": "#ec4899",
    "Qwen 3.5": "#f97316",
    "qwen-3-5": "#f97316",
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-1.5 px-1">
        <Bot size={12} className="text-amber-600" />
        <span className="text-[10px] font-bold uppercase tracking-wider text-amber-600">
          Backend Activity
        </span>
        <span className="text-[8px] text-stone-500 ml-auto">
          {frameActivities.length} events
        </span>
      </div>
      {usingFallback && (
        <span className="block px-1 text-[8px] text-stone-500">
          Showing the latest pipeline events while this frame is still quiet.
        </span>
      )}
      <div className="space-y-1 max-h-[280px] overflow-auto pr-1">
        {frameActivities.map((a) => {
          const color = modelColors[a.model_name] ?? "#8b7355";
          const dataEntries = Object.entries(a.data).filter(
            ([, v]) => v != null && (typeof v !== "object" || Array.isArray(v)),
          );
          return (
            <div
              key={a.id}
              className="rounded-lg border border-stone-200/50 bg-orange-100 px-2.5 py-2 transition-colors hover:bg-orange-100"
            >
              <div className="flex items-center gap-1.5 mb-1">
                <Sparkles size={9} style={{ color }} />
                <span className="text-[9px] font-bold" style={{ color }}>
                  {a.model_name}
                </span>
                <span className="text-[8px] text-stone-500 font-mono">
                  {a.action}
                </span>
                {a.stage_id && (
                  <span
                    className="text-[7px] font-bold uppercase px-1 py-0.5 rounded ml-auto"
                    style={{ backgroundColor: `${STAGE_COLORS[a.stage_id] ?? "#8b7355"}20`, color: STAGE_COLORS[a.stage_id] ?? "#8b7355" }}
                  >
                    {a.stage_id.split("_").slice(1).join("_")}
                  </span>
                )}
              </div>
              {dataEntries.length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {dataEntries.slice(0, 6).map(([k, v]) => (
                    <span
                      key={k}
                      className="rounded bg-orange-100 px-1.5 py-0.5 text-[8px] text-stone-400 font-mono border border-orange-200"
                    >
                      {k}: <span className="text-stone-700">{typeof v === "number" ? (Number.isInteger(v) ? v : (v as number).toFixed(2)) : String(v)}</span>
                    </span>
                  ))}
                </div>
              )}
              <span className="text-[7px] text-stone-400 block mt-1">
                {new Date(a.timestamp * 1000).toLocaleTimeString()}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ── Detection Summary Stats ──────────────────────────────────────

function DetectionSummaryStats({ frame }: { frame: FrameProcessingState }) {
  const s2 = frame.stages.find((s) => s.id === "S2_scene_analysis");
  const s3 = frame.stages.find((s) => s.id === "S3_anomaly_detection");
  const s4 = frame.stages.find((s) => s.id === "S4_deep_analysis");

  const vehicleCount = (s2?.details?.vehicles_count as number) ?? 0;
  const plateCount = (s2?.details?.plates_count as number) ?? 0;
  const ocrCount = (s3?.details?.ocr_results_count as number) ?? 0;
  const validatedCount = (s4?.details?.validated_count as number) ?? 0;
  const anomalyCount = ((frame.detection?.anomalies as Array<unknown> | undefined) ?? []).length;
  const objectCount = ((frame.detection?.objects_detected as Array<unknown> | undefined) ?? []).length;
  const riskLevel = ((frame.detection?.risk_level as string | undefined) ?? "").toUpperCase();
  const confidencePct = Math.round((((frame.detection?.confidence as number | undefined) ?? 0) * 100));

  if (vehicleCount === 0 && plateCount === 0 && anomalyCount === 0 && objectCount === 0 && confidencePct === 0) {
    return null;
  }

  if (vehicleCount === 0 && plateCount === 0 && ocrCount === 0 && validatedCount === 0) {
    return (
      <div className="grid grid-cols-4 gap-1.5">
        {[
          { label: "Anomalies", value: anomalyCount, color: "#f97316", icon: AlertTriangle },
          { label: "Objects", value: objectCount, color: "#ea7e30", icon: Eye },
          { label: "Risk", value: riskLevel || "LOW", color: "#f5a050", icon: Shield },
          { label: "Confidence", value: `${confidencePct}%`, color: "#22c55e", icon: Gauge },
        ].map((item) => (
          <div
            key={item.label}
            className="rounded-lg border p-2 text-center"
            style={{ borderColor: `${item.color}30`, backgroundColor: `${item.color}08` }}
          >
            <item.icon size={12} className="mx-auto mb-0.5" style={{ color: item.color }} />
            <div className="text-sm font-mono font-black tabular-nums" style={{ color: item.color }}>
              {item.value}
            </div>
            <div className="text-[7px] font-bold uppercase tracking-wider text-stone-500">{item.label}</div>
          </div>
        ))}
      </div>
    );
  }

  return (
    <div className="grid grid-cols-4 gap-1.5">
      {[
        { label: "Vehicles", value: vehicleCount, color: "#ea7e30", icon: Target },
        { label: "Plates", value: plateCount, color: "#ea7e30", icon: Scan },
        { label: "OCR Reads", value: ocrCount, color: "#22c55e", icon: Eye },
        { label: "Validated", value: validatedCount, color: "#3b82f6", icon: ShieldCheck },
      ].map((s) => (
        <div
          key={s.label}
          className="rounded-lg border p-2 text-center"
          style={{ borderColor: `${s.color}30`, backgroundColor: `${s.color}08` }}
        >
          <s.icon size={12} className="mx-auto mb-0.5" style={{ color: s.color }} />
          <div className="text-sm font-mono font-black tabular-nums" style={{ color: s.color }}>
            {s.value}
          </div>
          <div className="text-[7px] font-bold uppercase tracking-wider text-stone-500">{s.label}</div>
        </div>
      ))}
    </div>
  );
}

// ── Timing Waterfall (horizontal) ────────────────────────────────

function TheaterWaterfall({ frame }: { frame: FrameProcessingState }) {
  const stages = frame.stages.filter((s) => s.latency_ms != null);
  if (stages.length === 0) return null;

  const maxMs = Math.max(...stages.map((s) => s.latency_ms!), 1);
  const totalMs = frame.total_latency_ms ?? stages.reduce((sum, s) => sum + (s.latency_ms ?? 0), 0);

  return (
    <div className="rounded-xl border border-orange-200 bg-orange-50 p-3">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-1.5">
          <Gauge size={11} className="text-stone-500" />
          <span className="text-[10px] font-bold uppercase tracking-wider text-stone-400">
            Execution Timeline
          </span>
        </div>
        <span className="text-[11px] font-mono font-black tabular-nums text-stone-800">
          {totalMs.toFixed(0)}ms total
        </span>
      </div>
      <div className="space-y-1">
        {stages.map((stage) => {
          const color = STAGE_COLORS[stage.id] ?? "#8b7355";
          const pct = (stage.latency_ms! / maxMs) * 100;
          return (
            <div key={stage.id} className="flex items-center gap-2">
              <span className="text-[9px] text-stone-500 w-24 truncate font-semibold">
                {stage.name}
              </span>
              <div className="flex-1 h-4 rounded-md bg-orange-100 overflow-hidden relative">
                <div
                  className="h-full rounded-md transition-all duration-1000 ease-out relative"
                  style={{ width: `${pct}%`, backgroundColor: `${color}40` }}
                >
                  <div
                    className="absolute inset-y-0 left-0 rounded-md"
                    style={{ width: "100%", backgroundColor: color, opacity: 0.6 }}
                  />
                </div>
              </div>
              <span
                className="text-[10px] font-mono font-bold tabular-nums w-16 text-right"
                style={{ color }}
              >
                {stage.latency_ms!.toFixed(1)}ms
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ── Main stage detail view ───────────────────────────────────────

function formatDetailValue(v: unknown): string {
  if (v == null) return "—";
  if (typeof v === "object") {
    try {
      return JSON.stringify(v, null, 0);
    } catch {
      return String(v);
    }
  }
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(3);
  return String(v);
}

function GenericDetailPills({ details }: { details: Record<string, unknown> }) {
  const entries = Object.entries(details).filter(([, value]) => value != null);
  if (entries.length === 0) return null;

  return (
    <div className="flex flex-wrap gap-1.5">
      {entries.map(([key, value]) => {
        const formatted = formatDetailValue(value);
        if (formatted.length > 100) return null;
        return (
          <span
            key={key}
            className="rounded-md bg-orange-100 px-2 py-1 text-[9px] text-stone-400 font-mono border border-orange-200"
          >
            {key}: <span className="text-stone-700">{formatted}</span>
          </span>
        );
      })}
    </div>
  );
}

function StageDetailView({
  stage,
  frame,
}: {
  stage: StageState;
  frame: FrameProcessingState;
}) {
  const color = STAGE_COLORS[stage.id] ?? "#8b7355";
  const Icon = STAGE_ICONS[stage.id] ?? Activity;
  const progressPct = useMemo(() => {
    const completed = frame.stages.filter((s) => s.status === "completed").length;
    return Math.round((completed / Math.max(frame.stages.length, 1)) * 100);
  }, [frame.stages]);
  const sceneVehicles = (stage.details.vehicles as Array<{ class_name: string; confidence: number }> | undefined) ?? [];
  const scenePlates = (stage.details.plates as Array<{ confidence: number }> | undefined) ?? [];
  const anomalyOcrResults = (stage.details.ocr_results as Array<{ plate_text: string; confidence: number; engine: string; status: string }> | undefined) ?? [];
  const anomalyCards = (stage.details.anomalies as Array<{ type: string; description: string; severity: string; location?: string }> | undefined) ?? [];
  const validations = (stage.details.validations as Array<{ plate_text: string; confidence: number; status: string; corrections?: Record<string, string> }> | undefined) ?? [];
  const dispatched = (stage.details.dispatched as Array<{ plate_text: string; status: string }> | undefined) ?? [];

  return (
    <div className="flex flex-col h-full">
      {/* Stage header with progress indicator */}
      <div className="flex items-center gap-2 px-4 py-2 border-b border-stone-200/60 relative overflow-hidden">
        {/* Progress bar behind header */}
        <div
          className="absolute left-0 top-0 h-full transition-all duration-1000 ease-out"
          style={{
            width: `${progressPct}%`,
            backgroundColor: `${color}08`,
          }}
        />
        <div className="relative flex items-center gap-2 w-full">
          <div
            className={clsx(
              "flex h-7 w-7 items-center justify-center rounded-lg transition-transform duration-300",
              stage.status === "running" && "animate-pulse scale-110",
            )}
            style={{ backgroundColor: `${color}20` }}
          >
            <Icon size={14} style={{ color }} />
          </div>
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2">
              <h3 className="text-xs font-bold text-stone-800 truncate">{stage.name}</h3>
              <span
                className={clsx(
                  "text-[7px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded",
                  stage.status === "running"
                    ? "bg-amber-100/40 text-amber-600"
                    : stage.status === "completed"
                    ? "bg-amber-100/40 text-amber-600"
                    : stage.status === "failed"
                    ? "bg-rose-950/40 text-rose-400"
                    : "bg-orange-100/40 text-stone-500",
                )}
              >
                {stage.status}
              </span>
            </div>
            <p className="text-[9px] text-stone-500">{stage.description}</p>
          </div>
          <div className="flex items-center gap-2 flex-shrink-0">
            {stage.latency_ms != null && (
              <span
                className={clsx(
                  "text-xs font-mono font-bold tabular-nums rounded-lg px-2 py-1",
                  stage.latency_ms < 50
                    ? "bg-amber-100/30 text-amber-600"
                    : stage.latency_ms < 200
                    ? "bg-amber-100/30 text-amber-600"
                    : "bg-rose-950/30 text-rose-400",
                )}
              >
                {stage.latency_ms.toFixed(1)}ms
              </span>
            )}
            <span className="text-[9px] font-mono text-stone-500">
              {progressPct}%
            </span>
          </div>
        </div>
      </div>

      {/* Stage image — large, prominent, with smooth transitions */}
      <div className="flex-1 min-h-0 relative bg-orange-50 overflow-hidden">
        {(stage.thumbnail_b64 || frame.frame_thumbnail) ? (
          <img
            key={`${frame.frame_id}-${stage.id}`}
            src={`data:image/jpeg;base64,${stage.thumbnail_b64 || frame.frame_thumbnail}`}
            alt={`${stage.name} output`}
            className="w-full h-full object-contain animate-[fadeIn_0.5s_ease-out]"
            style={{ willChange: "opacity" }}
          />
        ) : (
          <div className="flex h-full items-center justify-center">
            <div className="text-center">
              <Icon size={40} className="mx-auto mb-2" style={{ color, opacity: 0.2 }} />
              <span className="text-[10px] text-stone-500 block">
                {stage.status === "running"
                  ? "Processing..."
                  : stage.status === "pending"
                  ? "Waiting..."
                  : "No preview available"}
              </span>
            </div>
          </div>
        )}

        {/* Stage status overlay — semi-transparent processing indicator */}
        {stage.status === "running" && (
          <div className="absolute inset-0 flex items-center justify-center bg-orange-50 backdrop-blur-[0.5px]">
            <div className="flex flex-col items-center gap-2 rounded-xl bg-orange-50 px-4 py-3">
              <Loader2 size={28} className="text-amber-600 animate-spin" />
              <span className="text-[10px] font-bold text-amber-700 tracking-wide">
                {stage.name}
              </span>
            </div>
          </div>
        )}

        {/* Corner badges for live context */}
        <div className="absolute top-2 left-2 flex items-center gap-1.5">
          <span
            className="rounded-md px-1.5 py-0.5 text-[8px] font-bold"
            style={{ backgroundColor: `${color}30`, color }}
          >
            Stage {stage.index + 1}/{frame.stages.length}
          </span>
        </div>
        {frame.total_latency_ms != null && (
          <div className="absolute top-2 right-2">
            <span className="rounded-md bg-black/50 px-1.5 py-0.5 text-[8px] font-mono font-bold text-stone-700 backdrop-blur-sm">
              Total: {frame.total_latency_ms.toFixed(0)}ms
            </span>
          </div>
        )}
      </div>

      {/* Stage details — rich structured data for detection stages */}
      {Object.keys(stage.details).length > 0 && (
        <div className="px-4 py-2 border-t border-stone-200/60 bg-white space-y-2">
          {/* Structured display for detection data */}
          {stage.id === "S2_scene_analysis" && (
            sceneVehicles.length > 0 || scenePlates.length > 0 ? (
              <div className="space-y-1.5">
                <div className="flex items-center gap-3">
                  <span className="text-[9px] font-bold uppercase tracking-wider text-yellow-600">
                    Vehicles: {(stage.details.vehicles_count as number) ?? 0}
                  </span>
                  <span className="text-[9px] font-bold uppercase tracking-wider text-orange-600">
                    Plates: {(stage.details.plates_count as number) ?? 0}
                  </span>
                </div>
                {sceneVehicles.map((v, i) => (
                  <div key={i} className="flex items-center gap-2 rounded-md bg-yellow-950/20 border border-yellow-900/20 px-2 py-1">
                    <Target size={9} className="text-yellow-600 flex-shrink-0" />
                    <span className="text-[9px] font-semibold text-yellow-700">{v.class_name}</span>
                    <div className="flex-1 h-1.5 rounded-full bg-orange-50 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-yellow-500 transition-all"
                        style={{ width: `${v.confidence * 100}%` }}
                      />
                    </div>
                    <span className="text-[8px] font-mono text-yellow-600">{(v.confidence * 100).toFixed(0)}%</span>
                  </div>
                ))}
                {scenePlates.map((p, i) => (
                  <div key={`p${i}`} className="flex items-center gap-2 rounded-md bg-orange-50 border border-orange-200/20 px-2 py-1">
                    <Scan size={9} className="text-orange-600 flex-shrink-0" />
                    <span className="text-[9px] font-semibold text-orange-700">Plate {i + 1}</span>
                    <div className="flex-1 h-1.5 rounded-full bg-orange-50 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-orange-500 transition-all"
                        style={{ width: `${p.confidence * 100}%` }}
                      />
                    </div>
                    <span className="text-[8px] font-mono text-orange-600">{(p.confidence * 100).toFixed(0)}%</span>
                  </div>
                ))}
              </div>
            ) : (
              <GenericDetailPills details={stage.details} />
            )
          )}

          {stage.id === "S3_anomaly_detection" && (
            anomalyOcrResults.length > 0 ? (
              <div className="space-y-1.5">
                <span className="text-[9px] font-bold uppercase tracking-wider text-amber-600">
                  OCR Results: {(stage.details.ocr_results_count as number) ?? 0}
                </span>
                {anomalyOcrResults.map((r, i) => (
                  <div key={i} className="rounded-md bg-amber-100/20 border border-amber-900/20 px-2.5 py-1.5">
                    <div className="flex items-center justify-between mb-0.5">
                      <span className="text-xs font-mono font-bold text-amber-200 tracking-wider">
                        {r.plate_text || "—"}
                      </span>
                      <span className={clsx(
                        "text-[7px] font-bold uppercase px-1.5 py-0.5 rounded",
                        r.status === "success" ? "bg-amber-100/40 text-amber-600" : "bg-amber-100/40 text-amber-600",
                      )}>
                        {r.status}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-1.5 rounded-full bg-orange-50 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-amber-500 transition-all"
                          style={{ width: `${r.confidence * 100}%` }}
                        />
                      </div>
                      <span className="text-[8px] font-mono text-amber-600">{(r.confidence * 100).toFixed(0)}%</span>
                      <span className="text-[7px] text-stone-500">{r.engine}</span>
                    </div>
                  </div>
                ))}
              </div>
            ) : anomalyCards.length > 0 ? (
              <div className="space-y-1.5">
                <span className="text-[9px] font-bold uppercase tracking-wider text-rose-400">
                  Anomalies: {anomalyCards.length}
                </span>
                {anomalyCards.map((anomaly, i) => (
                  <div key={i} className="rounded-md bg-rose-950/20 border border-rose-900/20 px-2.5 py-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[10px] font-bold uppercase tracking-wider text-rose-200">
                        {anomaly.type}
                      </span>
                      <span className="text-[7px] font-bold uppercase px-1.5 py-0.5 rounded bg-rose-900/40 text-rose-300">
                        {anomaly.severity}
                      </span>
                    </div>
                    <p className="mt-1 text-[9px] text-rose-200/85 leading-relaxed">{anomaly.description}</p>
                    {anomaly.location && (
                      <span className="mt-1 block text-[8px] text-rose-400/70">Location: {anomaly.location}</span>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <GenericDetailPills details={stage.details} />
            )
          )}

          {stage.id === "S4_deep_analysis" && (
            validations.length > 0 ? (
              <div className="space-y-1.5">
                <span className="text-[9px] font-bold uppercase tracking-wider text-orange-600">
                  Validated: {(stage.details.validated_count as number) ?? 0}
                </span>
                {validations.map((v, i) => (
                  <div key={i} className="rounded-md bg-orange-50 border border-orange-200/20 px-2.5 py-1.5">
                    <div className="flex items-center justify-between mb-0.5">
                      <span className="text-xs font-mono font-bold text-orange-200 tracking-wider">
                        {v.plate_text || "—"}
                      </span>
                      <span className={clsx(
                        "text-[7px] font-bold uppercase px-1.5 py-0.5 rounded",
                        v.status === "valid" || v.status === "accepted"
                          ? "bg-amber-100/40 text-amber-600"
                          : v.status === "corrected"
                          ? "bg-amber-100/40 text-amber-600"
                          : "bg-rose-900/40 text-rose-400",
                      )}>
                        {v.status}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-1.5 rounded-full bg-orange-50 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-orange-500 transition-all"
                          style={{ width: `${v.confidence * 100}%` }}
                        />
                      </div>
                      <span className="text-[8px] font-mono text-orange-600">{(v.confidence * 100).toFixed(0)}%</span>
                    </div>
                    {v.corrections && Object.keys(v.corrections).length > 0 && (
                      <div className="flex flex-wrap gap-1 mt-1">
                        {Object.entries(v.corrections).map(([from, to]) => (
                          <span key={from} className="text-[7px] rounded bg-amber-100/30 border border-amber-900/20 px-1 py-0.5 text-amber-700">
                            {from}→{to}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <GenericDetailPills details={stage.details} />
            )
          )}

          {stage.id === "S5_results" && (
            dispatched.length > 0 ? (
              <div className="space-y-1.5">
                <span className="text-[9px] font-bold uppercase tracking-wider text-pink-400">
                  Dispatched: {(stage.details.dispatched_count as number) ?? 0}
                </span>
                {dispatched.map((d, i) => (
                  <div key={i} className="flex items-center gap-2 rounded-md bg-pink-950/20 border border-pink-900/20 px-2 py-1.5">
                    <CheckCircle2 size={10} className="text-pink-400 flex-shrink-0" />
                    <span className="text-[10px] font-mono font-bold text-pink-200">{d.plate_text}</span>
                    <span className="text-[8px] text-pink-400 ml-auto">{d.status}</span>
                  </div>
                ))}
              </div>
            ) : (
              <GenericDetailPills details={stage.details} />
            )
          )}

          {/* Fallback: generic key-value pills for stages without custom rendering */}
          {!["S2_scene_analysis", "S3_anomaly_detection", "S4_deep_analysis", "S5_results"].includes(stage.id) && (
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(stage.details).map(([k, v]) => {
                const val = formatDetailValue(v);
                if (val.length > 80) return null;
                return (
                  <span
                    key={k}
                    className="rounded-md bg-orange-100 px-2 py-1 text-[9px] text-stone-400 font-mono border border-orange-200"
                  >
                    {k}: <span className="text-stone-700">{val}</span>
                  </span>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ── Recent frames carousel ───────────────────────────────────────

function RecentFramesBar({
  frames,
  selectedId,
  onSelect,
}: {
  frames: FrameProcessingState[];
  selectedId: string | null;
  onSelect: (frame: FrameProcessingState) => void;
}) {
  const scrollRef = useRef<HTMLDivElement>(null);

  if (frames.length === 0) return null;

  return (
    <div className="border-t border-stone-200/60 bg-white">
      <div className="flex items-center gap-2 px-3 py-1.5">
        <Clock size={10} className="text-stone-500 flex-shrink-0" />
        <span className="text-[9px] font-bold uppercase tracking-wider text-stone-500 flex-shrink-0">
          Recent ({frames.length})
        </span>
        <div
          ref={scrollRef}
          className="flex gap-1.5 overflow-x-auto scrollbar-thin scrollbar-track-transparent scrollbar-thumb-stone-700"
        >
          {frames.map((f) => {
            const isFlagged = f.status === "flagged";
            const isSelected = f.frame_id === selectedId;
            return (
              <button
                key={f.frame_id}
                onClick={() => onSelect(f)}
                className={clsx(
                  "flex-shrink-0 rounded-lg border overflow-hidden transition-all",
                  isSelected
                    ? "border-stone-400 ring-1 ring-orange-300/30"
                    : isFlagged
                    ? "border-rose-700/40 hover:border-rose-600/60"
                    : "border-orange-200 hover:border-orange-200",
                )}
              >
                {f.frame_thumbnail ? (
                  <img
                    src={`data:image/jpeg;base64,${f.frame_thumbnail}`}
                    alt=""
                    className="h-10 w-16 object-cover"
                  />
                ) : (
                  <div
                    className={clsx(
                      "h-10 w-16 flex items-center justify-center",
                      isFlagged ? "bg-rose-950/20" : "bg-orange-100/40",
                    )}
                  >
                    <Activity size={10} className="text-stone-400" />
                  </div>
                )}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}

// ── SVG Sparkline Chart ──────────────────────────────────────────

function Sparkline({
  data,
  width = 120,
  height = 32,
  color = "#fbbf24",
  fillOpacity = 0.15,
}: {
  data: number[];
  width?: number;
  height?: number;
  color?: string;
  fillOpacity?: number;
}) {
  if (data.length < 2) {
    return (
      <svg width={width} height={height} className="opacity-30">
        <line x1={0} y1={height / 2} x2={width} y2={height / 2} stroke={color} strokeWidth={1} strokeDasharray="3,3" />
      </svg>
    );
  }

  const max = Math.max(...data, 1);
  const min = Math.min(...data, 0);
  const range = max - min || 1;
  const step = width / (data.length - 1);
  const points = data.map((v, i) => ({
    x: i * step,
    y: height - ((v - min) / range) * (height - 4) - 2,
  }));
  const linePath = points.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const areaPath = `${linePath} L${points[points.length - 1].x.toFixed(1)},${height} L0,${height} Z`;

  return (
    <svg width={width} height={height} className="overflow-visible">
      <defs>
        <linearGradient id={`spark-${color.replace("#", "")}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity={fillOpacity} />
          <stop offset="100%" stopColor={color} stopOpacity={0} />
        </linearGradient>
      </defs>
      <path d={areaPath} fill={`url(#spark-${color.replace("#", "")})`} />
      <path d={linePath} fill="none" stroke={color} strokeWidth={1.5} strokeLinecap="round" strokeLinejoin="round" />
      {/* Current value dot */}
      <circle cx={points[points.length - 1].x} cy={points[points.length - 1].y} r={2.5} fill={color} />
    </svg>
  );
}

// ── Real-Time Metrics Dashboard ──────────────────────────────────

function RealTimeMetricsDashboard({ metrics, stages }: { metrics: PipelineMetrics; stages: StageState[] }) {
  const elapsedSec = metrics.startedAt ? Math.floor((Date.now() - metrics.startedAt) / 1000) : 0;
  const elapsedStr = elapsedSec > 60
    ? `${Math.floor(elapsedSec / 60)}m ${elapsedSec % 60}s`
    : `${elapsedSec}s`;

  return (
    <div className="space-y-2.5">
      {/* Summary row */}
      <div className="grid grid-cols-4 gap-1.5">
        {[
          {
            icon: Timer,
            label: "Avg Latency",
            value: metrics.avgPipelineLatency > 0 ? `${metrics.avgPipelineLatency.toFixed(0)}ms` : "—",
            color: "text-sky-400",
            bg: "bg-sky-950/30",
            border: "border-sky-800/30",
          },
          {
            icon: Gauge,
            label: "Throughput",
            value: metrics.throughput > 0 ? `${metrics.throughput.toFixed(2)}/s` : "—",
            color: "text-amber-600",
            bg: "bg-amber-100/30",
            border: "border-amber-800/30",
          },
          {
            icon: Flame,
            label: "Anomalies",
            value: String(metrics.anomalyCount),
            color: metrics.anomalyCount > 0 ? "text-rose-400" : "text-stone-400",
            bg: metrics.anomalyCount > 0 ? "bg-rose-950/30" : "bg-orange-100",
            border: metrics.anomalyCount > 0 ? "border-rose-800/30" : "border-orange-200",
          },
          {
            icon: Clock,
            label: "Elapsed",
            value: elapsedStr,
            color: "text-orange-600",
            bg: "bg-orange-100",
            border: "border-orange-200/30",
          },
        ].map((m) => (
          <div key={m.label} className={clsx("rounded-lg border p-2 text-center", m.bg, m.border)}>
            <m.icon size={12} className={clsx("mx-auto mb-0.5", m.color)} />
            <div className={clsx("text-[11px] font-mono font-black tabular-nums", m.color)}>{m.value}</div>
            <div className="text-[7px] font-bold uppercase tracking-wider text-stone-500">{m.label}</div>
          </div>
        ))}
      </div>

      {/* Total Pipeline Latency sparkline */}
      {metrics.totalLatencyHistory.length > 1 && (
        <div className="rounded-lg border border-orange-200 bg-orange-50 p-2.5">
          <div className="flex items-center justify-between mb-1.5">
            <div className="flex items-center gap-1.5">
              <BarChart3 size={10} className="text-sky-400" />
              <span className="text-[9px] font-bold uppercase tracking-wider text-stone-400">Pipeline Latency Trend</span>
            </div>
            <span className="text-[9px] font-mono text-stone-500">
              {metrics.totalLatencyHistory[metrics.totalLatencyHistory.length - 1]?.latency_ms.toFixed(0)}ms
            </span>
          </div>
          <Sparkline
            data={metrics.totalLatencyHistory.map((p) => p.latency_ms)}
            width={280}
            height={36}
            color="#f59e42"
          />
        </div>
      )}

      {/* FPS sparkline */}
      {metrics.fpsHistory.length > 1 && (
        <div className="rounded-lg border border-orange-200 bg-orange-50 p-2.5">
          <div className="flex items-center justify-between mb-1.5">
            <div className="flex items-center gap-1.5">
              <Zap size={10} className="text-amber-600" />
              <span className="text-[9px] font-bold uppercase tracking-wider text-stone-400">FPS Trend</span>
            </div>
            <span className="text-[9px] font-mono text-stone-500">
              {metrics.fpsHistory[metrics.fpsHistory.length - 1]?.fps.toFixed(1)}
            </span>
          </div>
          <Sparkline
            data={metrics.fpsHistory.map((p) => p.fps)}
            width={280}
            height={28}
            color="#fbbf24"
          />
        </div>
      )}

      {/* Per-stage latency breakdown */}
      <div className="rounded-lg border border-orange-200 bg-orange-50 p-2.5">
        <div className="flex items-center gap-1.5 mb-2">
          <Layers size={10} className="text-stone-400" />
          <span className="text-[9px] font-bold uppercase tracking-wider text-stone-400">Stage Performance</span>
        </div>
        <div className="space-y-1.5">
          {stages.map((stage) => {
            const color = STAGE_COLORS[stage.id] ?? "#8b7355";
            const hist = metrics.stageLatencyHistory[stage.id] ?? [];
            const avg = metrics.stageAvgLatency[stage.id] ?? 0;
            const max = metrics.stageMaxLatency[stage.id] ?? 0;
            const min = metrics.stageMinLatency[stage.id] ?? 0;
            const Icon = STAGE_ICONS[stage.id] ?? Activity;

            return (
              <div key={stage.id} className="flex items-center gap-2">
                <div className="flex items-center gap-1 w-20 flex-shrink-0">
                  <Icon size={9} style={{ color }} />
                  <span className="text-[8px] font-bold uppercase truncate" style={{ color }}>
                    {stage.id.split("_").slice(1).join("_")}
                  </span>
                </div>
                <div className="flex-1">
                  <Sparkline
                    data={hist.length > 1 ? hist.map((p) => p.latency_ms) : [0, 0]}
                    width={140}
                    height={18}
                    color={color}
                    fillOpacity={0.1}
                  />
                </div>
                <div className="flex items-center gap-1.5 flex-shrink-0">
                  <span className="text-[8px] font-mono text-stone-500" title="min">
                    {min > 0 ? `${min.toFixed(0)}` : "—"}
                  </span>
                  <span className="text-[9px] font-mono font-bold tabular-nums" style={{ color }}>
                    {avg > 0 ? `${avg.toFixed(0)}ms` : "—"}
                  </span>
                  <span className="text-[8px] font-mono text-stone-500" title="max">
                    {max > 0 ? `${max.toFixed(0)}` : "—"}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Queue depth sparkline */}
      {metrics.queueHistory.length > 1 && (
        <div className="rounded-lg border border-orange-200 bg-orange-50 p-2.5">
          <div className="flex items-center justify-between mb-1.5">
            <div className="flex items-center gap-1.5">
              <Layers size={10} className="text-amber-600" />
              <span className="text-[9px] font-bold uppercase tracking-wider text-stone-400">Queue Depth</span>
            </div>
            <span className="text-[9px] font-mono text-stone-500">
              {metrics.queueHistory[metrics.queueHistory.length - 1]?.depth}
            </span>
          </div>
          <Sparkline
            data={metrics.queueHistory.map((p) => p.depth)}
            width={280}
            height={24}
            color="#f59e0b"
          />
        </div>
      )}
    </div>
  );
}

// ── Main Theater Component ───────────────────────────────────────

export function PipelineVisionTheater() {
  const connected = usePipelineMonitorStore((s) => s.connected);
  const currentFrame = usePipelineMonitorStore((s) => s.currentFrame);
  const recentFrames = usePipelineMonitorStore((s) => s.recentFrames);
  const queueDepth = usePipelineMonitorStore((s) => s.queueDepth);
  const throttled = usePipelineMonitorStore((s) => s.throttled);
  const totalProcessed = usePipelineMonitorStore((s) => s.totalProcessed);
  const fps = usePipelineMonitorStore((s) => s.fps);
  const lastCompletedFrame = usePipelineMonitorStore((s) => s.lastCompletedFrame);
  const metrics = usePipelineMonitorStore((s) => s.metrics);
  const modelActivities = usePipelineMonitorStore((s) => s.modelActivities);
  const setPipelineTheater = useUiStore((s) => s.setPipelineTheater);

  const [selectedStageIdx, setSelectedStageIdx] = useState<number>(0);
  const [viewingFrame, setViewingFrame] = useState<FrameProcessingState | null>(null);
  const [showAnalysis, setShowAnalysis] = useState(true);
  const [showMetrics, setShowMetrics] = useState(true);
  const [showActivity, setShowActivity] = useState(true);

  // Use viewingFrame (from history) or currentFrame (live), with lastCompletedFrame to prevent flicker
  const activeFrame = viewingFrame ?? currentFrame ?? lastCompletedFrame ?? recentFrames[0] ?? null;

  // Ref keeps latest activeFrame for use inside effects without adding it as a dependency
  const activeFrameRef = useRef(activeFrame);
  activeFrameRef.current = activeFrame;

  // Stable key that only changes when stage statuses actually change (not on every store update)
  const stageStatusKey = useMemo(() => {
    if (!activeFrame) return "";
    return activeFrame.frame_id + ":" + activeFrame.stages.map((s) => s.status).join(",");
  }, [activeFrame]);

  // Gather stages for metrics display
  const allStages = useMemo(() => activeFrame?.stages ?? [], [activeFrame]);

  // Auto-track current running stage — depends on stageStatusKey for stability
  useEffect(() => {
    if (viewingFrame) return; // don't auto-track when viewing history
    const frame = activeFrameRef.current;
    if (!frame) return;
    const runningIdx = frame.stages.findIndex((s) => s.status === "running");
    if (runningIdx >= 0) {
      setSelectedStageIdx(runningIdx);
    } else {
      // Show last completed stage
      const lastDone = [...frame.stages].reverse().findIndex((s) => s.status === "completed");
      if (lastDone >= 0) {
        setSelectedStageIdx(frame.stages.length - 1 - lastDone);
      }
    }
  }, [stageStatusKey, viewingFrame]);

  const selectedStage = activeFrame?.stages[selectedStageIdx] ?? null;

  // Keyboard navigation
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setPipelineTheater(false);
      } else if (e.key === "ArrowLeft" && activeFrame) {
        setSelectedStageIdx((i) => Math.max(0, i - 1));
      } else if (e.key === "ArrowRight" && activeFrame) {
        setSelectedStageIdx((i) => Math.min(activeFrame.stages.length - 1, i + 1));
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [activeFrame, setPipelineTheater]);

  // Handle history frame selection
  const handleRecentSelect = useCallback((frame: FrameProcessingState) => {
    setViewingFrame((prev) => (prev?.frame_id === frame.frame_id ? null : frame));
    setSelectedStageIdx(0);
  }, []);

  return (
    <div className="flex flex-col h-full bg-[#FFF8F0] overflow-hidden">
      {/* ── Top bar ─────────────────────────────────────────────── */}
      <div className="flex items-center justify-between px-4 py-2 border-b border-stone-200/60 bg-orange-50">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5">
            <Activity
              size={16}
              className={clsx(connected ? "text-amber-500 animate-pulse" : "text-stone-500")}
            />
            <span className="text-xs font-bold uppercase tracking-[0.15em] text-stone-700">
              Pipeline Vision
            </span>
          </div>

          {/* Connection badge */}
          <div
            className={clsx(
              "flex items-center gap-1 rounded-md px-2 py-0.5 border text-[9px] font-bold uppercase",
              connected
                ? "border-amber-700/40 bg-amber-100/30 text-amber-600"
                : "border-rose-700/40 bg-rose-950/30 text-rose-400",
            )}
          >
            {connected ? <Wifi size={9} /> : <WifiOff size={9} />}
            {connected ? "Connected" : "Disconnected"}
          </div>

          {throttled && (
            <span className="rounded-md bg-amber-100/50 border border-amber-800/40 px-2 py-0.5 text-[9px] font-bold text-amber-600 uppercase">
              Throttled
            </span>
          )}

          {viewingFrame && (
            <button
              onClick={() => setViewingFrame(null)}
              className="flex items-center gap-1 rounded-md bg-sky-950/50 border border-sky-700/40 px-2 py-0.5 text-[9px] font-bold text-sky-400 uppercase hover:bg-sky-950/70 transition-colors"
            >
              <Activity size={9} />
              Return to Live
            </button>
          )}
        </div>

        {/* Live metrics */}
        <div className="flex items-center gap-3">
          {[
            { icon: Gauge, label: "FPS", value: fps.toFixed(1), active: fps > 0 },
            { icon: Layers, label: "Queue", value: String(queueDepth), active: queueDepth > 0 },
            { icon: Zap, label: "Processed", value: totalProcessed.toLocaleString(), active: true },
          ].map((m) => (
            <div key={m.label} className="flex items-center gap-1.5">
              <m.icon size={10} className={m.active ? "text-stone-400" : "text-stone-400"} />
              <span className="text-[10px] font-mono font-bold tabular-nums text-stone-700">{m.value}</span>
              <span className="text-[8px] text-stone-500 uppercase">{m.label}</span>
            </div>
          ))}

          {/* Metrics panel toggle */}
          <button
            onClick={() => setShowMetrics(!showMetrics)}
            className={clsx(
              "rounded-md px-2 py-1 text-[9px] font-bold uppercase border transition-colors",
              showMetrics
                ? "border-sky-700/40 bg-sky-950/30 text-sky-400"
                : "border-orange-200 bg-orange-100 text-stone-500 hover:text-stone-400",
            )}
          >
            <BarChart3 size={9} className="inline mr-1" />
            Metrics
          </button>

          {/* Analysis panel toggle */}
          <button
            onClick={() => setShowAnalysis(!showAnalysis)}
            className={clsx(
              "rounded-md px-2 py-1 text-[9px] font-bold uppercase border transition-colors",
              showAnalysis
                ? "border-orange-700/40 bg-orange-100 text-orange-600"
                : "border-orange-200 bg-orange-100 text-stone-500 hover:text-stone-400",
            )}
          >
            Analysis
          </button>

          {/* AI Activity toggle */}
          <button
            onClick={() => setShowActivity(!showActivity)}
            className={clsx(
              "rounded-md px-2 py-1 text-[9px] font-bold uppercase border transition-colors",
              showActivity
                ? "border-amber-700/40 bg-amber-100/30 text-amber-600"
                : "border-orange-200 bg-orange-100 text-stone-500 hover:text-stone-400",
            )}
          >
            <Bot size={9} className="inline mr-1" />
            Activity
          </button>

          {/* Close button */}
          <button
            onClick={() => setPipelineTheater(false)}
            className="rounded-md bg-orange-100 border border-orange-200 p-1.5 text-stone-400 hover:text-white hover:bg-orange-100 transition-colors"
            title="Exit theater mode (Esc)"
          >
            <Minimize2 size={14} />
          </button>
        </div>
      </div>

      {activeFrame ? (
        <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
          {/* ── Frame banner ───────────────────────────────────── */}
          <div
            className={clsx(
              "flex items-center justify-between px-4 py-1.5 border-b",
              activeFrame.status === "flagged"
                ? "border-rose-800/40 bg-rose-950/15"
                : activeFrame.status === "processing"
                ? "border-amber-800/30 bg-amber-100/10"
                : "border-stone-200/40 bg-stone-300/20",
            )}
          >
            <div className="flex items-center gap-3">
              <div
                className={clsx(
                  "h-2.5 w-2.5 rounded-full",
                  activeFrame.status === "processing"
                    ? "bg-amber-400 animate-pulse"
                    : activeFrame.status === "flagged"
                    ? "bg-rose-400 animate-pulse"
                    : "bg-stone-400",
                )}
              />
              <span className="text-[10px] font-mono font-bold text-stone-700">{activeFrame.frame_id}</span>
              <span className="text-[10px] text-stone-500">
                {activeFrame.camera_id} &middot;{" "}
                {new Date(activeFrame.started_at * 1000).toLocaleTimeString()}
              </span>
            </div>
            <div className="flex items-center gap-2">
              {/* Pipeline progress dots */}
              <div className="flex items-center gap-1">
                {activeFrame.stages.map((stage, i) => {
                  const color = STAGE_COLORS[stage.id] ?? "#8b7355";
                  const isRunning = stage.status === "running";
                  const isDone = stage.status === "completed";
                  const isSel = i === selectedStageIdx;
                  return (
                    <button
                      key={stage.id}
                      onClick={() => setSelectedStageIdx(i)}
                      className={clsx(
                        "transition-all duration-500 ease-out rounded-full",
                        isSel ? "h-3 w-3 ring-2 ring-white/20" : "h-2 w-2",
                        isRunning && "animate-pulse",
                        !isDone && !isRunning && "opacity-30",
                      )}
                      style={{
                        backgroundColor: isDone || isRunning ? (isRunning ? "#fbbf24" : color) : "#E8D5C4",
                      }}
                      title={stage.name}
                    />
                  );
                })}
              </div>
              {activeFrame.total_latency_ms != null && (
                <span className="text-[10px] font-mono font-bold text-stone-700 tabular-nums">
                  {activeFrame.total_latency_ms.toFixed(0)}ms
                </span>
              )}
              {activeFrame.status === "flagged" && (
                <span className="flex items-center gap-1 rounded-md bg-rose-900/60 border border-rose-600/40 px-2 py-0.5">
                  <AlertTriangle size={10} className="text-rose-300" />
                  <span className="text-[9px] font-bold text-rose-200 uppercase">Anomaly</span>
                </span>
              )}
            </div>
          </div>

          {/* ── Main content: Stage detail + Analysis panel ──── */}
          <div className="flex-1 flex min-h-0 overflow-hidden">
            {/* Left: Stage detail view */}
            <div className="flex-1 min-w-0 flex flex-col">
              {selectedStage && (
                <StageDetailView stage={selectedStage} frame={activeFrame} />
              )}
            </div>

            {/* Right panels: Metrics + Analysis + Charts + AI Feed (toggleable) */}
            {(showMetrics || showAnalysis || showActivity) && (
              <div className="w-[360px] flex-shrink-0 border-l border-stone-200/60 bg-[#180f0a] overflow-auto p-3 space-y-3">
                {/* Detection summary stats */}
                <DetectionSummaryStats frame={activeFrame} />

                {showMetrics && (
                  <RealTimeMetricsDashboard metrics={metrics} stages={allStages} />
                )}
                {showAnalysis && activeFrame.detection && (
                  <AnalysisResultsPanel frame={activeFrame} />
                )}
                {showAnalysis && (
                  <DetectionAnalyticsPanel frame={activeFrame} />
                )}
                {showActivity && (
                  <ModelActivityFeed
                    activities={modelActivities}
                    frameId={activeFrame.frame_id}
                  />
                )}
              </div>
            )}
          </div>

          {/* ── Stage strip (horizontal, full-width) ──────────── */}
          <div className="border-t border-stone-200/60 bg-white">
            <div className="flex items-center gap-2 px-3 py-2 overflow-x-auto scrollbar-thin scrollbar-track-transparent scrollbar-thumb-stone-700">
              {activeFrame.stages.map((stage, i) => (
                <StageSpotlight
                  key={stage.id}
                  stage={stage}
                  isSelected={i === selectedStageIdx}
                  onClick={() => setSelectedStageIdx(i)}
                />
              ))}
            </div>
          </div>

          {/* ── Timing waterfall ────────────────────────────────── */}
          <div className="border-t border-stone-200/60 bg-white px-3 py-2">
            <TheaterWaterfall frame={activeFrame} />
          </div>

          {/* ── Recent frames bar ──────────────────────────────── */}
          <RecentFramesBar
            frames={recentFrames}
            selectedId={viewingFrame?.frame_id ?? null}
            onSelect={handleRecentSelect}
          />
        </div>
      ) : (
        /* ── Empty / idle state ────────────────────────────────── */
        <div className="flex-1 flex items-center justify-center">
          <div className="text-center space-y-3">
            {connected ? (
              <>
                <div className="relative mx-auto w-16 h-16">
                  <div className="absolute inset-0 rounded-full border-2 border-orange-200 animate-ping opacity-20" />
                  <div className="absolute inset-2 rounded-full border-2 border-orange-200 animate-ping opacity-30 animation-delay-150" />
                  <div className="absolute inset-0 flex items-center justify-center">
                    <Eye size={24} className="text-stone-500" />
                  </div>
                </div>
                <div>
                  <p className="text-sm font-semibold text-stone-400">Pipeline Idle</p>
                  <p className="text-[10px] text-stone-400 mt-0.5">
                    Waiting for frames... Start a camera or upload a video to begin processing.
                  </p>
                </div>
              </>
            ) : (
              <>
                <WifiOff size={32} className="mx-auto text-stone-400" />
                <div>
                  <p className="text-sm font-semibold text-stone-400">Not Connected</p>
                  <p className="text-[10px] text-stone-400 mt-0.5">
                    Start the backend to enable pipeline monitoring.
                  </p>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
