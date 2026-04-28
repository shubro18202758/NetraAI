/**
 * Industrial-grade Autonomous Analysis Report
 * Tabbed sections with comprehensive visual analytics, charts, and metrics.
 */

import { useCallback, useMemo, useState } from "react";
import {
  X, AlertTriangle, Shield, ShieldAlert, ShieldCheck,
  TrendingUp, Activity, Brain, Target, Zap, ChevronRight,
  BarChart3, Clock, FileWarning, CheckCircle2, Eye,
  MapPin, Timer, Flame, Wind, Siren, Users, Package, Phone,
  ShieldHalf, Layers, Hash, LayoutDashboard, Gauge, Percent,
  Crosshair, Grid3X3,
} from "lucide-react";
import {
  BarChart, Bar, PieChart, Pie, Cell, AreaChart, Area,
  RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  LineChart, Line, ScatterChart, Scatter, ZAxis, Legend,
} from "recharts";
import clsx from "clsx";
import { useAutonomousStore } from "../../store/autonomousStore";
import type { AutonomousDetection, AutonomousAnalysis } from "../../types/api";

/* ────────────────────────────────────────────────────────── */
/*  Constants                                                 */
/* ────────────────────────────────────────────────────────── */

const RISK_COLORS: Record<string, string> = {
  LOW: "#d97706", MEDIUM: "#f59e0b", HIGH: "#f97316", CRITICAL: "#ef4444",
};

const CHART_PALETTE = [
  "#d97706", "#3b82f6", "#f59e0b", "#ef4444",
  "#ea7e30", "#ec4899", "#14b8a6", "#f97316",
];

const TOOLTIP_STYLE = {
  background: "#FFFFFF",
  border: "1px solid #475569",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#e2e8f0",
};

type TabId = "overview" | "risk" | "impact" | "analytics" | "timeline";

const TABS: { id: TabId; label: string; icon: React.ElementType }[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "risk", label: "Risk & Safety", icon: Shield },
  { id: "impact", label: "Impact & Response", icon: TrendingUp },
  { id: "analytics", label: "Analytics", icon: BarChart3 },
  { id: "timeline", label: "Timeline", icon: Clock },
];

/* ────────────────────────────────────────────────────────── */
/*  Risk Gauge (SVG arc meter)                                */
/* ────────────────────────────────────────────────────────── */

function RiskGauge({
  score,
  level,
  size = "normal",
}: {
  score: number;
  level: string;
  size?: "small" | "normal" | "large";
}) {
  const color = RISK_COLORS[level] || RISK_COLORS.MEDIUM;
  const pct = Math.min(100, Math.max(0, score));
  const angle = (pct / 100) * 180;
  const rad = (angle * Math.PI) / 180;
  const x = 100 + 80 * Math.cos(Math.PI - rad);
  const y = 100 - 80 * Math.sin(Math.PI - rad);
  const large = angle > 90 ? 1 : 0;
  const w =
    size === "large"
      ? "max-w-[260px]"
      : size === "small"
        ? "max-w-[140px]"
        : "max-w-[200px]";
  const fontSize = size === "large" ? 36 : size === "small" ? 20 : 28;

  return (
    <svg viewBox="0 0 200 120" className={clsx("mx-auto w-full", w)}>
      <path
        d="M 20 100 A 80 80 0 0 1 180 100"
        fill="none"
        stroke="#E8D5C4"
        strokeWidth="12"
        strokeLinecap="round"
      />
      {pct > 0 && (
        <path
          d={`M 20 100 A 80 80 0 ${large} 1 ${x.toFixed(2)} ${y.toFixed(2)}`}
          fill="none"
          stroke={color}
          strokeWidth="12"
          strokeLinecap="round"
        />
      )}
      <text
        x="100"
        y="88"
        textAnchor="middle"
        fill={color}
        fontSize={fontSize}
        fontWeight="bold"
      >
        {pct}
      </text>
      <text x="100" y="108" textAnchor="middle" fill="#8B7355" fontSize="12">
        {level}
      </text>
    </svg>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Section wrapper                                           */
/* ────────────────────────────────────────────────────────── */

function Section({
  title,
  icon: Icon,
  children,
  color = "text-stone-700",
}: {
  title: string;
  icon: React.ElementType;
  children: React.ReactNode;
  color?: string;
}) {
  return (
    <div className="rounded-lg border border-orange-200/40 bg-orange-100 p-4">
      <h3
        className={clsx(
          "mb-3 flex items-center gap-2 text-sm font-semibold",
          color,
        )}
      >
        <Icon className="h-4 w-4" /> {title}
      </h3>
      {children}
    </div>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Metric Card                                               */
/* ────────────────────────────────────────────────────────── */

function MetricCard({
  label,
  value,
  sub,
  icon: Icon,
  color = "text-stone-400",
}: {
  label: string;
  value: string | number;
  sub?: string;
  icon: React.ElementType;
  color?: string;
}) {
  return (
    <div className="rounded-lg border border-orange-200/40 bg-orange-100 p-3 text-center">
      <Icon className={clsx("mx-auto mb-1 h-4 w-4", color)} />
      <p className="text-lg font-bold text-stone-900">{value}</p>
      <p className="text-[10px] text-stone-500">{label}</p>
      {sub && <p className="text-[9px] text-stone-400">{sub}</p>}
    </div>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Empty chart placeholder                                   */
/* ────────────────────────────────────────────────────────── */

function EmptyChart({ label }: { label: string }) {
  return (
    <div className="flex h-[200px] items-center justify-center text-xs text-stone-500">
      <Eye className="mr-1.5 h-4 w-4 opacity-40" /> {label}
    </div>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Confidence Distribution (Bar)                      */
/* ────────────────────────────────────────────────────────── */

function ConfidenceChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const data = useMemo(() => {
    const buckets = Array.from({ length: 10 }, (_, i) => ({
      range: `${i * 10}–${(i + 1) * 10}%`,
      count: 0,
    }));
    for (const d of detections) {
      const idx = Math.min(9, Math.floor(d.confidence * 10));
      buckets[idx].count++;
    }
    return buckets;
  }, [detections]);

  if (!detections.length) return <EmptyChart label="No detections to chart" />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          dataKey="range"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          interval={1}
        />
        <YAxis
          tick={{ fill: "#8B7355", fontSize: 10 }}
          allowDecimals={false}
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Bar dataKey="count" fill="#d97706" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Class Distribution (Pie)                           */
/* ────────────────────────────────────────────────────────── */

function ClassChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const data = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const d of detections)
      counts[d.class_name] = (counts[d.class_name] || 0) + 1;
    return Object.entries(counts).map(([name, value]) => ({ name, value }));
  }, [detections]);

  if (!data.length) return <EmptyChart label="No class data" />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <PieChart>
        <Pie
          data={data}
          dataKey="value"
          nameKey="name"
          cx="50%"
          cy="50%"
          outerRadius={70}
          label={({
            name,
            percent,
          }: {
            name: string;
            percent: number;
          }) => `${name} ${(percent * 100).toFixed(0)}%`}
          labelLine={{ stroke: "#8b7355" }}
        >
          {data.map((_, i) => (
            <Cell key={i} fill={CHART_PALETTE[i % CHART_PALETTE.length]} />
          ))}
        </Pie>
        <Tooltip contentStyle={TOOLTIP_STYLE} />
      </PieChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Anomaly Timeline (Area)                            */
/* ────────────────────────────────────────────────────────── */

function TimelineChart({
  detections,
  totalFrames,
}: {
  detections: AutonomousDetection[];
  totalFrames: number;
}) {
  const data = useMemo(() => {
    const segments = 20;
    const segSize = Math.max(1, Math.ceil(totalFrames / segments));
    const bins = Array.from({ length: segments }, (_, i) => ({
      frame: `${i * segSize}`,
      anomalies: 0,
    }));
    for (const d of detections) {
      const idx = Math.min(segments - 1, Math.floor(d.frame_index / segSize));
      bins[idx].anomalies++;
    }
    return bins;
  }, [detections, totalFrames]);

  if (!detections.length)
    return <EmptyChart label="No anomaly timeline data" />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <AreaChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          dataKey="frame"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Frame",
            position: "insideBottom",
            fill: "#8b7355",
            fontSize: 10,
            offset: -2,
          }}
        />
        <YAxis
          tick={{ fill: "#8B7355", fontSize: 10 }}
          allowDecimals={false}
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Area
          type="monotone"
          dataKey="anomalies"
          stroke="#ef4444"
          fill="#ef444420"
          strokeWidth={2}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Phase Timing (Horizontal Bar)                      */
/* ────────────────────────────────────────────────────────── */

function PhaseTimingChart({
  log,
}: {
  log: { ts: number; phase: string; message: string }[];
}) {
  const data = useMemo(() => {
    const phases: Record<string, { start: number; end: number }> = {};
    for (const entry of log) {
      const p = entry.phase;
      if (p === "complete") continue;
      if (!phases[p]) phases[p] = { start: entry.ts, end: entry.ts };
      phases[p].end = entry.ts;
    }
    return Object.entries(phases).map(([phase, { start, end }]) => ({
      phase: phase.charAt(0).toUpperCase() + phase.slice(1),
      seconds: Math.max(0.1, (end - start) / 1000),
    }));
  }, [log]);

  if (!data.length) return <EmptyChart label="No timing data" />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data} layout="vertical">
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          type="number"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          tickFormatter={(v: number) => `${v.toFixed(1)}s`}
        />
        <YAxis
          type="category"
          dataKey="phase"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          width={60}
        />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          formatter={(v: number) => `${v.toFixed(2)}s`}
        />
        <Bar dataKey="seconds" radius={[0, 4, 4, 0]}>
          {data.map((_, i) => (
            <Cell key={i} fill={CHART_PALETTE[i % CHART_PALETTE.length]} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Risk Dimension Radar                               */
/* ────────────────────────────────────────────────────────── */

function RiskRadar({ analysis }: { analysis: AutonomousAnalysis }) {
  const data = useMemo(() => {
    const ra = analysis.risk_analysis;
    const ia = analysis.impact_analysis;
    const levelMap: Record<string, number> = {
      low: 25,
      moderate: 50,
      high: 75,
      minor: 20,
      severe: 70,
      catastrophic: 100,
    };
    return [
      {
        factor: "Escalation",
        value: levelMap[ra.likelihood_of_escalation ?? "low"] ?? 30,
      },
      {
        factor: "Severity",
        value: levelMap[ra.impact_severity ?? "minor"] ?? 20,
      },
      { factor: "Risk Score", value: ra.risk_score ?? 0 },
      {
        factor: "Affected Areas",
        value: Math.min(100, (ra.affected_areas?.length ?? 0) * 25),
      },
      {
        factor: "Cascading",
        value: Math.min(100, (ia.cascading_effects?.length ?? 0) * 20),
      },
      {
        factor: "Mitigations",
        value: Math.min(100, (ia.mitigation_actions?.length ?? 0) * 20),
      },
    ];
  }, [analysis]);

  return (
    <ResponsiveContainer width="100%" height={260}>
      <RadarChart data={data}>
        <PolarGrid stroke="#E8D5C4" />
        <PolarAngleAxis
          dataKey="factor"
          tick={{ fill: "#8B7355", fontSize: 10 }}
        />
        <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
        <Radar
          dataKey="value"
          stroke="#f59e0b"
          fill="#f59e0b"
          fillOpacity={0.2}
          strokeWidth={2}
        />
      </RadarChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Spatial Distribution (Scatter)                     */
/* ────────────────────────────────────────────────────────── */

function SpatialDistributionChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const { data, classes } = useMemo(() => {
    const classes = [...new Set(detections.map((d) => d.class_name))];
    const data = detections
      .filter((d) => d.bbox)
      .map((d) => ({
        x: (d.bbox!.x1 + d.bbox!.x2) / 2,
        y: (d.bbox!.y1 + d.bbox!.y2) / 2,
        z: d.confidence * 100,
        class_name: d.class_name,
        frame: d.frame_index,
      }));
    return { data, classes };
  }, [detections]);

  if (!data.length)
    return <EmptyChart label="No spatial data (no bounding boxes)" />;

  return (
    <ResponsiveContainer width="100%" height={250}>
      <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 10 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          type="number"
          dataKey="x"
          name="X"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "X Position",
            position: "insideBottom",
            fill: "#8b7355",
            fontSize: 10,
            offset: -5,
          }}
        />
        <YAxis
          type="number"
          dataKey="y"
          name="Y"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          reversed
          label={{
            value: "Y Position",
            angle: -90,
            position: "insideLeft",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <ZAxis type="number" dataKey="z" range={[40, 200]} name="Confidence" />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          formatter={(val: number, name: string) =>
            name === "Confidence" ? `${val.toFixed(1)}%` : val.toFixed(0)
          }
        />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        {classes.map((cls, i) => (
          <Scatter
            key={cls}
            name={cls}
            data={data.filter((d) => d.class_name === cls)}
            fill={CHART_PALETTE[i % CHART_PALETTE.length]}
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Confidence by Class (Grouped Bar)                  */
/* ────────────────────────────────────────────────────────── */

function ConfidenceByClassChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const data = useMemo(() => {
    const grouped: Record<string, number[]> = {};
    for (const d of detections) {
      if (!grouped[d.class_name]) grouped[d.class_name] = [];
      grouped[d.class_name].push(d.confidence * 100);
    }
    return Object.entries(grouped).map(([name, vals]) => ({
      name,
      avg: vals.reduce((a, b) => a + b, 0) / vals.length,
      min: Math.min(...vals),
      max: Math.max(...vals),
      count: vals.length,
    }));
  }, [detections]);

  if (!data.length) return <EmptyChart label="No class confidence data" />;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis dataKey="name" tick={{ fill: "#8B7355", fontSize: 10 }} />
        <YAxis
          tick={{ fill: "#8B7355", fontSize: 10 }}
          domain={[0, 100]}
          label={{
            value: "Confidence %",
            angle: -90,
            position: "insideLeft",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          formatter={(v: number) => `${v.toFixed(1)}%`}
        />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        <Bar
          dataKey="avg"
          name="Average"
          fill="#3b82f6"
          radius={[4, 4, 0, 0]}
        />
        <Bar
          dataKey="max"
          name="Maximum"
          fill="#d97706"
          radius={[4, 4, 0, 0]}
        />
        <Bar
          dataKey="min"
          name="Minimum"
          fill="#f59e0b"
          radius={[4, 4, 0, 0]}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Detection Density (Dual-axis Line)                 */
/* ────────────────────────────────────────────────────────── */

function DetectionDensityChart({
  detections,
  totalFrames,
}: {
  detections: AutonomousDetection[];
  totalFrames: number;
}) {
  const data = useMemo(() => {
    const segments = 30;
    const segSize = Math.max(1, Math.ceil(totalFrames / segments));
    const raw = Array.from({ length: segments }, (_, i) => {
      const segDetections = detections.filter(
        (d) => Math.floor(d.frame_index / segSize) === i,
      );
      const count = segDetections.length;
      const avgConf =
        segDetections.reduce((sum, d) => sum + d.confidence, 0) /
        (count || 1);
      return {
        frame: i * segSize,
        density: count,
        confidence: +(avgConf * 100).toFixed(1),
      };
    });
    // 3-point moving average for smoothing
    return raw.map((d, i) => {
      const prev = raw[i - 1]?.density ?? d.density;
      const next = raw[i + 1]?.density ?? d.density;
      return { ...d, smoothed: +((prev + d.density + next) / 3).toFixed(2) };
    });
  }, [detections, totalFrames]);

  if (!detections.length) return <EmptyChart label="No density data" />;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          dataKey="frame"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Frame",
            position: "insideBottom",
            fill: "#8b7355",
            fontSize: 10,
            offset: -2,
          }}
        />
        <YAxis
          yAxisId="left"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Detections",
            angle: -90,
            position: "insideLeft",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <YAxis
          yAxisId="right"
          orientation="right"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          domain={[0, 100]}
          label={{
            value: "Confidence %",
            angle: 90,
            position: "insideRight",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        <Line
          yAxisId="left"
          type="monotone"
          dataKey="smoothed"
          name="Detection Density"
          stroke="#ef4444"
          strokeWidth={2}
          dot={false}
        />
        <Line
          yAxisId="right"
          type="monotone"
          dataKey="confidence"
          name="Avg Confidence"
          stroke="#3b82f6"
          strokeWidth={1.5}
          dot={false}
          strokeDasharray="5 5"
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Bounding Box Size Distribution (Scatter)           */
/* ────────────────────────────────────────────────────────── */

function BboxSizeChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const { data, classes } = useMemo(() => {
    const pts = detections
      .filter((d) => d.bbox)
      .map((d) => ({
        width: d.bbox!.x2 - d.bbox!.x1,
        height: d.bbox!.y2 - d.bbox!.y1,
        confidence: +(d.confidence * 100).toFixed(1),
        class_name: d.class_name,
      }));
    const classes = [...new Set(pts.map((d) => d.class_name))];
    return { data: pts, classes };
  }, [detections]);

  if (!data.length) return <EmptyChart label="No bounding box size data" />;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <ScatterChart margin={{ top: 10, right: 10, bottom: 20, left: 10 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          type="number"
          dataKey="width"
          name="Width"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Bbox Width (px)",
            position: "insideBottom",
            fill: "#8b7355",
            fontSize: 10,
            offset: -5,
          }}
        />
        <YAxis
          type="number"
          dataKey="height"
          name="Height"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Bbox Height (px)",
            angle: -90,
            position: "insideLeft",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <ZAxis
          type="number"
          dataKey="confidence"
          range={[40, 180]}
          name="Confidence"
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        {classes.map((cls, i) => (
          <Scatter
            key={cls}
            name={cls}
            data={data.filter((d) => d.class_name === cls)}
            fill={CHART_PALETTE[i % CHART_PALETTE.length]}
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}

/* ════════════════════════════════════════════════════════════ */
/*  MAIN MODAL                                                 */
/* ════════════════════════════════════════════════════════════ */

export function AutonomousAnalysisModal() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");

  const {
    analysis,
    detections,
    totalFrames,
    anomalyFrames,
    totalElapsedMs,
    phasesCompleted,
    log,
    analysisModalOpen,
    closeAnalysisModal,
  } = useAutonomousStore();

  const close = useCallback(
    () => closeAnalysisModal(),
    [closeAnalysisModal],
  );

  /* ── Computed metrics ─────────────────────────────────── */
  const metrics = useMemo(() => {
    const fps =
      totalFrames > 0 && totalElapsedMs > 0
        ? totalFrames / (totalElapsedMs / 1000)
        : 0;
    const anomalyRate =
      totalFrames > 0 ? (anomalyFrames / totalFrames) * 100 : 0;
    const confidences = detections.map((d) => d.confidence);
    const avgConf =
      confidences.length > 0
        ? (confidences.reduce((a, b) => a + b, 0) / confidences.length) * 100
        : 0;
    const maxConf =
      confidences.length > 0 ? Math.max(...confidences) * 100 : 0;
    const minConf =
      confidences.length > 0 ? Math.min(...confidences) * 100 : 0;
    const uniqueClasses = new Set(detections.map((d) => d.class_name)).size;
    const detWithBbox = detections.filter((d) => d.bbox).length;
    const avgBboxArea =
      detections
        .filter((d) => d.bbox)
        .reduce((sum, d) => {
          const w = d.bbox!.x2 - d.bbox!.x1;
          const h = d.bbox!.y2 - d.bbox!.y1;
          return sum + w * h;
        }, 0) / (detWithBbox || 1);

    // Phase durations
    const phaseDurations: Record<string, number> = {};
    const phaseStarts: Record<string, number> = {};
    for (const entry of log) {
      if (entry.phase === "complete") continue;
      if (!phaseStarts[entry.phase])
        phaseStarts[entry.phase] = entry.ts;
      phaseDurations[entry.phase] =
        (entry.ts - phaseStarts[entry.phase]) / 1000;
    }

    return {
      fps: fps.toFixed(1),
      anomalyRate: anomalyRate.toFixed(1),
      avgConf: avgConf.toFixed(1),
      maxConf: maxConf.toFixed(1),
      minConf: minConf.toFixed(1),
      uniqueClasses,
      detWithBbox,
      avgBboxArea: avgBboxArea.toFixed(0),
      phaseDurations,
    };
  }, [detections, totalFrames, anomalyFrames, totalElapsedMs, log]);

  if (!analysisModalOpen || !analysis) return null;

  const riskColor = RISK_COLORS[analysis.risk_level] || RISK_COLORS.MEDIUM;
  const riskScore = analysis.risk_analysis.risk_score ?? 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm"
      onClick={close}
    >
      <div
        className="relative flex max-h-[94vh] w-[1100px] flex-col overflow-hidden rounded-2xl border border-orange-200/50 bg-stone-100 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* ── Header ───────────────────────────────────────── */}
        <div className="shrink-0 border-b border-orange-200/40 bg-stone-300/95 backdrop-blur">
          {/* Title row */}
          <div className="flex items-center justify-between px-6 pt-4 pb-2">
            <div className="flex items-center gap-3">
              <div
                className="rounded-lg p-2"
                style={{ background: `${riskColor}20` }}
              >
                <ShieldAlert
                  className="h-5 w-5"
                  style={{ color: riskColor }}
                />
              </div>
              <div>
                <h2 className="text-lg font-bold text-stone-900">
                  Autonomous Analysis Report
                </h2>
                <p className="text-xs text-stone-400">
                  {phasesCompleted.length} phases &middot; {totalFrames} frames
                  &middot; {(totalElapsedMs / 1000).toFixed(1)}s elapsed
                </p>
              </div>
            </div>
            <div className="flex items-center gap-3">
              <span
                className="rounded-full px-3 py-1 text-xs font-bold"
                style={{
                  background: `${riskColor}20`,
                  color: riskColor,
                }}
              >
                {analysis.risk_level} RISK
              </span>
              <button
                onClick={close}
                title="Close"
                className="rounded-lg p-1.5 text-stone-400 transition hover:bg-orange-50 hover:text-stone-800"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
          </div>

          {/* KPI Strip */}
          <div className="grid grid-cols-8 gap-2 px-6 pb-3">
            {(
              [
                { label: "Risk Score", value: riskScore, color: riskColor },
                {
                  label: "Detections",
                  value: detections.length,
                  color: "#ef4444",
                },
                {
                  label: "Anomaly Rate",
                  value: `${metrics.anomalyRate}%`,
                  color: "#f97316",
                },
                {
                  label: "Avg Confidence",
                  value: `${metrics.avgConf}%`,
                  color: "#3b82f6",
                },
                {
                  label: "Classes",
                  value: metrics.uniqueClasses,
                  color: "#ea7e30",
                },
                {
                  label: "Frames",
                  value: totalFrames,
                  color: "#14b8a6",
                },
                { label: "FPS", value: metrics.fps, color: "#f59e0b" },
                {
                  label: "Duration",
                  value: `${(totalElapsedMs / 1000).toFixed(1)}s`,
                  color: "#ec4899",
                },
              ] as const
            ).map(({ label, value, color: c }) => (
              <div
                key={label}
                className="rounded-md border border-orange-200/30 bg-orange-100/40 px-2 py-1.5 text-center"
              >
                <p className="text-xs font-bold" style={{ color: c }}>
                  {value}
                </p>
                <p className="text-[8px] text-stone-500">{label}</p>
              </div>
            ))}
          </div>

          {/* Tab bar */}
          <div className="flex gap-1 px-6">
            {TABS.map(({ id, label, icon: TabIcon }) => (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={clsx(
                  "flex items-center gap-1.5 rounded-t-lg px-4 py-2 text-xs font-medium transition",
                  activeTab === id
                    ? "border-b-2 border-orange-500 bg-orange-50 text-stone-900"
                    : "text-stone-500 hover:bg-orange-100/50 hover:text-stone-700",
                )}
              >
                <TabIcon className="h-3.5 w-3.5" /> {label}
              </button>
            ))}
          </div>
        </div>

        {/* ── Tab Content ──────────────────────────────────── */}
        <div className="flex-1 overflow-y-auto p-6 scrollbar-thin scrollbar-track-stone-900 scrollbar-thumb-stone-700">
          <div className="space-y-4">
            {/* ═══════════════════════════════════════════════ */}
            {/*  OVERVIEW TAB                                   */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "overview" && (
              <>
                {/* Executive Summary */}
                <Section
                  title="Executive Summary"
                  icon={FileWarning}
                  color="text-orange-600"
                >
                  <p className="text-sm leading-relaxed text-stone-700">
                    {analysis.summary}
                  </p>
                  {analysis.anomaly_description &&
                    analysis.anomaly_description !== analysis.summary && (
                      <p className="mt-2 text-xs italic text-stone-400">
                        {analysis.anomaly_description}
                      </p>
                    )}
                </Section>

                {/* 2-col: Risk Gauge + Class Pie */}
                <div className="grid grid-cols-2 gap-4">
                  <Section
                    title="Risk Score"
                    icon={Shield}
                    color="text-amber-600"
                  >
                    <RiskGauge
                      score={riskScore}
                      level={analysis.risk_level}
                      size="large"
                    />
                    <div className="mt-3 grid grid-cols-3 gap-2 text-center">
                      {(
                        [
                          [
                            "Escalation",
                            analysis.risk_analysis
                              .likelihood_of_escalation,
                          ],
                          [
                            "Severity",
                            analysis.risk_analysis.impact_severity,
                          ],
                          ["Score", `${riskScore}/100`],
                        ] as const
                      ).map(([k, v]) => (
                        <div
                          key={k}
                          className="rounded bg-orange-100/40 px-2 py-1"
                        >
                          <p className="text-[9px] text-stone-500">{k}</p>
                          <p className="text-xs font-bold capitalize text-stone-800">
                            {v || "\u2014"}
                          </p>
                        </div>
                      ))}
                    </div>
                  </Section>
                  <Section
                    title="Detection Classes"
                    icon={Target}
                    color="text-orange-600"
                  >
                    <ClassChart detections={detections} />
                  </Section>
                </div>

                {/* Anomaly Timeline full width */}
                <Section
                  title="Anomaly Timeline"
                  icon={Activity}
                  color="text-red-400"
                >
                  <TimelineChart
                    detections={detections}
                    totalFrames={totalFrames}
                  />
                </Section>

                {/* Situational Context */}
                {analysis.situational_context && (
                  <Section
                    title="Situational Context"
                    icon={MapPin}
                    color="text-yellow-600"
                  >
                    <div className="grid grid-cols-2 gap-3">
                      {analysis.situational_context.scene_description && (
                        <div className="rounded-lg border border-yellow-500/20 bg-yellow-500/5 p-3">
                          <h4 className="mb-1 text-xs font-bold text-yellow-600">
                            Scene
                          </h4>
                          <p className="text-[11px] leading-relaxed text-stone-700">
                            {
                              analysis.situational_context
                                .scene_description
                            }
                          </p>
                        </div>
                      )}
                      {analysis.situational_context
                        .anomaly_behaviour && (
                        <div className="rounded-lg border border-orange-500/20 bg-orange-500/5 p-3">
                          <h4 className="mb-1 text-xs font-bold text-orange-600">
                            Anomaly Behaviour
                          </h4>
                          <p className="text-[11px] leading-relaxed text-stone-700">
                            {
                              analysis.situational_context
                                .anomaly_behaviour
                            }
                          </p>
                        </div>
                      )}
                    </div>
                    {analysis.situational_context
                      .environmental_factors &&
                      analysis.situational_context.environmental_factors
                        .length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1.5">
                          {analysis.situational_context.environmental_factors.map(
                            (f, i) => (
                              <span
                                key={i}
                                className="inline-flex items-center gap-1 rounded-full border border-yellow-500/20 bg-yellow-500/10 px-2.5 py-0.5 text-[11px] font-medium text-yellow-600"
                              >
                                <Wind className="h-3 w-3" /> {f}
                              </span>
                            ),
                          )}
                        </div>
                      )}
                    {analysis.situational_context
                      .critical_observations &&
                      analysis.situational_context.critical_observations
                        .length > 0 && (
                        <div className="mt-2 space-y-1">
                          {analysis.situational_context.critical_observations.map(
                            (o, i) => (
                              <div
                                key={i}
                                className="flex items-start gap-2 text-[11px] text-stone-700"
                              >
                                <Eye className="mt-0.5 h-3 w-3 shrink-0 text-yellow-600" />{" "}
                                {o}
                              </div>
                            ),
                          )}
                        </div>
                      )}
                  </Section>
                )}

                {/* Quick Detection Stats */}
                <div className="grid grid-cols-4 gap-3">
                  <MetricCard
                    label="Max Confidence"
                    value={`${metrics.maxConf}%`}
                    icon={Gauge}
                    color="text-amber-600"
                  />
                  <MetricCard
                    label="Min Confidence"
                    value={`${metrics.minConf}%`}
                    icon={Gauge}
                    color="text-amber-600"
                  />
                  <MetricCard
                    label="With Bbox"
                    value={metrics.detWithBbox}
                    icon={Crosshair}
                    color="text-orange-600"
                  />
                  <MetricCard
                    label="Avg Bbox Area"
                    value={`${metrics.avgBboxArea}px\u00B2`}
                    icon={Grid3X3}
                    color="text-orange-600"
                  />
                </div>
              </>
            )}

            {/* ═══════════════════════════════════════════════ */}
            {/*  RISK & SAFETY TAB                              */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "risk" && (
              <>
                {/* Risk Gauge + Radar side by side */}
                <div className="grid grid-cols-2 gap-4">
                  <Section
                    title="Risk Score"
                    icon={Shield}
                    color="text-amber-600"
                  >
                    <RiskGauge
                      score={riskScore}
                      level={analysis.risk_level}
                      size="large"
                    />
                    <div className="mt-3 space-y-2">
                      {(
                        [
                          [
                            "Escalation Likelihood",
                            analysis.risk_analysis
                              .likelihood_of_escalation,
                          ],
                          [
                            "Impact Severity",
                            analysis.risk_analysis.impact_severity,
                          ],
                          [
                            "Escalation Potential",
                            analysis.risk_analysis
                              .escalation_potential,
                          ],
                        ] as const
                      ).map(
                        ([label, val]) =>
                          val && (
                            <div
                              key={label}
                              className="flex items-center justify-between rounded bg-orange-100/40 px-3 py-1.5"
                            >
                              <span className="text-xs text-stone-400">
                                {label}
                              </span>
                              <span className="text-xs font-medium capitalize text-stone-800">
                                {val}
                              </span>
                            </div>
                          ),
                      )}
                      {analysis.risk_analysis.affected_areas &&
                        analysis.risk_analysis.affected_areas.length >
                          0 && (
                          <div className="flex flex-wrap gap-1.5 pt-1">
                            {analysis.risk_analysis.affected_areas.map(
                              (area) => (
                                <span
                                  key={area}
                                  className="rounded-full border border-amber-500/20 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-600"
                                >
                                  {area}
                                </span>
                              ),
                            )}
                          </div>
                        )}
                    </div>
                  </Section>
                  <Section
                    title="Risk Dimension Analysis"
                    icon={ShieldAlert}
                    color="text-amber-600"
                  >
                    <RiskRadar analysis={analysis} />
                  </Section>
                </div>

                {/* Confidence Assessment */}
                {analysis.risk_analysis.confidence_assessment && (
                  <Section
                    title="Detection Confidence Assessment"
                    icon={Eye}
                    color="text-orange-600"
                  >
                    <p className="text-sm leading-relaxed text-stone-700">
                      {analysis.risk_analysis.confidence_assessment}
                    </p>
                    {analysis.risk_analysis
                      .industry_standards_referenced &&
                      analysis.risk_analysis
                        .industry_standards_referenced.length > 0 && (
                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {analysis.risk_analysis.industry_standards_referenced.map(
                            (std) => (
                              <span
                                key={std}
                                className="rounded-full border border-orange-500/20 bg-orange-500/10 px-2.5 py-0.5 text-[11px] font-medium text-orange-600"
                              >
                                {std}
                              </span>
                            ),
                          )}
                        </div>
                      )}
                  </Section>
                )}

                {/* Chain of Thought */}
                <Section
                  title="Chain of Thought"
                  icon={Brain}
                  color="text-orange-600"
                >
                  <ol className="space-y-2">
                    {analysis.chain_of_thought.map((step, i) => (
                      <li key={i} className="flex items-start gap-2">
                        <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-orange-500/20 text-[10px] font-bold text-orange-600">
                          {i + 1}
                        </span>
                        <p className="text-sm leading-relaxed text-stone-700">
                          {step}
                        </p>
                      </li>
                    ))}
                  </ol>
                </Section>

                {/* Predictive Assessment */}
                {analysis.predictive_assessment && (
                  <Section
                    title="Predictive Consequence Assessment"
                    icon={Timer}
                    color="text-orange-600"
                  >
                    <div className="space-y-3">
                      <div className="grid grid-cols-3 gap-3">
                        {(
                          [
                            [
                              "T + 5 min",
                              analysis.predictive_assessment
                                .t_plus_5min,
                              "border-yellow-500/30 bg-yellow-500/5",
                              "text-yellow-600",
                            ],
                            [
                              "T + 30 min",
                              analysis.predictive_assessment
                                .t_plus_30min,
                              "border-orange-500/30 bg-orange-500/5",
                              "text-orange-600",
                            ],
                            [
                              "T + 1 hour",
                              analysis.predictive_assessment
                                .t_plus_1hr,
                              "border-red-500/30 bg-red-500/5",
                              "text-red-400",
                            ],
                          ] as const
                        ).map(
                          ([label, val, style, textColor]) =>
                            val && (
                              <div
                                key={label}
                                className={clsx(
                                  "rounded-lg border p-3",
                                  style,
                                )}
                              >
                                <h4
                                  className={clsx(
                                    "mb-1.5 text-xs font-bold",
                                    textColor,
                                  )}
                                >
                                  {label}
                                </h4>
                                <p className="text-[11px] leading-relaxed text-stone-400">
                                  {val}
                                </p>
                              </div>
                            ),
                        )}
                      </div>
                      <div className="grid grid-cols-2 gap-3">
                        {analysis.predictive_assessment
                          .worst_case_scenario && (
                          <div className="rounded-lg border border-red-500/20 bg-red-500/5 p-3">
                            <h4 className="mb-1 flex items-center gap-1.5 text-xs font-bold text-red-400">
                              <Flame className="h-3.5 w-3.5" />{" "}
                              Worst-Case Scenario
                            </h4>
                            <p className="text-sm leading-relaxed text-stone-700">
                              {
                                analysis.predictive_assessment
                                  .worst_case_scenario
                              }
                            </p>
                          </div>
                        )}
                        {analysis.predictive_assessment
                          .intervention_window && (
                          <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-3">
                            <h4 className="mb-1 flex items-center gap-1.5 text-xs font-bold text-amber-600">
                              <Clock className="h-3.5 w-3.5" />{" "}
                              Intervention Window
                            </h4>
                            <p className="text-sm text-stone-700">
                              {
                                analysis.predictive_assessment
                                  .intervention_window
                              }
                            </p>
                          </div>
                        )}
                      </div>
                    </div>
                  </Section>
                )}
              </>
            )}

            {/* ═══════════════════════════════════════════════ */}
            {/*  IMPACT & RESPONSE TAB                          */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "impact" && (
              <>
                {/* Impact Analysis */}
                <Section
                  title="Impact Analysis"
                  icon={TrendingUp}
                  color="text-red-400"
                >
                  <div className="space-y-3">
                    {analysis.impact_analysis.immediate_impact && (
                      <div className="rounded-lg border border-red-500/20 bg-red-500/5 p-3">
                        <h4 className="mb-1 text-xs font-bold text-red-400">
                          Immediate Impact
                        </h4>
                        <p className="text-sm text-stone-700">
                          {analysis.impact_analysis.immediate_impact}
                        </p>
                      </div>
                    )}
                    {analysis.impact_analysis.cascading_effects &&
                      analysis.impact_analysis.cascading_effects.length >
                        0 && (
                        <div>
                          <h4 className="mb-1.5 text-xs font-semibold text-stone-400">
                            Cascading Effects
                          </h4>
                          <div className="space-y-1.5">
                            {analysis.impact_analysis.cascading_effects.map(
                              (e, i) => (
                                <div
                                  key={i}
                                  className="flex items-start gap-2 rounded-lg border border-red-500/10 bg-orange-100 p-2.5"
                                >
                                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-red-500/20 text-[9px] font-bold text-red-400">
                                    {i + 1}
                                  </span>
                                  <p className="text-sm text-stone-700">
                                    {e}
                                  </p>
                                </div>
                              ),
                            )}
                          </div>
                        </div>
                      )}
                  </div>
                </Section>

                {/* Operational Response */}
                {analysis.operational_response && (
                  <Section
                    title="Operational Response Protocol"
                    icon={Siren}
                    color="text-rose-400"
                  >
                    <div className="space-y-3">
                      {analysis.operational_response
                        .immediate_actions &&
                        analysis.operational_response.immediate_actions
                          .length > 0 && (
                          <div>
                            <h4 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-stone-400">
                              <Zap className="h-3 w-3 text-rose-400" />{" "}
                              Immediate Actions
                            </h4>
                            <ol className="space-y-1.5">
                              {analysis.operational_response.immediate_actions.map(
                                (a, i) => (
                                  <li
                                    key={i}
                                    className="flex items-start gap-2 rounded-lg border border-rose-500/10 bg-orange-100 p-2.5"
                                  >
                                    <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-rose-500/20 text-[9px] font-bold text-rose-400">
                                      {i + 1}
                                    </span>
                                    <span className="text-sm text-stone-700">
                                      {a}
                                    </span>
                                  </li>
                                ),
                              )}
                            </ol>
                          </div>
                        )}
                      <div className="grid grid-cols-2 gap-3">
                        {analysis.operational_response
                          .resource_requirements &&
                          analysis.operational_response
                            .resource_requirements.length > 0 && (
                            <div className="rounded-lg border border-orange-200/40 bg-orange-100 p-3">
                              <h4 className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-amber-600">
                                <Package className="h-3 w-3" />{" "}
                                Resource Requirements
                              </h4>
                              <div className="flex flex-wrap gap-1.5">
                                {analysis.operational_response.resource_requirements.map(
                                  (r, i) => (
                                    <span
                                      key={i}
                                      className="rounded-full border border-amber-500/20 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-medium text-amber-600"
                                    >
                                      {r}
                                    </span>
                                  ),
                                )}
                              </div>
                            </div>
                          )}
                        {analysis.operational_response
                          .containment_strategy && (
                          <div className="rounded-lg border border-orange-200/40 bg-orange-100 p-3">
                            <h4 className="mb-1 flex items-center gap-1.5 text-xs font-bold text-orange-600">
                              <ShieldHalf className="h-3.5 w-3.5" />{" "}
                              Containment Strategy
                            </h4>
                            <p className="text-sm leading-relaxed text-stone-700">
                              {
                                analysis.operational_response
                                  .containment_strategy
                              }
                            </p>
                          </div>
                        )}
                      </div>
                      {analysis.operational_response
                        .notification_chain &&
                        analysis.operational_response
                          .notification_chain.length > 0 && (
                          <div>
                            <h4 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-stone-400">
                              <Phone className="h-3 w-3 text-orange-600" />{" "}
                              Notification Chain
                            </h4>
                            <div className="flex flex-wrap items-center gap-1.5">
                              {analysis.operational_response.notification_chain.map(
                                (n, i) => (
                                  <span
                                    key={i}
                                    className="flex items-center gap-1.5"
                                  >
                                    {i > 0 && (
                                      <ChevronRight className="h-3 w-3 text-stone-400" />
                                    )}
                                    <span className="inline-flex items-center gap-1 rounded-full border border-orange-500/20 bg-orange-500/10 px-2.5 py-0.5 text-[11px] font-medium text-orange-600">
                                      <Users className="h-3 w-3" />{" "}
                                      {n}
                                    </span>
                                  </span>
                                ),
                              )}
                            </div>
                          </div>
                        )}
                    </div>
                  </Section>
                )}

                {/* Mitigation & Recommendations */}
                <div className="grid grid-cols-2 gap-4">
                  {analysis.impact_analysis.mitigation_actions &&
                    analysis.impact_analysis.mitigation_actions.length >
                      0 && (
                      <Section
                        title="Mitigation Actions"
                        icon={CheckCircle2}
                        color="text-amber-600"
                      >
                        <ul className="space-y-1.5">
                          {analysis.impact_analysis.mitigation_actions.map(
                            (a, i) => (
                              <li
                                key={i}
                                className="flex items-start gap-2 text-sm text-stone-700"
                              >
                                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />{" "}
                                {a}
                              </li>
                            ),
                          )}
                        </ul>
                      </Section>
                    )}
                  {analysis.impact_analysis
                    .long_term_recommendations &&
                    analysis.impact_analysis.long_term_recommendations
                      .length > 0 && (
                      <Section
                        title="Long-term Recommendations"
                        icon={ShieldCheck}
                        color="text-orange-600"
                      >
                        <ul className="space-y-1.5">
                          {analysis.impact_analysis.long_term_recommendations.map(
                            (r, i) => (
                              <li
                                key={i}
                                className="flex items-start gap-2 text-sm text-stone-700"
                              >
                                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-orange-600" />{" "}
                                {r}
                              </li>
                            ),
                          )}
                        </ul>
                      </Section>
                    )}
                </div>
              </>
            )}

            {/* ═══════════════════════════════════════════════ */}
            {/*  ANALYTICS TAB                                  */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "analytics" && (
              <>
                {/* Quick stats row */}
                <div className="grid grid-cols-6 gap-2">
                  <MetricCard
                    label="Total Detections"
                    value={detections.length}
                    icon={Target}
                    color="text-red-400"
                  />
                  <MetricCard
                    label="Anomaly Rate"
                    value={`${metrics.anomalyRate}%`}
                    icon={Percent}
                    color="text-orange-600"
                  />
                  <MetricCard
                    label="Avg Confidence"
                    value={`${metrics.avgConf}%`}
                    icon={Gauge}
                    color="text-orange-600"
                  />
                  <MetricCard
                    label="Max Confidence"
                    value={`${metrics.maxConf}%`}
                    icon={Gauge}
                    color="text-amber-600"
                  />
                  <MetricCard
                    label="Classes"
                    value={metrics.uniqueClasses}
                    icon={Layers}
                    color="text-orange-600"
                  />
                  <MetricCard
                    label="FPS"
                    value={metrics.fps}
                    icon={Zap}
                    color="text-amber-600"
                  />
                </div>

                {/* 2x2 main charts */}
                <div className="grid grid-cols-2 gap-4">
                  <Section
                    title="Confidence Distribution"
                    icon={BarChart3}
                    color="text-amber-600"
                  >
                    <ConfidenceChart detections={detections} />
                  </Section>
                  <Section
                    title="Detection Classes"
                    icon={Target}
                    color="text-orange-600"
                  >
                    <ClassChart detections={detections} />
                  </Section>
                  <Section
                    title="Anomaly Timeline"
                    icon={Activity}
                    color="text-red-400"
                  >
                    <TimelineChart
                      detections={detections}
                      totalFrames={totalFrames}
                    />
                  </Section>
                  <Section
                    title="Confidence by Class"
                    icon={Layers}
                    color="text-orange-600"
                  >
                    <ConfidenceByClassChart detections={detections} />
                  </Section>
                </div>

                {/* Full-width detection density */}
                <Section
                  title="Detection Density & Confidence Trend"
                  icon={TrendingUp}
                  color="text-red-400"
                >
                  <DetectionDensityChart
                    detections={detections}
                    totalFrames={totalFrames}
                  />
                </Section>

                {/* Spatial + Bbox size */}
                <div className="grid grid-cols-2 gap-4">
                  <Section
                    title="Spatial Distribution"
                    icon={Crosshair}
                    color="text-yellow-600"
                  >
                    <SpatialDistributionChart detections={detections} />
                  </Section>
                  <Section
                    title="Bounding Box Dimensions"
                    icon={Grid3X3}
                    color="text-amber-600"
                  >
                    <BboxSizeChart detections={detections} />
                  </Section>
                </div>

                {/* Phase timing */}
                <Section
                  title="Phase Execution Timing"
                  icon={Clock}
                  color="text-orange-600"
                >
                  <PhaseTimingChart log={log} />
                </Section>

                {/* Detection Table */}
                {detections.length > 0 && (
                  <Section
                    title="Detection Log"
                    icon={Hash}
                    color="text-stone-400"
                  >
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px]">
                        <thead>
                          <tr className="border-b border-orange-200/40 text-left">
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              #
                            </th>
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              Frame
                            </th>
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              Class
                            </th>
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              Confidence
                            </th>
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              Bbox
                            </th>
                            <th className="pb-2 font-semibold text-stone-400">
                              Source
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          {detections.slice(0, 25).map((d, i) => (
                            <tr
                              key={i}
                              className="border-b border-stone-200/40"
                            >
                              <td className="py-1.5 pr-3 tabular-nums text-stone-500">
                                {i + 1}
                              </td>
                              <td className="py-1.5 pr-3 tabular-nums text-stone-700">
                                {d.frame_index}
                              </td>
                              <td className="py-1.5 pr-3">
                                <span className="rounded-full border border-orange-200/40 bg-orange-50 px-2 py-0.5 text-[10px] text-stone-700">
                                  {d.class_name}
                                </span>
                              </td>
                              <td className="py-1.5 pr-3 tabular-nums">
                                <span
                                  className={clsx(
                                    "font-medium",
                                    d.confidence > 0.7
                                      ? "text-amber-600"
                                      : d.confidence > 0.4
                                        ? "text-amber-600"
                                        : "text-red-400",
                                  )}
                                >
                                  {(d.confidence * 100).toFixed(1)}%
                                </span>
                              </td>
                              <td className="py-1.5 pr-3 tabular-nums text-stone-500">
                                {d.bbox
                                  ? `${d.bbox.x1.toFixed(0)},${d.bbox.y1.toFixed(0)} \u2192 ${d.bbox.x2.toFixed(0)},${d.bbox.y2.toFixed(0)}`
                                  : "\u2014"}
                              </td>
                              <td className="py-1.5 text-stone-500">
                                {d.source}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      {detections.length > 25 && (
                        <p className="mt-2 text-[10px] text-stone-500">
                          Showing 25 of {detections.length} detections
                        </p>
                      )}
                    </div>
                  </Section>
                )}
              </>
            )}

            {/* ═══════════════════════════════════════════════ */}
            {/*  TIMELINE TAB                                   */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "timeline" && (
              <>
                {/* Phase Timing Chart */}
                <Section
                  title="Phase Execution Timing"
                  icon={Clock}
                  color="text-orange-600"
                >
                  <PhaseTimingChart log={log} />
                </Section>

                {/* Phase Summary Cards */}
                <div className="grid grid-cols-3 gap-3">
                  {phasesCompleted.map((phase) => {
                    const dur = metrics.phaseDurations[phase];
                    return (
                      <div
                        key={phase}
                        className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-3"
                      >
                        <div className="flex items-center justify-between">
                          <h4 className="text-xs font-bold capitalize text-amber-600">
                            {phase}
                          </h4>
                          <CheckCircle2 className="h-3.5 w-3.5 text-amber-600" />
                        </div>
                        <p className="mt-1 text-lg font-bold text-stone-900">
                          {dur ? `${dur.toFixed(1)}s` : "\u2014"}
                        </p>
                        <p className="text-[9px] text-stone-500">
                          completed
                        </p>
                      </div>
                    );
                  })}
                </div>

                {/* Activity Log */}
                <Section
                  title="Activity Log"
                  icon={Activity}
                  color="text-stone-400"
                >
                  <div className="max-h-[400px] space-y-1 overflow-y-auto">
                    {log.map((entry, i) => {
                      const time = new Date(
                        entry.ts,
                      ).toLocaleTimeString();
                      const phaseIndex = [
                        "plan",
                        "scout",
                        "acquire",
                        "detect",
                        "analyse",
                        "cleanup",
                        "complete",
                      ].indexOf(entry.phase);
                      return (
                        <div
                          key={i}
                          className="flex items-start gap-3 rounded border-l-2 border-orange-200/40 bg-orange-50 px-3 py-1.5"
                          style={{
                            borderLeftColor:
                              CHART_PALETTE[
                                phaseIndex >= 0
                                  ? phaseIndex %
                                    CHART_PALETTE.length
                                  : 0
                              ],
                          }}
                        >
                          <span className="shrink-0 text-[9px] tabular-nums text-stone-500">
                            {time}
                          </span>
                          <span className="shrink-0 rounded bg-orange-50 px-1.5 py-0.5 text-[9px] font-bold uppercase text-stone-400">
                            {entry.phase}
                          </span>
                          <span className="text-[11px] text-stone-700">
                            {entry.message}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </Section>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
/**
 * Industrial-grade Autonomous Analysis Report
 * Tabbed sections with comprehensive visual analytics, charts, and metrics.
 */

import { useCallback, useMemo, useState } from "react";
import {
  X, AlertTriangle, Shield, ShieldAlert, ShieldCheck,
  TrendingUp, Activity, Brain, Target, Zap, ChevronRight,
  BarChart3, Clock, FileWarning, CheckCircle2, Eye,
  MapPin, Timer, Flame, Wind, Siren, Users, Package, Phone,
  ShieldHalf, Layers, Hash, LayoutDashboard, Gauge, Percent,
  Crosshair, Grid3X3,
} from "lucide-react";
import {
  BarChart, Bar, PieChart, Pie, Cell, AreaChart, Area,
  RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  LineChart, Line, ScatterChart, Scatter, ZAxis, Legend,
} from "recharts";
import clsx from "clsx";
import { useAutonomousStore } from "../../store/autonomousStore";
import type { AutonomousDetection, AutonomousAnalysis } from "../../types/api";

/* ────────────────────────────────────────────────────────── */
/*  Constants                                                 */
/* ────────────────────────────────────────────────────────── */

const RISK_COLORS: Record<string, string> = {
  LOW: "#d97706", MEDIUM: "#f59e0b", HIGH: "#f97316", CRITICAL: "#ef4444",
};

const CHART_PALETTE = [
  "#d97706", "#3b82f6", "#f59e0b", "#ef4444",
  "#ea7e30", "#ec4899", "#14b8a6", "#f97316",
];

const TOOLTIP_STYLE = {
  background: "#FFFFFF",
  border: "1px solid #475569",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#e2e8f0",
};

type TabId = "overview" | "risk" | "impact" | "analytics" | "timeline";

const TABS: { id: TabId; label: string; icon: React.ElementType }[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "risk", label: "Risk & Safety", icon: Shield },
  { id: "impact", label: "Impact & Response", icon: TrendingUp },
  { id: "analytics", label: "Analytics", icon: BarChart3 },
  { id: "timeline", label: "Timeline", icon: Clock },
];

/* ────────────────────────────────────────────────────────── */
/*  Risk Gauge (SVG arc meter)                                */
/* ────────────────────────────────────────────────────────── */

function RiskGauge({
  score,
  level,
  size = "normal",
}: {
  score: number;
  level: string;
  size?: "small" | "normal" | "large";
}) {
  const color = RISK_COLORS[level] || RISK_COLORS.MEDIUM;
  const pct = Math.min(100, Math.max(0, score));
  const angle = (pct / 100) * 180;
  const rad = (angle * Math.PI) / 180;
  const x = 100 + 80 * Math.cos(Math.PI - rad);
  const y = 100 - 80 * Math.sin(Math.PI - rad);
  const large = angle > 90 ? 1 : 0;
  const w =
    size === "large"
      ? "max-w-[260px]"
      : size === "small"
        ? "max-w-[140px]"
        : "max-w-[200px]";
  const fontSize = size === "large" ? 36 : size === "small" ? 20 : 28;

  return (
    <svg viewBox="0 0 200 120" className={clsx("mx-auto w-full", w)}>
      <path
        d="M 20 100 A 80 80 0 0 1 180 100"
        fill="none"
        stroke="#E8D5C4"
        strokeWidth="12"
        strokeLinecap="round"
      />
      {pct > 0 && (
        <path
          d={`M 20 100 A 80 80 0 ${large} 1 ${x.toFixed(2)} ${y.toFixed(2)}`}
          fill="none"
          stroke={color}
          strokeWidth="12"
          strokeLinecap="round"
        />
      )}
      <text
        x="100"
        y="88"
        textAnchor="middle"
        fill={color}
        fontSize={fontSize}
        fontWeight="bold"
      >
        {pct}
      </text>
      <text x="100" y="108" textAnchor="middle" fill="#8B7355" fontSize="12">
        {level}
      </text>
    </svg>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Section wrapper                                           */
/* ────────────────────────────────────────────────────────── */

function Section({
  title,
  icon: Icon,
  children,
  color = "text-stone-700",
}: {
  title: string;
  icon: React.ElementType;
  children: React.ReactNode;
  color?: string;
}) {
  return (
    <div className="rounded-lg border border-orange-200/40 bg-orange-100 p-4">
      <h3
        className={clsx(
          "mb-3 flex items-center gap-2 text-sm font-semibold",
          color,
        )}
      >
        <Icon className="h-4 w-4" /> {title}
      </h3>
      {children}
    </div>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Metric Card                                               */
/* ────────────────────────────────────────────────────────── */

function MetricCard({
  label,
  value,
  sub,
  icon: Icon,
  color = "text-stone-400",
}: {
  label: string;
  value: string | number;
  sub?: string;
  icon: React.ElementType;
  color?: string;
}) {
  return (
    <div className="rounded-lg border border-orange-200/40 bg-orange-100 p-3 text-center">
      <Icon className={clsx("mx-auto mb-1 h-4 w-4", color)} />
      <p className="text-lg font-bold text-stone-900">{value}</p>
      <p className="text-[10px] text-stone-500">{label}</p>
      {sub && <p className="text-[9px] text-stone-400">{sub}</p>}
    </div>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Empty chart placeholder                                   */
/* ────────────────────────────────────────────────────────── */

function EmptyChart({ label }: { label: string }) {
  return (
    <div className="flex h-[200px] items-center justify-center text-xs text-stone-500">
      <Eye className="mr-1.5 h-4 w-4 opacity-40" /> {label}
    </div>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Confidence Distribution (Bar)                      */
/* ────────────────────────────────────────────────────────── */

function ConfidenceChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const data = useMemo(() => {
    const buckets = Array.from({ length: 10 }, (_, i) => ({
      range: `${i * 10}–${(i + 1) * 10}%`,
      count: 0,
    }));
    for (const d of detections) {
      const idx = Math.min(9, Math.floor(d.confidence * 10));
      buckets[idx].count++;
    }
    return buckets;
  }, [detections]);

  if (!detections.length) return <EmptyChart label="No detections to chart" />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          dataKey="range"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          interval={1}
        />
        <YAxis
          tick={{ fill: "#8B7355", fontSize: 10 }}
          allowDecimals={false}
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Bar dataKey="count" fill="#d97706" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Class Distribution (Pie)                           */
/* ────────────────────────────────────────────────────────── */

function ClassChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const data = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const d of detections)
      counts[d.class_name] = (counts[d.class_name] || 0) + 1;
    return Object.entries(counts).map(([name, value]) => ({ name, value }));
  }, [detections]);

  if (!data.length) return <EmptyChart label="No class data" />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <PieChart>
        <Pie
          data={data}
          dataKey="value"
          nameKey="name"
          cx="50%"
          cy="50%"
          outerRadius={70}
          label={({
            name,
            percent,
          }: {
            name: string;
            percent: number;
          }) => `${name} ${(percent * 100).toFixed(0)}%`}
          labelLine={{ stroke: "#8b7355" }}
        >
          {data.map((_, i) => (
            <Cell key={i} fill={CHART_PALETTE[i % CHART_PALETTE.length]} />
          ))}
        </Pie>
        <Tooltip contentStyle={TOOLTIP_STYLE} />
      </PieChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Anomaly Timeline (Area)                            */
/* ────────────────────────────────────────────────────────── */

function TimelineChart({
  detections,
  totalFrames,
}: {
  detections: AutonomousDetection[];
  totalFrames: number;
}) {
  const data = useMemo(() => {
    const segments = 20;
    const segSize = Math.max(1, Math.ceil(totalFrames / segments));
    const bins = Array.from({ length: segments }, (_, i) => ({
      frame: `${i * segSize}`,
      anomalies: 0,
    }));
    for (const d of detections) {
      const idx = Math.min(segments - 1, Math.floor(d.frame_index / segSize));
      bins[idx].anomalies++;
    }
    return bins;
  }, [detections, totalFrames]);

  if (!detections.length)
    return <EmptyChart label="No anomaly timeline data" />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <AreaChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          dataKey="frame"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Frame",
            position: "insideBottom",
            fill: "#8b7355",
            fontSize: 10,
            offset: -2,
          }}
        />
        <YAxis
          tick={{ fill: "#8B7355", fontSize: 10 }}
          allowDecimals={false}
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Area
          type="monotone"
          dataKey="anomalies"
          stroke="#ef4444"
          fill="#ef444420"
          strokeWidth={2}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Phase Timing (Horizontal Bar)                      */
/* ────────────────────────────────────────────────────────── */

function PhaseTimingChart({
  log,
}: {
  log: { ts: number; phase: string; message: string }[];
}) {
  const data = useMemo(() => {
    const phases: Record<string, { start: number; end: number }> = {};
    for (const entry of log) {
      const p = entry.phase;
      if (p === "complete") continue;
      if (!phases[p]) phases[p] = { start: entry.ts, end: entry.ts };
      phases[p].end = entry.ts;
    }
    return Object.entries(phases).map(([phase, { start, end }]) => ({
      phase: phase.charAt(0).toUpperCase() + phase.slice(1),
      seconds: Math.max(0.1, (end - start) / 1000),
    }));
  }, [log]);

  if (!data.length) return <EmptyChart label="No timing data" />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data} layout="vertical">
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          type="number"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          tickFormatter={(v: number) => `${v.toFixed(1)}s`}
        />
        <YAxis
          type="category"
          dataKey="phase"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          width={60}
        />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          formatter={(v: number) => `${v.toFixed(2)}s`}
        />
        <Bar dataKey="seconds" radius={[0, 4, 4, 0]}>
          {data.map((_, i) => (
            <Cell key={i} fill={CHART_PALETTE[i % CHART_PALETTE.length]} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Risk Dimension Radar                               */
/* ────────────────────────────────────────────────────────── */

function RiskRadar({ analysis }: { analysis: AutonomousAnalysis }) {
  const data = useMemo(() => {
    const ra = analysis.risk_analysis;
    const ia = analysis.impact_analysis;
    const levelMap: Record<string, number> = {
      low: 25,
      moderate: 50,
      high: 75,
      minor: 20,
      severe: 70,
      catastrophic: 100,
    };
    return [
      {
        factor: "Escalation",
        value: levelMap[ra.likelihood_of_escalation ?? "low"] ?? 30,
      },
      {
        factor: "Severity",
        value: levelMap[ra.impact_severity ?? "minor"] ?? 20,
      },
      { factor: "Risk Score", value: ra.risk_score ?? 0 },
      {
        factor: "Affected Areas",
        value: Math.min(100, (ra.affected_areas?.length ?? 0) * 25),
      },
      {
        factor: "Cascading",
        value: Math.min(100, (ia.cascading_effects?.length ?? 0) * 20),
      },
      {
        factor: "Mitigations",
        value: Math.min(100, (ia.mitigation_actions?.length ?? 0) * 20),
      },
    ];
  }, [analysis]);

  return (
    <ResponsiveContainer width="100%" height={260}>
      <RadarChart data={data}>
        <PolarGrid stroke="#E8D5C4" />
        <PolarAngleAxis
          dataKey="factor"
          tick={{ fill: "#8B7355", fontSize: 10 }}
        />
        <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
        <Radar
          dataKey="value"
          stroke="#f59e0b"
          fill="#f59e0b"
          fillOpacity={0.2}
          strokeWidth={2}
        />
      </RadarChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Spatial Distribution (Scatter)                     */
/* ────────────────────────────────────────────────────────── */

function SpatialDistributionChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const { data, classes } = useMemo(() => {
    const classes = [...new Set(detections.map((d) => d.class_name))];
    const data = detections
      .filter((d) => d.bbox)
      .map((d) => ({
        x: (d.bbox!.x1 + d.bbox!.x2) / 2,
        y: (d.bbox!.y1 + d.bbox!.y2) / 2,
        z: d.confidence * 100,
        class_name: d.class_name,
        frame: d.frame_index,
      }));
    return { data, classes };
  }, [detections]);

  if (!data.length)
    return <EmptyChart label="No spatial data (no bounding boxes)" />;

  return (
    <ResponsiveContainer width="100%" height={250}>
      <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 10 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          type="number"
          dataKey="x"
          name="X"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "X Position",
            position: "insideBottom",
            fill: "#8b7355",
            fontSize: 10,
            offset: -5,
          }}
        />
        <YAxis
          type="number"
          dataKey="y"
          name="Y"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          reversed
          label={{
            value: "Y Position",
            angle: -90,
            position: "insideLeft",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <ZAxis type="number" dataKey="z" range={[40, 200]} name="Confidence" />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          formatter={(val: number, name: string) =>
            name === "Confidence" ? `${val.toFixed(1)}%` : val.toFixed(0)
          }
        />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        {classes.map((cls, i) => (
          <Scatter
            key={cls}
            name={cls}
            data={data.filter((d) => d.class_name === cls)}
            fill={CHART_PALETTE[i % CHART_PALETTE.length]}
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Confidence by Class (Grouped Bar)                  */
/* ────────────────────────────────────────────────────────── */

function ConfidenceByClassChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const data = useMemo(() => {
    const grouped: Record<string, number[]> = {};
    for (const d of detections) {
      if (!grouped[d.class_name]) grouped[d.class_name] = [];
      grouped[d.class_name].push(d.confidence * 100);
    }
    return Object.entries(grouped).map(([name, vals]) => ({
      name,
      avg: vals.reduce((a, b) => a + b, 0) / vals.length,
      min: Math.min(...vals),
      max: Math.max(...vals),
      count: vals.length,
    }));
  }, [detections]);

  if (!data.length) return <EmptyChart label="No class confidence data" />;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis dataKey="name" tick={{ fill: "#8B7355", fontSize: 10 }} />
        <YAxis
          tick={{ fill: "#8B7355", fontSize: 10 }}
          domain={[0, 100]}
          label={{
            value: "Confidence %",
            angle: -90,
            position: "insideLeft",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          formatter={(v: number) => `${v.toFixed(1)}%`}
        />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        <Bar
          dataKey="avg"
          name="Average"
          fill="#3b82f6"
          radius={[4, 4, 0, 0]}
        />
        <Bar
          dataKey="max"
          name="Maximum"
          fill="#d97706"
          radius={[4, 4, 0, 0]}
        />
        <Bar
          dataKey="min"
          name="Minimum"
          fill="#f59e0b"
          radius={[4, 4, 0, 0]}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Detection Density (Dual-axis Line)                 */
/* ────────────────────────────────────────────────────────── */

function DetectionDensityChart({
  detections,
  totalFrames,
}: {
  detections: AutonomousDetection[];
  totalFrames: number;
}) {
  const data = useMemo(() => {
    const segments = 30;
    const segSize = Math.max(1, Math.ceil(totalFrames / segments));
    const raw = Array.from({ length: segments }, (_, i) => {
      const segDetections = detections.filter(
        (d) => Math.floor(d.frame_index / segSize) === i,
      );
      const count = segDetections.length;
      const avgConf =
        segDetections.reduce((sum, d) => sum + d.confidence, 0) /
        (count || 1);
      return {
        frame: i * segSize,
        density: count,
        confidence: +(avgConf * 100).toFixed(1),
      };
    });
    // 3-point moving average for smoothing
    return raw.map((d, i) => {
      const prev = raw[i - 1]?.density ?? d.density;
      const next = raw[i + 1]?.density ?? d.density;
      return { ...d, smoothed: +((prev + d.density + next) / 3).toFixed(2) };
    });
  }, [detections, totalFrames]);

  if (!detections.length) return <EmptyChart label="No density data" />;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          dataKey="frame"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Frame",
            position: "insideBottom",
            fill: "#8b7355",
            fontSize: 10,
            offset: -2,
          }}
        />
        <YAxis
          yAxisId="left"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Detections",
            angle: -90,
            position: "insideLeft",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <YAxis
          yAxisId="right"
          orientation="right"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          domain={[0, 100]}
          label={{
            value: "Confidence %",
            angle: 90,
            position: "insideRight",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        <Line
          yAxisId="left"
          type="monotone"
          dataKey="smoothed"
          name="Detection Density"
          stroke="#ef4444"
          strokeWidth={2}
          dot={false}
        />
        <Line
          yAxisId="right"
          type="monotone"
          dataKey="confidence"
          name="Avg Confidence"
          stroke="#3b82f6"
          strokeWidth={1.5}
          dot={false}
          strokeDasharray="5 5"
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

/* ────────────────────────────────────────────────────────── */
/*  Chart: Bounding Box Size Distribution (Scatter)           */
/* ────────────────────────────────────────────────────────── */

function BboxSizeChart({
  detections,
}: {
  detections: AutonomousDetection[];
}) {
  const { data, classes } = useMemo(() => {
    const pts = detections
      .filter((d) => d.bbox)
      .map((d) => ({
        width: d.bbox!.x2 - d.bbox!.x1,
        height: d.bbox!.y2 - d.bbox!.y1,
        confidence: +(d.confidence * 100).toFixed(1),
        class_name: d.class_name,
      }));
    const classes = [...new Set(pts.map((d) => d.class_name))];
    return { data: pts, classes };
  }, [detections]);

  if (!data.length) return <EmptyChart label="No bounding box size data" />;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <ScatterChart margin={{ top: 10, right: 10, bottom: 20, left: 10 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E8D5C4" />
        <XAxis
          type="number"
          dataKey="width"
          name="Width"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Bbox Width (px)",
            position: "insideBottom",
            fill: "#8b7355",
            fontSize: 10,
            offset: -5,
          }}
        />
        <YAxis
          type="number"
          dataKey="height"
          name="Height"
          tick={{ fill: "#8B7355", fontSize: 10 }}
          label={{
            value: "Bbox Height (px)",
            angle: -90,
            position: "insideLeft",
            fill: "#8b7355",
            fontSize: 10,
          }}
        />
        <ZAxis
          type="number"
          dataKey="confidence"
          range={[40, 180]}
          name="Confidence"
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        {classes.map((cls, i) => (
          <Scatter
            key={cls}
            name={cls}
            data={data.filter((d) => d.class_name === cls)}
            fill={CHART_PALETTE[i % CHART_PALETTE.length]}
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}

/* ════════════════════════════════════════════════════════════ */
/*  MAIN MODAL                                                 */
/* ════════════════════════════════════════════════════════════ */

export function AutonomousAnalysisModal() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");

  const {
    analysis,
    detections,
    totalFrames,
    anomalyFrames,
    totalElapsedMs,
    phasesCompleted,
    log,
    analysisModalOpen,
    closeAnalysisModal,
  } = useAutonomousStore();

  const close = useCallback(
    () => closeAnalysisModal(),
    [closeAnalysisModal],
  );

  /* ── Computed metrics ─────────────────────────────────── */
  const metrics = useMemo(() => {
    const fps =
      totalFrames > 0 && totalElapsedMs > 0
        ? totalFrames / (totalElapsedMs / 1000)
        : 0;
    const anomalyRate =
      totalFrames > 0 ? (anomalyFrames / totalFrames) * 100 : 0;
    const confidences = detections.map((d) => d.confidence);
    const avgConf =
      confidences.length > 0
        ? (confidences.reduce((a, b) => a + b, 0) / confidences.length) * 100
        : 0;
    const maxConf =
      confidences.length > 0 ? Math.max(...confidences) * 100 : 0;
    const minConf =
      confidences.length > 0 ? Math.min(...confidences) * 100 : 0;
    const uniqueClasses = new Set(detections.map((d) => d.class_name)).size;
    const detWithBbox = detections.filter((d) => d.bbox).length;
    const avgBboxArea =
      detections
        .filter((d) => d.bbox)
        .reduce((sum, d) => {
          const w = d.bbox!.x2 - d.bbox!.x1;
          const h = d.bbox!.y2 - d.bbox!.y1;
          return sum + w * h;
        }, 0) / (detWithBbox || 1);

    // Phase durations
    const phaseDurations: Record<string, number> = {};
    const phaseStarts: Record<string, number> = {};
    for (const entry of log) {
      if (entry.phase === "complete") continue;
      if (!phaseStarts[entry.phase])
        phaseStarts[entry.phase] = entry.ts;
      phaseDurations[entry.phase] =
        (entry.ts - phaseStarts[entry.phase]) / 1000;
    }

    return {
      fps: fps.toFixed(1),
      anomalyRate: anomalyRate.toFixed(1),
      avgConf: avgConf.toFixed(1),
      maxConf: maxConf.toFixed(1),
      minConf: minConf.toFixed(1),
      uniqueClasses,
      detWithBbox,
      avgBboxArea: avgBboxArea.toFixed(0),
      phaseDurations,
    };
  }, [detections, totalFrames, anomalyFrames, totalElapsedMs, log]);

  if (!analysisModalOpen || !analysis) return null;

  const riskColor = RISK_COLORS[analysis.risk_level] || RISK_COLORS.MEDIUM;
  const riskScore = analysis.risk_analysis.risk_score ?? 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm"
      onClick={close}
    >
      <div
        className="relative flex max-h-[94vh] w-[1100px] flex-col overflow-hidden rounded-2xl border border-orange-200/50 bg-stone-100 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* ── Header ───────────────────────────────────────── */}
        <div className="shrink-0 border-b border-orange-200/40 bg-stone-300/95 backdrop-blur">
          {/* Title row */}
          <div className="flex items-center justify-between px-6 pt-4 pb-2">
            <div className="flex items-center gap-3">
              <div
                className="rounded-lg p-2"
                style={{ background: `${riskColor}20` }}
              >
                <ShieldAlert
                  className="h-5 w-5"
                  style={{ color: riskColor }}
                />
              </div>
              <div>
                <h2 className="text-lg font-bold text-stone-900">
                  Autonomous Analysis Report
                </h2>
                <p className="text-xs text-stone-400">
                  {phasesCompleted.length} phases &middot; {totalFrames} frames
                  &middot; {(totalElapsedMs / 1000).toFixed(1)}s elapsed
                </p>
              </div>
            </div>
            <div className="flex items-center gap-3">
              <span
                className="rounded-full px-3 py-1 text-xs font-bold"
                style={{
                  background: `${riskColor}20`,
                  color: riskColor,
                }}
              >
                {analysis.risk_level} RISK
              </span>
              <button
                onClick={close}
                title="Close"
                className="rounded-lg p-1.5 text-stone-400 transition hover:bg-orange-50 hover:text-stone-800"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
          </div>

          {/* KPI Strip */}
          <div className="grid grid-cols-8 gap-2 px-6 pb-3">
            {(
              [
                { label: "Risk Score", value: riskScore, color: riskColor },
                {
                  label: "Detections",
                  value: detections.length,
                  color: "#ef4444",
                },
                {
                  label: "Anomaly Rate",
                  value: `${metrics.anomalyRate}%`,
                  color: "#f97316",
                },
                {
                  label: "Avg Confidence",
                  value: `${metrics.avgConf}%`,
                  color: "#3b82f6",
                },
                {
                  label: "Classes",
                  value: metrics.uniqueClasses,
                  color: "#ea7e30",
                },
                {
                  label: "Frames",
                  value: totalFrames,
                  color: "#14b8a6",
                },
                { label: "FPS", value: metrics.fps, color: "#f59e0b" },
                {
                  label: "Duration",
                  value: `${(totalElapsedMs / 1000).toFixed(1)}s`,
                  color: "#ec4899",
                },
              ] as const
            ).map(({ label, value, color: c }) => (
              <div
                key={label}
                className="rounded-md border border-orange-200/30 bg-orange-100/40 px-2 py-1.5 text-center"
              >
                <p className="text-xs font-bold" style={{ color: c }}>
                  {value}
                </p>
                <p className="text-[8px] text-stone-500">{label}</p>
              </div>
            ))}
          </div>

          {/* Tab bar */}
          <div className="flex gap-1 px-6">
            {TABS.map(({ id, label, icon: TabIcon }) => (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={clsx(
                  "flex items-center gap-1.5 rounded-t-lg px-4 py-2 text-xs font-medium transition",
                  activeTab === id
                    ? "border-b-2 border-orange-500 bg-orange-50 text-stone-900"
                    : "text-stone-500 hover:bg-orange-100/50 hover:text-stone-700",
                )}
              >
                <TabIcon className="h-3.5 w-3.5" /> {label}
              </button>
            ))}
          </div>
        </div>

        {/* ── Tab Content ──────────────────────────────────── */}
        <div className="flex-1 overflow-y-auto p-6 scrollbar-thin scrollbar-track-stone-900 scrollbar-thumb-stone-700">
          <div className="space-y-4">
            {/* ═══════════════════════════════════════════════ */}
            {/*  OVERVIEW TAB                                   */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "overview" && (
              <>
                {/* Executive Summary */}
                <Section
                  title="Executive Summary"
                  icon={FileWarning}
                  color="text-orange-600"
                >
                  <p className="text-sm leading-relaxed text-stone-700">
                    {analysis.summary}
                  </p>
                  {analysis.anomaly_description &&
                    analysis.anomaly_description !== analysis.summary && (
                      <p className="mt-2 text-xs italic text-stone-400">
                        {analysis.anomaly_description}
                      </p>
                    )}
                </Section>

                {/* 2-col: Risk Gauge + Class Pie */}
                <div className="grid grid-cols-2 gap-4">
                  <Section
                    title="Risk Score"
                    icon={Shield}
                    color="text-amber-600"
                  >
                    <RiskGauge
                      score={riskScore}
                      level={analysis.risk_level}
                      size="large"
                    />
                    <div className="mt-3 grid grid-cols-3 gap-2 text-center">
                      {(
                        [
                          [
                            "Escalation",
                            analysis.risk_analysis
                              .likelihood_of_escalation,
                          ],
                          [
                            "Severity",
                            analysis.risk_analysis.impact_severity,
                          ],
                          ["Score", `${riskScore}/100`],
                        ] as const
                      ).map(([k, v]) => (
                        <div
                          key={k}
                          className="rounded bg-orange-100/40 px-2 py-1"
                        >
                          <p className="text-[9px] text-stone-500">{k}</p>
                          <p className="text-xs font-bold capitalize text-stone-800">
                            {v || "\u2014"}
                          </p>
                        </div>
                      ))}
                    </div>
                  </Section>
                  <Section
                    title="Detection Classes"
                    icon={Target}
                    color="text-orange-600"
                  >
                    <ClassChart detections={detections} />
                  </Section>
                </div>

                {/* Anomaly Timeline full width */}
                <Section
                  title="Anomaly Timeline"
                  icon={Activity}
                  color="text-red-400"
                >
                  <TimelineChart
                    detections={detections}
                    totalFrames={totalFrames}
                  />
                </Section>

                {/* Situational Context */}
                {analysis.situational_context && (
                  <Section
                    title="Situational Context"
                    icon={MapPin}
                    color="text-yellow-600"
                  >
                    <div className="grid grid-cols-2 gap-3">
                      {analysis.situational_context.scene_description && (
                        <div className="rounded-lg border border-yellow-500/20 bg-yellow-500/5 p-3">
                          <h4 className="mb-1 text-xs font-bold text-yellow-600">
                            Scene
                          </h4>
                          <p className="text-[11px] leading-relaxed text-stone-700">
                            {
                              analysis.situational_context
                                .scene_description
                            }
                          </p>
                        </div>
                      )}
                      {analysis.situational_context
                        .anomaly_behaviour && (
                        <div className="rounded-lg border border-orange-500/20 bg-orange-500/5 p-3">
                          <h4 className="mb-1 text-xs font-bold text-orange-600">
                            Anomaly Behaviour
                          </h4>
                          <p className="text-[11px] leading-relaxed text-stone-700">
                            {
                              analysis.situational_context
                                .anomaly_behaviour
                            }
                          </p>
                        </div>
                      )}
                    </div>
                    {analysis.situational_context
                      .environmental_factors &&
                      analysis.situational_context.environmental_factors
                        .length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1.5">
                          {analysis.situational_context.environmental_factors.map(
                            (f, i) => (
                              <span
                                key={i}
                                className="inline-flex items-center gap-1 rounded-full border border-yellow-500/20 bg-yellow-500/10 px-2.5 py-0.5 text-[11px] font-medium text-yellow-600"
                              >
                                <Wind className="h-3 w-3" /> {f}
                              </span>
                            ),
                          )}
                        </div>
                      )}
                    {analysis.situational_context
                      .critical_observations &&
                      analysis.situational_context.critical_observations
                        .length > 0 && (
                        <div className="mt-2 space-y-1">
                          {analysis.situational_context.critical_observations.map(
                            (o, i) => (
                              <div
                                key={i}
                                className="flex items-start gap-2 text-[11px] text-stone-700"
                              >
                                <Eye className="mt-0.5 h-3 w-3 shrink-0 text-yellow-600" />{" "}
                                {o}
                              </div>
                            ),
                          )}
                        </div>
                      )}
                  </Section>
                )}

                {/* Quick Detection Stats */}
                <div className="grid grid-cols-4 gap-3">
                  <MetricCard
                    label="Max Confidence"
                    value={`${metrics.maxConf}%`}
                    icon={Gauge}
                    color="text-amber-600"
                  />
                  <MetricCard
                    label="Min Confidence"
                    value={`${metrics.minConf}%`}
                    icon={Gauge}
                    color="text-amber-600"
                  />
                  <MetricCard
                    label="With Bbox"
                    value={metrics.detWithBbox}
                    icon={Crosshair}
                    color="text-orange-600"
                  />
                  <MetricCard
                    label="Avg Bbox Area"
                    value={`${metrics.avgBboxArea}px\u00B2`}
                    icon={Grid3X3}
                    color="text-orange-600"
                  />
                </div>
              </>
            )}

            {/* ═══════════════════════════════════════════════ */}
            {/*  RISK & SAFETY TAB                              */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "risk" && (
              <>
                {/* Risk Gauge + Radar side by side */}
                <div className="grid grid-cols-2 gap-4">
                  <Section
                    title="Risk Score"
                    icon={Shield}
                    color="text-amber-600"
                  >
                    <RiskGauge
                      score={riskScore}
                      level={analysis.risk_level}
                      size="large"
                    />
                    <div className="mt-3 space-y-2">
                      {(
                        [
                          [
                            "Escalation Likelihood",
                            analysis.risk_analysis
                              .likelihood_of_escalation,
                          ],
                          [
                            "Impact Severity",
                            analysis.risk_analysis.impact_severity,
                          ],
                          [
                            "Escalation Potential",
                            analysis.risk_analysis
                              .escalation_potential,
                          ],
                        ] as const
                      ).map(
                        ([label, val]) =>
                          val && (
                            <div
                              key={label}
                              className="flex items-center justify-between rounded bg-orange-100/40 px-3 py-1.5"
                            >
                              <span className="text-xs text-stone-400">
                                {label}
                              </span>
                              <span className="text-xs font-medium capitalize text-stone-800">
                                {val}
                              </span>
                            </div>
                          ),
                      )}
                      {analysis.risk_analysis.affected_areas &&
                        analysis.risk_analysis.affected_areas.length >
                          0 && (
                          <div className="flex flex-wrap gap-1.5 pt-1">
                            {analysis.risk_analysis.affected_areas.map(
                              (area) => (
                                <span
                                  key={area}
                                  className="rounded-full border border-amber-500/20 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-600"
                                >
                                  {area}
                                </span>
                              ),
                            )}
                          </div>
                        )}
                    </div>
                  </Section>
                  <Section
                    title="Risk Dimension Analysis"
                    icon={ShieldAlert}
                    color="text-amber-600"
                  >
                    <RiskRadar analysis={analysis} />
                  </Section>
                </div>

                {/* Confidence Assessment */}
                {analysis.risk_analysis.confidence_assessment && (
                  <Section
                    title="Detection Confidence Assessment"
                    icon={Eye}
                    color="text-orange-600"
                  >
                    <p className="text-sm leading-relaxed text-stone-700">
                      {analysis.risk_analysis.confidence_assessment}
                    </p>
                    {analysis.risk_analysis
                      .industry_standards_referenced &&
                      analysis.risk_analysis
                        .industry_standards_referenced.length > 0 && (
                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {analysis.risk_analysis.industry_standards_referenced.map(
                            (std) => (
                              <span
                                key={std}
                                className="rounded-full border border-orange-500/20 bg-orange-500/10 px-2.5 py-0.5 text-[11px] font-medium text-orange-600"
                              >
                                {std}
                              </span>
                            ),
                          )}
                        </div>
                      )}
                  </Section>
                )}

                {/* Chain of Thought */}
                <Section
                  title="Chain of Thought"
                  icon={Brain}
                  color="text-orange-600"
                >
                  <ol className="space-y-2">
                    {analysis.chain_of_thought.map((step, i) => (
                      <li key={i} className="flex items-start gap-2">
                        <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-orange-500/20 text-[10px] font-bold text-orange-600">
                          {i + 1}
                        </span>
                        <p className="text-sm leading-relaxed text-stone-700">
                          {step}
                        </p>
                      </li>
                    ))}
                  </ol>
                </Section>

                {/* Predictive Assessment */}
                {analysis.predictive_assessment && (
                  <Section
                    title="Predictive Consequence Assessment"
                    icon={Timer}
                    color="text-orange-600"
                  >
                    <div className="space-y-3">
                      <div className="grid grid-cols-3 gap-3">
                        {(
                          [
                            [
                              "T + 5 min",
                              analysis.predictive_assessment
                                .t_plus_5min,
                              "border-yellow-500/30 bg-yellow-500/5",
                              "text-yellow-600",
                            ],
                            [
                              "T + 30 min",
                              analysis.predictive_assessment
                                .t_plus_30min,
                              "border-orange-500/30 bg-orange-500/5",
                              "text-orange-600",
                            ],
                            [
                              "T + 1 hour",
                              analysis.predictive_assessment
                                .t_plus_1hr,
                              "border-red-500/30 bg-red-500/5",
                              "text-red-400",
                            ],
                          ] as const
                        ).map(
                          ([label, val, style, textColor]) =>
                            val && (
                              <div
                                key={label}
                                className={clsx(
                                  "rounded-lg border p-3",
                                  style,
                                )}
                              >
                                <h4
                                  className={clsx(
                                    "mb-1.5 text-xs font-bold",
                                    textColor,
                                  )}
                                >
                                  {label}
                                </h4>
                                <p className="text-[11px] leading-relaxed text-stone-400">
                                  {val}
                                </p>
                              </div>
                            ),
                        )}
                      </div>
                      <div className="grid grid-cols-2 gap-3">
                        {analysis.predictive_assessment
                          .worst_case_scenario && (
                          <div className="rounded-lg border border-red-500/20 bg-red-500/5 p-3">
                            <h4 className="mb-1 flex items-center gap-1.5 text-xs font-bold text-red-400">
                              <Flame className="h-3.5 w-3.5" />{" "}
                              Worst-Case Scenario
                            </h4>
                            <p className="text-sm leading-relaxed text-stone-700">
                              {
                                analysis.predictive_assessment
                                  .worst_case_scenario
                              }
                            </p>
                          </div>
                        )}
                        {analysis.predictive_assessment
                          .intervention_window && (
                          <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-3">
                            <h4 className="mb-1 flex items-center gap-1.5 text-xs font-bold text-amber-600">
                              <Clock className="h-3.5 w-3.5" />{" "}
                              Intervention Window
                            </h4>
                            <p className="text-sm text-stone-700">
                              {
                                analysis.predictive_assessment
                                  .intervention_window
                              }
                            </p>
                          </div>
                        )}
                      </div>
                    </div>
                  </Section>
                )}
              </>
            )}

            {/* ═══════════════════════════════════════════════ */}
            {/*  IMPACT & RESPONSE TAB                          */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "impact" && (
              <>
                {/* Impact Analysis */}
                <Section
                  title="Impact Analysis"
                  icon={TrendingUp}
                  color="text-red-400"
                >
                  <div className="space-y-3">
                    {analysis.impact_analysis.immediate_impact && (
                      <div className="rounded-lg border border-red-500/20 bg-red-500/5 p-3">
                        <h4 className="mb-1 text-xs font-bold text-red-400">
                          Immediate Impact
                        </h4>
                        <p className="text-sm text-stone-700">
                          {analysis.impact_analysis.immediate_impact}
                        </p>
                      </div>
                    )}
                    {analysis.impact_analysis.cascading_effects &&
                      analysis.impact_analysis.cascading_effects.length >
                        0 && (
                        <div>
                          <h4 className="mb-1.5 text-xs font-semibold text-stone-400">
                            Cascading Effects
                          </h4>
                          <div className="space-y-1.5">
                            {analysis.impact_analysis.cascading_effects.map(
                              (e, i) => (
                                <div
                                  key={i}
                                  className="flex items-start gap-2 rounded-lg border border-red-500/10 bg-orange-100 p-2.5"
                                >
                                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-red-500/20 text-[9px] font-bold text-red-400">
                                    {i + 1}
                                  </span>
                                  <p className="text-sm text-stone-700">
                                    {e}
                                  </p>
                                </div>
                              ),
                            )}
                          </div>
                        </div>
                      )}
                  </div>
                </Section>

                {/* Operational Response */}
                {analysis.operational_response && (
                  <Section
                    title="Operational Response Protocol"
                    icon={Siren}
                    color="text-rose-400"
                  >
                    <div className="space-y-3">
                      {analysis.operational_response
                        .immediate_actions &&
                        analysis.operational_response.immediate_actions
                          .length > 0 && (
                          <div>
                            <h4 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-stone-400">
                              <Zap className="h-3 w-3 text-rose-400" />{" "}
                              Immediate Actions
                            </h4>
                            <ol className="space-y-1.5">
                              {analysis.operational_response.immediate_actions.map(
                                (a, i) => (
                                  <li
                                    key={i}
                                    className="flex items-start gap-2 rounded-lg border border-rose-500/10 bg-orange-100 p-2.5"
                                  >
                                    <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-rose-500/20 text-[9px] font-bold text-rose-400">
                                      {i + 1}
                                    </span>
                                    <span className="text-sm text-stone-700">
                                      {a}
                                    </span>
                                  </li>
                                ),
                              )}
                            </ol>
                          </div>
                        )}
                      <div className="grid grid-cols-2 gap-3">
                        {analysis.operational_response
                          .resource_requirements &&
                          analysis.operational_response
                            .resource_requirements.length > 0 && (
                            <div className="rounded-lg border border-orange-200/40 bg-orange-100 p-3">
                              <h4 className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-amber-600">
                                <Package className="h-3 w-3" />{" "}
                                Resource Requirements
                              </h4>
                              <div className="flex flex-wrap gap-1.5">
                                {analysis.operational_response.resource_requirements.map(
                                  (r, i) => (
                                    <span
                                      key={i}
                                      className="rounded-full border border-amber-500/20 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-medium text-amber-600"
                                    >
                                      {r}
                                    </span>
                                  ),
                                )}
                              </div>
                            </div>
                          )}
                        {analysis.operational_response
                          .containment_strategy && (
                          <div className="rounded-lg border border-orange-200/40 bg-orange-100 p-3">
                            <h4 className="mb-1 flex items-center gap-1.5 text-xs font-bold text-orange-600">
                              <ShieldHalf className="h-3.5 w-3.5" />{" "}
                              Containment Strategy
                            </h4>
                            <p className="text-sm leading-relaxed text-stone-700">
                              {
                                analysis.operational_response
                                  .containment_strategy
                              }
                            </p>
                          </div>
                        )}
                      </div>
                      {analysis.operational_response
                        .notification_chain &&
                        analysis.operational_response
                          .notification_chain.length > 0 && (
                          <div>
                            <h4 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-stone-400">
                              <Phone className="h-3 w-3 text-orange-600" />{" "}
                              Notification Chain
                            </h4>
                            <div className="flex flex-wrap items-center gap-1.5">
                              {analysis.operational_response.notification_chain.map(
                                (n, i) => (
                                  <span
                                    key={i}
                                    className="flex items-center gap-1.5"
                                  >
                                    {i > 0 && (
                                      <ChevronRight className="h-3 w-3 text-stone-400" />
                                    )}
                                    <span className="inline-flex items-center gap-1 rounded-full border border-orange-500/20 bg-orange-500/10 px-2.5 py-0.5 text-[11px] font-medium text-orange-600">
                                      <Users className="h-3 w-3" />{" "}
                                      {n}
                                    </span>
                                  </span>
                                ),
                              )}
                            </div>
                          </div>
                        )}
                    </div>
                  </Section>
                )}

                {/* Mitigation & Recommendations */}
                <div className="grid grid-cols-2 gap-4">
                  {analysis.impact_analysis.mitigation_actions &&
                    analysis.impact_analysis.mitigation_actions.length >
                      0 && (
                      <Section
                        title="Mitigation Actions"
                        icon={CheckCircle2}
                        color="text-amber-600"
                      >
                        <ul className="space-y-1.5">
                          {analysis.impact_analysis.mitigation_actions.map(
                            (a, i) => (
                              <li
                                key={i}
                                className="flex items-start gap-2 text-sm text-stone-700"
                              >
                                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />{" "}
                                {a}
                              </li>
                            ),
                          )}
                        </ul>
                      </Section>
                    )}
                  {analysis.impact_analysis
                    .long_term_recommendations &&
                    analysis.impact_analysis.long_term_recommendations
                      .length > 0 && (
                      <Section
                        title="Long-term Recommendations"
                        icon={ShieldCheck}
                        color="text-orange-600"
                      >
                        <ul className="space-y-1.5">
                          {analysis.impact_analysis.long_term_recommendations.map(
                            (r, i) => (
                              <li
                                key={i}
                                className="flex items-start gap-2 text-sm text-stone-700"
                              >
                                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-orange-600" />{" "}
                                {r}
                              </li>
                            ),
                          )}
                        </ul>
                      </Section>
                    )}
                </div>
              </>
            )}

            {/* ═══════════════════════════════════════════════ */}
            {/*  ANALYTICS TAB                                  */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "analytics" && (
              <>
                {/* Quick stats row */}
                <div className="grid grid-cols-6 gap-2">
                  <MetricCard
                    label="Total Detections"
                    value={detections.length}
                    icon={Target}
                    color="text-red-400"
                  />
                  <MetricCard
                    label="Anomaly Rate"
                    value={`${metrics.anomalyRate}%`}
                    icon={Percent}
                    color="text-orange-600"
                  />
                  <MetricCard
                    label="Avg Confidence"
                    value={`${metrics.avgConf}%`}
                    icon={Gauge}
                    color="text-orange-600"
                  />
                  <MetricCard
                    label="Max Confidence"
                    value={`${metrics.maxConf}%`}
                    icon={Gauge}
                    color="text-amber-600"
                  />
                  <MetricCard
                    label="Classes"
                    value={metrics.uniqueClasses}
                    icon={Layers}
                    color="text-orange-600"
                  />
                  <MetricCard
                    label="FPS"
                    value={metrics.fps}
                    icon={Zap}
                    color="text-amber-600"
                  />
                </div>

                {/* 2x2 main charts */}
                <div className="grid grid-cols-2 gap-4">
                  <Section
                    title="Confidence Distribution"
                    icon={BarChart3}
                    color="text-amber-600"
                  >
                    <ConfidenceChart detections={detections} />
                  </Section>
                  <Section
                    title="Detection Classes"
                    icon={Target}
                    color="text-orange-600"
                  >
                    <ClassChart detections={detections} />
                  </Section>
                  <Section
                    title="Anomaly Timeline"
                    icon={Activity}
                    color="text-red-400"
                  >
                    <TimelineChart
                      detections={detections}
                      totalFrames={totalFrames}
                    />
                  </Section>
                  <Section
                    title="Confidence by Class"
                    icon={Layers}
                    color="text-orange-600"
                  >
                    <ConfidenceByClassChart detections={detections} />
                  </Section>
                </div>

                {/* Full-width detection density */}
                <Section
                  title="Detection Density & Confidence Trend"
                  icon={TrendingUp}
                  color="text-red-400"
                >
                  <DetectionDensityChart
                    detections={detections}
                    totalFrames={totalFrames}
                  />
                </Section>

                {/* Spatial + Bbox size */}
                <div className="grid grid-cols-2 gap-4">
                  <Section
                    title="Spatial Distribution"
                    icon={Crosshair}
                    color="text-yellow-600"
                  >
                    <SpatialDistributionChart detections={detections} />
                  </Section>
                  <Section
                    title="Bounding Box Dimensions"
                    icon={Grid3X3}
                    color="text-amber-600"
                  >
                    <BboxSizeChart detections={detections} />
                  </Section>
                </div>

                {/* Phase timing */}
                <Section
                  title="Phase Execution Timing"
                  icon={Clock}
                  color="text-orange-600"
                >
                  <PhaseTimingChart log={log} />
                </Section>

                {/* Detection Table */}
                {detections.length > 0 && (
                  <Section
                    title="Detection Log"
                    icon={Hash}
                    color="text-stone-400"
                  >
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px]">
                        <thead>
                          <tr className="border-b border-orange-200/40 text-left">
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              #
                            </th>
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              Frame
                            </th>
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              Class
                            </th>
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              Confidence
                            </th>
                            <th className="pb-2 pr-3 font-semibold text-stone-400">
                              Bbox
                            </th>
                            <th className="pb-2 font-semibold text-stone-400">
                              Source
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          {detections.slice(0, 25).map((d, i) => (
                            <tr
                              key={i}
                              className="border-b border-stone-200/40"
                            >
                              <td className="py-1.5 pr-3 tabular-nums text-stone-500">
                                {i + 1}
                              </td>
                              <td className="py-1.5 pr-3 tabular-nums text-stone-700">
                                {d.frame_index}
                              </td>
                              <td className="py-1.5 pr-3">
                                <span className="rounded-full border border-orange-200/40 bg-orange-50 px-2 py-0.5 text-[10px] text-stone-700">
                                  {d.class_name}
                                </span>
                              </td>
                              <td className="py-1.5 pr-3 tabular-nums">
                                <span
                                  className={clsx(
                                    "font-medium",
                                    d.confidence > 0.7
                                      ? "text-amber-600"
                                      : d.confidence > 0.4
                                        ? "text-amber-600"
                                        : "text-red-400",
                                  )}
                                >
                                  {(d.confidence * 100).toFixed(1)}%
                                </span>
                              </td>
                              <td className="py-1.5 pr-3 tabular-nums text-stone-500">
                                {d.bbox
                                  ? `${d.bbox.x1.toFixed(0)},${d.bbox.y1.toFixed(0)} \u2192 ${d.bbox.x2.toFixed(0)},${d.bbox.y2.toFixed(0)}`
                                  : "\u2014"}
                              </td>
                              <td className="py-1.5 text-stone-500">
                                {d.source}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      {detections.length > 25 && (
                        <p className="mt-2 text-[10px] text-stone-500">
                          Showing 25 of {detections.length} detections
                        </p>
                      )}
                    </div>
                  </Section>
                )}
              </>
            )}

            {/* ═══════════════════════════════════════════════ */}
            {/*  TIMELINE TAB                                   */}
            {/* ═══════════════════════════════════════════════ */}
            {activeTab === "timeline" && (
              <>
                {/* Phase Timing Chart */}
                <Section
                  title="Phase Execution Timing"
                  icon={Clock}
                  color="text-orange-600"
                >
                  <PhaseTimingChart log={log} />
                </Section>

                {/* Phase Summary Cards */}
                <div className="grid grid-cols-3 gap-3">
                  {phasesCompleted.map((phase) => {
                    const dur = metrics.phaseDurations[phase];
                    return (
                      <div
                        key={phase}
                        className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-3"
                      >
                        <div className="flex items-center justify-between">
                          <h4 className="text-xs font-bold capitalize text-amber-600">
                            {phase}
                          </h4>
                          <CheckCircle2 className="h-3.5 w-3.5 text-amber-600" />
                        </div>
                        <p className="mt-1 text-lg font-bold text-stone-900">
                          {dur ? `${dur.toFixed(1)}s` : "\u2014"}
                        </p>
                        <p className="text-[9px] text-stone-500">
                          completed
                        </p>
                      </div>
                    );
                  })}
                </div>

                {/* Activity Log */}
                <Section
                  title="Activity Log"
                  icon={Activity}
                  color="text-stone-400"
                >
                  <div className="max-h-[400px] space-y-1 overflow-y-auto">
                    {log.map((entry, i) => {
                      const time = new Date(
                        entry.ts,
                      ).toLocaleTimeString();
                      const phaseIndex = [
                        "plan",
                        "scout",
                        "acquire",
                        "detect",
                        "analyse",
                        "cleanup",
                        "complete",
                      ].indexOf(entry.phase);
                      return (
                        <div
                          key={i}
                          className="flex items-start gap-3 rounded border-l-2 border-orange-200/40 bg-orange-50 px-3 py-1.5"
                          style={{
                            borderLeftColor:
                              CHART_PALETTE[
                                phaseIndex >= 0
                                  ? phaseIndex %
                                    CHART_PALETTE.length
                                  : 0
                              ],
                          }}
                        >
                          <span className="shrink-0 text-[9px] tabular-nums text-stone-500">
                            {time}
                          </span>
                          <span className="shrink-0 rounded bg-orange-50 px-1.5 py-0.5 text-[9px] font-bold uppercase text-stone-400">
                            {entry.phase}
                          </span>
                          <span className="text-[11px] text-stone-700">
                            {entry.message}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </Section>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
