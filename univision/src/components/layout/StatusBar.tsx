import { useGraphStore } from "../../store/graphStore";
import { useModelStore } from "../../store/modelStore";
import { useEffect, useRef, useState } from "react";
import { Box, Cpu } from "lucide-react";
import { fetchHealth } from "../../services/api";
import type { HealthResponse } from "../../types/api";

function formatUptime(secs: number): string {
  if (!Number.isFinite(secs) || secs < 0) return "0s";
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  const s = Math.floor(secs % 60);
  return `${h > 0 ? `${h}h ` : ""}${m}m ${s}s`;
}

/** Poll /health every 5s. Tracks reachability so we can show a real
 *  "Connected/Offline" indicator instead of an always-green stub. */
function useLiveHealth() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [reachable, setReachable] = useState<boolean>(false);
  const [tickedUptime, setTickedUptime] = useState<number>(0);
  const baseRef = useRef<{ uptime: number; ts: number } | null>(null);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const h = await fetchHealth();
        if (cancelled) return;
        setHealth(h);
        setReachable(true);
        if (typeof h.uptime_seconds === "number") {
          baseRef.current = { uptime: h.uptime_seconds, ts: Date.now() / 1000 };
          setTickedUptime(h.uptime_seconds);
        }
      } catch {
        if (!cancelled) setReachable(false);
      }
    };
    poll();
    const id = setInterval(poll, 5000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  // Smooth 1s tick between /health polls so the uptime counter never freezes.
  useEffect(() => {
    const id = setInterval(() => {
      if (baseRef.current) {
        const drift = Date.now() / 1000 - baseRef.current.ts;
        setTickedUptime(baseRef.current.uptime + drift);
      }
    }, 1000);
    return () => clearInterval(id);
  }, []);

  return { health, reachable, uptime: tickedUptime };
}

export function StatusBar() {
  const blocks = useGraphStore((s) => s.blocks);
  const connections = useGraphStore((s) => s.connections);
  const executionStates = useGraphStore((s) => s.executionStates);
  const activeModel = useModelStore((s) => s.activeModel);
  const { health, reachable, uptime } = useLiveHealth();

  const runningCount = Object.values(executionStates).filter((s) => s === "running").length;
  const successCount = Object.values(executionStates).filter((s) => s === "success").length;
  const errorCount = Object.values(executionStates).filter((s) => s === "error").length;

  const modelLabel =
    activeModel ?? health?.ollama_model ?? "Qwen 3.5";

  // Real GPU memory if available, otherwise fall back gracefully.
  const vramLabel = (() => {
    if (health?.gpu_available && health.gpu_used_mb && health.gpu_total_mb) {
      const usedGb = (health.gpu_used_mb / 1024).toFixed(1);
      const totalGb = (health.gpu_total_mb / 1024).toFixed(1);
      return `${usedGb} / ${totalGb} GB`;
    }
    return "CPU";
  })();

  const ollamaOk = health?.ollama_reachable ?? false;
  const connectedDot = reachable && ollamaOk
    ? "bg-yellow-300 animate-pulse"
    : reachable
      ? "bg-amber-200"
      : "bg-red-400";
  const connectedLabel = !reachable
    ? "Offline"
    : ollamaOk
      ? "Connected"
      : "Backend up · LLM unreachable";

  return (
    <footer className="flex h-7 shrink-0 items-center gap-3 border-t border-orange-300 bg-orange-500 px-4 text-[10px] font-medium text-white select-none">
      <div className="flex items-center gap-1" title="Nodes · Edges">
        <Box size={10} className="text-white/70" />
        <span className="tabular-nums">{blocks.length} nodes</span>
        <span className="text-white/50 mx-0.5">·</span>
        <span className="tabular-nums">{connections.length} edges</span>
      </div>

      <div className="h-3 w-px bg-white/30" />

      {runningCount > 0 && (
        <span className="text-yellow-200">{runningCount} running</span>
      )}
      {successCount > 0 && (
        <span className="text-yellow-200">{successCount} done</span>
      )}
      {errorCount > 0 && (
        <span className="text-red-100 font-medium">{errorCount} failed</span>
      )}

      <div className="flex-1" />

      <div className="flex items-center gap-1" title={`Active LLM · ${health?.ollama_base_url ?? ""}`}>
        <Cpu size={10} className="text-white/70" />
        <span className="text-yellow-200 font-bold">{modelLabel}</span>
      </div>

      <div className="h-3 w-px bg-white/30" />

      <span
        className="tabular-nums"
        title={health?.gpu_name ? `GPU · ${health.gpu_name}` : "VRAM"}
      >
        {vramLabel}
      </span>

      <div className="h-3 w-px bg-white/30" />

      <span className="tabular-nums" title="Server uptime">{formatUptime(uptime)}</span>

      <div className="h-3 w-px bg-white/30" />

      <div className="flex items-center gap-1" title={connectedLabel}>
        <span className={`h-1.5 w-1.5 rounded-full ${connectedDot}`} />
        <span className="text-white/90">{connectedLabel}</span>
      </div>
    </footer>
  );
}
