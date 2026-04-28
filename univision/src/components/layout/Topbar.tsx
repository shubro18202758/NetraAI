import { useState, useMemo, useEffect } from "react";
import { Sparkles, Save, Play, Square, CheckCircle, Loader2, Download, Upload, Zap } from "lucide-react";
import { PipelineStatus } from "../status/PipelineStatus";
import { getCurrentGraph } from "../../store/graphStore";
import { useGraphStore } from "../../store/graphStore";
import { saveGraph } from "../../lib/graphSerializer";
import { listUploads, stopAllProcessing } from "../../services/api";
import { useToastStore } from "../../store/toastStore";
import { useKeyboardShortcuts } from "../../hooks/useKeyboardShortcuts";
import { exportPipelineJson, importPipelineJson } from "../../lib/pipelineIO";
import { useModelStore } from "../../store/modelStore";
import { useUiStore } from "../../store/uiStore";
import { useAutonomousStore } from "../../store/autonomousStore";
import { useComposeStore } from "../../store/composeStore";
import type { WorkflowContext } from "../../types/api";

function Breadcrumb() {
  const projectName = useGraphStore((s) => s.projectName);
  const blockCount = useGraphStore((s) => s.blocks.length);
  return (
    <div className="hidden lg:flex items-center gap-1.5 ml-2 pl-2 border-l border-white/30">
      <span className="text-[10px] text-white/80">{projectName}</span>
      <span className="text-[10px] text-white/50">/</span>
      <span className="text-[10px] text-white/80">{blockCount} nodes</span>
    </div>
  );
}

export function Topbar() {
  const [saving, setSaving] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [saveOk, setSaveOk] = useState(false);
  const [pipelineRunning, setPipelineRunning] = useState(false);
  const addToast = useToastStore((s) => s.addToast);
  const setGraph = useGraphStore((s) => s.setGraph);

  const { phase, activeModel, transitioning, activateForLaunch, activateForDesign, refresh } = useModelStore();

  // Refresh model state on mount
  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleSave = async () => {
    setSaving(true);
    const graph = getCurrentGraph();
    saveGraph(graph);
    setSaveOk(true);
    setSaving(false);
    addToast("success", "Pipeline draft saved");
    setTimeout(() => setSaveOk(false), 2000);
  };

  const handleLaunch = async () => {
    setLaunching(true);
    const graph = getCurrentGraph();
    const { setBlockExecState, setAllExecStates } = useGraphStore.getState();

    // Ensure primary model is ready for pipeline processing
    await activateForLaunch();

    // Visual: mark every block queued
    setAllExecStates("queued");

    try {
      // Fetch uploaded videos — need at least one to process
      const uploads = await listUploads();

      if (uploads.length === 0) {
        addToast("warning", "No uploaded videos found — upload a video first in CAMS tab");
        setAllExecStates("queued");
        useGraphStore.getState().clearExecStates();
        setLaunching(false);
        return;
      }

      // Build workflow context from composed graph + compose prompt
      const composePrompt = useComposeStore.getState().promptHistory[0] ?? "";
      const workflowContext: WorkflowContext | undefined =
        composePrompt || graph.blocks.length > 0
          ? {
              compose_prompt: composePrompt,
              blocks: graph.blocks.map((b) => ({
                id: b.id,
                type: b.type,
                label: b.label,
                category: b.category,
                instruction: (b.config?.instruction as string) ?? "",
                config: b.config ?? {},
              })),
              connections: graph.connections.map((c) => ({
                from_block: c.source,
                to_block: c.target,
              })),
            }
          : undefined;

      // Use the compose prompt as the detection prompt, falling back to project name
      const prompt = composePrompt || graph.project.name || "Detect anomalies in this video";

      // Mark blocks as running
      for (const block of graph.blocks) {
        setBlockExecState(block.id, "running");
      }

      // ── Route through the Autonomous Pipeline ──
      // Qwen 3.5 plans → scouts → acquires resources → detects → analyses → cleans up
      const autonomousStore = useAutonomousStore.getState();

      // Start listening for WebSocket events if not already
      const unsub = autonomousStore.startListening();

      // Launch autonomous pipeline for the first uploaded video
      const sourceUrl = uploads[0].source_url;
      const jobId = await autonomousStore.start({
        prompt,
        source_url: sourceUrl,
        max_frames: 300,
        workflow_context: workflowContext,
      });

      if (!jobId) {
        unsub();
        throw new Error("Autonomous pipeline failed to start");
      }

      // Switch center panel to Autonomous Pipeline View for full transparency
      useUiStore.getState().setAutonomousMode(true);

      // Mark all blocks as success (they've been dispatched to the autonomous agent)
      for (const block of graph.blocks) {
        setBlockExecState(block.id, "success");
      }

      setPipelineRunning(true);
      addToast("info", `Autonomous pipeline launched — Qwen 3.5 is processing "${uploads[0].filename}". Full transparency view active.`);
    } catch {
      // Mark remaining non-success blocks as error
      const states = useGraphStore.getState().executionStates;
      for (const block of graph.blocks) {
        if (states[block.id] !== "success") {
          setBlockExecState(block.id, "error");
        }
      }
      addToast("warning", "Autonomous pipeline launch failed — check backend logs");
    } finally {
      setLaunching(false);
    }
  };

  const handleStop = async () => {
    // ── Stop all active processing jobs ──
    try {
      const result = await stopAllProcessing();
      addToast("info", `Stopped ${result.count} processing job(s)`);
    } catch {
      addToast("warning", "Could not stop processing — backend may be unreachable");
    }

    // Reset autonomous pipeline state if active
    const autonomousStore = useAutonomousStore.getState();
    if (autonomousStore.active || autonomousStore.jobId) {
      autonomousStore.reset();
      useUiStore.getState().setAutonomousMode(false);
    }

    // Keep primary model in ready state (single-model setup)
    await activateForDesign();
    useGraphStore.getState().clearExecStates();
    setPipelineRunning(false);
  };

  const handleExport = () => {
    const graph = getCurrentGraph();
    exportPipelineJson(graph);
    addToast("success", "Pipeline exported as JSON");
  };

  const handleImport = async () => {
    const graph = await importPipelineJson();
    if (graph) {
      setGraph(graph);
      addToast("success", `Imported "${graph.project.name}"`);
    } else {
      addToast("error", "Failed to import pipeline — invalid file");
    }
  };

  const shortcutHandlers = useMemo(
    () => ({ onSave: handleSave, onLaunch: handleLaunch, onExport: handleExport, onImport: handleImport }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );
  useKeyboardShortcuts(shortcutHandlers);

  // Model indicator config
  const modelLabel = activeModel ?? "Manual Mode";
  const modelColor = activeModel ? "violet" : "emerald";

  return (
    <header className="flex h-12 items-center justify-between border-b border-orange-600 bg-gradient-to-r from-orange-500 via-yellow-500 to-amber-500 px-5 shadow-md shadow-orange-500/20">
      <div className="flex items-center gap-3">
        <div className="flex h-7 w-7 items-center justify-center rounded-md bg-yellow-400 text-black shadow-sm shadow-yellow-400/40">
          <Sparkles size={14} />
        </div>
        <span className="text-[13px] font-bold tracking-tight text-white">UniVision</span>
        {/* Breadcrumb */}
        <Breadcrumb />
      </div>

      <div className="flex items-center gap-2.5">
        <PipelineStatus />
        {/* Active Model Indicator */}
        <div className={`flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[10px] font-medium transition-all ${
          transitioning
            ? "border-yellow-300/50 bg-yellow-400/20 text-white"
            : modelColor === "violet"
              ? "border-white/30 bg-white/15 text-white"
              : modelColor === "emerald"
                ? "border-yellow-300/40 bg-yellow-400/15 text-white"
                : "border-white/20 bg-white/10 text-white/70"
        }`}>
          {transitioning ? (
            <Loader2 size={10} className="animate-spin" />
          ) : (
            <Zap size={10} />
          )}
          {modelLabel}
        </div>
      </div>

      <div className="flex items-center gap-1">
        <button
          onClick={handleExport}
          className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-white/70 hover:bg-white/15 hover:text-white transition-colors"
          title="Export pipeline (Ctrl+Shift+E)"
        >
          <Download size={12} />
          Export
        </button>
        <button
          onClick={handleImport}
          className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-white/70 hover:bg-white/15 hover:text-white transition-colors"
          title="Import pipeline (Ctrl+Shift+I)"
        >
          <Upload size={12} />
          Import
        </button>
        <div className="mx-1 h-4 w-px bg-white/20" />
        <button
          onClick={handleSave}
          disabled={saving}
          className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-white/70 hover:bg-white/15 hover:text-white transition-colors disabled:opacity-40"
          title="Save draft (Ctrl+S)"
        >
          {saveOk ? <CheckCircle size={13} className="text-yellow-300" /> : <Save size={13} />}
          {saveOk ? "Saved" : "Save"}
        </button>
        {pipelineRunning ? (
          <button
            onClick={handleStop}
            disabled={transitioning}
            className="flex items-center gap-1 rounded-md bg-rose-600/90 px-3 py-1 text-[11px] font-medium text-white hover:bg-rose-500 transition-colors disabled:opacity-40"
            title="Stop pipeline"
          >
            {transitioning ? <Loader2 size={13} className="animate-spin" /> : <Square size={13} />}
            {transitioning ? "Stopping..." : "Stop"}
          </button>
        ) : (
          <button
            onClick={handleLaunch}
            disabled={launching || transitioning}
            className="flex items-center gap-1 rounded-md bg-yellow-400 px-3 py-1 text-[11px] font-bold text-black hover:bg-yellow-300 shadow-md shadow-yellow-400/40 transition-colors disabled:opacity-40"
            title="Launch pipeline (Ctrl+Shift+P)"
          >
            {launching ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} />}
            {launching ? "Launching..." : "Launch"}
          </button>
        )}
      </div>
    </header>
  );
}
