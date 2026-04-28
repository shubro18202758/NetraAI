import React, { useState, useRef, useEffect } from "react";
import {
  Sparkles,
  Loader2,
  X,
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Check,
  RefreshCw,
  Send,
  Pencil,
  Brain,
  Cpu,
  Network,
  ShieldCheck,
  CheckCircle2,
  Clock,
  MessageSquare,
  Zap,
  Link2,
  Code2,
} from "lucide-react";
import { useGraphStore } from "../../store/graphStore";
import {
  useComposeStore,
  type ComposePhase,
  type ReasoningStep,
  type BlockFramework,
} from "../../store/composeStore";
import { getBlockDefinition } from "../../lib/blockRegistry";
import type { ComposeBlock, ComposeConnection } from "../../services/api";
import type { GraphBlock } from "../../types/block";
import type { GraphConnection } from "../../types/connection";

// ── Topological layered layout (Sugiyama-lite) ──────────────────
const LAYER_GAP_X = 280;
const NODE_GAP_Y = 160;
const ORIGIN = { x: 80, y: 80 };

function computeLayeredLayout(
  blocks: ComposeBlock[],
  connections: ComposeConnection[],
): Record<string, { x: number; y: number }> {
  const ids = blocks.map((b) => b.id);
  const adj = new Map<string, string[]>();
  const inDeg = new Map<string, number>();
  for (const id of ids) {
    adj.set(id, []);
    inDeg.set(id, 0);
  }
  for (const c of connections) {
    adj.get(c.from_block)?.push(c.to_block);
    inDeg.set(c.to_block, (inDeg.get(c.to_block) ?? 0) + 1);
  }
  const layers: string[][] = [];
  const visited = new Set<string>();
  let frontier = ids.filter((id) => (inDeg.get(id) ?? 0) === 0);
  while (frontier.length > 0) {
    layers.push([...frontier]);
    for (const id of frontier) visited.add(id);
    const next: string[] = [];
    for (const id of frontier) {
      for (const nb of adj.get(id) ?? []) {
        const deg = (inDeg.get(nb) ?? 1) - 1;
        inDeg.set(nb, deg);
        if (deg === 0 && !visited.has(nb)) next.push(nb);
      }
    }
    frontier = next;
  }
  for (const id of ids) {
    if (!visited.has(id)) {
      if (layers.length === 0) layers.push([]);
      layers[layers.length - 1].push(id);
    }
  }
  const positions: Record<string, { x: number; y: number }> = {};
  for (let col = 0; col < layers.length; col++) {
    const layer = layers[col];
    const totalHeight = (layer.length - 1) * NODE_GAP_Y;
    const startY = ORIGIN.y + Math.max(0, (3 * NODE_GAP_Y - totalHeight) / 2);
    for (let row = 0; row < layer.length; row++) {
      positions[layer[row]] = {
        x: ORIGIN.x + col * LAYER_GAP_X,
        y: startY + row * NODE_GAP_Y,
      };
    }
  }
  return positions;
}

// ── Phase icons & labels ─────────────────────────────────────────

const PHASE_META: Record<
  string,
  { icon: React.ReactNode; label: string; color: string }
> = {
  analyzing: {
    icon: <Brain size={13} />,
    label: "Analyzing Requirements",
    color: "text-orange-600",
  },
  selecting: {
    icon: <Cpu size={13} />,
    label: "Selecting Blocks",
    color: "text-yellow-600",
  },
  designing: {
    icon: <Network size={13} />,
    label: "Designing Pipeline",
    color: "text-orange-600",
  },
  validating: {
    icon: <ShieldCheck size={13} />,
    label: "Validating DAG",
    color: "text-amber-600",
  },
  complete: {
    icon: <CheckCircle2 size={13} />,
    label: "Complete",
    color: "text-amber-600",
  },
  error: {
    icon: <AlertTriangle size={13} />,
    label: "Error",
    color: "text-red-400",
  },
};

const PHASE_ORDER: ComposePhase[] = [
  "analyzing",
  "selecting",
  "designing",
  "validating",
  "complete",
];

// ── PhaseIndicator — horizontal stepper ──────────────────────────

function PhaseIndicator({ current }: { current: ComposePhase }) {
  const currentIdx = PHASE_ORDER.indexOf(current);
  return (
    <div className="flex items-center gap-1 px-1">
      {PHASE_ORDER.slice(0, -1).map((p, i) => {
        const meta = PHASE_META[p];
        const done = i < currentIdx;
        const active = p === current;
        return (
          <div key={p} className="flex items-center gap-1">
            <div
              className={`flex items-center gap-1 rounded-full px-2 py-0.5 text-[9px] font-semibold uppercase tracking-wider transition-all ${
                active
                  ? `${meta.color} bg-white/5 ring-1 ring-current`
                  : done
                    ? "text-amber-500/70 line-through opacity-60"
                    : "text-stone-400 opacity-40"
              }`}
            >
              {done ? <Check size={9} /> : meta.icon}
              <span className="hidden sm:inline">{meta.label}</span>
            </div>
            {i < PHASE_ORDER.length - 2 && (
              <div
                className={`h-px w-3 ${
                  i < currentIdx ? "bg-amber-500/40" : "bg-stone-200"
                }`}
              />
            )}
          </div>
        );
      })}
    </div>
  );
}

// ── Action icons for event types ─────────────────────────────────

const ACTION_META: Record<
  string,
  { icon: React.ReactNode; accent: string; label: string }
> = {
  llm_call: {
    icon: <MessageSquare size={10} />,
    accent: "text-amber-600 bg-amber-400/10 border-amber-500/20",
    label: "LLM Prompt",
  },
  llm_response: {
    icon: <Zap size={10} />,
    accent: "text-amber-600 bg-amber-400/10 border-amber-500/20",
    label: "LLM Response",
  },
  parsing: {
    icon: <Code2 size={10} />,
    accent: "text-yellow-600 bg-yellow-400/10 border-yellow-500/20",
    label: "Parsing",
  },
  wiring: {
    icon: <Link2 size={10} />,
    accent: "text-fuchsia-400 bg-fuchsia-400/10 border-fuchsia-500/20",
    label: "Wiring",
  },
  info: {
    icon: <Brain size={10} />,
    accent: "text-stone-400 bg-orange-50 border-orange-200",
    label: "Info",
  },
};

// ── ReasoningStream — live thought feed ──────────────────────────

function ReasoningStream({ steps }: { steps: ReasoningStep[] }) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [steps.length]);

  if (steps.length === 0) return null;

  return (
    <div className="flex flex-col gap-1 max-h-[380px] overflow-y-auto pr-1 custom-scrollbar">
      {steps.map((step, i) => {
        const meta = PHASE_META[step.phase] ?? PHASE_META.analyzing;
        const actionMeta =
          ACTION_META[step.action ?? "info"] ?? ACTION_META.info;
        const hasDetail = step.detail != null;
        const hasExcerpt = !!step.llm_excerpt;
        const hasPrompt = !!step.prompt;
        const isExpandable = hasDetail || hasExcerpt || hasPrompt;
        const isExpanded = expandedIdx === i;
        const isWiring = step.action === "wiring";
        const isLlmCall = step.action === "llm_call";
        const isLlmResponse = step.action === "llm_response";

        return (
          <div
            key={i}
            className={`rounded-lg border px-2.5 py-1.5 text-[10px] transition-all ${
              isLlmCall
                ? "border-amber-500/20 bg-amber-100/20"
                : isLlmResponse
                  ? "border-amber-500/20 bg-amber-100/20"
                  : isWiring
                    ? "border-fuchsia-500/10 bg-fuchsia-950/10 py-1"
                    : "border-orange-200 bg-orange-100"
            }`}
          >
            <div
              className={`flex items-start gap-2 ${isExpandable ? "cursor-pointer" : ""}`}
              onClick={() =>
                isExpandable && setExpandedIdx(isExpanded ? null : i)
              }
            >
              {/* Action type badge */}
              <span
                className={`mt-0.5 shrink-0 flex items-center gap-0.5 rounded-full px-1.5 py-0.5 text-[8px] font-bold uppercase tracking-wider border ${actionMeta.accent}`}
              >
                {actionMeta.icon}
                <span className="hidden sm:inline">{actionMeta.label}</span>
              </span>

              <div className="flex-1 min-w-0">
                <span
                  className={`${isWiring ? "text-fuchsia-300/80 font-mono text-[9px]" : "text-stone-700"}`}
                >
                  {step.thought}
                </span>
                {/* Timing badges */}
                <span className="ml-1 inline-flex items-center gap-2">
                  {step.elapsed_ms != null && (
                    <span className="text-stone-400 inline-flex items-center gap-0.5">
                      <Clock size={8} />
                      {Math.round(step.elapsed_ms)}ms
                    </span>
                  )}
                  {step.llm_ms != null && (
                    <span className="text-amber-600/70 inline-flex items-center gap-0.5 text-[8px]">
                      <Zap size={7} />
                      LLM {Math.round(step.llm_ms)}ms
                    </span>
                  )}
                </span>
              </div>
              {isExpandable && (
                <span className="shrink-0 text-stone-400 mt-0.5">
                  {isExpanded ? (
                    <ChevronDown size={11} />
                  ) : (
                    <ChevronRight size={11} />
                  )}
                </span>
              )}
            </div>

            {/* Expanded detail + LLM excerpt + prompt */}
            {isExpanded && (hasDetail || hasExcerpt || hasPrompt) && (
              <div className="mt-1.5 ml-5 space-y-1.5">
                {hasPrompt && (
                  <div className="rounded bg-amber-100/30 border border-amber-700/20 p-2">
                    <div className="text-[8px] font-bold uppercase tracking-widest text-amber-500/60 mb-1">
                      Prompt Sent to Qwen 3.5
                    </div>
                    <pre className="overflow-x-auto text-[9px] text-amber-700/70 leading-relaxed whitespace-pre-wrap break-all max-h-[120px] overflow-y-auto">
                      {step.prompt}
                    </pre>
                  </div>
                )}
                {hasExcerpt && (
                  <div className="rounded bg-orange-50 border border-orange-200 p-2">
                    <div className="text-[8px] font-bold uppercase tracking-widest text-amber-500/60 mb-1">
                      Qwen 3.5 Raw Output
                    </div>
                    <pre className="overflow-x-auto text-[9px] text-stone-400 leading-relaxed whitespace-pre-wrap break-all max-h-[200px] overflow-y-auto">
                      {step.llm_excerpt}
                    </pre>
                  </div>
                )}
                {hasDetail && (
                  <pre className="overflow-x-auto rounded bg-black/30 p-2 text-[9px] text-stone-400 leading-relaxed max-h-[160px] overflow-y-auto">
                    {typeof step.detail === "string"
                      ? step.detail
                      : JSON.stringify(step.detail, null, 2)}
                  </pre>
                )}
              </div>
            )}
          </div>
        );
      })}
      <div ref={bottomRef} />
    </div>
  );
}

// ── WorkflowPreview — compact block list ─────────────────────────

function WorkflowPreview({
  blocks,
  connections,
  frameworks,
}: {
  blocks: ComposeBlock[];
  connections: ComposeConnection[];
  frameworks?: BlockFramework[];
}) {
  const fwMap = new Map(
    (frameworks ?? []).map((f) => [f.block, f]),
  );

  return (
    <div className="rounded-lg border border-amber-800/30 bg-amber-100/20 p-2">
      <div className="text-[9px] font-bold uppercase tracking-widest text-amber-500/70 mb-1.5">
        Pipeline Preview — {blocks.length} blocks, {connections.length}{" "}
        connections
      </div>
      <div className="flex flex-wrap gap-1.5">
        {blocks.map((b, i) => {
          const fw = fwMap.get(b.type);
          return (
            <div
              key={b.id}
              className="flex items-center gap-1 rounded-md bg-orange-100 border border-orange-200 px-2 py-1 text-[10px] text-stone-700"
              title={
                fw
                  ? `${fw.framework} (${fw.lib}) — ${fw.device}`
                  : b.type
              }
            >
              <span className="text-orange-600 font-mono text-[9px]">
                {i + 1}
              </span>
              {b.type.replace(/-/g, " ")}
              {fw && (
                <span className="text-[7px] text-yellow-500/70 font-mono ml-0.5">
                  {fw.lib}
                </span>
              )}
            </div>
          );
        })}
      </div>

      {/* Framework / Library table */}
      {frameworks && frameworks.length > 0 && (
        <div className="mt-2 border-t border-orange-200 pt-2">
          <div className="text-[8px] font-bold uppercase tracking-widest text-yellow-600/60 mb-1">
            Runtime Libraries &amp; Frameworks
          </div>
          <div className="grid grid-cols-[1fr_1fr_auto] gap-x-3 gap-y-0.5 text-[9px]">
            <span className="text-stone-400 font-bold">Block</span>
            <span className="text-stone-400 font-bold">Framework</span>
            <span className="text-stone-400 font-bold">Device</span>
            {frameworks.map((fw) => (
              <React.Fragment key={fw.block}>
                <span className="text-stone-400 font-mono truncate">
                  {fw.block}
                </span>
                <span className="text-yellow-700/80">
                  {fw.framework}{" "}
                  <span className="text-stone-500">({fw.lib})</span>
                </span>
                <span className="text-amber-600/60 text-[8px]">
                  {fw.device}
                </span>
              </React.Fragment>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

const EXECUTION_CONTRACT = [
  {
    label: "Design Phase",
    value: "Qwen 3.5 plans and refines the workflow before video execution starts.",
    tone: "text-orange-700",
  },
  {
    label: "Video Runtime",
    value: "Uploaded frames run only through deterministic CV, OCR, and rule-based blocks.",
    tone: "text-amber-700",
  },
  {
    label: "Post-Detection Reasoning",
    value: "Qwen 3.5 returns only after detections exist, using structured outputs instead of raw frame streaming.",
    tone: "text-yellow-700",
  },
  {
    label: "Think Mode",
    value: "Disabled. Normal generation mode only.",
    tone: "text-amber-700",
  },
] as const;

function ExecutionContract() {
  return (
    <div className="rounded-lg border border-yellow-800/30 bg-yellow-950/15 p-2.5">
      <div className="text-[9px] font-bold uppercase tracking-widest text-yellow-600/70 mb-2">
        Execution Contract
      </div>
      <div className="space-y-1.5">
        {EXECUTION_CONTRACT.map((item) => (
          <div key={item.label} className="rounded border border-orange-200 bg-orange-50 px-2 py-1.5">
            <div className="text-[8px] font-bold uppercase tracking-widest text-stone-500">
              {item.label}
            </div>
            <div className={`text-[10px] leading-relaxed ${item.tone}`}>{item.value}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Main export: WorkflowComposeBar ──────────────────────────────

export function WorkflowComposeBar() {
  const [input, setInput] = useState("");
  const [refineInput, setRefineInput] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const refineRef = useRef<HTMLInputElement>(null);
  const setGraph = useGraphStore((s) => s.setGraph);
  const projectName = useGraphStore((s) => s.projectName);

  const {
    open,
    setOpen,
    phase,
    steps,
    result,
    error,
    streaming,
    promptHistory,
    compose,
    refine,
    reset,
  } = useComposeStore();

  function handleOpen() {
    setOpen(true);
    setTimeout(() => inputRef.current?.focus(), 60);
  }

  function handleClose() {
    setOpen(false);
    if (!streaming) reset();
  }

  async function handleCompose() {
    const desc = input.trim();
    if (!desc || streaming) return;
    await compose(desc);
  }

  async function handleRefine() {
    const instr = refineInput.trim();
    if (!instr || streaming) return;
    setRefineInput("");
    await refine(instr);
  }

  function handleApplyToCanvas() {
    if (!result) return;
    const positions = computeLayeredLayout(result.blocks, result.connections);

    const blocks: GraphBlock[] = result.blocks.map((b) => {
      const definition = getBlockDefinition(b.type);
      return {
        id: b.id,
        type: b.type,
        label:
          definition?.label ??
          b.type.replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()),
        category: definition?.category ?? "Utility",
        position: positions[b.id] ?? { x: 80, y: 80 },
        config: (b.config ?? {}) as Record<string, string | number | boolean>,
        status: "idle" as const,
      };
    });

    const connections: GraphConnection[] = result.connections.map((c, i) => ({
      id: `conn-${i}`,
      source: c.from_block,
      sourceHandle: c.from_port,
      target: c.to_block,
      targetHandle: c.to_port,
    }));

    setGraph({
      project: { name: result.name || projectName, version: "0.1.0" },
      blocks,
      connections,
    });

    setInput("");
    setRefineInput("");
  }

  function handleRegenerate() {
    const desc = promptHistory[0] ?? input.trim();
    if (!desc) return;
    compose(desc);
  }

  // ── Collapsed button ──────────────────────────────────────────
  if (!open) {
    return (
      <button
        onClick={handleOpen}
        className="flex items-center gap-1.5 rounded-lg border-2 border-yellow-400 bg-yellow-400 px-3 py-1.5 text-[11px] font-bold text-black transition-all hover:bg-yellow-300 hover:border-yellow-300 shadow-lg shadow-yellow-400/40"
        title="Design workflow with agentic AI"
      >
        <Sparkles size={13} />
        AI Compose
      </button>
    );
  }

  // ── Expanded panel ────────────────────────────────────────────
  const isIdle = phase === "idle";
  const isComplete = phase === "complete" && result !== null;
  const isError = phase === "error";
  const showRefine = isComplete;

  return (
    <div className="flex flex-col rounded-xl border-2 border-orange-400 bg-white p-3 shadow-2xl shadow-orange-400/30 backdrop-blur-sm w-[520px] max-h-[80vh]">
      {/* Header — always pinned */}
      <div className="flex items-center justify-between px-0.5 pb-2 shrink-0">
        <span className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-widest text-orange-600">
          <Sparkles size={12} />
          Agentic Workflow Composer
          {streaming && (
            <span className="ml-1 flex items-center gap-1 text-[9px] font-normal text-orange-500 animate-pulse">
              <Loader2 size={9} className="animate-spin" />
              reasoning…
            </span>
          )}
        </span>
        <button
          onClick={handleClose}
          className="text-stone-500 hover:text-stone-700 transition-colors"
          title="Close composer"
          aria-label="Close composer"
        >
          <X size={14} />
        </button>
      </div>

      {/* Phase stepper (shown when streaming or complete) — pinned */}
      {!isIdle && <div className="shrink-0 pb-1"><PhaseIndicator current={phase} /></div>}

      {/* Primary input (shown only in idle or error state) — pinned */}
      {(isIdle || isError) && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleCompose();
          }}
          className="flex items-center gap-2 shrink-0 pb-1"
        >
          <input
            ref={inputRef}
            className="flex-1 rounded-lg border border-orange-200 bg-orange-50 px-3 py-2 text-[11px] text-stone-800 placeholder:text-stone-500 focus:border-orange-500 focus:outline-none focus:ring-2 focus:ring-orange-400/30"
            placeholder="Describe your surveillance pipeline…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={streaming}
          />
          <button
            type="submit"
            disabled={!input.trim() || streaming}
            className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-orange-600 to-fuchsia-600 text-white transition-all disabled:opacity-40 disabled:cursor-not-allowed hover:scale-105 shadow-lg"
            title="Generate workflow"
          >
            {streaming ? (
              <Loader2 size={14} className="animate-spin" />
            ) : (
              <Sparkles size={14} />
            )}
          </button>
        </form>
      )}

      {/* Prompt history indicator */}
      {promptHistory.length > 0 && !isIdle && (
        <div className="text-[9px] text-stone-500 px-0.5 truncate shrink-0">
          Prompt: &quot;{promptHistory[promptHistory.length - 1]}&quot;
          {promptHistory.length > 1 && (
            <span className="ml-1 text-orange-600">
              ({promptHistory.length} iterations)
            </span>
          )}
        </div>
      )}

      {/* ── Scrollable content area ─────────────────────────────── */}
      <div className="flex-1 min-h-0 overflow-y-auto space-y-2 scrollbar-thin scrollbar-thumb-stone-700 scrollbar-track-transparent pr-1">
        {/* Live reasoning stream */}
        {steps.length > 0 && <ReasoningStream steps={steps} />}

        {/* Streaming indicator when no steps yet */}
        {streaming && steps.length === 0 && (
          <div className="flex items-center justify-center gap-2 py-6 text-[11px] text-stone-500">
            <Loader2 size={14} className="animate-spin text-orange-600" />
            Initialising agentic reasoning…
          </div>
        )}

        {/* Error display */}
        {isError && error && (
          <div className="flex items-start gap-1.5 rounded-lg bg-red-50 border border-red-300 px-2.5 py-2 text-[10px] text-red-700">
            <AlertTriangle size={12} className="mt-0.5 shrink-0" />
            <div className="flex-1">{error}</div>
          </div>
        )}

        {/* Result preview */}
        {isComplete && result && (
          <>
            <WorkflowPreview
              blocks={result.blocks}
              connections={result.connections}
              frameworks={result.frameworks}
            />

            <ExecutionContract />

            {result.validation_errors.length > 0 && (
              <div className="rounded-lg bg-amber-100/30 border border-amber-800/30 px-2.5 py-1.5 text-[10px] text-amber-700">
                <strong>Validation warnings:</strong>{" "}
                {result.validation_errors.join("; ")}
              </div>
            )}
          </>
        )}
      </div>

      {/* ── Pinned bottom: action buttons + refine input ────────── */}
      {isComplete && result && (
        <div className="flex items-center gap-2 shrink-0 pt-2 border-t border-orange-200 mt-1">
          <button
            onClick={handleApplyToCanvas}
            className="flex-1 flex items-center justify-center gap-1.5 rounded-lg bg-gradient-to-r from-amber-600 to-yellow-600 px-3 py-1.5 text-[11px] font-semibold text-white shadow-lg hover:scale-[1.02] transition-all"
          >
            <Check size={13} />
            Apply to Canvas
          </button>
          <button
            onClick={handleRegenerate}
            disabled={streaming}
            className="flex items-center gap-1 rounded-lg border border-orange-200 bg-orange-100 px-2.5 py-1.5 text-[10px] text-stone-700 hover:bg-orange-100 transition-colors disabled:opacity-40"
            title="Regenerate from the original prompt"
          >
            <RefreshCw size={11} />
            Retry
          </button>
          <button
            onClick={() => {
              handleApplyToCanvas();
              handleClose();
            }}
            className="flex items-center gap-1 rounded-lg border border-orange-200 bg-orange-100 px-2.5 py-1.5 text-[10px] text-stone-700 hover:bg-orange-100 transition-colors"
            title="Apply and close — edit directly on the canvas"
          >
            <Pencil size={11} />
            Apply &amp; Edit
          </button>
        </div>
      )}

      {/* Refinement input (shown after a successful compose) */}
      {showRefine && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleRefine();
          }}
          className="flex items-center gap-2 shrink-0 border-t border-orange-200 pt-2 mt-1"
        >
          <input
            ref={refineRef}
            className="flex-1 rounded-lg border border-orange-200 bg-orange-50 px-3 py-1.5 text-[10px] text-stone-800 placeholder:text-stone-500 focus:border-orange-500 focus:outline-none focus:ring-2 focus:ring-orange-400/30"
            placeholder="Refine: e.g. &quot;add a dispatcher block at the end&quot;…"
            value={refineInput}
            onChange={(e) => setRefineInput(e.target.value)}
            disabled={streaming}
          />
          <button
            type="submit"
            disabled={!refineInput.trim() || streaming}
            className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-orange-600 to-fuchsia-600 text-white transition-all disabled:opacity-40 disabled:cursor-not-allowed hover:scale-105"
            title="Refine workflow"
          >
            <Send size={12} />
          </button>
        </form>
      )}
    </div>
  );
}
