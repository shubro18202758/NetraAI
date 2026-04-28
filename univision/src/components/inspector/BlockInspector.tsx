import { useState, useCallback } from "react";
import { getBlockDefinition } from "../../lib/blockRegistry";
import { useGraphStore } from "../../store/graphStore";
import { ConfigFieldRenderer } from "./ConfigFieldRenderer";
import { getCategoryColor } from "../../constants/categories";
import { ChevronDown, ChevronRight, MessageSquareText, Lightbulb, ArrowRight, ArrowLeft, Code2, SlidersHorizontal } from "lucide-react";

/** Computer-vision pipeline instruction presets per category. */
const INSTRUCTION_PRESETS: Record<string, string[]> = {
  Input: [
    "Connect to the facility entrance RTSP camera and stream at 5 FPS",
    "Load test images from the captured samples folder",
    "Stream from the warehouse security camera with H.265 encoding",
  ],
  Ingestion: [
    "Sample every 3rd frame to balance coverage and processing load",
    "Drop frames when GPU utilisation exceeds 85%",
    "Buffer 10 frames and release the sharpest one per batch",
  ],
  Detection: [
    "Detect all objects of interest — people, vehicles, hazards — with ≥50% confidence",
    "Detect anomalies such as fire, smoke, intrusions, or structural defects",
    "Use YOLOv8 nano model for real-time detection on 1080p streams",
  ],
  Preprocessing: [
    "Deskew and enhance contrast on cropped regions for better recognition",
    "Apply CLAHE histogram equalisation and resize ROI to 200px width",
    "Sharpen blurry night-time captures before analysis",
  ],
  OCR: [
    "Extract visible text, labels, or identifiers with high accuracy",
    "Use PaddleOCR with high-accuracy mode for text extraction",
    "Read multi-line text regions with confidence scoring",
  ],
  PostProcessing: [
    "Validate detections against expected patterns or thresholds",
    "Remove duplicate readings within a 10-second window using perceptual hash",
    "Normalise output — strip noise, fix common recognition confusions",
  ],
  Output: [
    "Save validated detections to database and broadcast via Redis pub/sub",
    "Draw bounding boxes and labels on the live monitoring feed",
    "Export detection logs as CSV every hour",
  ],
  Utility: [
    "Log pipeline throughput metrics to Prometheus",
    "Add a 500ms delay between processing batches",
    "Route frames to different branches based on confidence score",
  ],
};

export function BlockInspector() {
  const selectedBlockId = useGraphStore((state) => state.selectedBlockId);
  const blocks = useGraphStore((state) => state.blocks);
  const updateBlockConfig = useGraphStore((state) => state.updateBlockConfig);
  const updateBlockLabel = useGraphStore((state) => state.updateBlockLabel);
  const updateBlockRaw = useGraphStore((state) => state.updateBlockRaw);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [presetsOpen, setPresetsOpen] = useState(false);
  const [editorMode, setEditorMode] = useState<"visual" | "json">("visual");
  const [jsonDraft, setJsonDraft] = useState("");
  const [jsonError, setJsonError] = useState<string | null>(null);

  const block = blocks.find((item) => item.id === selectedBlockId);
  const definition = block ? getBlockDefinition(block.type) : undefined;

  const switchToJson = useCallback(() => {
    if (block) {
      setJsonDraft(JSON.stringify(block.config, null, 2));
      setJsonError(null);
    }
    setEditorMode("json");
  }, [block]);

  const applyJson = useCallback(() => {
    if (!block) return;
    try {
      const parsed = JSON.parse(jsonDraft);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        setJsonError("Config must be a JSON object");
        return;
      }
      // Validate all values are primitives
      for (const [k, v] of Object.entries(parsed)) {
        if (typeof v !== "string" && typeof v !== "number" && typeof v !== "boolean") {
          setJsonError(`Value for "${k}" must be string, number, or boolean`);
          return;
        }
      }
      updateBlockRaw(block.id, parsed as Record<string, string | number | boolean>);
      setJsonError(null);
    } catch {
      setJsonError("Invalid JSON syntax");
    }
  }, [block, jsonDraft, updateBlockRaw]);

  if (!block || !definition) {
    return (
      <div className="flex flex-col items-center justify-center gap-3 p-8 text-center">
        <div className="flex h-12 w-12 items-center justify-center rounded-full bg-orange-100 border-2 border-orange-300">
          <ArrowLeft size={18} className="text-orange-500" />
        </div>
        <p className="text-sm text-stone-600 font-medium">Select a block on the canvas to configure it.</p>
        <p className="text-[10px] text-stone-500">Drag blocks from the palette or double-click the canvas</p>
      </div>
    );
  }

  const catColor = getCategoryColor(block.category);
  const instructionField = definition.configSchema.find((f) => f.key === "instruction");
  const advancedFields = definition.configSchema.filter((f) => f.key !== "instruction");
  const presets = INSTRUCTION_PRESETS[block.category] ?? [];

  return (
    <div className="space-y-5 p-5">
      {/* Category badge */}
      <div className="flex items-center gap-2">
        <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: catColor }} />
        <p className="text-[10px] font-bold uppercase tracking-[0.3em] text-stone-500">{block.category}</p>
      </div>

      {/* Editable label */}
      <div>
        <label className="text-[10px] font-bold uppercase tracking-wider text-stone-500 mb-1 block">Block Name</label>
        <input
          className="w-full text-lg font-bold tracking-tight text-stone-900 bg-transparent border-b-2 border-transparent hover:border-orange-200 focus:border-orange-200 outline-none pb-1 transition-colors"
          value={block.label}
          onChange={(e) => updateBlockLabel(block.id, e.target.value)}
        />
      </div>

      {/* Description */}
      <p className="text-xs leading-relaxed text-stone-500">{definition.description}</p>

      {/* Port summary */}
      <div className="flex items-center gap-3">
        {definition.inputs.length > 0 && (
          <div className="flex items-center gap-1.5 text-[10px] text-orange-600/80">
            <ArrowRight size={10} />
            <span className="font-bold">{definition.inputs.length}</span>
            <span className="text-stone-500">input{definition.inputs.length > 1 ? "s" : ""}</span>
            <span className="text-stone-400">({definition.inputs.map((p) => p.name).join(", ")})</span>
          </div>
        )}
        {definition.outputs.length > 0 && (
          <div className="flex items-center gap-1.5 text-[10px] text-amber-600/80">
            <ArrowLeft size={10} />
            <span className="font-bold">{definition.outputs.length}</span>
            <span className="text-stone-500">output{definition.outputs.length > 1 ? "s" : ""}</span>
          </div>
        )}
      </div>

      {/* ── Editor Mode Toggle ── */}
      <div className="flex rounded-lg border border-orange-200 overflow-hidden">
        <button
          onClick={() => setEditorMode("visual")}
          className={`flex-1 flex items-center justify-center gap-1.5 px-3 py-2 text-[10px] font-bold uppercase tracking-wider transition-colors ${
            editorMode === "visual"
              ? "bg-orange-500 text-stone-800"
              : "bg-transparent text-stone-500 hover:text-stone-400"
          }`}
        >
          <SlidersHorizontal size={12} />
          Visual
        </button>
        <button
          onClick={switchToJson}
          className={`flex-1 flex items-center justify-center gap-1.5 px-3 py-2 text-[10px] font-bold uppercase tracking-wider transition-colors ${
            editorMode === "json"
              ? "bg-orange-500 text-stone-800"
              : "bg-transparent text-stone-500 hover:text-stone-400"
          }`}
        >
          <Code2 size={12} />
          JSON Code
        </button>
      </div>

      {editorMode === "json" ? (
        /* ── JSON / Python Code Editor ── */
        <div className="space-y-4">
          {/* JSON Config */}
          <div className="rounded-xl border border-orange-200 bg-orange-50 p-4 space-y-3">
            <div className="flex items-center gap-2 mb-2">
              <Code2 size={16} className="text-stone-400" />
              <h3 className="text-xs font-bold text-stone-400 uppercase tracking-wider">Block Config (JSON)</h3>
            </div>
            <textarea
              className="w-full rounded-lg bg-[#160e08] border border-orange-200 px-3 py-3 text-xs text-green-300 font-mono leading-relaxed placeholder:text-stone-400 focus:ring-2 focus:ring-orange-300/30 focus:border-orange-200 outline-none resize-y min-h-[200px] transition-all"
              rows={12}
              value={jsonDraft}
              onChange={(e) => {
                setJsonDraft(e.target.value);
                setJsonError(null);
              }}
              spellCheck={false}
            />
            {jsonError && (
              <p className="text-[10px] text-red-400 font-medium">{jsonError}</p>
            )}
            <div className="flex items-center gap-2">
              <button
                onClick={applyJson}
                className="rounded-lg bg-orange-600/80 hover:bg-orange-600 px-4 py-2 text-[11px] font-bold text-white transition-colors"
              >
                Apply Changes
              </button>
              <button
                onClick={() => {
                  if (block) setJsonDraft(JSON.stringify(block.config, null, 2));
                  setJsonError(null);
                }}
                className="rounded-lg border border-orange-200 px-4 py-2 text-[11px] font-bold text-stone-400 hover:text-stone-800 transition-colors"
              >
                Reset
              </button>
            </div>
            <p className="text-[10px] text-stone-400 leading-relaxed">
              Edit the block configuration as raw JSON. All values must be string, number, or boolean.
            </p>
          </div>

          {/* Python Custom Code */}
          <div className="rounded-xl border border-amber-800/30 bg-amber-100/10 p-4 space-y-3">
            <div className="flex items-center gap-2 mb-2">
              <Code2 size={16} className="text-amber-600/80" />
              <h3 className="text-xs font-bold text-amber-600/80 uppercase tracking-wider">Custom Python Code</h3>
            </div>
            <textarea
              className="w-full rounded-lg bg-[#160e08] border border-amber-800/30 px-3 py-3 text-xs text-amber-200 font-mono leading-relaxed placeholder:text-stone-400 focus:ring-2 focus:ring-amber-500/20 focus:border-amber-600/40 outline-none resize-y min-h-[140px] transition-all"
              rows={8}
              placeholder={`# Custom processing logic for this block\ndef process(frame, config):\n    # frame: input image/data from previous block\n    # config: this block's configuration dict\n    return frame`}
              value={String(block.config.custom_code ?? "")}
              onChange={(e) => updateBlockConfig(block.id, "custom_code", e.target.value)}
              spellCheck={false}
            />
            <p className="text-[10px] text-stone-400 leading-relaxed">
              Optional Python code executed at runtime. Receives <code className="text-amber-600/60">frame</code> and <code className="text-amber-600/60">config</code> as arguments.
            </p>
          </div>
        </div>
      ) : (
        <>
      {/* ── Instruction — Hero field ── */}
      {instructionField && (
        <div className="rounded-xl border border-orange-200 bg-orange-50 p-4">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <MessageSquareText size={16} className="text-stone-400" />
              <h3 className="text-xs font-bold text-stone-400 uppercase tracking-wider">Your Instruction</h3>
            </div>
            {presets.length > 0 && (
              <button
                onClick={() => setPresetsOpen(!presetsOpen)}
                className="flex items-center gap-1 rounded-md px-2 py-1 text-[9px] font-bold text-amber-600/80 hover:bg-amber-100/30 transition-colors"
              >
                <Lightbulb size={10} />
                Suggestions
                {presetsOpen ? <ChevronDown size={10} /> : <ChevronRight size={10} />}
              </button>
            )}
          </div>

          {/* Instruction presets */}
          {presetsOpen && presets.length > 0 && (
            <div className="mb-3 space-y-1">
              {presets.map((preset) => (
                <button
                  key={preset}
                  onClick={() => {
                    updateBlockConfig(block.id, "instruction", preset);
                    setPresetsOpen(false);
                  }}
                  className="w-full text-left rounded-lg border border-amber-800/20 bg-amber-100/20 px-3 py-2 text-[10px] text-amber-700/80 hover:border-amber-600/40 hover:bg-amber-100/40 transition-all"
                >
                  {preset}
                </button>
              ))}
            </div>
          )}

          <textarea
            className="w-full rounded-lg bg-orange-50 border border-orange-200 px-3 py-3 text-sm text-stone-800 leading-relaxed placeholder:text-stone-400 focus:ring-2 focus:ring-orange-400/30 focus:border-orange-400 outline-none resize-y min-h-[80px] transition-all"
            rows={5}
            placeholder={instructionField.placeholder ?? "Describe what this step should do in plain English..."}
            value={String(block.config.instruction ?? "")}
            onChange={(e) => updateBlockConfig(block.id, "instruction", e.target.value)}
          />
          <p className="text-[10px] text-stone-400 mt-2 leading-relaxed">
            Write what you want this step to do. The AI pipeline will interpret your intent when launched.
          </p>
        </div>
      )}

      {/* ── Advanced Settings — collapsible ── */}
      {advancedFields.length > 0 && (
        <div className="rounded-xl border border-orange-200 overflow-hidden">
          <button
            className="w-full flex items-center justify-between px-4 py-3 bg-orange-50 hover:bg-orange-100 transition-colors text-left"
            onClick={() => setAdvancedOpen(!advancedOpen)}
          >
            <span className="text-xs font-bold text-stone-400 uppercase tracking-wider">
              Advanced Settings
            </span>
            <div className="flex items-center gap-2">
              <span className="text-[10px] text-stone-400 font-medium">{advancedFields.length} fields</span>
              {advancedOpen ? (
                <ChevronDown size={14} className="text-stone-500" />
              ) : (
                <ChevronRight size={14} className="text-stone-500" />
              )}
            </div>
          </button>
          {advancedOpen && (
            <div className="space-y-4 p-4 border-t border-orange-200">
              {advancedFields.map((field) => (
                <ConfigFieldRenderer
                  key={field.key}
                  field={field}
                  onChange={(value) => updateBlockConfig(block.id, field.key, value)}
                  value={block.config[field.key]}
                />
              ))}
            </div>
          )}
        </div>
      )}
        </>
      )}
    </div>
  );
}
