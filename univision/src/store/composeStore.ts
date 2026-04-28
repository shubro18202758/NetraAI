/**
 * Zustand store for the agentic workflow composer.
 *
 * Tracks the multi-phase compose lifecycle, streams reasoning events,
 * and holds the resulting workflow for review / refinement / apply.
 */

import { create } from "zustand";
import {
  streamComposeWorkflow,
  streamRefineWorkflow,
  type ComposeBlock,
  type ComposeConnection,
} from "../services/api";

// ── Types ────────────────────────────────────────────────────────

export type ComposePhase =
  | "idle"
  | "analyzing"
  | "selecting"
  | "designing"
  | "validating"
  | "complete"
  | "error";

export interface ReasoningStep {
  phase: ComposePhase;
  thought: string;
  detail?: unknown;
  elapsed_ms?: number;
  timestamp: number;
  /** Distinguishes event types: llm_call, llm_response, parsing, wiring, info */
  action?: string;
  /** Raw excerpt of LLM output for transparency */
  llm_excerpt?: string;
  /** LLM call duration in ms */
  llm_ms?: number;
  /** Prompt sent to the LLM (truncated) */
  prompt?: string;
}

/** Framework/library mapping for each block */
export interface BlockFramework {
  block: string;
  framework: string;
  lib: string;
  device: string;
}

export interface ComposeWorkflowResult {
  name: string;
  description: string;
  blocks: ComposeBlock[];
  connections: ComposeConnection[];
  validation_errors: string[];
  success: boolean;
  /** Block → framework/library table (populated by agent) */
  frameworks?: BlockFramework[];
}

interface ComposeState {
  /** Whether the compose panel is visible */
  open: boolean;
  /** Current phase of the agentic pipeline */
  phase: ComposePhase;
  /** All reasoning steps streamed from the agent */
  steps: ReasoningStep[];
  /** Final workflow result (null until complete) */
  result: ComposeWorkflowResult | null;
  /** Error message if compose failed */
  error: string | null;
  /** Whether an SSE stream is in-flight */
  streaming: boolean;
  /** History of prompts for this compose session */
  promptHistory: string[];

  // Actions
  setOpen: (open: boolean) => void;
  reset: () => void;
  /** Start a new agentic compose from a description */
  compose: (description: string) => Promise<void>;
  /** Refine the current result with a follow-up instruction */
  refine: (instruction: string) => Promise<void>;
}

// ── Store ────────────────────────────────────────────────────────

export const useComposeStore = create<ComposeState>((set, get) => ({
  open: false,
  phase: "idle",
  steps: [],
  result: null,
  error: null,
  streaming: false,
  promptHistory: [],

  setOpen: (open) => set({ open }),

  reset: () =>
    set({
      phase: "idle",
      steps: [],
      result: null,
      error: null,
      streaming: false,
      promptHistory: [],
    }),

  compose: async (description) => {
    set({
      phase: "analyzing",
      steps: [],
      result: null,
      error: null,
      streaming: true,
      promptHistory: [description],
    });

    try {
      for await (const { event, data } of streamComposeWorkflow(description)) {
        const phase = (event || data.phase || "info") as ComposePhase;

        // Accumulate reasoning steps
        if (data.thought) {
          set((s) => ({
            phase,
            steps: [
              ...s.steps,
              {
                phase,
                thought: data.thought as string,
                detail: data.detail,
                elapsed_ms: data.elapsed_ms as number | undefined,
                timestamp: Date.now(),
                action: (data.action as string) || "info",
                llm_excerpt: data.llm_excerpt as string | undefined,
                llm_ms: data.llm_ms as number | undefined,
                prompt: data.prompt as string | undefined,
              },
            ],
          }));
        }

        // Complete event carries the full workflow
        if (phase === "complete" && data.workflow) {
          set({
            phase: "complete",
            result: data.workflow as ComposeWorkflowResult,
            streaming: false,
          });
        }

        // Error event
        if (phase === "error") {
          set({
            phase: "error",
            error: (data.message as string) || "Unknown error",
            streaming: false,
          });
        }
      }

      // If stream ends without complete/error, mark done
      const state = get();
      if (state.streaming) {
        set({ streaming: false });
      }
    } catch (err) {
      set({
        phase: "error",
        error: err instanceof Error ? err.message : "Compose stream failed",
        streaming: false,
      });
    }
  },

  refine: async (instruction) => {
    const { result, promptHistory } = get();
    if (!result) return;

    // Build the existing workflow payload for the refine endpoint
    const existingWorkflow = {
      name: result.name,
      description: result.description,
      blocks: result.blocks,
      connections: result.connections,
    };

    set((s) => ({
      phase: "analyzing",
      steps: [],
      error: null,
      streaming: true,
      promptHistory: [...s.promptHistory, instruction],
    }));

    try {
      for await (const { event, data } of streamRefineWorkflow(
        instruction,
        existingWorkflow,
      )) {
        const phase = (event || data.phase || "info") as ComposePhase;

        if (data.thought) {
          set((s) => ({
            phase,
            steps: [
              ...s.steps,
              {
                phase,
                thought: data.thought as string,
                detail: data.detail,
                elapsed_ms: data.elapsed_ms as number | undefined,
                timestamp: Date.now(),
                action: (data.action as string) || "info",
                llm_excerpt: data.llm_excerpt as string | undefined,
                llm_ms: data.llm_ms as number | undefined,
                prompt: data.prompt as string | undefined,
              },
            ],
          }));
        }

        if (phase === "complete" && data.workflow) {
          set({
            phase: "complete",
            result: data.workflow as ComposeWorkflowResult,
            streaming: false,
          });
        }

        if (phase === "error") {
          set({
            phase: "error",
            error: (data.message as string) || "Refinement failed",
            streaming: false,
          });
        }
      }

      const state = get();
      if (state.streaming) {
        set({ streaming: false });
      }
    } catch (err) {
      set({
        phase: "error",
        error: err instanceof Error ? err.message : "Refine stream failed",
        streaming: false,
      });
    }
  },
}));
