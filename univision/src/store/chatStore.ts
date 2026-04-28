import { create } from "zustand";
import type { AgentStreamFrame, AssistantTurn } from "../types/api";
import {
  sendAgentChat,
  streamAgentChat,
  sendAssistantChat,
  streamAssistantChat,
} from "../services/api";
import {
  connectAgentStream,
  sendAgentMessage,
  onAgentStream,
  onAgentConnectionChange,
  disconnectAgentStream,
} from "../services/websocket";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  timestamp: number;
  intent?: string;
  agentRole?: string;
  steps?: AgentStreamFrame[];
  streaming?: boolean;
  suggestions?: string[];
}

interface ChatState {
  messages: ChatMessage[];
  sessionId: string | null;
  wsConnected: boolean;
  sending: boolean;
  streamMode: boolean;

  /** Send via REST (batch response) */
  sendChat: (message: string) => Promise<void>;

  /** Send via WebSocket (streaming) */
  sendStream: (message: string) => void;

  /** Send via SSE (streaming with better reliability) */
  sendSSE: (message: string) => Promise<void>;

  /** Toggle between REST and WS streaming */
  setStreamMode: (mode: boolean) => void;

  clearMessages: () => void;

  /** Start WebSocket agent listener */
  startAgentWs: () => () => void;
}

let streamBuffer: AgentStreamFrame[] = [];

export const useChatStore = create<ChatState>((set, get) => ({
  messages: [],
  sessionId: null,
  wsConnected: false,
  sending: false,
  streamMode: true,

  sendChat: async (message) => {
    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: message,
      timestamp: Date.now(),
    };
    set((s) => ({ messages: [...s.messages, userMsg], sending: true }));

    // Build short multi-turn history for Gemini context.
    const history: AssistantTurn[] = get()
      .messages.filter((m) => m.role === "user" || m.role === "assistant")
      .slice(-10)
      .map((m) => ({
        role: m.role === "user" ? "user" : "assistant",
        content: m.content,
      }));

    try {
      const res = await sendAssistantChat({
        message,
        history,
        session_id: get().sessionId ?? undefined,
      });
      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: res.answer,
        timestamp: Date.now(),
        suggestions: res.suggestions,
        agentRole: res.model,
      };
      set((s) => ({
        messages: [...s.messages, assistantMsg],
        sessionId: res.session_id ?? s.sessionId,
        sending: false,
      }));
    } catch (e) {
      const errMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "system",
        content: e instanceof Error ? e.message : "Failed to reach assistant",
        timestamp: Date.now(),
      };
      set((s) => ({ messages: [...s.messages, errMsg], sending: false }));
    }
  },

  sendStream: (message) => {
    // The landing-page assistant uses Gemini SSE rather than the Qwen
    // agent WebSocket.  Delegate to sendSSE for a unified streaming UX.
    void get().sendSSE(message);
  },

  sendSSE: async (message) => {
    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: message,
      timestamp: Date.now(),
    };
    const placeholderId = crypto.randomUUID();
    const placeholder: ChatMessage = {
      id: placeholderId,
      role: "assistant",
      content: "",
      timestamp: Date.now(),
      streaming: true,
    };
    set((s) => ({ messages: [...s.messages, userMsg, placeholder], sending: true }));

    const history: AssistantTurn[] = get()
      .messages.filter((m) => m.role === "user" || m.role === "assistant")
      .slice(-10)
      .map((m) => ({
        role: m.role === "user" ? "user" : "assistant",
        content: m.content,
      }));

    try {
      for await (const { event, data } of streamAssistantChat({
        message,
        history,
        session_id: get().sessionId ?? undefined,
      })) {
        if (event === "delta") {
          const piece = (data.content as string) ?? "";
          if (!piece) continue;
          set((s) => {
            const msgs = [...s.messages];
            const idx = msgs.findIndex((m) => m.id === placeholderId);
            if (idx !== -1) {
              msgs[idx] = { ...msgs[idx], content: msgs[idx].content + piece };
            }
            return { messages: msgs };
          });
        } else if (event === "done") {
          const finalAnswer = (data.answer as string) ?? "";
          const suggestions = (data.suggestions as string[]) ?? [];
          set((s) => {
            const msgs = [...s.messages];
            const idx = msgs.findIndex((m) => m.id === placeholderId);
            if (idx !== -1) {
              msgs[idx] = {
                ...msgs[idx],
                content: finalAnswer || msgs[idx].content,
                streaming: false,
                suggestions,
                agentRole: (data.model as string) ?? msgs[idx].agentRole,
              };
            }
            return {
              messages: msgs,
              sending: false,
              sessionId: (data.session_id as string) ?? s.sessionId,
            };
          });
        } else if (event === "error") {
          set((s) => {
            const msgs = [...s.messages];
            const idx = msgs.findIndex((m) => m.id === placeholderId);
            if (idx !== -1) {
              msgs[idx] = {
                ...msgs[idx],
                content: (data.message as string) ?? "Assistant error",
                streaming: false,
              };
            }
            return { messages: msgs, sending: false };
          });
        }
      }
    } catch (e) {
      const errContent = e instanceof Error ? e.message : "SSE stream failed";
      set((s) => {
        const msgs = [...s.messages];
        const idx = msgs.findIndex((m) => m.id === placeholderId);
        if (idx !== -1) {
          msgs[idx] = { ...msgs[idx], content: errContent, streaming: false };
        }
        return { messages: msgs, sending: false };
      });
    }
  },

  setStreamMode: (mode) => set({ streamMode: mode }),

  clearMessages: () => set({ messages: [], sessionId: null }),

  startAgentWs: () => {
    connectAgentStream();

    const unsub1 = onAgentStream((frame) => {
      streamBuffer.push(frame);

      if (frame.type === "done" || frame.type === "error") {
        // Finalize the streaming message
        set((s) => {
          const msgs = [...s.messages];
          const idx = msgs.findIndex((m) => m.streaming);
          if (idx !== -1) {
            msgs[idx] = {
              ...msgs[idx],
              content: frame.answer || msgs[idx].content || frame.content || "",
              streaming: false,
              steps: [...streamBuffer],
              agentRole: frame.role,
            };
          } else if (frame.type === "error") {
            // Error arrived after done already finalised — append as system message
            msgs.push({
              id: crypto.randomUUID(),
              role: "system",
              content: frame.content || "Agent encountered an error",
              timestamp: Date.now(),
            });
          }
          streamBuffer = [];
          return {
            messages: msgs,
            sending: false,
            sessionId: frame.session_id ?? s.sessionId,
          };
        });
        return;
      }

      // Update streaming message in-place
      set((s) => {
        const msgs = [...s.messages];
        const idx = msgs.findIndex((m) => m.streaming);
        if (idx !== -1) {
          const contentParts: string[] = [];
          if (frame.type === "thought" && frame.content) contentParts.push(frame.content);
          if (frame.type === "answer" && frame.content) contentParts.push(frame.content);

          if (contentParts.length > 0) {
            const prev = msgs[idx].content;
            msgs[idx] = {
              ...msgs[idx],
              content: prev ? `${prev}\n${contentParts.join("\n")}` : contentParts.join("\n"),
              steps: [...streamBuffer],
            };
          }
        }
        return { messages: msgs };
      });
    });

    const unsub2 = onAgentConnectionChange((connected) => {
      set({ wsConnected: connected });
    });

    return () => {
      unsub1();
      unsub2();
      disconnectAgentStream();
    };
  },
}));
