import { useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Bot,
  Send,
  Trash2,
  Zap,
  Loader2,
  Wifi,
  WifiOff,
  Sparkles,
  User,
  ArrowUp,
  Globe,
  Copy,
  Check,
} from "lucide-react";
import { useChatStore } from "../../store/chatStore";
import { AgentStepsAccordion } from "./AgentStepsAccordion";
import clsx from "clsx";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
export function AgentChat() {
  const messages = useChatStore((s) => s.messages);
  const sending = useChatStore((s) => s.sending);
  const wsConnected = useChatStore((s) => s.wsConnected);
  const streamMode = useChatStore((s) => s.streamMode);
  const sendChat = useChatStore((s) => s.sendChat);
  const sendStream = useChatStore((s) => s.sendStream);
  const clearMessages = useChatStore((s) => s.clearMessages);
  const startAgentWs = useChatStore((s) => s.startAgentWs);

  const [input, setInput] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const cleanup = startAgentWs();
    return cleanup;
  }, [startAgentWs]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  function handleSend(override?: string) {
    const msg = (override ?? input).trim();
    if (!msg || sending) return;

    setInput("");
    if (streamMode) {
      sendStream(msg);
    } else {
      sendChat(msg);
    }
  }

  function sendSuggestion(text: string) {
    if (sending) return;
    setInput("");
    if (streamMode) {
      sendStream(text);
    } else {
      sendChat(text);
    }
  }

  // ── Quick action suggestions (grounded in Uni-Vision KB) ──────────────

  const quickActions = [
    { label: "What is Uni-Vision?", icon: Sparkles, action: "Give me a concise overview of the Uni-Vision prototype." },
    { label: "Autonomous pipeline", icon: Zap, action: "Explain how the autonomous detection pipeline works end-to-end." },
    { label: "Fire & smoke detection", icon: Bot, action: "How does fire and smoke detection work in this prototype?" },
    { label: "Anomaly reports", icon: Globe, action: "How are anomaly reports generated and what do they contain?" },
    { label: "Deployment", icon: Wifi, action: "How do I deploy Uni-Vision on Windows with Docker?" },
  ];

  return (
    <section
      className="flex flex-col overflow-hidden"
      style={{ height: 420 }}
    >
      {/* ── Header with gradient accent ──────────────────────── */}
      <div className="relative flex items-center justify-between px-4 py-2.5 bg-gradient-to-r from-orange-500 via-orange-500 to-amber-500">
        {/* Top gradient line */}
        <div className="absolute inset-x-0 top-0 h-[1px] bg-gradient-to-r from-transparent via-amber-500/50 to-transparent" />

        <div className="flex items-center gap-2.5">
          <div className="relative flex h-7 w-7 items-center justify-center rounded-lg bg-white/20 ring-1 ring-white/40">
            <Bot size={14} className="text-white" />
            {/* Online pulse */}
            {wsConnected && (
              <span className="absolute -top-0.5 -right-0.5 h-2 w-2 rounded-full bg-amber-400 ring-2 ring-[#FFEBD8]">
                <span className="absolute inset-0 animate-ping rounded-full bg-amber-400 opacity-40" />
              </span>
            )}
          </div>
          <div>
            <span className="text-[11px] font-bold text-white tracking-wide">
              Uni-Vision Assistant
            </span>
            <span className="flex items-center gap-1 text-[9px] text-white/80">
              <span className="h-1 w-1 rounded-full bg-amber-300" />
              Powered by Gemini
            </span>
          </div>
        </div>
        <button
          onClick={clearMessages}
          className="rounded-md p-1.5 text-stone-500 hover:bg-orange-100/50 hover:text-rose-400 transition-all"
          title="Clear chat"
        >
          <Trash2 size={12} />
        </button>
      </div>

      {/* ── Messages area ────────────────────────────────────── */}
      <div
        ref={scrollRef}
        className="flex-1 overflow-auto px-3 py-3 space-y-3 scrollbar-thin scrollbar-thumb-stone-700/40"
      >
        {messages.length === 0 && (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4 }}
            className="flex flex-col items-center justify-center h-full text-center px-2"
          >
            {/* Central icon */}
            <div className="relative mb-4">
              <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-amber-500/15 to-yellow-500/15 ring-1 ring-amber-500/20">
                <Sparkles size={24} className="text-amber-600" />
              </div>
              <div className="absolute -inset-3 rounded-3xl bg-amber-500/5 blur-xl" />
            </div>

            <h3 className="text-sm font-bold text-stone-700 mb-1">
              How can I help?
            </h3>
            <p className="text-[10px] text-stone-500 leading-relaxed max-w-[240px]">
              Ask anything about the Uni-Vision prototype — architecture, pipeline, detection models, deployment, and reports.
            </p>

            {/* Quick actions */}
            <div className="mt-4 flex flex-col gap-1.5 w-full max-w-[260px]">
              {quickActions.map((qa) => (
                <button
                  key={qa.label}
                  onClick={() => sendSuggestion(qa.action)}
                  className="group flex items-center gap-2 rounded-lg border border-orange-200 bg-orange-50 px-3 py-2 text-left transition-all hover:border-amber-500/30 hover:bg-amber-100/20"
                >
                  <qa.icon size={12} className="text-stone-500 group-hover:text-amber-600 transition-colors shrink-0" />
                  <span className="text-[10px] text-stone-600 group-hover:text-stone-800 transition-colors">
                    {qa.label}
                  </span>
                </button>
              ))}
            </div>
          </motion.div>
        )}

        <AnimatePresence>
          {messages.map((msg, i) => (
            <motion.div
              key={msg.id}
              initial={{ opacity: 0, y: 6, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.2, delay: i === messages.length - 1 ? 0.05 : 0 }}
              className={clsx("flex gap-2", msg.role === "user" ? "justify-end" : "justify-start")}
            >
              {/* Avatar — assistant only */}
              {msg.role !== "user" && (
                <div className="shrink-0 mt-0.5">
                  <div
                    className={clsx(
                      "flex h-6 w-6 items-center justify-center rounded-md",
                      msg.role === "system"
                        ? "bg-rose-500/15 ring-1 ring-rose-500/30"
                        : "bg-gradient-to-br from-amber-500/20 to-yellow-500/20 ring-1 ring-amber-500/30",
                    )}
                  >
                    <Bot
                      size={12}
                      className={msg.role === "system" ? "text-rose-400" : "text-amber-600"}
                    />
                  </div>
                </div>
              )}

              {/* Message bubble */}
              <div
                className={clsx(
                  "max-w-[80%] rounded-xl px-3 py-2 text-[11px] leading-relaxed",
                  msg.role === "user"
                    ? "bg-gradient-to-br from-amber-600/90 to-yellow-600/80 text-white rounded-tr-sm shadow-lg shadow-amber-200/30"
                    : msg.role === "system"
                      ? "bg-rose-950/25 text-rose-300 border border-rose-800/30 rounded-tl-sm"
                      : "bg-white/80 text-stone-700 border border-orange-200 rounded-tl-sm backdrop-blur-sm",
                )}
              >
                {msg.streaming && !msg.content ? (
                  <span className="flex items-center gap-2 text-stone-400 py-0.5">
                    <span className="flex gap-0.5">
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-bounce" style={{ animationDelay: "0ms" }} />
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-bounce" style={{ animationDelay: "150ms" }} />
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-bounce" style={{ animationDelay: "300ms" }} />
                    </span>
                    <span className="text-[10px]">Thinking...</span>
                  </span>
                ) : (
                  <div className="prose prose-invert prose-xs max-w-none
                    prose-p:my-1 prose-p:leading-relaxed
                    prose-pre:bg-orange-100 prose-pre:border prose-pre:border-orange-200 prose-pre:rounded-lg prose-pre:text-[10px] prose-pre:p-2
                    prose-code:text-amber-700 prose-code:bg-orange-100 prose-code:rounded prose-code:px-1 prose-code:py-0.5 prose-code:text-[10px] prose-code:before:content-none prose-code:after:content-none
                    prose-headings:text-stone-800 prose-headings:font-semibold
                    prose-strong:text-amber-700
                    prose-a:text-yellow-600 prose-a:no-underline hover:prose-a:underline
                    prose-ul:my-1 prose-ol:my-1 prose-li:my-0
                    prose-table:text-[10px]
                    [&_pre]:relative"
                  >
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {msg.content}
                    </ReactMarkdown>
                  </div>
                )}
                {msg.agentRole && (
                  <span className={clsx(
                    "mt-1.5 flex items-center gap-1 text-[8px] uppercase tracking-widest font-bold",
                    msg.role === "user" ? "text-white/50" : "text-stone-500",
                  )}>
                    <Zap size={7} />
                    {msg.agentRole}
                  </span>
                )}
                {msg.role === "assistant" && msg.steps && msg.steps.length > 0 && (
                  <AgentStepsAccordion steps={msg.steps} />
                )}
                {msg.role === "assistant" &&
                  !msg.streaming &&
                  msg.suggestions &&
                  msg.suggestions.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {msg.suggestions.map((s) => (
                        <button
                          key={s}
                          onClick={() => sendSuggestion(s)}
                          disabled={sending}
                          className="group flex items-center gap-1 rounded-full border border-amber-300/60 bg-amber-50 px-2.5 py-1 text-[10px] text-amber-700 transition-all hover:bg-amber-100 hover:border-amber-400 disabled:opacity-50 disabled:cursor-not-allowed"
                          title="Ask this follow-up"
                        >
                          <ArrowUp size={9} className="rotate-45 text-amber-500 group-hover:text-amber-600" />
                          <span className="truncate max-w-[200px]">{s}</span>
                        </button>
                      ))}
                    </div>
                  )}
              </div>

              {/* Avatar — user only */}
              {msg.role === "user" && (
                <div className="shrink-0 mt-0.5">
                  <div className="flex h-6 w-6 items-center justify-center rounded-md bg-gradient-to-br from-orange-500/20 to-orange-500/20 ring-1 ring-orange-500/30">
                    <User size={12} className="text-orange-600" />
                  </div>
                </div>
              )}
            </motion.div>
          ))}
        </AnimatePresence>

        {/* Typing indicator */}
        {sending && messages[messages.length - 1]?.role === "user" && (
          <motion.div
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            className="flex items-center gap-2 pl-1"
          >
            <div className="flex h-6 w-6 items-center justify-center rounded-md bg-gradient-to-br from-amber-500/20 to-yellow-500/20 ring-1 ring-amber-500/30">
              <Bot size={12} className="text-amber-600" />
            </div>
            <div className="flex items-center gap-1 rounded-xl bg-white/80 border border-orange-200 px-3 py-2">
              <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-bounce" style={{ animationDelay: "0ms" }} />
              <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-bounce" style={{ animationDelay: "150ms" }} />
              <span className="h-1.5 w-1.5 rounded-full bg-amber-400 animate-bounce" style={{ animationDelay: "300ms" }} />
            </div>
          </motion.div>
        )}
      </div>

      {/* ── Input area ───────────────────────────────────────── */}
      <div className="relative border-t border-orange-300 bg-orange-50 p-2.5">
        <form
          onSubmit={(e) => { e.preventDefault(); handleSend(); }}
          className="flex items-end gap-2"
        >
          <div className="relative flex-1">
            <input
              className="w-full rounded-xl border border-orange-200 bg-white px-3.5 py-2 pr-8 text-[11px] text-stone-800 placeholder:text-stone-500 focus:border-amber-500/40 focus:outline-none focus:ring-1 focus:ring-amber-500/20 transition-all"
              placeholder="Ask about Uni-Vision…"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={sending}
            />
            {!wsConnected && (
              <WifiOff size={10} className="absolute right-3 top-1/2 -translate-y-1/2 text-stone-400" />
            )}
          </div>
          <button
            type="submit"
            disabled={!input.trim() || sending}
            className={clsx(
              "flex h-8 w-8 shrink-0 items-center justify-center rounded-xl transition-all",
              input.trim() && !sending
                ? "bg-gradient-to-br from-amber-500 to-yellow-500 text-white shadow-lg shadow-amber-200/40 hover:shadow-amber-200/60 hover:scale-105"
                : "bg-orange-100/50 text-stone-400 cursor-not-allowed",
            )}
          >
            {sending ? (
              <Loader2 size={13} className="animate-spin" />
            ) : (
              <ArrowUp size={14} />
            )}
          </button>
        </form>
      </div>
    </section>
  );
}
