"use client";

import { createContext, type ReactNode, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, type EntityRef, type SourceRef, type Stage, streamChat, type Turn } from "@/lib/api";

export type ChatErrorCode = "rate_limited" | "unavailable" | "failed" | "network";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  stages?: Stage[];
  queries?: string[];
  candidates?: number;
  sources?: SourceRef[];
  entities?: EntityRef[];
  followUps?: string[];
  error?: { code: ChatErrorCode; retryAfter?: number };
  streaming?: boolean;
  stopped?: boolean;
}

interface Chat {
  messages: ChatMessage[];
  busy: boolean;
  ask: (question: string) => void;
  stop: () => void;
  reset: () => void;
}

const STORAGE_KEY = "askmycv:chat";
const ChatContext = createContext<Chat | null>(null);
let counter = 0;
const uid = () => `${Date.now().toString(36)}-${(counter++).toString(36)}`;

function toError(error: unknown): ChatMessage["error"] {
  if (error instanceof ApiError) {
    if (error.status === 429) return { code: "rate_limited", retryAfter: error.retryAfter ?? 60 };
    if (error.status === 503) return { code: "unavailable" };
    return { code: "failed" };
  }
  return { code: "network" };
}

/** Lives in the root layout: the conversation survives navigation, and reloads via sessionStorage. */
export function ChatProvider({ children }: { children: ReactNode }) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const current = useRef<ChatMessage[]>([]);
  const controller = useRef<AbortController | null>(null);
  current.current = messages;
  const busy = messages.some((m) => m.streaming);

  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(STORAGE_KEY);
      if (saved) setMessages(JSON.parse(saved) as ChatMessage[]);
    } catch {
      sessionStorage.removeItem(STORAGE_KEY);
    }
  }, []);

  useEffect(() => {
    if (!busy) sessionStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-40)));
  }, [messages, busy]);

  const update = useCallback((id: string, patch: (message: ChatMessage) => Partial<ChatMessage>) => {
    setMessages((all) => all.map((m) => (m.id === id ? { ...m, ...patch(m) } : m)));
  }, []);

  const ask = useCallback(
    (text: string) => {
      const question = text.trim().slice(0, 2000);
      if (!question || controller.current) return;
      const history: Turn[] = current.current
        .filter((m) => m.content && !m.error)
        .slice(-12)
        .map((m) => ({ role: m.role, content: m.content.slice(0, 8000) }));
      const id = uid();
      setMessages((all) => [
        ...all,
        { id: uid(), role: "user", content: question },
        { id, role: "assistant", content: "", streaming: true, stages: ["planning"] },
      ]);
      const abort = new AbortController();
      controller.current = abort;

      streamChat(
        question,
        history,
        (event) => {
          switch (event.type) {
            case "status":
              update(id, (m) => ({
                stages: [...(m.stages ?? []).filter((s) => s !== event.data.stage), event.data.stage],
                queries: event.data.queries ?? m.queries,
                candidates: event.data.candidates ?? m.candidates,
              }));
              break;
            case "sources":
              update(id, () => ({ sources: event.data.sources, entities: event.data.entities }));
              break;
            case "delta":
              update(id, (m) => ({ content: m.content + event.data.text }));
              break;
            case "follow_ups":
              update(id, () => ({ followUps: event.data.questions }));
              break;
            case "error":
              update(id, () => ({ error: { code: event.data.code === "unavailable" ? "unavailable" : "failed" } }));
              break;
          }
        },
        abort.signal,
      )
        .catch((error: unknown) => update(id, () => (abort.signal.aborted ? { stopped: true } : { error: toError(error) })))
        .finally(() => {
          controller.current = null;
          update(id, () => ({ streaming: false }));
        });
    },
    [update],
  );

  const stop = useCallback(() => controller.current?.abort(), []);

  const reset = useCallback(() => {
    controller.current?.abort();
    setMessages([]);
  }, []);

  const value = useMemo(() => ({ messages, busy, ask, stop, reset }), [messages, busy, ask, stop, reset]);
  return <ChatContext value={value}>{children}</ChatContext>;
}

export function useChat(): Chat {
  const context = useContext(ChatContext);
  if (!context) throw new Error("useChat outside ChatProvider");
  return context;
}
