"use client";

import { RotateCcw } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef } from "react";
import type { ProfileResponse } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { SITE } from "@/lib/site";
import { useApi } from "@/lib/use-api";
import { useChat } from "./chat-store";
import { Composer } from "./composer";
import { Hero } from "./hero";
import { AssistantMessage, UserMessage } from "./message";

/** `/?q=...` deep links (from the graph, the journey page or shared URLs) ask the question once. */
function QuestionFromUrl({ onQuestion }: { onQuestion: (q: string) => void }) {
  const params = useSearchParams();
  const router = useRouter();
  const handled = useRef<string | null>(null);
  const question = params.get("q");
  useEffect(() => {
    if (!question || handled.current === question) return;
    handled.current = question;
    onQuestion(question);
    router.replace("/", { scroll: false });
  }, [question, onQuestion, router]);
  return null;
}

export function ChatView() {
  const { t } = useI18n();
  const { messages, busy, ask, stop, reset } = useChat();
  const { data, error } = useApi<ProfileResponse>("/api/profile");
  const name = data?.profile.name ?? SITE.name;
  const follow = useRef(true);
  const stage = messages.at(-1)?.stages?.at(-1);

  useEffect(() => {
    const onScroll = () => {
      follow.current = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 160;
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (messages.length && follow.current) window.scrollTo({ top: document.documentElement.scrollHeight });
  }, [messages]);

  const send = (question: string) => {
    follow.current = true;
    ask(question);
  };

  return (
    <div className="mx-auto flex min-h-[calc(100dvh-4rem)] w-full max-w-3xl flex-col px-4 sm:px-6">
      <Suspense fallback={null}>
        <QuestionFromUrl onQuestion={send} />
      </Suspense>
      {messages.length === 0 ? (
        <Hero data={data} error={error} onAsk={send} />
      ) : (
        <section aria-label={t("chat.label")} className="flex-1 space-y-8 pt-6 pb-10">
          <div className="flex justify-end">
            <button
              type="button"
              onClick={reset}
              className="inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs text-muted transition hover:bg-raised hover:text-ink"
            >
              <RotateCcw className="size-3.5" aria-hidden="true" />
              {t("action.newChat")}
            </button>
          </div>
          {messages.map((message, i) =>
            message.role === "user" ? (
              <UserMessage key={message.id} message={message} />
            ) : (
              <AssistantMessage key={message.id} message={message} last={i === messages.length - 1} onAsk={send} />
            ),
          )}
        </section>
      )}
      <p className="sr-only" aria-live="polite">
        {busy && stage ? t(`stage.${stage}`, { n: "" }) : ""}
      </p>
      <div className="sticky bottom-0 z-10 -mx-2 bg-gradient-to-t from-bg from-60% to-transparent px-2 pt-6 pb-3">
        <Composer busy={busy} onSend={send} onStop={stop} />
        <p className="mt-2 text-center text-[11px] text-pretty text-muted">{t("composer.disclaimer", { name })}</p>
      </div>
    </div>
  );
}
