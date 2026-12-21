"use client";

import { ArrowUp, Square } from "lucide-react";
import { type FormEvent, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useI18n } from "@/lib/i18n";
import { cn } from "@/lib/site";

const LIMIT = 2000;

export function Composer({ busy, onSend, onStop }: { busy: boolean; onSend: (q: string) => void; onStop: () => void }) {
  const { t } = useI18n();
  const [value, setValue] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);

  useLayoutEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [value]);

  useEffect(() => {
    if (matchMedia("(pointer: fine)").matches) input.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (e.key === "/" && !target.closest("input, textarea, [contenteditable]")) {
        e.preventDefault();
        input.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const question = value.trim();
    if (!question || busy) return;
    onSend(question);
    setValue("");
  };

  return (
    <form
      onSubmit={submit}
      className="relative rounded-[1.4rem] border border-line bg-surface/90 shadow-xl shadow-ink/5 backdrop-blur-xl transition focus-within:border-accent/50 focus-within:ring-4 focus-within:ring-accent/10"
    >
      <label htmlFor="question" className="sr-only">
        {t("composer.label")}
      </label>
      <textarea
        id="question"
        ref={input}
        rows={1}
        maxLength={LIMIT}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
        }}
        placeholder={t("composer.placeholder")}
        className="block max-h-[200px] w-full resize-none bg-transparent py-3.5 pr-16 pl-4.5 text-[15.5px] outline-none placeholder:text-muted/80"
      />
      {value.length > LIMIT - 200 ? (
        <span className="absolute right-16 bottom-4 font-mono text-[11px] text-muted tabular-nums">
          {value.length}/{LIMIT}
        </span>
      ) : null}
      <div className="absolute right-2 bottom-2">
        {busy ? (
          <button
            type="button"
            onClick={onStop}
            aria-label={t("action.stop")}
            title={t("action.stop")}
            className="grid size-10 place-items-center rounded-full bg-ink text-bg transition hover:opacity-85"
          >
            <Square className="size-3.5 fill-current" />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!value.trim()}
            aria-label={t("action.send")}
            title={t("action.send")}
            className={cn(
              "grid size-10 place-items-center rounded-full transition",
              value.trim() ? "bg-accent text-accent-ink hover:brightness-110" : "bg-raised text-muted",
            )}
          >
            <ArrowUp className="size-[18px]" strokeWidth={2.4} />
          </button>
        )}
      </div>
    </form>
  );
}
