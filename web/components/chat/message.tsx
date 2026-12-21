"use client";

import { ArrowRight, Check, CircleAlert, Loader2 } from "lucide-react";
import Link from "next/link";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { SourceRef, Stage } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { cn, SITE } from "@/lib/site";
import { CopyButton } from "../header";
import { GROUPS, groupOf, SOURCES } from "../meta";
import type { ChatMessage } from "./chat-store";

const INITIALS = SITE.name
  .split(/\s+/)
  .map((word) => word[0])
  .join("");

const CITATION = /\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\](?!\()/g;

/** "[1, 3]" -> links the renderer turns into citation chips (Markdown links stay untouched). */
const linkCitations = (text: string) =>
  text.replace(CITATION, (_, numbers: string) =>
    numbers
      .split(/\s*,\s*/)
      .map((n) => `[${n}](#cite-${n})`)
      .join(""),
  );

export const stripCitations = (text: string) => text.replace(/\s?\[\d{1,2}(?:\s*,\s*\d{1,2})*\](?!\()/g, "");

function Citation({ n, source, anchor }: { n: number; source?: SourceRef; anchor: string }) {
  const { t } = useI18n();
  const chip = useRef<HTMLAnchorElement>(null);
  const [rect, setRect] = useState<DOMRect | null>(null);

  useEffect(() => {
    if (!rect) return;
    const hide = () => setRect(null);
    window.addEventListener("scroll", hide, { passive: true, once: true });
    return () => window.removeEventListener("scroll", hide);
  }, [rect]);

  if (!source) return <sup className="text-muted">[{n}]</sup>;
  const meta = SOURCES[source.kind];
  const Icon = meta.icon;
  const tipId = `${anchor}-tip-${n}`;
  const show = () => setRect(chip.current?.getBoundingClientRect() ?? null);
  const hide = () => setRect(null);
  const above = rect ? rect.top > 240 : true;

  return (
    <>
      <a
        ref={chip}
        href={`#${anchor}-${n}`}
        aria-describedby={rect ? tipId : undefined}
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
        className={cn(
          "mx-0.5 inline-grid h-[1.15rem] min-w-[1.15rem] place-items-center rounded-md px-1 align-[0.12em] font-mono text-[0.68rem] font-semibold no-underline ring-1 ring-inset transition hover:brightness-110",
          meta.tone,
        )}
      >
        {n}
      </a>
      {rect
        ? createPortal(
            // portal: escapes the sticky header and the messages' stacking contexts
            <span
              id={tipId}
              role="tooltip"
              style={{
                left: Math.min(Math.max(rect.left + rect.width / 2 - 144, 8), window.innerWidth - 296),
                top: above ? rect.top - 8 : rect.bottom + 8,
              }}
              className={cn(
                "pointer-events-none fixed z-50 block w-72 animate-rise rounded-xl border border-line bg-surface p-3 text-left text-xs leading-relaxed text-ink shadow-xl",
                above && "-translate-y-full",
              )}
            >
              <span className="flex items-center gap-1.5 font-medium">
                <Icon size={12} className="size-3 shrink-0" />
                <span className="truncate">{source.title}</span>
                <span className="ml-auto shrink-0 text-muted">{t(meta.label)}</span>
              </span>
              <span className="mt-0.5 block truncate text-muted">{source.section}</span>
              <span className="mt-1.5 line-clamp-4 block text-muted">{source.snippet}</span>
            </span>,
            document.body,
          )
        : null}
    </>
  );
}

const Markdown = memo(function Markdown({
  content,
  sources,
  anchor,
  streaming,
}: {
  content: string;
  sources?: SourceRef[];
  anchor: string;
  streaming?: boolean;
}) {
  const text = useMemo(() => linkCitations(content), [content]);
  const components = useMemo<Components>(
    () => ({
      a: ({ href, children }) => {
        if (href?.startsWith("#cite-")) {
          const n = Number(href.slice(6));
          return <Citation n={n} source={sources?.find((s) => s.n === n)} anchor={anchor} />;
        }
        const external = href ? /^https?:/i.test(href) : false;
        return (
          <a
            href={href}
            {...(external ? { target: "_blank", rel: "noopener noreferrer" } : {})}
            {...(href === "/api/cv" ? { download: true } : {})}
          >
            {children}
          </a>
        );
      },
    }),
    [sources, anchor],
  );
  return (
    <div className={cn("answer text-[15.5px]", streaming && "streaming")}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  );
});

function Pipeline({ message }: { message: ChatMessage }) {
  const { t } = useI18n();
  const stages: Stage[] = message.stages ?? ["planning"];
  return (
    <ol className="space-y-2 text-sm" aria-label={t("answer.assistant")}>
      {stages.map((stage, i) => {
        const active = i === stages.length - 1;
        return (
          <li key={stage} className={cn("flex items-start gap-2.5 animate-rise", !active && "text-muted")}>
            <span className="mt-0.5 grid size-4 place-items-center">
              {active ? (
                <Loader2 className="size-4 animate-spin text-accent" aria-hidden="true" />
              ) : (
                <Check className="size-4 text-src-doc" aria-hidden="true" />
              )}
            </span>
            <span className="min-w-0">
              <span className={cn(active && "shimmer")}>{t(`stage.${stage}`, { n: message.candidates ?? "" })}</span>
              {stage === "searching" && message.queries?.length ? (
                <span className="mt-1.5 flex flex-wrap gap-1.5">
                  {message.queries.map((q) => (
                    <code key={q} className="rounded-md bg-raised px-1.5 py-0.5 font-mono text-[11px] text-muted">
                      {q}
                    </code>
                  ))}
                </span>
              ) : null}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

function Sources({ message, anchor }: { message: ChatMessage; anchor: string }) {
  const { t } = useI18n();
  const sources = message.sources ?? [];
  return (
    <section aria-label={t("answer.sources")}>
      <h3 className="flex items-baseline gap-2 text-xs font-medium tracking-wide text-muted uppercase">
        {t("answer.sources")}
        {message.candidates ? (
          <span className="font-normal tracking-normal normal-case">
            {t("answer.trace", { sources: sources.length, candidates: message.candidates })}
          </span>
        ) : null}
      </h3>
      <ol className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
        {sources.map((source) => {
          const meta = SOURCES[source.kind];
          const Icon = meta.icon;
          const body = (
            <>
              <span className={cn("grid size-7 shrink-0 place-items-center rounded-lg ring-1 ring-inset", meta.tone)}>
                <Icon size={14} className="size-3.5" />
              </span>
              <span className="min-w-0">
                <span className="flex items-center gap-1.5 text-sm">
                  <span className="font-mono text-[11px] text-muted">{source.n}</span>
                  <span className="truncate font-medium">{source.title}</span>
                </span>
                <span className="block truncate text-xs text-muted">{source.section}</span>
              </span>
            </>
          );
          const className =
            "flex items-center gap-2.5 rounded-xl border border-line bg-surface/60 p-2 transition target:ring-2 target:ring-accent";
          return (
            <li key={source.id} id={`${anchor}-${source.n}`} className="scroll-mt-24">
              {source.url ? (
                <a
                  href={source.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className={cn(className, "hover:border-accent/40")}
                >
                  {body}
                </a>
              ) : (
                <div className={className}>{body}</div>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

export function UserMessage({ message }: { message: ChatMessage }) {
  const { t } = useI18n();
  return (
    <div className="flex animate-rise justify-end">
      <p className="sr-only">{t("answer.you")}:</p>
      <div className="max-w-[85%] rounded-3xl rounded-br-lg bg-ink px-4 py-2.5 text-[15px] whitespace-pre-wrap text-bg">
        {message.content}
      </div>
    </div>
  );
}

export function AssistantMessage({
  message,
  last,
  onAsk,
}: {
  message: ChatMessage;
  last: boolean;
  onAsk: (question: string) => void;
}) {
  const { t } = useI18n();
  const anchor = `src-${message.id}`;
  const done = !message.streaming;
  const error = message.error;
  return (
    <article className="flex animate-rise gap-3" aria-busy={message.streaming || undefined}>
      <span
        aria-hidden="true"
        className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-lg bg-accent/10 text-[0.65rem] font-bold tracking-tight text-accent ring-1 ring-accent/20"
      >
        {INITIALS}
      </span>
      <div className="min-w-0 flex-1 space-y-4">
        <p className="sr-only">{t("answer.assistant")}:</p>
        {message.streaming && !message.content ? <Pipeline message={message} /> : null}
        {message.content ? (
          <Markdown content={message.content} sources={message.sources} anchor={anchor} streaming={message.streaming} />
        ) : null}
        {message.stopped ? <p className="text-sm text-muted">{t("answer.stopped")}</p> : null}
        {error ? (
          <p role="alert" className="flex items-start gap-2 rounded-2xl border border-src-letter/30 bg-src-letter/10 px-3.5 py-2.5 text-sm">
            <CircleAlert className="mt-0.5 size-4 shrink-0 text-src-letter" aria-hidden="true" />
            {t(`errors.${error.code}`, { seconds: error.retryAfter ?? 60 })}
          </p>
        ) : null}
        {done && message.sources?.length && message.content ? <Sources message={message} anchor={anchor} /> : null}
        {done && message.entities?.length ? (
          <section aria-label={t("answer.topics")} className="flex flex-wrap items-center gap-1.5">
            <h3 className="mr-1 text-xs font-medium tracking-wide text-muted uppercase">{t("answer.topics")}</h3>
            {message.entities.map((entity) => (
              <Link
                key={entity.id}
                href={`/graph?focus=${entity.id}`}
                className="inline-flex items-center gap-1.5 rounded-full border border-line px-2.5 py-1 text-xs transition hover:border-accent/50 hover:bg-surface"
              >
                <span className="size-2 rounded-full" style={{ background: GROUPS[groupOf(entity.type)].color }} />
                {entity.name}
              </Link>
            ))}
          </section>
        ) : null}
        {done && last && message.followUps?.length ? (
          <section aria-label={t("answer.followUps")}>
            <h3 className="text-xs font-medium tracking-wide text-muted uppercase">{t("answer.followUps")}</h3>
            <ul className="mt-2 flex flex-col items-start gap-1.5">
              {message.followUps.map((question) => (
                <li key={question}>
                  <button
                    type="button"
                    onClick={() => onAsk(question)}
                    className="group inline-flex items-center gap-2 rounded-full border border-line bg-surface/60 px-3.5 py-1.5 text-left text-sm transition hover:border-accent/50 hover:text-accent"
                  >
                    {question}
                    <ArrowRight className="size-3.5 shrink-0 transition group-hover:translate-x-0.5" aria-hidden="true" />
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ) : null}
        {done && message.content ? (
          <div className="-ml-2.5 flex">
            <CopyButton text={stripCitations(message.content)} label={t("action.copy")} />
          </div>
        ) : null}
      </div>
    </article>
  );
}
