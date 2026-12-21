"use client";

import { ArrowUpRight, Briefcase, Cloud, FileDown, FolderGit2, Sparkles, Target } from "lucide-react";
import type { ApiError, ProfileResponse } from "@/lib/api";
import { formatRelative, type MessageKey, useI18n } from "@/lib/i18n";
import { cn, SITE } from "@/lib/site";
import { SOURCE_ORDER, SOURCES } from "../meta";

interface Props {
  data?: ProfileResponse;
  error?: ApiError;
  onAsk: (question: string) => void;
}

export function Hero({ data, error, onAsk }: Props) {
  const { t, locale } = useI18n();
  const profile = data?.profile;
  const stats = data?.stats;
  const name = profile?.name ?? SITE.name;
  const first = name.split(" ")[0];
  const project = profile?.projects[0]?.name;

  const prompts: { icon: typeof Briefcase; title: MessageKey; question: string; span?: string }[] = [
    { icon: Briefcase, title: "prompt.now.title", question: t("prompt.now.q", { first }), span: "sm:col-span-2" },
    { icon: Sparkles, title: "prompt.ai.title", question: t("prompt.ai.q", { first }) },
    { icon: Cloud, title: "prompt.cloud.title", question: t("prompt.cloud.q", { first }) },
    {
      icon: FolderGit2,
      title: "prompt.project.title",
      question: project ? t("prompt.project.q", { project }) : t("prompt.projects.q"),
    },
    { icon: Target, title: "prompt.skills.title", question: t("prompt.skills.q", { first }) },
    ...(stats?.cv_available
      ? [{ icon: FileDown, title: "prompt.cv.title" as const, question: t("prompt.cv.q"), span: "sm:col-span-3" }]
      : []),
  ];

  const numbers = [
    { value: profile?.years_of_experience, label: t("stats.years") },
    { value: profile?.projects.length, label: t("stats.projects") },
    { value: stats?.entities, label: t("stats.entities") },
    { value: stats?.relations, label: t("stats.relations") },
  ].filter((n) => n.value);

  return (
    <section className="flex flex-1 flex-col justify-center py-10 sm:py-14">
      <div className="animate-rise">
        {stats ? (
          <p className="inline-flex items-center gap-2 rounded-full border border-line bg-surface/70 px-3 py-1 text-xs text-muted">
            <span className="relative flex size-2">
              <span className="absolute inline-flex size-full animate-ping rounded-full bg-src-doc/60 motion-reduce:hidden" />
              <span className="relative inline-flex size-2 rounded-full bg-src-doc" />
            </span>
            {t("hero.updated", { date: formatRelative(stats.built_at, locale) })}
          </p>
        ) : null}
        <h1 className="mt-5 font-serif text-[2.6rem] leading-[1.05] tracking-tight text-balance sm:text-6xl">
          {t("hero.title")} <span className="text-accent italic">{name}</span>
        </h1>
        <p className="mt-4 max-w-2xl text-lg text-pretty text-muted">
          {profile ? (
            <>
              {profile.headline}
              {profile.location ? <span className="whitespace-nowrap"> · {profile.location}</span> : null}
            </>
          ) : error ? (
            t("hero.fallback")
          ) : (
            <span className="inline-block h-5 w-72 max-w-full animate-pulse rounded bg-raised align-middle" />
          )}
        </p>
      </div>

      {numbers.length ? (
        <dl className="mt-8 grid animate-rise grid-cols-2 gap-x-6 gap-y-4 [animation-delay:80ms] sm:grid-cols-4">
          {numbers.map((n) => (
            <div key={n.label} className="border-l border-line pl-4">
              <dt className="sr-only">{n.label}</dt>
              <dd className="font-serif text-3xl tabular-nums">{n.value}</dd>
              <dd className="text-xs text-muted">{n.label}</dd>
            </div>
          ))}
        </dl>
      ) : null}

      {stats ? (
        <div className="mt-6 flex animate-rise flex-wrap items-center gap-2 text-xs [animation-delay:120ms]">
          <span className="mr-1 text-muted">{t("hero.groundedIn")}</span>
          {SOURCE_ORDER.filter((kind) => stats.sources[kind]).map((kind) => {
            const { icon: Icon, tone, label } = SOURCES[kind];
            const count = stats.sources[kind] ?? 0;
            return (
              <span key={kind} className={cn("inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 ring-1 ring-inset", tone)}>
                <Icon size={12} className="size-3" />
                <span className="font-medium text-ink">{t(label)}</span>
                {count > 1 ? <span className="tabular-nums opacity-80">{count}</span> : null}
              </span>
            );
          })}
        </div>
      ) : null}

      {error?.status === 503 ? (
        <p role="status" className="mt-6 rounded-2xl border border-src-cv/30 bg-src-cv/10 px-4 py-3 text-sm">
          {t("errors.unavailable")}
        </p>
      ) : null}

      <ul className="mt-10 grid animate-rise grid-cols-1 gap-3 [animation-delay:160ms] sm:grid-cols-3">
        {prompts.map(({ icon: Icon, title, question, span }) => (
          <li key={title} className={span}>
            <button
              type="button"
              onClick={() => onAsk(question)}
              className="group flex h-full w-full flex-col gap-3 rounded-2xl border border-line bg-surface/70 p-4 text-left shadow-[0_1px_0_var(--line)] transition hover:-translate-y-0.5 hover:border-accent/40 hover:shadow-lg hover:shadow-accent/5 focus-visible:outline-2 focus-visible:outline-accent"
            >
              <span className="flex items-center justify-between">
                <span className="inline-flex items-center gap-2 text-xs font-medium tracking-wide text-muted uppercase">
                  <Icon className="size-4 text-accent" aria-hidden="true" />
                  {t(title)}
                </span>
                <ArrowUpRight
                  className="size-4 text-muted opacity-0 transition group-hover:opacity-100"
                  aria-hidden="true"
                />
              </span>
              <span className="text-[15px] leading-snug text-pretty">{question}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
