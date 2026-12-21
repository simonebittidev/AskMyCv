"use client";

import { ArrowUpRight, Award, BookOpen, Download, GitCommitHorizontal, Globe, GraduationCap, Mail, MapPin, MessageSquareText, Star } from "lucide-react";
import Link from "next/link";
import type { ComponentType, ReactNode } from "react";
import type { Contact, Credential, ProfileResponse } from "@/lib/api";
import { formatDuration, formatMonth, formatRelative, useI18n } from "@/lib/i18n";
import { cn } from "@/lib/site";
import { useApi } from "@/lib/use-api";
import { GitHubMark, LinkedInMark } from "./meta";

type Icon = ComponentType<{ size?: number; className?: string }>;

const CONTACT_ICONS: Record<Contact["kind"], Icon> = {
  email: Mail,
  linkedin: LinkedInMark,
  github: GitHubMark,
  website: Globe,
};

const CREDENTIAL_ICONS: Record<Credential["kind"], Icon> = {
  certification: Award,
  course: BookOpen,
  award: Star,
};

function Section({ title, children, className }: { title: string; children: ReactNode; className?: string }) {
  return (
    <section className={cn("animate-rise", className)}>
      <h2 className="text-xs font-medium tracking-[0.14em] text-muted uppercase">{title}</h2>
      <div className="mt-4">{children}</div>
    </section>
  );
}

const ask = (question: string) => `/?q=${encodeURIComponent(question)}`;

export function JourneyView() {
  const { t, locale } = useI18n();
  const { data, error } = useApi<ProfileResponse>("/api/profile");

  if (!data) {
    return (
      <div className="mx-auto max-w-5xl px-5 py-16">
        {error ? (
          <p className="text-muted">{t(error.status === 503 ? "errors.unavailable" : "errors.failed")}</p>
        ) : (
          <div className="space-y-4" aria-label={t("common.loading")}>
            <div className="h-12 w-2/3 animate-pulse rounded-xl bg-raised" />
            <div className="h-5 w-1/2 animate-pulse rounded bg-raised" />
            <div className="mt-10 h-64 animate-pulse rounded-2xl bg-raised" />
          </div>
        )}
      </div>
    );
  }

  const { profile, stats } = data;
  const first = profile.name.split(" ")[0];
  const period = (start: string | null, end: string | null) =>
    [formatMonth(start, locale), end ? formatMonth(end, locale) : t("journey.present")].filter(Boolean).join(" – ");
  const sourceCount = Object.values(stats.sources).reduce((a, b) => a + (b ?? 0), 0);

  return (
    <div className="mx-auto max-w-5xl px-5 pt-12 pb-20 sm:pt-16">
      <header className="animate-rise">
        <p className="text-xs font-medium tracking-[0.14em] text-accent uppercase">{t("journey.title")}</p>
        <h1 className="mt-3 font-serif text-5xl leading-[1.05] tracking-tight sm:text-6xl">{profile.name}</h1>
        <p className="mt-3 max-w-2xl text-lg text-pretty text-muted">{profile.headline}</p>
        <div className="mt-5 flex flex-wrap items-center gap-2">
          {profile.location ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-line px-3 py-1.5 text-sm text-muted">
              <MapPin className="size-4" aria-hidden="true" />
              {profile.location}
            </span>
          ) : null}
          {profile.contacts.map((contact) => {
            const Icon = CONTACT_ICONS[contact.kind];
            return (
              <a
                key={contact.url}
                href={contact.url}
                {...(contact.kind === "email" ? {} : { target: "_blank", rel: "noopener noreferrer" })}
                className="inline-flex items-center gap-1.5 rounded-full border border-line bg-surface/60 px-3 py-1.5 text-sm transition hover:border-accent/50"
              >
                <Icon size={14} className="size-3.5" aria-hidden="true" />
                {contact.label}
              </a>
            );
          })}
          {stats.cv_available ? (
            <a
              href="/api/cv"
              download
              className="inline-flex items-center gap-1.5 rounded-full bg-accent px-3.5 py-1.5 text-sm font-medium text-accent-ink transition hover:brightness-110"
            >
              <Download className="size-4" aria-hidden="true" />
              {t("action.downloadCv")}
            </a>
          ) : null}
        </div>
        <p className="mt-8 max-w-3xl text-[17px] leading-relaxed text-pretty">{profile.summary}</p>
      </header>

      <div className="mt-14 grid gap-14 lg:grid-cols-[1fr_19rem]">
        <div className="space-y-14">
          <Section title={t("journey.experience")}>
            <ol className="relative space-y-8 border-l border-line pl-6">
              {profile.experiences.map((job) => (
                <li key={`${job.organization}-${job.role}-${job.start}`} className="relative">
                  <span
                    aria-hidden="true"
                    className={cn(
                      "absolute top-1.5 -left-[1.86rem] size-3 rounded-full ring-4 ring-bg",
                      job.end ? "bg-line" : "bg-accent",
                    )}
                  />
                  <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
                    <h3 className="text-lg font-semibold tracking-tight">
                      {job.role} <span className="font-normal text-muted">· {job.organization}</span>
                    </h3>
                    <Link
                      href={ask(t("journey.askRole", { first, role: job.role, organization: job.organization }))}
                      className="inline-flex items-center gap-1 text-xs text-muted transition hover:text-accent"
                    >
                      <MessageSquareText className="size-3.5" aria-hidden="true" />
                      {t("journey.ask")}
                    </Link>
                  </div>
                  <p className="mt-0.5 text-sm text-muted">
                    {period(job.start, job.end)}
                    {formatDuration(job.start, job.end, locale) ? ` · ${formatDuration(job.start, job.end, locale)}` : ""}
                    {job.location ? ` · ${job.location}` : ""}
                  </p>
                  <p className="mt-2.5 leading-relaxed text-pretty">{job.summary}</p>
                  {job.highlights.length ? (
                    <ul className="mt-2.5 space-y-1.5 text-[15px] text-muted">
                      {job.highlights.map((h) => (
                        <li key={h} className="flex gap-2">
                          <span aria-hidden="true" className="mt-2.5 size-1 shrink-0 rounded-full bg-accent" />
                          {h}
                        </li>
                      ))}
                    </ul>
                  ) : null}
                  {job.technologies.length ? (
                    <ul className="mt-3 flex flex-wrap gap-1.5">
                      {job.technologies.map((tech) => (
                        <li key={tech} className="rounded-md bg-raised px-2 py-0.5 text-xs">
                          {tech}
                        </li>
                      ))}
                    </ul>
                  ) : null}
                </li>
              ))}
            </ol>
          </Section>

          {profile.education.length ? (
            <Section title={t("journey.education")}>
              <ul className="space-y-4">
                {profile.education.map((school) => (
                  <li key={`${school.institution}-${school.degree}`} className="flex gap-3">
                    <GraduationCap className="mt-0.5 size-5 shrink-0 text-accent" aria-hidden="true" />
                    <div>
                      <p className="font-medium">{school.degree}</p>
                      <p className="text-sm text-muted">
                        {school.institution}
                        {school.start || school.end ? ` · ${period(school.start, school.end)}` : ""}
                      </p>
                      {school.details ? <p className="mt-1 text-sm">{school.details}</p> : null}
                    </div>
                  </li>
                ))}
              </ul>
            </Section>
          ) : null}
        </div>

        <aside className="space-y-12">
          {profile.skill_groups.length ? (
            <Section title={t("journey.skills")}>
              <div className="space-y-5">
                {profile.skill_groups.map((group) => (
                  <div key={group.category}>
                    <h3 className="text-sm font-medium">{group.category}</h3>
                    <ul className="mt-2 flex flex-wrap gap-1.5">
                      {group.items.map((item) => (
                        <li key={item} className="rounded-full border border-line px-2.5 py-0.5 text-xs">
                          {item}
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            </Section>
          ) : null}
          {profile.languages.length ? (
            <Section title={t("journey.languages")}>
              <ul className="space-y-1.5 text-sm">
                {profile.languages.map((language) => (
                  <li key={language.name} className="flex justify-between gap-3">
                    <span>{language.name}</span>
                    <span className="text-muted">{language.level}</span>
                  </li>
                ))}
              </ul>
            </Section>
          ) : null}
          {profile.credentials.length ? (
            <Section title={t("journey.credentials")}>
              <ul className="space-y-3 text-sm">
                {profile.credentials.map((credential) => {
                  const Icon = CREDENTIAL_ICONS[credential.kind];
                  return (
                    <li key={`${credential.name}-${credential.date}`} className="flex gap-2.5">
                      <Icon className="mt-0.5 size-4 shrink-0 text-accent" aria-hidden="true" />
                      <span>
                        <span className="block font-medium">{credential.name}</span>
                        <span className="text-muted">
                          {[credential.issuer, formatMonth(credential.date, locale)].filter(Boolean).join(" · ")}
                        </span>
                      </span>
                    </li>
                  );
                })}
              </ul>
            </Section>
          ) : null}
          {profile.motivations.length ? (
            <Section title={t("journey.motivations")}>
              <ul className="space-y-2 text-sm leading-relaxed">
                {profile.motivations.map((m) => (
                  <li key={m} className="border-l-2 border-accent/40 pl-3">
                    {m}
                  </li>
                ))}
              </ul>
            </Section>
          ) : null}
        </aside>
      </div>

      {profile.projects.length ? (
        <Section title={t("journey.projects")} className="mt-16">
          <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {profile.projects.map((project) => (
              <li
                key={project.url}
                className="group flex flex-col rounded-2xl border border-line bg-surface/70 p-5 transition hover:-translate-y-0.5 hover:border-src-github/40 hover:shadow-lg"
              >
                <div className="flex items-start justify-between gap-3">
                  <a
                    href={project.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 font-semibold tracking-tight hover:text-src-github"
                  >
                    <GitHubMark size={15} className="size-[15px] shrink-0" />
                    {project.name}
                    <ArrowUpRight className="size-3.5 opacity-0 transition group-hover:opacity-100" aria-hidden="true" />
                  </a>
                  <span className="rounded-full bg-src-github/12 px-2 py-0.5 text-[10px] font-medium tracking-wide text-src-github uppercase">
                    {project.category}
                  </span>
                </div>
                <p className="mt-2.5 text-sm leading-relaxed text-pretty text-muted">{project.summary}</p>
                {project.technologies.length ? (
                  <ul className="mt-3 flex flex-wrap gap-1">
                    {project.technologies.slice(0, 6).map((tech) => (
                      <li key={tech} className="rounded-md bg-raised px-1.5 py-0.5 text-[11px]">
                        {tech}
                      </li>
                    ))}
                  </ul>
                ) : null}
                <div className="mt-auto flex items-center gap-3 pt-4 text-xs text-muted">
                  {project.language ? <span>{project.language}</span> : null}
                  {project.stars ? (
                    <span className="inline-flex items-center gap-1">
                      <Star className="size-3.5" aria-hidden="true" />
                      {project.stars}
                    </span>
                  ) : null}
                  {project.commits ? (
                    <span className="inline-flex items-center gap-1">
                      <GitCommitHorizontal className="size-3.5" aria-hidden="true" />
                      {t("journey.commits", { n: project.commits })}
                    </span>
                  ) : null}
                  <Link
                    href={ask(t("journey.askProject", { name: project.name }))}
                    className="ml-auto inline-flex items-center gap-1 transition hover:text-accent"
                  >
                    <MessageSquareText className="size-3.5" aria-hidden="true" />
                    {t("journey.ask")}
                  </Link>
                </div>
              </li>
            ))}
          </ul>
        </Section>
      ) : null}

      <footer className="mt-20 border-t border-line pt-6 text-xs text-muted">
        {t("journey.updated", { date: formatRelative(stats.built_at, locale), sources: sourceCount })}
      </footer>
    </div>
  );
}
