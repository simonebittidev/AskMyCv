"use client";

import { Check, Copy, Download, MessageSquareText, Moon, Route, Sun, Waypoints } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import type { ProfileResponse } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { cn, SITE } from "@/lib/site";
import { useTheme } from "@/lib/theme";
import { useApi } from "@/lib/use-api";

const iconButton =
  "inline-flex h-9 min-w-9 items-center justify-center gap-1.5 rounded-full px-2.5 text-sm text-muted transition hover:bg-raised hover:text-ink focus-visible:outline-2 focus-visible:outline-accent";

export function CopyButton({ text, label, className }: { text: string; label: string; className?: string }) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className={cn(iconButton, className)}
      onClick={() =>
        navigator.clipboard.writeText(text).then(() => {
          setCopied(true);
          setTimeout(() => setCopied(false), 1600);
        })
      }
    >
      {copied ? <Check className="size-4 text-src-doc" /> : <Copy className="size-4" />}
      <span className="sr-only sm:not-sr-only">{copied ? t("action.copied") : label}</span>
    </button>
  );
}

export function Header() {
  const pathname = usePathname();
  const { t, locale, setLocale } = useI18n();
  const { dark, toggle } = useTheme();
  const { data } = useApi<ProfileResponse>("/api/profile");
  const links = [
    { href: "/", label: t("nav.chat"), icon: MessageSquareText },
    { href: "/graph", label: t("nav.graph"), icon: Waypoints },
    { href: "/journey", label: t("nav.journey"), icon: Route },
  ];
  const isActive = (href: string) => (href === "/" ? pathname === "/" : pathname.startsWith(href));

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-bg/70 backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-6xl items-center gap-2 px-3 sm:gap-4 sm:px-5">
        <Link
          href="/"
          className="flex shrink-0 flex-col rounded-xl leading-tight md:flex-row md:items-baseline md:gap-1.5"
        >
          <span className="text-sm font-semibold tracking-tight md:text-base">Ask My CV</span>
          <span className="text-xs text-muted md:text-base">
            <span aria-hidden="true" className="hidden md:inline">
              –{" "}
            </span>
            {SITE.name}
          </span>
        </Link>
        <nav aria-label={t("nav.label")} className="flex items-center rounded-full border border-line bg-surface/70 p-1">
          {links.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              aria-current={isActive(href) ? "page" : undefined}
              className={cn(
                "inline-flex h-8 items-center gap-1.5 rounded-full px-3 text-sm transition",
                isActive(href) ? "bg-ink text-bg shadow-sm" : "text-muted hover:text-ink",
              )}
            >
              <Icon className="size-4" aria-hidden="true" />
              <span className="sr-only sm:not-sr-only">{label}</span>
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-0.5 sm:gap-1">
          <button
            type="button"
            className={cn(iconButton, "font-mono text-xs font-medium tracking-wider uppercase")}
            onClick={() => setLocale(locale === "it" ? "en" : "it")}
            aria-label={t("action.language")}
            title={t("action.language")}
          >
            {locale === "it" ? "en" : "it"}
          </button>
          <button type="button" className={iconButton} onClick={toggle} aria-label={t("action.theme")} title={t("action.theme")}>
            {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
          </button>
          {data?.stats.cv_available ? (
            <a
              href="/api/cv"
              download
              className="ml-1 hidden h-9 items-center gap-1.5 rounded-full bg-accent px-3.5 text-sm font-medium text-accent-ink shadow-sm transition hover:brightness-110 sm:inline-flex"
              title={t("action.downloadCv")}
            >
              <Download className="size-4" aria-hidden="true" />
              {t("action.cv")}
            </a>
          ) : null}
        </div>
      </div>
    </header>
  );
}
