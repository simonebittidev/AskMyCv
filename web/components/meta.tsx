import { FileText, Files, Mail } from "lucide-react";
import type { ComponentType, SVGProps } from "react";
import type { SourceKind } from "@/lib/api";
import type { MessageKey } from "@/lib/i18n";

type IconProps = SVGProps<SVGSVGElement> & { size?: number | string };

// Brand marks (Simple Icons, CC0): lucide no longer ships brand icons.
export function GitHubMark({ size = 16, ...props }: IconProps) {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} fill="currentColor" aria-hidden="true" {...props}>
      <path d="M12 .3a12 12 0 0 0-3.8 23.38c.6.12.83-.26.83-.57L9 21.07c-3.34.72-4.04-1.61-4.04-1.61-.55-1.39-1.34-1.76-1.34-1.76-1.08-.74.09-.73.09-.73 1.2.09 1.84 1.24 1.84 1.24 1.07 1.83 2.81 1.3 3.5 1 .1-.78.42-1.31.76-1.61-2.67-.3-5.47-1.33-5.47-5.93 0-1.31.47-2.38 1.24-3.22-.14-.3-.54-1.52.1-3.18 0 0 1-.32 3.3 1.23a11.5 11.5 0 0 1 6 0c2.28-1.55 3.29-1.23 3.29-1.23.64 1.66.24 2.88.12 3.18a4.65 4.65 0 0 1 1.23 3.22c0 4.61-2.8 5.63-5.48 5.92.42.36.81 1.1.81 2.22l-.01 3.29c0 .31.2.69.82.57A12 12 0 0 0 12 .3" />
    </svg>
  );
}

export function LinkedInMark({ size = 16, ...props }: IconProps) {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} fill="currentColor" aria-hidden="true" {...props}>
      <path d="M20.45 20.45h-3.55v-5.57c0-1.33-.03-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.35V9h3.41v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 1 1 0-4.13 2.06 2.06 0 0 1 0 4.13zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z" />
    </svg>
  );
}

export const SOURCES: Record<SourceKind, { label: MessageKey; icon: ComponentType<IconProps>; tone: string; dot: string }> = {
  cv: { label: "source.cv", icon: FileText, tone: "text-src-cv bg-src-cv/12 ring-src-cv/30", dot: "bg-src-cv" },
  linkedin: {
    label: "source.linkedin",
    icon: LinkedInMark,
    tone: "text-src-linkedin bg-src-linkedin/12 ring-src-linkedin/30",
    dot: "bg-src-linkedin",
  },
  github: {
    label: "source.github",
    icon: GitHubMark,
    tone: "text-src-github bg-src-github/12 ring-src-github/30",
    dot: "bg-src-github",
  },
  cover_letter: {
    label: "source.cover_letter",
    icon: Mail,
    tone: "text-src-letter bg-src-letter/12 ring-src-letter/30",
    dot: "bg-src-letter",
  },
  document: { label: "source.document", icon: Files, tone: "text-src-doc bg-src-doc/12 ring-src-doc/30", dot: "bg-src-doc" },
};

export const SOURCE_ORDER: SourceKind[] = ["cv", "linkedin", "github", "cover_letter", "document"];

// Entity types of the ontology, grouped for colour and legend.
export type Group = "person" | "role" | "organization" | "education" | "project" | "tech" | "knowledge" | "other";

export const GROUPS: Record<Group, { label: MessageKey; color: string }> = {
  person: { label: "group.person", color: "var(--accent)" },
  role: { label: "group.role", color: "#d08a1e" },
  organization: { label: "group.organization", color: "#2a7fc9" },
  education: { label: "group.education", color: "#d4466c" },
  project: { label: "group.project", color: "#7c5cf0" },
  tech: { label: "group.tech", color: "#23946a" },
  knowledge: { label: "group.knowledge", color: "#0f9bb0" },
  other: { label: "group.other", color: "#8a8178" },
};

/** Legend order, and orbit order from the centre outwards. */
export const GROUP_ORDER: Group[] = ["person", "role", "organization", "education", "project", "tech", "knowledge", "other"];

const TYPE_GROUP: Record<string, Group> = {
  Person: "person",
  Role: "role",
  Organization: "organization",
  Location: "organization",
  Degree: "education",
  Certification: "education",
  Course: "education",
  Award: "education",
  Project: "project",
  PersonalProject: "project",
  ProgrammingLanguage: "tech",
  Framework: "tech",
  Database: "tech",
  CloudService: "tech",
  DevOpsTool: "tech",
  Technology: "tech",
  Concept: "knowledge",
  Methodology: "knowledge",
  Domain: "knowledge",
  Skill: "knowledge",
};

export const groupOf = (type: string): Group => TYPE_GROUP[type] ?? "other";

/** "PersonalProject" -> "Personal project" */
export const humanizeType = (type: string) => {
  const words = type.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
};
