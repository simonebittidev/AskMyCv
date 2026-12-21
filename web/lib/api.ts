export type SourceKind = "cv" | "linkedin" | "github" | "cover_letter" | "document";

export interface Experience {
  organization: string;
  role: string;
  start: string | null;
  end: string | null;
  location: string | null;
  summary: string;
  highlights: string[];
  technologies: string[];
}

export interface Education {
  institution: string;
  degree: string;
  start: string | null;
  end: string | null;
  details: string | null;
}

export interface Credential {
  name: string;
  kind: "certification" | "course" | "award";
  issuer: string | null;
  date: string | null;
}

export interface Contact {
  kind: "email" | "linkedin" | "github" | "website";
  label: string;
  url: string;
}

export interface Project {
  name: string;
  url: string;
  summary: string;
  highlights: string[];
  technologies: string[];
  category: string;
  language: string | null;
  stars: number;
  commits: number | null;
  updated_at: string | null;
}

export interface Profile {
  name: string;
  headline: string;
  location: string | null;
  summary: string;
  experiences: Experience[];
  education: Education[];
  credentials: Credential[];
  languages: { name: string; level: string }[];
  skill_groups: { category: string; items: string[] }[];
  motivations: string[];
  contacts: Contact[];
  projects: Project[];
  years_of_experience: number | null;
}

export interface Stats {
  built_at: string;
  sources: Partial<Record<SourceKind, number>>;
  chunks: number;
  entities: number;
  relations: number;
  cv_available: boolean;
}

export interface ProfileResponse {
  profile: Profile;
  stats: Stats;
}

export interface GraphNode {
  id: string;
  name: string;
  type: string;
  description: string;
  degree: number;
  sources: SourceKind[];
  subject: boolean;
}

export interface GraphLink {
  source: string;
  target: string;
  type: string;
  period: string | null;
  description: string;
}

export interface GraphData {
  nodes: GraphNode[];
  links: GraphLink[];
}

export interface SourceRef {
  n: number;
  id: string;
  kind: SourceKind;
  title: string;
  url: string | null;
  section: string;
  snippet: string;
}

export interface EntityRef {
  id: string;
  name: string;
  type: string;
}

export type Stage = "planning" | "searching" | "ranking" | "writing";

export type ChatEvent =
  | { type: "status"; data: { stage: Stage; queries?: string[]; candidates?: number } }
  | { type: "sources"; data: { sources: SourceRef[]; entities: EntityRef[] } }
  | { type: "delta"; data: { text: string } }
  | { type: "follow_ups"; data: { questions: string[] } }
  | { type: "error"; data: { code: string; message: string } }
  | { type: "done"; data: Record<string, never> };

export interface Turn {
  role: "user" | "assistant";
  content: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly retryAfter?: number;

  constructor(status: number, message: string, retryAfter?: number) {
    super(message);
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

async function failure(response: Response): Promise<ApiError> {
  let message = response.statusText || "Request failed";
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") message = body.detail;
  } catch {
    // not JSON
  }
  const retry = Number(response.headers.get("Retry-After"));
  return new ApiError(response.status, message, retry > 0 ? retry : undefined);
}

const cache = new Map<string, Promise<unknown>>();

/** GET a JSON endpoint once per page load; failed requests are retried on the next call. */
export function load<T>(path: string): Promise<T> {
  let request = cache.get(path) as Promise<T> | undefined;
  if (!request) {
    request = fetch(path, { headers: { Accept: "application/json" } }).then(async (response) => {
      if (!response.ok) throw await failure(response);
      return (await response.json()) as T;
    });
    request.catch(() => cache.delete(path));
    cache.set(path, request);
  }
  return request;
}

/** POST /api/chat and dispatch its server-sent events as they arrive. */
export async function streamChat(
  message: string,
  history: Turn[],
  onEvent: (event: ChatEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ message, history }),
    signal,
  });
  if (!response.ok || !response.body) throw await failure(response);

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value.replace(/\r\n/g, "\n");
    let end: number;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let type = "";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) type = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (type && data) onEvent({ type, data: JSON.parse(data) } as ChatEvent);
    }
  }
}
