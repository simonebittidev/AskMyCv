"use client";

import { ArrowUpRight, Maximize2, Minus, Plus, Search, X } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { GraphData, GraphNode, ProfileResponse } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { cn, SITE } from "@/lib/site";
import { useApi } from "@/lib/use-api";
import { GROUP_ORDER, type Group, GROUPS, groupOf, humanizeType, SOURCES } from "./meta";

interface Node extends GraphNode {
  r: number;
  group: Group;
  x: number;
  y: number;
}

interface Edge {
  source: Node;
  target: Node;
  type: string;
  period: string | null;
}

interface View {
  x: number;
  y: number;
  k: number;
}

interface Layout {
  nodes: Node[];
  edges: Edge[];
  rings: Map<Group, number>;
}

const fold = (s: string) =>
  s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();

/** Orbits from the centre outwards; other people sit with "other" kinds near the edge. */
const RING_ORDER: Group[] = ["organization", "role", "education", "project", "tech", "knowledge", "person", "other"];

/** Deterministic orbit layout: the person at the centre, one ring per entity group, sized to fit it.
 *  Nodes are spaced evenly on their ring, ordered by the mean angle of their neighbours on inner
 *  rings, so a project's technologies sit next to it. */
function layout(data: GraphData): Layout {
  const nodes: Node[] = data.nodes.map((n) => ({
    ...n,
    r: n.subject ? 18 : 4.5 + Math.sqrt(n.degree) * 2,
    group: groupOf(n.type),
    x: 0,
    y: 0,
  }));
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const links = data.links.filter((l) => byId.has(l.source) && byId.has(l.target));
  const adjacent = new Map<string, string[]>();
  for (const l of links) {
    adjacent.set(l.source, [...(adjacent.get(l.source) ?? []), l.target]);
    adjacent.set(l.target, [...(adjacent.get(l.target) ?? []), l.source]);
  }

  const angles = new Map<string, number>();
  const rings = new Map<Group, number>();
  let radius = 30;
  for (const group of RING_ORDER) {
    const members = nodes.filter((n) => n.group === group && !n.subject);
    if (!members.length) continue;
    const spans = members.map((n) => 2 * n.r + 10);
    const circumference = spans.reduce((a, b) => a + b, 0);
    radius = Math.max(radius + 85, circumference / (2 * Math.PI));
    rings.set(group, radius);

    const wanted = (n: Node) => {
      let x = 0;
      let y = 0;
      for (const id of adjacent.get(n.id) ?? []) {
        const angle = angles.get(id);
        if (angle !== undefined) {
          x += Math.cos(angle);
          y += Math.sin(angle);
        }
      }
      return x || y ? Math.atan2(y, x) : null;
    };
    const scored = members.map((n) => ({ n, angle: wanted(n) }));
    const anchored = scored.filter((s) => s.angle !== null).sort((a, b) => (a.angle ?? 0) - (b.angle ?? 0));
    const free = scored
      .filter((s) => s.angle === null)
      .sort((a, b) => b.n.degree - a.n.degree || a.n.name.localeCompare(b.n.name));
    let offset = anchored.length ? (anchored[0].angle ?? 0) : -Math.PI / 2 + rings.size * 0.7;
    for (const { n } of [...anchored, ...free]) {
      const span = 2 * n.r + 10;
      const angle = offset + (span / 2 / circumference) * 2 * Math.PI;
      offset += (span / circumference) * 2 * Math.PI;
      angles.set(n.id, angle);
      n.x = Math.cos(angle) * radius;
      n.y = Math.sin(angle) * radius;
    }
  }

  const edges = links.map((l) => ({
    source: byId.get(l.source) as Node,
    target: byId.get(l.target) as Node,
    type: l.type,
    period: l.period,
  }));
  return { nodes, edges, rings };
}

type Box = [number, number, number, number];
const overlaps = (a: Box, b: Box) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];

export function GraphView() {
  const { t } = useI18n();
  const router = useRouter();
  const params = useSearchParams();
  const { data, error, loading } = useApi<GraphData>("/api/graph");
  const { data: profileData } = useApi<ProfileResponse>("/api/profile");
  const first = (profileData?.profile.name ?? SITE.name).split(" ")[0];

  const graph = useMemo(() => (data ? layout(data) : null), [data]);
  const container = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [view, setView] = useState<View>({ x: 0, y: 0, k: 1 });
  const [selected, setSelected] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [hidden, setHidden] = useState<Set<Group>>(new Set());
  const drag = useRef<{ x: number; y: number; view: View; node: string | null; moved: boolean } | null>(null);

  // screen area not covered by the floating panels
  const wide = size.width >= 768;
  const area = useMemo(
    () => ({
      left: wide ? 352 : 0,
      top: wide ? 0 : 140,
      right: size.width - (wide && selected ? 344 : 0),
      bottom: wide || !selected ? size.height : size.height * 0.42,
    }),
    [wide, selected, size],
  );

  const byId = useMemo(() => new Map(graph?.nodes.map((n) => [n.id, n])), [graph]);
  const neighbours = useMemo(() => {
    const map = new Map<string, { node: Node; type: string; period: string | null; outgoing: boolean }[]>();
    const add = (id: string, entry: { node: Node; type: string; period: string | null; outgoing: boolean }) =>
      map.set(id, [...(map.get(id) ?? []), entry]);
    for (const e of graph?.edges ?? []) {
      add(e.source.id, { node: e.target, type: e.type, period: e.period, outgoing: true });
      add(e.target.id, { node: e.source, type: e.type, period: e.period, outgoing: false });
    }
    return map;
  }, [graph]);

  const counts = useMemo(() => {
    const c = new Map<Group, number>();
    graph?.nodes.forEach((n) => c.set(n.group, (c.get(n.group) ?? 0) + 1));
    return c;
  }, [graph]);

  const matches = useMemo(() => {
    const q = fold(query.trim());
    if (!q || !graph) return null;
    return new Set(graph.nodes.filter((n) => fold(n.name).includes(q)).map((n) => n.id));
  }, [query, graph]);

  const focusId = hovered ?? selected;
  const focusSet = useMemo(() => {
    if (!focusId) return null;
    return new Set([focusId, ...(neighbours.get(focusId) ?? []).map((n) => n.node.id)]);
  }, [focusId, neighbours]);

  // labels: most important first, skipping any that would overlap one already placed
  const labels = useMemo(() => {
    const placed: Box[] = [];
    const shown = new Set<string>();
    if (!graph) return shown;
    const rank = (n: Node) =>
      (n.subject ? 8e5 : 0) +
      (n.id === selected ? 4e5 : 0) +
      (n.id === hovered ? 2e5 : 0) +
      (focusSet?.has(n.id) ? 1e5 : 0) +
      (matches?.has(n.id) ? 5e4 : 0) +
      n.degree;
    const candidates = graph.nodes
      .filter((n) => !hidden.has(n.group))
      .filter((n) => (!focusSet && !matches) || n.subject || focusSet?.has(n.id) || matches?.has(n.id))
      .sort((a, b) => rank(b) - rank(a));
    for (const n of candidates) {
      const width = n.name.length * 6.6 + 8;
      const cx = n.x * view.k + view.x;
      const top = (n.y + n.r) * view.k + view.y + 2;
      const box: Box = [cx - width / 2, top, cx + width / 2, top + 15];
      if (box[2] < 0 || box[0] > size.width || box[3] < 0 || box[1] > size.height) continue;
      const forced = n.subject || n.id === selected || n.id === hovered;
      if (!forced && placed.some((b) => overlaps(b, box))) continue;
      placed.push(box);
      shown.add(n.id);
      if (shown.size >= 90) break;
    }
    return shown;
  }, [graph, view, size, selected, hovered, focusSet, matches, hidden]);

  useEffect(() => {
    const el = container.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) =>
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height }),
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [graph]);

  const fit = useCallback(() => {
    if (!graph?.nodes.length || !size.width) return;
    const extent = Math.max(...graph.nodes.map((n) => Math.hypot(n.x, n.y) + n.r)) + 24;
    const width = size.width - (wide ? 352 : 0);
    const height = size.height - (wide ? 0 : 140);
    const k = Math.min(width / (extent * 2), height / (extent * 2), 1.6);
    setView({ k, x: (wide ? 352 : 0) + width / 2, y: (wide ? 0 : 140) + height / 2 });
  }, [graph, size, wide]);

  useEffect(fit, [fit]);

  const centerOn = useCallback(
    (id: string) => {
      const node = byId.get(id);
      if (!node || !size.width) return;
      const right = size.width - (wide ? 344 : 0);
      const bottom = wide ? size.height : size.height * 0.42;
      setView((v) => {
        const k = Math.max(v.k, 1.1);
        return { k, x: (area.left + right) / 2 - node.x * k, y: (area.top + bottom) / 2 - node.y * k };
      });
    },
    [byId, size, wide, area.left, area.top],
  );

  const select = useCallback(
    (id: string | null) => {
      setSelected(id);
      if (id) centerOn(id);
    },
    [centerOn],
  );

  // ?focus=<entity id> from the chat "Topics" chips
  const focusParam = params.get("focus");
  const focused = useRef<string | null>(null);
  useEffect(() => {
    if (!focusParam || focused.current === focusParam || !byId.has(focusParam) || !size.width) return;
    focused.current = focusParam;
    select(focusParam);
  }, [focusParam, byId, size.width, select]);

  // wheel zoom around the pointer (non-passive so the page does not scroll)
  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      setView((v) => {
        const k = Math.min(Math.max(v.k * Math.exp(-e.deltaY * 0.0018), 0.15), 6);
        return { k, x: px - ((px - v.x) * k) / v.k, y: py - ((py - v.y) * k) / v.k };
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [graph]);

  const zoom = (factor: number) =>
    setView((v) => {
      const k = Math.min(Math.max(v.k * factor, 0.15), 6);
      const cx = (area.left + area.right) / 2;
      const cy = (area.top + area.bottom) / 2;
      return { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k };
    });

  if (loading || error || !graph) {
    return (
      <div className="grid h-[calc(100dvh-4rem)] place-items-center px-6 text-center text-muted">
        {error ? t(error.status === 503 ? "errors.unavailable" : "errors.failed") : t("common.loading")}
      </div>
    );
  }

  const visible = (n: Node) => !hidden.has(n.group);
  const selectedNode = selected ? byId.get(selected) : undefined;
  const connections = selectedNode
    ? (neighbours.get(selectedNode.id) ?? []).toSorted((a, b) => b.node.degree - a.node.degree)
    : [];

  return (
    <div ref={container} className="relative h-[calc(100dvh-4rem)] overflow-hidden">
      {graph.nodes.length === 0 ? (
        <p className="grid h-full place-items-center text-muted">{t("graph.empty")}</p>
      ) : (
        <svg
          ref={svg}
          role="img"
          aria-label={t("graph.aria", { nodes: graph.nodes.length, links: graph.edges.length })}
          className="h-full w-full cursor-grab touch-none select-none active:cursor-grabbing"
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            const node = (e.target as Element).closest("[data-node]")?.getAttribute("data-node") ?? null;
            e.currentTarget.setPointerCapture(e.pointerId);
            drag.current = { x: e.clientX, y: e.clientY, view, node, moved: false };
          }}
          onPointerMove={(e) => {
            const d = drag.current;
            if (!d) return;
            const dx = e.clientX - d.x;
            const dy = e.clientY - d.y;
            if (!d.moved && Math.abs(dx) + Math.abs(dy) < 4) return;
            d.moved = true;
            setView({ ...d.view, x: d.view.x + dx, y: d.view.y + dy });
          }}
          onPointerUp={() => {
            const d = drag.current;
            drag.current = null;
            if (d && !d.moved) select(d.node);
          }}
        >
          <g transform={`translate(${view.x},${view.y}) scale(${view.k})`}>
            {[...graph.rings]
              .filter(([group]) => !hidden.has(group))
              .map(([group, r]) => (
                <circle
                  key={group}
                  r={r}
                  fill="none"
                  stroke={GROUPS[group].color}
                  strokeOpacity={0.22}
                  strokeWidth={1 / view.k}
                  strokeDasharray={`${2 / view.k} ${6 / view.k}`}
                />
              ))}
            <g>
              {graph.edges.map((e, i) => {
                if (!visible(e.source) || !visible(e.target)) return null;
                const lit = focusId !== null && (e.source.id === focusId || e.target.id === focusId);
                return (
                  <line
                    key={i}
                    x1={e.source.x}
                    y1={e.source.y}
                    x2={e.target.x}
                    y2={e.target.y}
                    stroke={lit ? GROUPS[(e.source.id === focusId ? e.target : e.source).group].color : "var(--ink)"}
                    strokeOpacity={lit ? 0.8 : focusSet || matches ? 0.025 : 0.07}
                    strokeWidth={(lit ? 1.5 : 0.8) / view.k}
                  />
                );
              })}
            </g>
            <g>
              {graph.nodes.map((n) => {
                if (!visible(n)) return null;
                const dim = (focusSet && !focusSet.has(n.id)) || (matches && !matches.has(n.id));
                const isSelected = n.id === selected;
                return (
                  <g
                    key={n.id}
                    data-node={n.id}
                    transform={`translate(${n.x},${n.y})`}
                    opacity={dim ? 0.16 : 1}
                    className="cursor-pointer transition-opacity duration-200"
                    onPointerEnter={() => !drag.current && setHovered(n.id)}
                    onPointerLeave={() => setHovered((h) => (h === n.id ? null : h))}
                  >
                    {isSelected ? <circle r={n.r + 5 / view.k} fill={GROUPS[n.group].color} fillOpacity={0.2} /> : null}
                    <circle
                      r={n.r}
                      fill={GROUPS[n.group].color}
                      stroke={isSelected ? "var(--ink)" : "var(--bg)"}
                      strokeWidth={(isSelected ? 2 : 1.25) / view.k}
                    />
                    {n.subject ? (
                      <text
                        textAnchor="middle"
                        dy="0.35em"
                        fontSize={12.5}
                        fontWeight={600}
                        fill="var(--accent-ink)"
                        className="pointer-events-none"
                      >
                        {n.name
                          .split(" ")
                          .map((w) => w[0])
                          .join("")
                          .slice(0, 2)}
                      </text>
                    ) : null}
                    {labels.has(n.id) ? (
                      <text
                        y={n.r + 13 / view.k}
                        textAnchor="middle"
                        fontSize={11.5 / view.k}
                        fontWeight={isSelected || n.subject ? 600 : 450}
                        fill="var(--ink)"
                        stroke="var(--bg)"
                        strokeWidth={3.5 / view.k}
                        paintOrder="stroke"
                        className="pointer-events-none"
                      >
                        {n.name}
                      </text>
                    ) : null}
                  </g>
                );
              })}
            </g>
          </g>
        </svg>
      )}

      {/* title, search, legend */}
      <div className="pointer-events-none absolute inset-x-3 top-3 md:right-auto md:w-80">
        <div className="pointer-events-auto rounded-2xl border border-line bg-surface/85 p-3 shadow-lg backdrop-blur-xl">
          <div className="flex items-baseline justify-between gap-2">
            <h1 className="font-serif text-xl leading-tight">{t("graph.title")}</h1>
            <span className="shrink-0 text-[11px] text-muted tabular-nums">
              {t("graph.stats", { nodes: graph.nodes.length, links: graph.edges.length })}
            </span>
          </div>
          <label className="mt-2 flex items-center gap-2 rounded-xl border border-line bg-bg/60 px-2.5 focus-within:border-accent/50">
            <Search className="size-4 shrink-0 text-muted" aria-hidden="true" />
            <span className="sr-only">{t("graph.search")}</span>
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && matches?.size) select([...matches][0]);
              }}
              placeholder={t("graph.search")}
              className="h-9 min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-muted/80"
            />
            {matches ? (
              <span className="shrink-0 text-[11px] text-muted tabular-nums">{t("graph.matches", { n: matches.size })}</span>
            ) : null}
          </label>
          <fieldset className="mt-2.5 hidden md:block">
            <legend className="sr-only">{t("graph.legend")}</legend>
            <div className="flex flex-wrap gap-1.5">
              {GROUP_ORDER.filter((g) => counts.get(g)).map((g) => {
                const off = hidden.has(g);
                return (
                  <button
                    key={g}
                    type="button"
                    aria-pressed={!off}
                    onClick={() =>
                      setHidden((h) => {
                        const next = new Set(h);
                        if (off) next.delete(g);
                        else next.add(g);
                        return next;
                      })
                    }
                    className={cn(
                      "inline-flex items-center gap-1.5 rounded-full border border-line px-2 py-0.5 text-[11px] transition",
                      off ? "text-muted line-through opacity-60" : "bg-bg/50 hover:border-accent/40",
                    )}
                  >
                    <span className="size-2 rounded-full" style={{ background: GROUPS[g].color }} />
                    {t(GROUPS[g].label)}
                    <span className="text-muted tabular-nums">{counts.get(g)}</span>
                  </button>
                );
              })}
            </div>
          </fieldset>
        </div>
        <p className="mt-2 hidden px-1 text-[11px] text-muted md:block">{t("graph.hint")}</p>
      </div>

      {/* zoom */}
      <div className="absolute bottom-3 left-3 flex flex-col overflow-hidden rounded-xl border border-line bg-surface/85 shadow-lg backdrop-blur-xl">
        {[
          { label: t("graph.zoomIn"), icon: Plus, run: () => zoom(1.35) },
          { label: t("graph.zoomOut"), icon: Minus, run: () => zoom(1 / 1.35) },
          { label: t("graph.fit"), icon: Maximize2, run: fit },
        ].map(({ label, icon: Icon, run }) => (
          <button
            key={label}
            type="button"
            onClick={run}
            aria-label={label}
            title={label}
            className="grid size-9 place-items-center text-muted transition hover:bg-raised hover:text-ink"
          >
            <Icon className="size-4" />
          </button>
        ))}
      </div>

      {/* details */}
      {selectedNode ? (
        <aside
          aria-label={selectedNode.name}
          className="absolute inset-x-3 bottom-3 max-h-[56%] animate-rise overflow-y-auto rounded-2xl border border-line bg-surface/95 p-5 shadow-2xl backdrop-blur-xl md:inset-x-auto md:top-3 md:right-3 md:bottom-3 md:max-h-none md:w-80"
        >
          <div className="flex items-start justify-between gap-3">
            <span
              className="inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-medium"
              style={{ background: `color-mix(in oklab, ${GROUPS[selectedNode.group].color} 14%, transparent)` }}
            >
              <span className="size-2 rounded-full" style={{ background: GROUPS[selectedNode.group].color }} />
              {humanizeType(selectedNode.type)}
            </span>
            <button
              type="button"
              onClick={() => setSelected(null)}
              aria-label={t("action.close")}
              className="-mt-1 -mr-1 grid size-8 place-items-center rounded-full text-muted hover:bg-raised hover:text-ink"
            >
              <X className="size-4" />
            </button>
          </div>
          <h2 className="mt-2 font-serif text-2xl leading-tight">{selectedNode.name}</h2>
          {selectedNode.description ? (
            <p className="mt-2 text-sm leading-relaxed text-muted">{selectedNode.description}</p>
          ) : null}
          {selectedNode.sources.length ? (
            <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[11px]">
              <span className="text-muted">{t("graph.foundIn")}</span>
              {selectedNode.sources.map((kind) => {
                const meta = SOURCES[kind];
                const Icon = meta.icon;
                return (
                  <span
                    key={kind}
                    className={cn("inline-flex items-center gap-1 rounded-full px-2 py-0.5 ring-1 ring-inset", meta.tone)}
                  >
                    <Icon size={11} className="size-[11px]" />
                    <span className="text-ink">{t(meta.label)}</span>
                  </span>
                );
              })}
            </div>
          ) : null}
          {!selectedNode.subject ? (
            <button
              type="button"
              onClick={() =>
                router.push(`/?q=${encodeURIComponent(t("graph.question", { first, name: selectedNode.name }))}`)
              }
              className="mt-4 inline-flex items-center gap-1.5 rounded-full bg-accent px-3.5 py-1.5 text-sm font-medium text-accent-ink transition hover:brightness-110"
            >
              {t("graph.ask")}
              <ArrowUpRight className="size-4" aria-hidden="true" />
            </button>
          ) : null}
          <h3 className="mt-5 text-xs font-medium tracking-wide text-muted uppercase">
            {t("graph.connections")} <span className="tabular-nums">{connections.length}</span>
          </h3>
          <ul className="mt-2 space-y-0.5">
            {connections.map(({ node, type, period, outgoing }) => (
              <li key={`${node.id}-${type}-${outgoing}`}>
                <button
                  type="button"
                  onClick={() => select(node.id)}
                  className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-sm transition hover:bg-raised"
                >
                  <span className="size-2 shrink-0 rounded-full" style={{ background: GROUPS[node.group].color }} />
                  <span className="min-w-0 flex-1 truncate">{node.name}</span>
                  <span className="shrink-0 font-mono text-[10px] text-muted">
                    {outgoing ? "" : "← "}
                    {type.toLowerCase().replaceAll("_", " ")}
                    {period ? ` · ${period}` : ""}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </aside>
      ) : null}
    </div>
  );
}
