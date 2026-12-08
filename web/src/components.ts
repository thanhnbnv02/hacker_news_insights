import { h } from "./dom";
import { domainOf, hnItemUrl, plural, timeAgo, utcStamp } from "./format";
import type { StorySummary } from "./types";

export function storyHref(id: string): string {
  return `/story/${encodeURIComponent(id)}`;
}

const EXTERNAL = { target: "_blank", rel: "noopener noreferrer" } as const;

/** Title plus its site. The title opens `titleHref`; the site opens the article. */
export function titleLine(story: StorySummary, titleHref: string, external = false): HTMLElement {
  const domain = domainOf(story.url);
  return h(
    "span",
    { class: "titleline" },
    h("a", { href: titleHref, ...(external ? EXTERNAL : {}) }, story.title ?? "(untitled)"),
    domain && story.url ? h("span", { class: "sitebit" }, h("a", { href: story.url, ...EXTERNAL }, domain)) : null,
  );
}

/** The model score as a number over a small gauge. */
export function scoreMeter(story: StorySummary): HTMLElement {
  const score = story.probability.toFixed(2);
  return h(
    "span",
    { class: `score${story.viral ? " score-viral" : ""}`, title: `Model score ${score}. Higher ranks as more likely to pass 100 points.` },
    h("span", { class: "score-num" }, score),
    h("span", { class: "meter", "aria-hidden": "true" }, h("span", { style: `width:${(story.probability * 100).toFixed(1)}%` })),
  );
}

export function viralTag(story: StorySummary): HTMLElement | null {
  if (!story.viral) return null;
  const settled = story.viral_source === "points";
  return h(
    "span",
    {
      class: `tag${settled ? " tag-settled" : ""}`,
      title: settled ? "Settled story with more than 100 points" : "Fresh story whose model score clears the viral threshold",
    },
    settled ? "Viral" : "Likely viral",
  );
}

/** Items separated by a middle dot, as in "1 point · 3 hours ago · HN". */
export function metaLine(parts: (Node | string | null)[]): HTMLElement {
  const line = h("span", { class: "meta" });
  parts
    .filter((part): part is Node | string => part !== null)
    .forEach((part, index) => {
      if (index) line.append(h("span", { class: "dot", "aria-hidden": "true" }, "·"));
      line.append(typeof part === "string" ? h("span", {}, part) : part);
    });
  return line;
}

export function postedAt(story: StorySummary, now: number): HTMLElement {
  return h(
    "time",
    { datetime: new Date(story.created_at_i * 1000).toISOString(), title: utcStamp(story.created_at_i) },
    timeAgo(story.created_at_i, now),
  );
}

export function storyMeta(story: StorySummary, now: number): HTMLElement {
  return metaLine([
    plural(story.points, "point"),
    postedAt(story, now),
    viralTag(story),
    h("a", { href: hnItemUrl(story.id), ...EXTERNAL, class: "hn-link" }, "HN ↗"),
  ]);
}

/** One ranked row: rank, title and meta, and the score on the right. */
export function storyItem(story: StorySummary, rank: number, now: number): HTMLLIElement {
  return h(
    "li",
    { class: "item", "data-id": story.id },
    h("span", { class: "rank" }, String(rank)),
    h("div", { class: "item-body" }, titleLine(story, storyHref(story.id)), h("div", { class: "subtext" }, storyMeta(story, now))),
    scoreMeter(story),
  );
}

export function message(text: string, kind: "muted" | "error" = "muted"): HTMLElement {
  return h("p", { class: `notice ${kind}`, role: kind === "error" ? "alert" : "status" }, text);
}

/** "Loading…", then after a few seconds a hint that the API may be waking up. */
export function loading(text: string, signal: AbortSignal): HTMLElement {
  const element = message(text);
  const timer = setTimeout(() => {
    if (element.isConnected) element.append(" The first load after a while wakes the API, which takes about 30 seconds.");
  }, 4000);
  signal.addEventListener("abort", () => clearTimeout(timer));
  return element;
}

/** Inline SVG icons: small, stroke-based, coloured by `currentColor`. */
export function icon(name: "search" | "chevron" | "arrow-left"): SVGSVGElement {
  const paths = {
    search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zm9 16-4.35-4.35",
    chevron: "m9 6 6 6-6 6",
    "arrow-left": "M19 12H5m6-6-6 6 6 6",
  };
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  for (const [key, value] of Object.entries({
    viewBox: "0 0 24 24", width: "18", height: "18", fill: "none", stroke: "currentColor",
    "stroke-width": "2", "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true",
  })) {
    svg.setAttribute(key, value);
  }
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", paths[name]);
  svg.append(path);
  return svg;
}
