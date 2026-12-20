import { h } from "./dom";
import { dateStamp, domainOf, hnItemUrl } from "./format";
import { STATUS_LABEL, type Status } from "./status";
import type { StorySummary } from "./types";

export const EXTERNAL = { target: "_blank", rel: "noopener noreferrer" } as const;

export function storyHref(id: string): string {
  return `/story/${encodeURIComponent(id)}`;
}

/** The story's site, or "Text post" when it links nowhere. */
export function siteOf(story: Pick<StorySummary, "url">): string {
  return domainOf(story.url) ?? "Text post";
}

export function statusBadge(status: Status): HTMLElement {
  return h("span", { class: `badge badge-${status}` }, STATUS_LABEL[status]);
}

/** The model score as a number beside a small bar. */
export function scoreBar(probability: number, status: Status): HTMLElement {
  const score = probability.toFixed(2);
  return h(
    "span",
    { class: `scorebar scorebar-${status}`, title: `Model score ${score} out of 1.00.` },
    h("span", { class: "scorebar-track", "aria-hidden": "true" }, h("span", { style: `width:${(probability * 100).toFixed(1)}%` })),
    h("span", { class: "scorebar-num" }, score),
  );
}

export function hnThreadLink(id: string, text = "HN thread"): HTMLAnchorElement {
  return h("a", { href: hnItemUrl(id), ...EXTERNAL, class: "external" }, text, icon("external"));
}

export function message(text: string, kind: "muted" | "error" = "muted", detail?: string): HTMLElement {
  return h(
    "div",
    { class: `notice notice-${kind}`, role: kind === "error" ? "alert" : "status" },
    h("p", {}, text),
    detail ? h("p", { class: "notice-detail" }, detail) : null,
  );
}

/** A loading line that, after a few seconds, explains the API may be waking up. */
export function loading(text: string, signal: AbortSignal): HTMLElement {
  const element = h("div", { class: "notice notice-muted loading", role: "status" }, h("p", {}, text));
  const timer = setTimeout(() => {
    if (element.isConnected) {
      element.append(h("p", { class: "notice-detail" }, "The first load after a quiet spell wakes the prediction service, which takes about 30 seconds."));
    }
  }, 4000);
  signal.addEventListener("abort", () => clearTimeout(timer));
  return element;
}

/** Says how old the data is when `staleSince` finds it old; nothing otherwise. */
export function dataDate(newest: number | null): HTMLElement | null {
  return newest === null ? null : h("p", { class: "caption data-date" }, `Data as of ${dateStamp(newest)}. Ages are counted from then.`);
}

/** Small caps label above a heading, as in the Streamlit frontend ("HN INSIGHTS"). */
export function eyebrow(text: string): HTMLElement {
  return h("p", { class: "eyebrow" }, text);
}

type IconName = "search" | "chevron" | "arrow-left" | "external" | "trend" | "gauge" | "tag" | "chat" | "info";

const ICON_PATHS: Record<IconName, string[]> = {
  search: ["M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14z", "m20 20-4.35-4.35"],
  chevron: ["m9 6 6 6-6 6"],
  "arrow-left": ["M19 12H5", "m11 6-6 6 6 6"],
  external: ["M14 4h6v6", "M20 4 11 13", "M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"],
  trend: ["M3 17l6-6 4 4 8-8", "M15 7h6v6"],
  gauge: ["M4 18a8 8 0 1 1 16 0", "M12 18l4-6"],
  tag: ["M3 12V4a1 1 0 0 1 1-1h8l9 9-9 9z", "M8 8h.01"],
  chat: ["M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"],
  info: ["M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z", "M12 16v-4", "M12 8h.01"],
};

/** Inline stroke icons, coloured by `currentColor`. */
export function icon(name: IconName, size = 16): SVGSVGElement {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  for (const [key, value] of Object.entries({
    viewBox: "0 0 24 24", width: String(size), height: String(size), fill: "none", stroke: "currentColor",
    "stroke-width": "2", "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true", class: "icon",
  })) {
    svg.setAttribute(key, value);
  }
  for (const d of ICON_PATHS[name]) {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}
