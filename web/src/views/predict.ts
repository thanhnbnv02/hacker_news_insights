import { describeError, getStories } from "../api";
import { dataDate, eyebrow, icon, loading, message, scoreBar, siteOf, statusBadge, storyHref } from "../components";
import { h } from "../dom";
import { staleSince, timeAgo, utcStamp } from "../format";
import { STATUS_LABEL, isStatus, statusOf, type Status } from "../status";
import type { StorySummary } from "../types";
import type { ViewContext } from "./context";

export const PAGE_SIZE = 25;

export type SortKey = "title" | "points" | "probability" | "status" | "created";
const SORT_KEYS: readonly SortKey[] = ["title", "points", "probability", "status", "created"];

export interface ListState {
  search: string;
  status: Status | "all";
  min: number;
  max: number;
  sort: SortKey;
  dir: "asc" | "desc";
  page: number;
}

export const DEFAULT_STATE: ListState = {
  search: "", status: "all", min: 0, max: 1, sort: "probability", dir: "desc", page: 1,
};

/** The last list URL, so "Back to stories" returns to the same filters and page. */
let lastListUrl = "/";
export function listUrl(): string {
  return lastListUrl;
}

const clamp01 = (value: number) => Math.min(1, Math.max(0, value));

export function readState(query: URLSearchParams): ListState {
  const number = (key: string, fallback: number) => {
    const value = Number.parseFloat(query.get(key) ?? "");
    return Number.isFinite(value) ? clamp01(value) : fallback;
  };
  const sortParam = query.get("sort");
  const sort: SortKey = SORT_KEYS.includes(sortParam as SortKey) ? (sortParam as SortKey) : DEFAULT_STATE.sort;
  const dirParam = query.get("dir");
  const status = query.get("status");
  let min = number("min", 0);
  let max = number("max", 1);
  if (min > max) [min, max] = [max, min];
  return {
    search: query.get("q") ?? "",
    status: isStatus(status) ? status : "all",
    min,
    max,
    sort,
    dir: dirParam === "asc" || dirParam === "desc" ? dirParam : defaultDir(sort),
    page: Math.max(1, Number.parseInt(query.get("page") ?? "1", 10) || 1),
  };
}

/** Text columns start A→Z; numbers start highest first. */
export function defaultDir(sort: SortKey): "asc" | "desc" {
  return sort === "title" || sort === "status" ? "asc" : "desc";
}

/** Only the settings that differ from the defaults, so a plain visit stays at "/". */
export function writeState(state: ListState): string {
  const query = new URLSearchParams();
  if (state.search) query.set("q", state.search);
  if (state.status !== "all") query.set("status", state.status);
  if (state.min > 0) query.set("min", state.min.toFixed(2));
  if (state.max < 1) query.set("max", state.max.toFixed(2));
  if (state.sort !== DEFAULT_STATE.sort || state.dir !== DEFAULT_STATE.dir) {
    query.set("sort", state.sort);
    query.set("dir", state.dir);
  }
  if (state.page > 1) query.set("page", String(state.page));
  const search = query.toString();
  return search ? `/?${search}` : "/";
}

const STATUS_ORDER: Record<Status, number> = { already: 0, likely: 1, "not-likely": 2, "not-viral": 3 };

export function filterAndSort(stories: StorySummary[], state: ListState): StorySummary[] {
  const needle = state.search.trim().toLowerCase();
  const kept = stories.filter(
    (story) =>
      (!needle || (story.title ?? "").toLowerCase().includes(needle)) &&
      (state.status === "all" || statusOf(story) === state.status) &&
      story.probability >= state.min - 1e-9 &&
      story.probability <= state.max + 1e-9,
  );
  const value = (story: StorySummary): number | string => {
    switch (state.sort) {
      case "title":
        return (story.title ?? "").toLowerCase();
      case "points":
        return story.points;
      case "status":
        return STATUS_ORDER[statusOf(story)];
      case "created":
        return story.created_at_i;
      default:
        return story.probability;
    }
  };
  const sign = state.dir === "asc" ? 1 : -1;
  return [...kept].sort((a, b) => {
    const x = value(a);
    const y = value(b);
    const order = typeof x === "string" ? x.localeCompare(y as string) : x - (y as number);
    return sign * order || a.id.localeCompare(b.id);
  });
}

export function countByStatus(stories: StorySummary[]): Record<Status, number> {
  const counts: Record<Status, number> = { already: 0, likely: 0, "not-likely": 0, "not-viral": 0 };
  for (const story of stories) counts[statusOf(story)] += 1;
  return counts;
}

const CARD_NOTES: Record<"all" | Exclude<Status, "not-viral">, string> = {
  all: "Click any title to inspect its score",
  already: "Already crossed 100 points on HN",
  likely: "Not yet over 100 points, flagged by the model",
  "not-likely": "Not yet over 100 points, below the model cutoff",
};

export async function predictView(main: HTMLElement, { query, signal, now }: ViewContext): Promise<void> {
  main.replaceChildren(hero(), loading("Loading stories…", signal));
  let stories: StorySummary[];
  try {
    stories = await getStories();
  } catch (error) {
    if (!signal.aborted) {
      main.replaceChildren(hero(), message("We couldn’t connect to the prediction service.", "error", describeError(error)));
    }
    return;
  }
  if (signal.aborted) return;
  if (stories.length === 0) {
    main.replaceChildren(hero(), message("No stories are currently available."));
    return;
  }

  const newest = staleSince(stories, now);
  const asOf = dataDate(newest);
  const shownNow = newest === null ? now : newest * 1000;
  let state = readState(query);
  const counts = countByStatus(stories);
  lastListUrl = writeState(state);

  const results = h("section", { class: "results", "aria-label": "Stories" });
  const cards = h("div", { class: "summary" });
  const searchInput = h("input", {
    type: "search", value: state.search, placeholder: "Search by story title…", "aria-label": "Search stories", autocomplete: "off",
  });
  const statusSelect = h(
    "select",
    { "aria-label": "Virality status" },
    h("option", { value: "all" }, "All"),
    ...(["already", "likely", "not-likely", ...(counts["not-viral"] ? ["not-viral"] : [])] as Status[]).map((status) =>
      h("option", { value: status }, STATUS_LABEL[status]),
    ),
  );
  statusSelect.value = state.status;
  const minInput = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: state.min, "aria-label": "Lowest model score" });
  const maxInput = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: state.max, "aria-label": "Highest model score" });
  const rangeText = h("output", { class: "range-text" });

  const update = (change: Partial<ListState>, keepPage = false) => {
    state = { ...state, ...change, ...(keepPage ? {} : { page: 1 }) };
    lastListUrl = writeState(state);
    history.replaceState(history.state, "", lastListUrl);
    draw();
  };

  searchInput.addEventListener("input", () => update({ search: searchInput.value }));
  statusSelect.addEventListener("change", () => update({ status: statusSelect.value as ListState["status"] }));
  const onRange = (moved: "min" | "max") => {
    let min = Number(minInput.value);
    let max = Number(maxInput.value);
    if (min > max) {
      if (moved === "min") max = min;
      else min = max;
      minInput.value = String(min);
      maxInput.value = String(max);
    }
    update({ min, max });
  };
  minInput.addEventListener("input", () => onRange("min"));
  maxInput.addEventListener("input", () => onRange("max"));

  const draw = () => {
    rangeText.textContent = `${state.min.toFixed(2)} – ${state.max.toFixed(2)}`;
    statusSelect.value = state.status;
    cards.replaceChildren(
      summaryCard("all", "Stories (last 24h)", stories.length, state.status === "all", () => setStatus("all")),
      summaryCard("already", "Already viral", counts.already, state.status === "already", () => setStatus("already")),
      summaryCard("likely", "Likely viral", counts.likely, state.status === "likely", () => setStatus("likely")),
      summaryCard("not-likely", "Not likely viral", counts["not-likely"], state.status === "not-likely", () => setStatus("not-likely")),
    );
    results.replaceChildren(...table(stories, state, shownNow, (sort) => {
      const dir = state.sort === sort ? (state.dir === "asc" ? "desc" : "asc") : defaultDir(sort);
      update({ sort, dir });
    }, (page) => {
      update({ page }, true);
      results.scrollIntoView({ block: "start" });
    }));
  };
  const setStatus = (status: ListState["status"]) => update({ status: state.status === status && status !== "all" ? "all" : status });

  main.replaceChildren(
    hero(),
    ...(asOf ? [asOf] : []),
    cards,
    h(
      "div",
      { class: "filters" },
      h("label", { class: "field field-search" }, h("span", { class: "field-label" }, "Search stories"), h("span", { class: "input-icon" }, icon("search"), searchInput)),
      h("label", { class: "field" }, h("span", { class: "field-label" }, "Virality status"), statusSelect),
      h(
        "div",
        { class: "field field-range", role: "group", "aria-label": "Model score range" },
        h("span", { class: "field-label" }, "Model score range ", rangeText),
        h("div", { class: "range-pair" }, h("label", { class: "range-end" }, "Min", minInput), h("label", { class: "range-end" }, "Max", maxInput)),
      ),
    ),
    results,
  );
  draw();
}

function hero(): HTMLElement {
  return h(
    "header",
    { class: "hero" },
    eyebrow("HN Insights"),
    h("h1", {}, "Can this Hacker News story go viral?"),
    h(
      "p",
      { class: "lede" },
      "Assess a story’s viral potential: stories over 100 points are already viral; the model classifies the rest.",
    ),
  );
}

function summaryCard(
  key: "all" | Exclude<Status, "not-viral">,
  label: string,
  count: number,
  active: boolean,
  onClick: () => void,
): HTMLElement {
  return h(
    "button",
    { type: "button", class: `summary-card summary-${key}${active ? " active" : ""}`, "aria-pressed": String(active), onclick: onClick },
    h("span", { class: "summary-label" }, label),
    h("span", { class: "summary-value" }, count.toLocaleString("en-US")),
    h("span", { class: "summary-note" }, CARD_NOTES[key]),
  );
}

const COLUMNS: { key: SortKey; label: string; className?: string }[] = [
  { key: "title", label: "Story" },
  { key: "points", label: "Points", className: "num" },
  { key: "probability", label: "Model score" },
  { key: "status", label: "Status" },
  { key: "created", label: "Posted" },
];

function table(
  stories: StorySummary[],
  state: ListState,
  now: number,
  onSort: (key: SortKey) => void,
  onPage: (page: number) => void,
): Node[] {
  const matching = filterAndSort(stories, state);
  if (matching.length === 0) return [message("No stories match your search and filters.")];
  const pages = Math.ceil(matching.length / PAGE_SIZE);
  const page = Math.min(state.page, pages);
  const start = (page - 1) * PAGE_SIZE;
  const shown = matching.slice(start, start + PAGE_SIZE);

  const head = h(
    "tr",
    {},
    ...COLUMNS.map((column) => {
      const sorted = state.sort === column.key;
      return h(
        "th",
        { scope: "col", class: column.className ?? "", "aria-sort": sorted ? (state.dir === "asc" ? "ascending" : "descending") : null },
        h(
          "button",
          { type: "button", class: `sort${sorted ? " sorted" : ""}`, onclick: () => onSort(column.key) },
          column.label,
          h("span", { class: "sort-arrow", "aria-hidden": "true" }, sorted ? (state.dir === "asc" ? "↑" : "↓") : "↕"),
        ),
      );
    }),
  );

  const rows = shown.map((story) => {
    const status = statusOf(story);
    return h(
      "tr",
      { "data-id": story.id },
      h(
        "td",
        { class: "cell-story" },
        h("a", { href: storyHref(story.id), class: "row-link" }, story.title ?? "(Untitled story)"),
        h("span", { class: "cell-site" }, siteOf(story)),
      ),
      h("td", { class: "num" }, story.points.toLocaleString("en-US")),
      h("td", {}, scoreBar(story.probability, status)),
      h("td", {}, statusBadge(status)),
      h("td", { class: "cell-posted" }, h("time", { datetime: new Date(story.created_at_i * 1000).toISOString(), title: utcStamp(story.created_at_i) }, timeAgo(story.created_at_i, now))),
    );
  });

  return [
    h("div", { class: "table-wrap" }, h("table", { class: "stories" }, h("thead", {}, head), h("tbody", {}, ...rows))),
    h(
      "div",
      { class: "table-foot" },
      h(
        "p",
        { class: "caption" },
        `Showing ${start + 1}–${start + shown.length} of ${matching.length.toLocaleString("en-US")} matching stories (${stories.length.toLocaleString("en-US")} total in the last 24h).`,
      ),
      h(
        "nav",
        { class: "pager", "aria-label": "Pages" },
        h("button", { type: "button", class: "button", disabled: page <= 1, onclick: () => onPage(page - 1) }, "← Previous"),
        h("span", { class: "pager-text" }, `Page ${page} of ${pages}`),
        h("button", { type: "button", class: "button", disabled: page >= pages, onclick: () => onPage(page + 1) }, "Next →"),
      ),
    ),
  ];
}
