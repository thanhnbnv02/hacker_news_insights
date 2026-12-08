import { describeError, getStories } from "../api";
import { loading, message, storyItem } from "../components";
import { h } from "../dom";
import { plural, utcStamp } from "../format";
import type { StorySummary } from "../types";
import type { ViewContext } from "./context";

export const PAGE_SIZE = 30;

export type ListMode = "newest" | "viral" | "likeliest";

const MODES: { mode: ListMode; label: string; hint: string }[] = [
  { mode: "newest", label: "Newest", hint: "Newest first." },
  { mode: "viral", label: "Viral", hint: "Settled stories over 100 points, and fresh ones the model flags." },
  { mode: "likeliest", label: "Likeliest", hint: "Highest model score first." },
];

export function listMode(query: URLSearchParams): ListMode {
  const view = query.get("view");
  return view === "viral" || view === "likeliest" ? view : "newest";
}

export function listHref(mode: ListMode, page = 1): string {
  const query = new URLSearchParams();
  if (mode !== "newest") query.set("view", mode);
  if (page > 1) query.set("p", String(page));
  const search = query.toString();
  return search ? `/?${search}` : "/";
}

/** The API sends newest first; the other modes filter or re-sort that list. */
export function selectStories(stories: StorySummary[], mode: ListMode): StorySummary[] {
  if (mode === "viral") return stories.filter((story) => story.viral);
  if (mode === "likeliest") {
    return [...stories].sort((a, b) => b.probability - a.probability || a.id.localeCompare(b.id));
  }
  return stories;
}

export async function storiesView(main: HTMLElement, { query, signal, now }: ViewContext): Promise<void> {
  main.replaceChildren(loading("Loading stories…", signal));
  let stories: StorySummary[];
  try {
    stories = await getStories();
  } catch (error) {
    if (!signal.aborted) main.replaceChildren(message(describeError(error), "error"));
    return;
  }
  if (signal.aborted) return;

  if (stories.length === 0) {
    main.replaceChildren(message("No scored stories yet. Run the daily job (make score-new)."));
    return;
  }

  const mode = listMode(query);
  const selected = selectStories(stories, mode);
  const pages = Math.max(1, Math.ceil(selected.length / PAGE_SIZE));
  const page = Math.min(Math.max(1, Number.parseInt(query.get("p") ?? "1", 10) || 1), pages);
  const first = (page - 1) * PAGE_SIZE;
  const newest = Math.max(...stories.map((story) => story.created_at_i));
  const viralCount = stories.filter((story) => story.viral).length;

  main.replaceChildren(
    h(
      "header",
      { class: "page-head" },
      h("h1", {}, "The last 24 hours"),
      h(
        "p",
        { class: "lede" },
        `${plural(stories.length, "story", "stories")} · ${viralCount} viral · up to ${utcStamp(newest)}`,
      ),
    ),
    h(
      "div",
      { class: "toolbar" },
      h(
        "nav",
        { class: "segmented", "aria-label": "Order" },
        ...MODES.map((item) =>
          h(
            "a",
            { href: listHref(item.mode), class: item.mode === mode ? "active" : "", "aria-current": item.mode === mode ? "page" : null },
            item.label,
          ),
        ),
      ),
      h("p", { class: "toolbar-hint" }, MODES.find((item) => item.mode === mode)!.hint),
    ),
    selected.length === 0
      ? message("No viral stories in this window.")
      : h(
          "ol",
          { class: "items card", start: first + 1 },
          ...selected.slice(first, first + PAGE_SIZE).map((story, index) => storyItem(story, first + index + 1, now)),
        ),
    h(
      "div",
      { class: "pager" },
      h("span", { class: "muted" }, `Page ${page} of ${pages}`),
      page < pages ? h("a", { class: "button", href: listHref(mode, page + 1), rel: "next" }, "More stories") : "",
    ),
  );
}
