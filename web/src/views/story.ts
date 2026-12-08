import { describeError, getStories, getStory } from "../api";
import { icon, loading, message, storyMeta } from "../components";
import { h } from "../dom";
import { domainOf, hnItemUrl, signed, timeAgo, utcStamp } from "../format";
import { finalLogOdds, sortedContributions, topContributions } from "../shap";
import { shapChart } from "../shapChart";
import type { StoryDetail, StorySummary } from "../types";
import type { ViewContext } from "./context";

export const TOP_INPUTS = 12;

/** "1st", "2nd", "3rd", "11th", "112th". */
export function ordinal(n: number): string {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${suffix}`;
}

/** 1-based rank of `id` by model score among `stories`, or null if it is not there. */
export function scoreRank(stories: StorySummary[], id: string): number | null {
  const story = stories.find((candidate) => candidate.id === id);
  if (!story) return null;
  return stories.filter((other) => other.probability > story.probability).length + 1;
}

export async function storyView(main: HTMLElement, id: string, { signal, now, setTitle }: ViewContext): Promise<void> {
  main.replaceChildren(loading("Loading story…", signal));
  let story: StoryDetail;
  // The list only adds the "Nth of M" line, so the page does not fail without it.
  const listing = getStories().catch(() => null);
  try {
    story = await getStory(id);
  } catch (error) {
    if (!signal.aborted) main.replaceChildren(backLink(), message(describeError(error), "error"));
    return;
  }
  const stories = await listing;
  if (signal.aborted) return;
  setTitle(story.title ?? "Story");

  const rank = stories ? scoreRank(stories, story.id) : null;
  let expanded = false;
  const chartSlot = h("div", { class: "chart-slot" });
  const toggle = h("button", {
    type: "button",
    class: "button button-quiet",
    onclick: () => {
      expanded = !expanded;
      drawChart();
    },
  });
  const drawChart = () => {
    const shap = story.prediction.shap;
    const rows = expanded ? sortedContributions(shap) : topContributions(shap, TOP_INPUTS);
    chartSlot.replaceChildren(shapChart(rows));
    toggle.textContent = expanded ? `Show top ${TOP_INPUTS}` : `Show all ${Object.keys(shap).length} inputs`;
    toggle.setAttribute("aria-expanded", String(expanded));
  };
  drawChart();

  const domain = domainOf(story.url);
  main.replaceChildren(
    backLink(),
    h(
      "article",
      { class: "story" },
      h(
        "header",
        { class: "story-head" },
        h(
          "h1",
          {},
          story.url
            ? h("a", { href: story.url, target: "_blank", rel: "noopener noreferrer" }, story.title ?? "(untitled)")
            : (story.title ?? "(untitled)"),
        ),
        h("div", { class: "subtext" }, domain ? h("span", { class: "sitebit" }, domain) : null, storyMeta(story, now)),
      ),
      stats(story, rank, stories?.length ?? null, now),
      h(
        "section",
        { class: "card why", "aria-labelledby": "why-title" },
        h("h2", { id: "why-title" }, "Why this score"),
        explanation(story),
        h(
          "p",
          { class: "legend" },
          h("span", { class: "swatch pos", "aria-hidden": "true" }),
          "Toward viral",
          h("span", { class: "swatch neg", "aria-hidden": "true" }),
          "Away from viral",
          h("span", { class: "swatch other", "aria-hidden": "true" }),
          "Remaining inputs, summed",
        ),
        chartSlot,
        h("div", { class: "chart-foot" }, toggle),
      ),
      h(
        "p",
        { class: "links" },
        story.url ? h("a", { href: story.url, target: "_blank", rel: "noopener noreferrer", class: "url" }, story.url) : null,
        h("a", { href: hnItemUrl(story.id), target: "_blank", rel: "noopener noreferrer" }, "Discussion on Hacker News ↗"),
      ),
    ),
  );
}

function backLink(): HTMLElement {
  return h("a", { href: "/", class: "back" }, icon("arrow-left"), "All stories");
}

function stat(label: string, value: string, note: string, extraClass = ""): HTMLElement {
  return h(
    "div",
    { class: `stat${extraClass ? ` ${extraClass}` : ""}` },
    h("div", { class: "stat-label" }, label),
    h("div", { class: "stat-value" }, value),
    h("div", { class: "stat-note" }, note),
  );
}

function stats(story: StoryDetail, rank: number | null, total: number | null, now: number): HTMLElement {
  const settled = story.viral_source === "points";
  const verdict = story.viral ? (settled ? "Viral" : "Likely viral") : settled ? "Not viral" : "Not likely";
  const judged = settled
    ? story.viral
      ? "Settled with more than 100 points"
      : "Settled at 100 points or fewer"
    : story.viral
      ? "Score clears the viral threshold"
      : "Score is under the viral threshold";
  return h(
    "div",
    { class: "stats" },
    stat(
      "Model score",
      story.probability.toFixed(2),
      rank !== null && total !== null ? `${ordinal(rank)} of ${total} in the last 24 hours` : "Ranks stories; not a chance",
    ),
    stat("Verdict", verdict, judged, story.viral ? "stat-viral" : ""),
    stat("Points", String(story.points), settled ? "Final: 3+ days old" : "Still climbing: under 3 days old"),
    stat("Posted", timeAgo(story.created_at_i, now), utcStamp(story.created_at_i)),
  );
}

function explanation(story: StoryDetail): HTMLElement {
  const { base_value: base, probability } = story.prediction;
  const total = finalLogOdds(story.prediction);
  return h(
    "p",
    { class: "explain" },
    `Every story starts at the model’s average, ${signed(base)} in log-odds. `,
    `Each input below pushes that up or down; together they add ${signed(total - base)}, `,
    `ending at ${signed(total)}, which is a score of ${probability.toFixed(2)}. `,
    h("span", { class: "muted" }, "The score ranks stories well, but it is not a calibrated chance."),
  );
}
