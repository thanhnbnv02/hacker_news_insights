import type { StorySummary } from "./types";

/**
 * The four labels the Streamlit frontend shows, from the API's `viral` and `viral_source`:
 * judged by points (over 100, or settled) or, for fresh stories, by the model.
 */
export type Status = "already" | "likely" | "not-likely" | "not-viral";

export const STATUSES: readonly Status[] = ["already", "likely", "not-likely", "not-viral"];

export const STATUS_LABEL: Record<Status, string> = {
  already: "Already viral",
  likely: "Likely viral",
  "not-likely": "Not likely viral",
  "not-viral": "Not viral",
};

/** The labels the "How it works" page explains; "Not viral" only shows on settled stories. */
export const MODEL_STATUSES = ["already", "likely", "not-likely"] as const satisfies readonly Status[];

/** One line per label, as on the "How it works" page. */
export const STATUS_MEANING: Record<(typeof MODEL_STATUSES)[number], string> = {
  already: "Over 100 points on HN",
  likely: "Predicted to take off",
  "not-likely": "Predicted to stay ≤ 100",
};

export function statusOf(story: Pick<StorySummary, "viral" | "viral_source">): Status {
  if (story.viral_source === "points") return story.viral ? "already" : "not-viral";
  return story.viral ? "likely" : "not-likely";
}

export function isStatus(value: string | null): value is Status {
  return value !== null && (STATUSES as readonly string[]).includes(value);
}

/** The sentence under the verdict on a story's page. */
export function verdictNote(status: Status): string {
  switch (status) {
    case "already":
      return "Based on observed points (more than 100 points), not the model score.";
    case "not-viral":
      return "Settled story (at or under 100 points): judged on observed points.";
    default:
      return "Fresh story (at or under 100 points): classified using the model’s validation threshold.";
  }
}
