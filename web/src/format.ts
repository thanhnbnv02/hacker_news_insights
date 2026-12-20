/** "example.com" from a URL, without "www."; null for a text post or a malformed URL. */
export function domainOf(url: string | null): string | null {
  if (!url) return null;
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return null;
  }
}

/** HN-style relative time: "just now", "1 minute ago", "3 hours ago", "2 days ago". */
export function timeAgo(createdSeconds: number, nowMs: number = Date.now()): string {
  const minutes = Math.floor((nowMs / 1000 - createdSeconds) / 60);
  if (minutes < 1) return "just now";
  if (minutes < 60) return plural(minutes, "minute") + " ago";
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return plural(hours, "hour") + " ago";
  return plural(Math.floor(hours / 24), "day") + " ago";
}

const UTC_STAMP = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC",
  weekday: "short",
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
});

/** "Sun 7 Dec 14:30 UTC". */
export function utcStamp(seconds: number): string {
  const parts = Object.fromEntries(
    UTC_STAMP.formatToParts(new Date(seconds * 1000)).map((part) => [part.type, part.value]),
  );
  return `${parts.weekday} ${parts.day} ${parts.month} ${parts.hour}:${parts.minute} UTC`;
}

const STALE_AFTER_SECONDS = 48 * 3600; // the job runs daily; this leaves room for one missed run

/**
 * The newest story's time (Unix seconds) when the data is more than 48 h old, else null.
 * Old data is shown as of that time, so "last 24h" and "3 hours ago" still make sense.
 */
export function staleSince(stories: readonly { created_at_i: number }[], nowMs: number): number | null {
  if (stories.length === 0) return null;
  const newest = stories.reduce((latest, story) => Math.max(latest, story.created_at_i), 0);
  return nowMs / 1000 - newest > STALE_AFTER_SECONDS ? newest : null;
}

const DATE = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", day: "numeric", month: "short", year: "numeric" });

/** "20 Dec 2026". */
export function dateOnly(time: Date): string {
  return DATE.format(time);
}

/** "20 Dec 2026, 05:50 UTC". */
export function dateStamp(seconds: number): string {
  const time = new Date(seconds * 1000);
  return `${dateOnly(time)}, ${time.toISOString().slice(11, 16)} UTC`;
}

export function plural(count: number, noun: string, nouns = `${noun}s`): string {
  return `${count} ${count === 1 ? noun : nouns}`;
}

/** "+0.66" or "−0.21", with a true minus sign so columns of numbers line up. */
export function signed(value: number, digits = 2): string {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return (0).toFixed(digits);
  return (value > 0 ? "+" : "−") + text;
}

export function sigmoid(logOdds: number): number {
  return 1 / (1 + Math.exp(-logOdds));
}

export function hnItemUrl(id: string): string {
  return `https://news.ycombinator.com/item?id=${encodeURIComponent(id)}`;
}

/** Plain-English names for the model's inputs, worded as in the Streamlit frontend. */
export const FEATURE_LABELS: Readonly<Record<string, string>> = {
  title: "Headline wording",
  title_len: "Headline length",
  title_words: "Words in the headline",
  caps_ratio: "Capital letters in headline",
  is_question: "Headline is a question",
  has_number: "Headline contains a number",
  is_hn_who: "Monthly Who’s Hiring / Freelancer thread",
  prefix: "Story format (Ask HN, Show HN, etc.)",
  title_tag: "Headline topic or format",
  has_url: "Story includes an external link",
  url_domain: "Website",
  url_tld: "Website domain ending",
  url_path_depth: "Link structure",
  url_is_homepage: "Links to website homepage",
  url_year: "Year in the link",
  url_is_pdf: "Links to a PDF",
  queue_1h: "Stories submitted in the previous hour",
  queue_6h: "Stories submitted in the previous six hours",
  same_domain_today: "Other stories from this website today",
  same_url_today: "Other posts of this link today",
  same_author_today: "Other stories by this author today",
  author_post_count: "Author’s previous stories",
  author_recency: "Time since author’s previous post",
  author_days_active: "Author’s active days",
  author_is_new: "New author on Hacker News",
  author_settled_posts: "Author’s past stories with settled scores",
  author_hit_rate: "Author’s historical viral rate",
  author_mean_log_points: "Author’s average past story performance",
  author_ever_viral: "Author has had a viral story before",
  domain_n_posts: "Previous stories from this website",
  domain_hit_rate: "Website’s historical viral rate",
  url_n_prior_posts: "Previous posts of this link",
  hours_since_url_first_posted: "Time since this link first appeared",
  url_best_prior_points: "Link’s best previous score",
  hour: "Hour posted (UTC)",
  dow: "Day of week posted (UTC)",
};

export function featureLabel(name: string): string {
  return FEATURE_LABELS[name] ?? name.replaceAll("_", " ");
}
