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

/** Plain-English names for the model's inputs (see extended_features/ and base_features/). */
export const FEATURE_LABELS: Readonly<Record<string, string>> = {
  title: "Words in the title",
  is_hn_who: "“Who is hiring?” thread",
  title_len: "Title length",
  title_words: "Words in title (count)",
  caps_ratio: "Capital letters in title",
  is_question: "Title is a question",
  has_number: "Title has a number",
  has_url: "Has a link",
  url_path_depth: "Link path depth",
  url_is_homepage: "Links to a homepage",
  url_year: "Year in the link",
  url_is_pdf: "Links to a PDF",
  queue_1h: "Posts in the hour before",
  queue_6h: "Posts in the 6 hours before",
  same_domain_today: "Same site earlier today",
  same_url_today: "Same link earlier today",
  same_author_today: "Author’s posts earlier today",
  author_post_count: "Author’s earlier posts",
  author_recency: "Time since author’s last post",
  author_days_active: "Author’s active days",
  author_is_new: "Author’s first post",
  author_settled_posts: "Author’s settled posts",
  author_hit_rate: "Author’s viral rate",
  author_mean_log_points: "Author’s typical points",
  author_ever_viral: "Author has gone viral before",
  domain_n_posts: "Site’s earlier posts",
  domain_hit_rate: "Site’s viral rate",
  url_n_prior_posts: "Times link was posted before",
  hours_since_url_first_posted: "Hours since link first posted",
  url_best_prior_points: "Link’s best earlier points",
  hour: "Hour posted (UTC)",
  dow: "Day of week posted",
  prefix: "Show HN / Ask HN prefix",
  title_tag: "Title tag: (year), [pdf], [video]",
  url_domain: "Which site",
  url_tld: "Domain ending (.com, .org…)",
};

export function featureLabel(name: string): string {
  return FEATURE_LABELS[name] ?? name.replaceAll("_", " ");
}
