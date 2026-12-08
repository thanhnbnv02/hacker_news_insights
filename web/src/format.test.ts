import { describe, expect, it } from "vitest";
import story from "./__fixtures__/story.json";
import { FEATURE_LABELS, domainOf, featureLabel, plural, signed, sigmoid, timeAgo, utcStamp } from "./format";
import { renderInline, renderMarkdown } from "./markdown";
import { finalLogOdds, sortedContributions, topContributions } from "./shap";
import askFixture from "./__fixtures__/ask.json";

describe("format", () => {
  it("takes the host of a link without www", () => {
    expect(domainOf("https://www.vox.com/down-to-earth/511999/x")).toBe("vox.com");
    expect(domainOf("https://probelab.io/blog/")).toBe("probelab.io");
    expect(domainOf(null)).toBeNull();
    expect(domainOf("not a url")).toBeNull();
  });

  it("says how long ago, HN-style", () => {
    const now = 1_796_638_232_000; // the newest fixture story, in ms
    const at = (secondsAgo: number) => timeAgo(1_796_638_232 - secondsAgo, now);
    expect(at(30)).toBe("just now");
    expect(at(60)).toBe("1 minute ago");
    expect(at(59 * 60)).toBe("59 minutes ago");
    expect(at(3600)).toBe("1 hour ago");
    expect(at(23 * 3600 + 3599)).toBe("23 hours ago");
    expect(at(3 * 86400)).toBe("3 days ago");
  });

  it("stamps UTC times", () => {
    expect(utcStamp(0)).toBe("Thu 1 Jan 00:00 UTC");
    expect(utcStamp(1_796_638_232)).toBe("Mon 7 Dec 10:10 UTC");
  });

  it("pluralizes and signs", () => {
    expect(plural(1, "point")).toBe("1 point");
    expect(plural(0, "point")).toBe("0 points");
    expect(plural(2, "story", "stories")).toBe("2 stories");
    expect(signed(0.6644)).toBe("+0.66");
    expect(signed(-0.2091)).toBe("−0.21");
    expect(signed(-0.0001)).toBe("0.00");
  });

  it("has a plain-English label for every input the served model explains", () => {
    const names = Object.keys(story.prediction.shap);
    expect(names).toHaveLength(36);
    expect(names.filter((name) => !(name in FEATURE_LABELS))).toEqual([]);
    expect(featureLabel("some_new_input")).toBe("some new input");
  });
});

describe("shap", () => {
  it("adds up to the story's score: sigmoid(base_value + sum(shap)) is the probability", () => {
    expect(sigmoid(finalLogOdds(story.prediction))).toBeCloseTo(story.prediction.probability, 6);
    expect(story.prediction.probability).toBe(story.probability);
  });

  it("orders inputs by absolute contribution", () => {
    const rows = sortedContributions(story.prediction.shap);
    expect(rows.slice(0, 4).map((row) => row.name)).toEqual(["domain_hit_rate", "caps_ratio", "title_len", "title"]);
    expect(rows).toHaveLength(36);
  });

  it("keeps the top inputs and sums the rest into one row, losing nothing", () => {
    const rows = topContributions(story.prediction.shap, 12);
    expect(rows).toHaveLength(13);
    expect(rows[12]).toMatchObject({ name: null, label: "24 other features combined" });
    const total = rows.reduce((sum, row) => sum + row.value, 0);
    const expected = Object.values(story.prediction.shap).reduce((sum, value) => sum + value, 0);
    expect(total).toBeCloseTo(expected, 12);
    expect(topContributions({ a: 1, b: -2 }, 12)).toHaveLength(2);
  });
});

describe("markdown", () => {
  const html = (fragment: DocumentFragment) => {
    const div = document.createElement("div");
    div.append(fragment);
    return div;
  };

  it("renders a real /ask answer: an intro, five bullets with bold leads, a closing paragraph", () => {
    const div = html(renderMarkdown(askFixture.answer));
    expect(div.querySelectorAll("p")).toHaveLength(2);
    const items = div.querySelectorAll("ul > li");
    expect(items).toHaveLength(5);
    expect(items[0].querySelector("strong")?.textContent).toBe("Trust and dependence on tech platforms:");
    expect(items[0].textContent).toContain("Anthropic suspending a user");
    expect(div.textContent).not.toContain("**");
  });

  it("never turns model text into markup", () => {
    const div = html(renderMarkdown('<img src=x onerror="alert(1)"> **<b>bold</b>**'));
    expect(div.querySelector("img")).toBeNull();
    expect(div.querySelector("b")).toBeNull();
    expect(div.querySelector("strong")?.textContent).toBe("<b>bold</b>");
  });

  it("handles numbered lists, headings, code and italics", () => {
    const div = html(renderMarkdown("## Themes\n1. one\n2. `two`\n\nplain *soft* text"));
    expect(div.querySelector("p > strong")?.textContent).toBe("Themes");
    expect(div.querySelectorAll("ol > li")).toHaveLength(2);
    expect(div.querySelector("code")?.textContent).toBe("two");
    expect(div.querySelector("em")?.textContent).toBe("soft");
  });

  it("leaves a lone asterisk alone", () => {
    expect(html(renderInline("5 * 3 = 15")).textContent).toBe("5 * 3 = 15");
  });
});
