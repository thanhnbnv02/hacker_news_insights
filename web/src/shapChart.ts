import { h } from "./dom";
import { signed } from "./format";
import type { ShapRow } from "./shap";

/**
 * Diverging bars around a zero axis: right/orange pushes toward viral, left/blue away.
 * A table underneath, so each input's name and exact value are text, not color alone.
 */
export function shapChart(rows: ShapRow[]): HTMLTableElement {
  const largest = Math.max(...rows.map((row) => Math.abs(row.value)), 1e-9);
  return h(
    "table",
    { class: "shap" },
    h("caption", { class: "visually-hidden" }, "Contribution of each model input, in log-odds"),
    h(
      "thead",
      {},
      h(
        "tr",
        {},
        h("th", { scope: "col" }, "input"),
        h(
          "th",
          { scope: "col", class: "shap-axis-head" },
          h("span", {}, "← away", h("span", { class: "wide-only" }, " from viral")),
          h("span", {}, "toward", h("span", { class: "wide-only" }, " viral"), " →"),
        ),
        h("th", { scope: "col", class: "num" }, "log-odds"),
      ),
    ),
    h("tbody", {}, ...rows.map((row) => shapRow(row, largest))),
  );
}

function shapRow(row: ShapRow, largest: number): HTMLTableRowElement {
  const share = (Math.abs(row.value) / largest) * 50;
  const direction = row.name === null ? "other" : row.value >= 0 ? "toward" : "away";
  const side = row.value >= 0 ? `left:50%;width:${share}%` : `right:50%;width:${share}%`;
  const effect =
    row.value === 0 ? "no effect" : row.value > 0 ? "pushes toward viral" : "pushes away from viral";
  return h(
    "tr",
    {
      class: `shap-row shap-${direction}`,
      title: `${row.label}${row.name ? ` (${row.name})` : ""}: ${signed(row.value, 3)} log-odds, ${effect}`,
    },
    h("th", { scope: "row" }, row.label),
    h(
      "td",
      { class: "shap-track", "aria-hidden": "true" },
      h("span", { class: "shap-zero" }),
      share > 0 ? h("span", { class: `shap-bar ${row.value >= 0 ? "pos" : "neg"}`, style: side }) : null,
    ),
    h("td", { class: "num" }, signed(row.value)),
  );
}
