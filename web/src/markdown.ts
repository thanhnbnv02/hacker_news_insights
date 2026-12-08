/**
 * The small Markdown subset /ask answers use: paragraphs, "-"/"*"/"1." lists,
 * headings (shown as bold lines), **bold**, *italic* and `code`. Builds DOM nodes
 * from text, never innerHTML, so model output cannot inject markup.
 */

const LIST_ITEM = /^\s*(?:[-*•]|\d+[.)])\s+(.*)$/;
const ORDERED_ITEM = /^\s*\d+[.)]\s+/;
const HEADING = /^#{1,6}\s+(.*)$/;
const INLINE = /(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\*[^*\s](?:[^*]*[^*\s])?\*)/g;

export function renderMarkdown(text: string): DocumentFragment {
  const fragment = document.createDocumentFragment();
  let paragraph: string[] = [];
  let list: HTMLOListElement | HTMLUListElement | null = null;

  const flushParagraph = () => {
    if (paragraph.length) {
      const p = document.createElement("p");
      p.append(renderInline(paragraph.join(" ")));
      fragment.append(p);
      paragraph = [];
    }
  };

  for (const rawLine of text.replace(/\r\n?/g, "\n").split("\n")) {
    const line = rawLine.trim();
    const item = LIST_ITEM.exec(rawLine);
    if (item) {
      flushParagraph();
      const tag = ORDERED_ITEM.test(rawLine) ? "ol" : "ul";
      if (!list || list.tagName.toLowerCase() !== tag) {
        list = document.createElement(tag);
        fragment.append(list);
      }
      const li = document.createElement("li");
      li.append(renderInline(item[1]));
      list.append(li);
      continue;
    }
    if (!line) {
      flushParagraph();
      list = null;
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      flushParagraph();
      list = null;
      const p = document.createElement("p");
      const strong = document.createElement("strong");
      strong.append(renderInline(heading[1]));
      p.append(strong);
      fragment.append(p);
      continue;
    }
    if (list && paragraph.length === 0 && /^\s{2,}/.test(rawLine)) {
      // An indented continuation of the previous list item.
      list.lastElementChild?.append(" ", renderInline(line));
      continue;
    }
    list = null;
    paragraph.push(line);
  }
  flushParagraph();
  return fragment;
}

export function renderInline(text: string): DocumentFragment {
  const fragment = document.createDocumentFragment();
  for (const piece of text.split(INLINE)) {
    if (!piece) continue;
    let element: HTMLElement | null = null;
    if ((piece.startsWith("**") && piece.endsWith("**")) || (piece.startsWith("__") && piece.endsWith("__"))) {
      element = document.createElement("strong");
      element.textContent = piece.slice(2, -2);
    } else if (piece.startsWith("`") && piece.endsWith("`") && piece.length > 2) {
      element = document.createElement("code");
      element.textContent = piece.slice(1, -1);
    } else if (piece.startsWith("*") && piece.endsWith("*") && piece.length > 2) {
      element = document.createElement("em");
      element.textContent = piece.slice(1, -1);
    }
    fragment.append(element ?? document.createTextNode(piece));
  }
  return fragment;
}
