// Markdown for assistant messages. Raw HTML and images are dropped and only http(s) links are
// kept, so model output can never inject markup or scripts into the app.
import { marked } from "marked";

const escapeAttr = (value) => String(value).replace(/&/g, "&amp;").replace(/"/g, "&quot;");

marked.use({
  gfm: true,
  breaks: true,
  renderer: {
    html() {
      return "";
    },
    image() {
      return "";
    },
    link({ href, tokens }) {
      const text = this.parser.parseInline(tokens);
      return /^https?:\/\//i.test(href || "")
        ? `<a href="${escapeAttr(href)}" target="_blank" rel="noreferrer">${text}</a>`
        : text;
    },
  },
});

export function renderMarkdown(text) {
  return marked.parse(text || "");
}
