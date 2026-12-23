// All text of the side panel lives in _locales/<language>/messages.json. Chrome picks the language.
// As a plain web page, which is how the browser tests open the panel, there is no chrome.i18n and the English file is read.
import { USER_ERROR } from "../models/user_error.js";

const english = globalThis.chrome?.i18n ? null
  : await (await fetch(new URL("../_locales/en/messages.json", import.meta.url))).json();

/** The message with $1, $2 and so on replaced by the values. */
export function tr(key, ...values) {
  const given = values.map(String);
  const message = english
    ? english[key]?.message.replace(/\$([1-9])/g, (_, n) => given[n - 1] ?? "")
    : chrome.i18n.getMessage(key, given);
  if (!message) console.error("No text for " + key);
  return message || key;
}

/** What went wrong, in the user's language if the engine used userError(), else as it came. */
export function explain(error) {
  const reason = String(error?.message ?? error ?? "");
  const [mark, key, ...values] = reason.split("\u001f");
  return mark === USER_ERROR && key ? tr(key, ...values) : reason;
}

/**
 * Fills a page: data-text is the content, data-title the tooltip and data-label the name for screen readers.
 * Elements that are already inside an element with data-text take the places of $1, $2 in its message.
 */
export function fillPage(root = document) {
  for (const el of root.querySelectorAll("[data-text]")) {
    const inside = [...el.children];
    const parts = tr(el.dataset.text, "$1", "$2", "$3").split(/(\$[1-3])/);
    el.replaceChildren(...parts.map((part) => (/^\$[1-3]$/.test(part) ? inside[part[1] - 1] : part)));
  }
  for (const el of root.querySelectorAll("[data-title]")) el.title = tr(el.dataset.title);
  for (const el of root.querySelectorAll("[data-label]")) el.setAttribute("aria-label", tr(el.dataset.label));
  document.documentElement.lang = tr("languageCode");
}
