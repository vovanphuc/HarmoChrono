// Errors pass from the workers to the side panel as plain strings. One made here names a message in _locales instead of
// an English sentence, and the side panel turns it into the user's language (explain() in sidepanel/text.js).
export const USER_ERROR = "user-error";

export function userError(key, ...values) {
  return new Error([USER_ERROR, key, ...values].join("\u001f"));
}
