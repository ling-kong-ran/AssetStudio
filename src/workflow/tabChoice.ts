import { useCallback, useState } from "react";

export function readChoice(key:string|undefined, fallback:string) {
  if (key) {
    try {
      const value = sessionStorage.getItem(key);
      if (value && value.length <= 220) return value;
    } catch { /* The composer also works without session storage. */ }
  }
  return fallback;
}

/** Preserve explicit choices on reload only in the originating tab and
 * project. Draft contents, files, credentials and auto-submit are excluded.
 * Omitting a key keeps the original in-memory behavior for other workshops. */
export function useTabChoice(key:string|undefined, fallback:string) {
  const [choice, setChoice] = useState(() => ({key, value: readChoice(key, fallback)}));
  const value = choice.key === key ? choice.value : readChoice(key, fallback);
  const select = useCallback((next:string) => {
    setChoice({key, value:next});
    if (!key) return;
    try {
      if (next === fallback) sessionStorage.removeItem(key);
      else sessionStorage.setItem(key, next);
    } catch { /* private windows */ }
  }, [key, fallback]);
  return [value, select] as const;
}
