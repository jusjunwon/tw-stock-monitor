/**
 * Safe localStorage helpers with try-catch guards for private browsing,
 * quota errors, and corrupted JSON payloads.
 */

export function readStorageJSON<T>(key: string, fallback: T): T {
  try {
    if (typeof window === "undefined" || !window.localStorage) {
      return fallback;
    }
    const raw = window.localStorage.getItem(key);
    if (raw === null) return fallback;
    const parsed: unknown = JSON.parse(raw);
    if (parsed === null || parsed === undefined) {
      return fallback;
    }
    // If fallback is a plain object, ensure parsed value is also a plain object (not array/primitive)
    if (
      typeof fallback === "object" &&
      fallback !== null &&
      !Array.isArray(fallback) &&
      (typeof parsed !== "object" || Array.isArray(parsed))
    ) {
      return fallback;
    }
    return parsed as T;
  } catch {
    return fallback;
  }
}

export function writeStorageJSON<T>(key: string, value: T): boolean {
  try {
    if (typeof window === "undefined" || !window.localStorage) {
      return false;
    }
    window.localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}
