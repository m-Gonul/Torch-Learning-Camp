const legacyKey = "torch-camp-v1";
const storeName = "learning";
let database;
const collections = ["done", "code", "checks", "reviews", "notes"];

export const state = { done: {}, code: {}, checks: {}, reviews: {}, notes: {}, last: "" };

export async function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(legacyKey));
    for (const name of collections) {
      if (saved?.[name] && typeof saved[name] === "object") Object.assign(state[name], saved[name]);
    }
    if (typeof saved?.last === "string") state.last = saved.last;
  } catch {
    // A restricted browser can still use the in-memory state.
  }
  try {
    const opened = await new Promise((resolve, reject) => {
      const request = indexedDB.open("torch-camp", 1);
      request.onupgradeneeded = () => request.result.createObjectStore(storeName);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
      request.onblocked = () => reject(new Error("IndexedDB is blocked"));
    });
    const rows = await new Promise((resolve, reject) => {
      const values = [];
      const transaction = opened.transaction(storeName);
      const request = transaction.objectStore(storeName).openCursor();
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) return;
        values.push([cursor.key, cursor.value]);
        cursor.continue();
      };
      transaction.oncomplete = () => resolve(values);
      transaction.onabort = () => reject(transaction.error);
    });
    for (const [record, value] of rows) {
      const [name, id] = record.split(":");
      if (name === "last") state.last = value;
      else if (collections.includes(name)) state[name][id] = value;
    }
    database = opened;
  } catch {
    // Changes fall back to localStorage when IndexedDB is unavailable.
  }
}

export function save(name, id, value) {
  const fallback = () => {
    try { localStorage.setItem(legacyKey, JSON.stringify(state)); } catch { /* memory only */ }
  };
  if (id === null) state[name] = value;
  else state[name][id] = value;
  if (!database) {
    fallback();
    return;
  }
  try {
    const transaction = database.transaction(storeName, "readwrite");
    transaction.onabort = fallback;
    transaction.objectStore(storeName).put(value, id === null ? name : `${name}:${id}`);
  } catch {
    fallback();
  }
}
