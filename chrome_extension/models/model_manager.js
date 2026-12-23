/**
 * IndexedDB Model Weight Cache + SHA-256 Integrity Verifier for HarmoChrono Studio.
 *
 * Strictly separates model weights (stored in IndexedDB `weights` store) from
 * any user audio / voice data (which is volatile RAM-only unless explicitly saved).
 */

import { userError } from "./user_error.js";

const DB_NAME = "HarmoChronoStudioCache";
const DB_VERSION = 2;
const STORE_METADATA = "metadata";
const STORE_WEIGHTS = "weights";

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = (event) => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_WEIGHTS)) {
        db.createObjectStore(STORE_WEIGHTS, { keyPath: "id" });
      }
      // Read one old record at a time during upgrade. Panel opens after
      // migration only fetch small records, never the ONNX byte arrays.
      const metadata = db.createObjectStore(STORE_METADATA, { keyPath: "id" });
      if (event.oldVersion === 1) {
        const request = req.transaction.objectStore(STORE_WEIGHTS).openCursor();
        request.onsuccess = () => {
          const cursor = request.result;
          if (!cursor) return;
          const { bytes, ...details } = cursor.value;
          metadata.put(details);
          cursor.continue();
        };
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function sha256Hex(arrayBuffer) {
  const hash = await crypto.subtle.digest("SHA-256", arrayBuffer);
  const bytes = new Uint8Array(hash);
  let hex = "";
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

export async function putCachedModel(id, arrayBuffer, meta = {}) {
  const digest = await sha256Hex(arrayBuffer);
  if (meta.expectedSha256 && digest !== meta.expectedSha256.toLowerCase()) {
    console.error(`SHA-256 mismatch for ${id}: expected ${meta.expectedSha256}, got ${digest}`);
    throw userError("errorChecksum");
  }
  const db = await openDb();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_WEIGHTS, STORE_METADATA], "readwrite");
      const details = {
        id,
        sizeBytes: arrayBuffer.byteLength,
        sha256: digest,
        fileName: meta.fileName || `${id}.onnx`,
        precision: meta.precision || "fp32",
        savedAt: Date.now(),
      };
      tx.objectStore(STORE_WEIGHTS).put({ ...details, bytes: arrayBuffer });
      tx.objectStore(STORE_METADATA).put(details);
      tx.oncomplete = () => resolve();
      tx.onabort = tx.onerror = () => reject(tx.error);
    });
    return { id, sizeBytes: arrayBuffer.byteLength, sha256: digest };
  } finally {
    db.close();
  }
}

export async function getCachedModel(id) {
  const db = await openDb();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_WEIGHTS, "readonly");
      const req = tx.objectStore(STORE_WEIGHTS).get(id);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } finally {
    db.close();
  }
}

export async function listCachedModels() {
  const db = await openDb();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_METADATA, "readonly");
      const req = tx.objectStore(STORE_METADATA).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
  } finally {
    db.close();
  }
}

export async function deleteCachedModel(id) {
  const db = await openDb();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_WEIGHTS, STORE_METADATA], "readwrite");
      tx.objectStore(STORE_WEIGHTS).delete(id);
      tx.objectStore(STORE_METADATA).delete(id);
      tx.oncomplete = () => resolve();
      tx.onabort = tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

export async function clearAllCachedModels() {
  const db = await openDb();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_WEIGHTS, STORE_METADATA], "readwrite");
      tx.objectStore(STORE_WEIGHTS).clear();
      tx.objectStore(STORE_METADATA).clear();
      tx.oncomplete = () => resolve();
      tx.onabort = tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

/**
 * Download model from URL with streaming progress callback and SHA-256 verification.
 */
export async function downloadAndCacheModel(id, url, { expectedSha256 = null, precision = "fp32", onProgress = null } = {}) {
  const resp = await fetch(url);
  if (!resp.ok) throw userError("errorDownload", resp.status);
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !resp.body.getReader) {
    const buf = await resp.arrayBuffer();
    if (onProgress) onProgress({ loaded: buf.byteLength, total: buf.byteLength, pct: 100 });
    return await putCachedModel(id, buf, { expectedSha256, precision, fileName: url.split("/").pop() });
  }
  const reader = resp.body.getReader();
  // Avoid retaining a second full copy when the server supplies a byte count.
  const direct = total > 0 && total <= 128 * 1024 * 1024 && !resp.headers.get("content-encoding")
    ? new Uint8Array(total) : null;
  const chunks = [];
  let lastUpdate = -Infinity;
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (direct) {
      if (loaded + value.length > total) throw userError("errorDownloadIncomplete");
      direct.set(value, loaded);
    } else chunks.push(value);
    loaded += value.byteLength;
    if (onProgress && (loaded === total || performance.now() - lastUpdate > 100)) {
      lastUpdate = performance.now();
      const pct = total > 0 ? Math.min(100, Math.round((100 * loaded) / total)) : 0;
      onProgress({ loaded, total, pct });
    }
  }
  if (direct && loaded !== total) throw userError("errorDownloadIncomplete");
  const combined = direct || new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    combined.set(c, off);
    off += c.byteLength;
  }
  return await putCachedModel(id, combined.buffer, {
    expectedSha256,
    precision,
    fileName: url.split("/").pop(),
  });
}
