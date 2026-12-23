/**
 * HarmoChrono Studio — MV3 Background Service Worker.
 *
 * Manages Side Panel behavior, tabCapture streamId handoff, lazy Offscreen Document lifecycle,
 * session-persisted tab tracking (survives MV3 SW suspension), and automatic recurrent-state
 * reset when captured tabs navigate to a new video/song or close.
 */

import { userError } from "../models/user_error.js";

const OFFSCREEN_URL = "offscreen/offscreen.html";
const SESSION_KEY = "hc_capture_tab";

let creatingOffscreen = null;
let capturedTabId = null;
let capturedTabUrl = "";

function normalizeNavigationUrl(rawUrl) {
  if (!rawUrl) return "";
  try {
    const u = new URL(rawUrl);
    return `${u.origin}${u.pathname}${u.search}`;
  } catch (_) {
    return String(rawUrl).split("#")[0];
  }
}

async function saveCapturedTab(tabId, tabUrl = "") {
  capturedTabId = tabId;
  capturedTabUrl = normalizeNavigationUrl(tabUrl);
  try {
    if (chrome.storage?.session) {
      if (tabId === null) {
        await chrome.storage.session.remove(SESSION_KEY);
      } else {
        await chrome.storage.session.set({
          [SESSION_KEY]: { tabId, tabUrl: capturedTabUrl },
        });
      }
    }
  } catch (_) {}
}

async function restoreCapturedTab() {
  if (capturedTabId !== null) return { tabId: capturedTabId, tabUrl: capturedTabUrl };
  try {
    if (chrome.storage?.session) {
      const data = await chrome.storage.session.get(SESSION_KEY);
      const saved = data?.[SESSION_KEY];
      if (saved && typeof saved.tabId === "number") {
        capturedTabId = saved.tabId;
        capturedTabUrl = saved.tabUrl || "";
      }
    }
  } catch (_) {}
  return { tabId: capturedTabId, tabUrl: capturedTabUrl };
}

chrome.runtime.onInstalled.addListener(() => {
  if (chrome.sidePanel?.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: false }).catch(() => {});
  }
});

// Invoke the action itself so Chrome grants activeTab to this specific tab.
// Automatic panel opening can consume the click without granting tabCapture.
chrome.action.onClicked.addListener((tab) => {
  chrome.sidePanel.open({ windowId: tab.windowId }).catch(console.error);
});

async function hasOffscreenDocument() {
  const existing = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
  });
  return Array.isArray(existing) && existing.length > 0;
}

async function ensureOffscreenDocument() {
  if (await hasOffscreenDocument()) return;

  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }
  creatingOffscreen = chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ["USER_MEDIA", "AUDIO_PLAYBACK", "WORKERS"],
    justification: "Real-time local WebGPU/WASM audio enhancement and stereo music separation for captured tab audio.",
  });
  try {
    await creatingOffscreen;
  } finally {
    creatingOffscreen = null;
  }
}

async function sendToOffscreen(msg, { createIfMissing = true } = {}) {
  if (createIfMissing) {
    await ensureOffscreenDocument();
  } else if (!(await hasOffscreenDocument())) {
    return null;
  }
  return await chrome.runtime.sendMessage({ ...msg, target: "offscreen" });
}

chrome.tabs.onRemoved.addListener(async (tabId) => {
  const { tabId: curId } = await restoreCapturedTab();
  if (tabId === curId) {
    await saveCapturedTab(null, "");
    sendToOffscreen({ type: "stop_capture" }, { createIfMissing: false }).catch(() => {});
  }
});

chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
  const { tabId: curId, tabUrl: prevNormUrl } = await restoreCapturedTab();
  if (tabId !== curId) return;

  const nextNormUrl = normalizeNavigationUrl(changeInfo.url || tab?.url || "");
  const urlChanged = Boolean(nextNormUrl && prevNormUrl && nextNormUrl !== prevNormUrl);

  if (urlChanged) {
    await saveCapturedTab(tabId, nextNormUrl);
    sendToOffscreen(
      {
        type: "tab_navigated",
        tabId,
        tabTitle: tab?.title || changeInfo.title || "",
        tabUrl: tab?.url || changeInfo.url || "",
      },
      { createIfMissing: false }
    ).catch(() => {});
  } else if (changeInfo.title) {
    sendToOffscreen(
      {
        type: "update_tab_meta",
        tabId,
        tabTitle: changeInfo.title,
        tabUrl: tab?.url || "",
      },
      { createIfMissing: false }
    ).catch(() => {});
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.target !== "background") return false;
  (async () => {
    try {
      switch (msg.type) {
        case "capture_active_tab": {
          const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
          if (!tab || !tab.id) throw userError("errorNoTab");
          if (tab.url && /^(chrome|chrome-extension|edge|about):/i.test(tab.url)) {
            throw userError("errorInternalPage");
          }
          await ensureOffscreenDocument();
          const streamId = await new Promise((resolve, reject) => {
            chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id }, (id) => {
              if (chrome.runtime.lastError || !id) {
                reject(new Error(chrome.runtime.lastError?.message || "Failed to acquire tabCapture streamId"));
              } else {
                resolve(id);
              }
            });
          });
          await saveCapturedTab(tab.id, tab.url || "");
          const resp = await sendToOffscreen({
            type: "start_capture",
            streamId,
            tabId: tab.id,
            tabTitle: tab.title || "",
            tabUrl: tab.url || "",
          });
          sendResponse({ ...resp, tabTitle: tab.title || "", tabUrl: tab.url || "" });
          break;
        }
        case "stop_capture": {
          await saveCapturedTab(null, "");
          const resp = await sendToOffscreen({ type: "stop_capture" }, { createIfMissing: false });
          sendResponse(resp || { ok: true });
          break;
        }
        case "forward_offscreen": {
          const resp = await sendToOffscreen(msg.payload);
          sendResponse(resp);
          break;
        }
        default:
          sendResponse({ ok: false, error: `Unknown background cmd: ${msg.type}` });
      }
    } catch (err) {
      sendResponse({ ok: false, error: String(err?.message || err) });
    }
  })();
  return true;
});
