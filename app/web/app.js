"use strict";

(() => {
  const state = { token: null, documentId: null, busy: false };
  const byId = (id) => document.getElementById(id);
  const fileInput = byId("file-input");
  const dropzone = byId("dropzone");
  const question = byId("question");
  const messages = byId("messages");
  const notice = byId("notice");
  const maxBytes = 10 * 1024 * 1024;

  function showError(message) {
    notice.textContent = message;
    notice.hidden = false;
  }

  function clearError() {
    notice.hidden = true;
    notice.textContent = "";
  }

  function setBusy(busy, label = "Working…") {
    state.busy = busy;
    byId("loading").hidden = !busy;
    byId("loading-text").textContent = label;
    fileInput.disabled = busy || !state.token;
    dropzone.setAttribute("aria-disabled", String(fileInput.disabled));
    byId("delete-document").disabled = busy || !state.documentId;
    byId("new-session").disabled = busy;
    question.disabled = busy || !state.documentId;
    byId("send").disabled = busy || !state.documentId;
  }

  function clearDocument() {
    state.documentId = null;
    byId("document-name").textContent = "No document yet";
    byId("document-status").textContent = "Waiting for upload";
    byId("status-dot").classList.remove("ready");
    messages.replaceChildren();
    byId("empty-state").hidden = false;
    question.value = "";
    fileInput.value = "";
  }

  const errorMessages = {
    400: "The document could not be read. Check its contents and try again.",
    404: "This session or document is no longer available. Start a new session.",
    413: "The document or question exceeds a supported limit.",
    415: "Unsupported file type. Choose a UTF-8 TXT or text-based PDF.",
    422: "Please enter a valid, non-empty question of up to 4,000 characters.",
    503: "The service is busy or unavailable. Check that local models are configured and try again.",
  };

  async function request(path, options = {}, allowMissing = false) {
    const headers = new Headers(options.headers || {});
    if (state.token) headers.set("X-Nabd-Session", state.token);
    const response = await fetch(path, { ...options, headers, cache: "no-store" });
    if (!response.ok && !(allowMissing && response.status === 404)) {
      throw new Error(errorMessages[response.status] || "Something went wrong. Please try again.");
    }
    return response;
  }

  async function createSession() {
    const response = await request("/v1/sessions", { method: "POST" });
    const result = await response.json();
    state.token = result.session_token;
  }

  async function resetSession() {
    if (state.busy) return;
    clearError();
    setBusy(true, "Starting a local session…");
    try {
      if (state.token) {
        await request("/v1/sessions/current", { method: "DELETE" }, true);
        state.token = null;
        clearDocument();
      }
      await createSession();
    } catch (error) {
      showError(error.message || "Could not start a session. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  async function deleteDocument() {
    if (!state.documentId) return;
    await request(`/v1/documents/${encodeURIComponent(state.documentId)}`,
      { method: "DELETE" });
    clearDocument();
  }

  async function upload(file) {
    if (state.busy || !state.token || !file) return;
    clearError();
    const name = file.name.toLowerCase();
    const isPdf = name.endsWith(".pdf");
    if (!isPdf && !name.endsWith(".txt")) {
      showError(errorMessages[415]);
      fileInput.value = "";
      return;
    }
    if (file.size > maxBytes) {
      showError("The file exceeds the 10 MiB upload limit.");
      fileInput.value = "";
      return;
    }
    setBusy(true, "Preparing your document…");
    byId("document-status").textContent = "Preparing document…";
    try {
      if (state.documentId) await deleteDocument();
      const response = await request(isPdf ? "/v1/documents/pdf" : "/v1/documents", {
        method: "POST",
        headers: { "Content-Type": isPdf ? "application/pdf" : "text/plain; charset=utf-8" },
        body: file,
      });
      const result = await response.json();
      state.documentId = result.document_id;
      byId("document-name").textContent = file.name;
      byId("document-status").textContent = "Ready to explore";
      byId("status-dot").classList.add("ready");
    } catch (error) {
      showError(error.message || "Upload failed. Please try again.");
    } finally {
      fileInput.value = "";
      byId("document-status").textContent = state.documentId ?
        "Ready to explore" : "Waiting for upload";
      setBusy(false);
      if (state.documentId) question.focus();
    }
  }

  function addMessage(role, text, sources, status) {
    const bubble = document.createElement("article");
    bubble.className = `message ${role}`;
    const label = document.createElement("span");
    label.className = "message-label";
    label.textContent = role === "user" ? "YOU" : "NABD AI";
    const content = document.createElement("div");
    content.className = "message-content";
    content.dir = "auto";
    content.textContent = text;
    bubble.append(label, content);
    if (role === "assistant") {
      const details = document.createElement("div");
      details.className = "sources";
      const heading = document.createElement("strong");
      heading.textContent = status === "insufficient_evidence" ?
        "Insufficient evidence" : "Generated · Evidence supplied to the model";
      details.append(heading);
      for (const source of sources) {
        const line = document.createElement("div");
        line.className = "source-item";
        const identity = document.createElement("span");
        identity.className = "source-identity";
        const page = source.page_number === null ?
          "Page unavailable" : `Page ${source.page_number}`;
        identity.textContent = `Source rank ${source.rank} · ${page}`;
        const offsets = document.createElement("span");
        offsets.className = "source-offsets";
        offsets.textContent = `Characters ${source.start_char}–${source.end_char}`;
        line.append(identity, offsets);
        details.append(line);
      }
      if (!sources.length) {
        const line = document.createElement("div");
        line.textContent = "No sources returned.";
        details.append(line);
      }
      bubble.append(details);
    }
    messages.append(bubble);
    byId("empty-state").hidden = true;
    bubble.scrollIntoView({ block: "nearest" });
  }

  byId("chat-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = question.value;
    if (state.busy || !state.documentId || !text.trim()) return;
    clearError();
    addMessage("user", text);
    question.value = "";
    setBusy(true, "Searching your document and generating an answer…");
    try {
      const response = await request("/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document_id: state.documentId, message: text }),
      });
      const result = await response.json();
      addMessage("assistant", result.answer, result.sources, result.status);
    } catch (error) {
      showError(error.message || "Could not get an answer. Please try again.");
    } finally {
      setBusy(false);
      question.focus();
    }
  });

  fileInput.addEventListener("change", () => upload(fileInput.files[0]));
  dropzone.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && !fileInput.disabled) {
      event.preventDefault();
      fileInput.click();
    }
  });
  for (const type of ["dragenter", "dragover"]) {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      if (!fileInput.disabled) dropzone.classList.add("dragging");
    });
  }
  for (const type of ["dragleave", "drop"]) {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragging");
      if (type === "drop") upload(event.dataTransfer.files[0]);
    });
  }
  byId("delete-document").addEventListener("click", async () => {
    if (state.busy || !state.documentId) return;
    clearError();
    setBusy(true, "Deleting your document…");
    try {
      await deleteDocument();
    } catch (error) {
      showError(error.message || "Could not delete the document.");
    } finally {
      setBusy(false);
    }
  });
  byId("new-session").addEventListener("click", resetSession);
  window.addEventListener("pagehide", () => {
    state.token = null;
    clearDocument();
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) resetSession();
  });
  resetSession();
})();
