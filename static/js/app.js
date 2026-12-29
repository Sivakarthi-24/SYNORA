// SYNORA Stage 7 frontend logic (keyboard-accessible tabs + live polling + lookup)

(function () {
  "use strict";

  // --- Accessible two-tab switching ---
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(targetTab) {
    tabs.forEach((tab) => {
      const isSelected = tab === targetTab;
      tab.setAttribute("aria-selected", String(isSelected));
      tab.setAttribute("tabindex", isSelected ? "0" : "-1");
      tab.classList.toggle("active", isSelected);
    });

    panels.forEach((panel) => {
      const controlsId = targetTab.getAttribute("aria-controls");
      panel.hidden = panel.id !== controlsId;
    });
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activateTab(tab));

    tab.addEventListener("keydown", (event) => {
      let nextIndex = null;
      if (event.key === "ArrowRight") nextIndex = (index + 1) % tabs.length;
      if (event.key === "ArrowLeft") nextIndex = (index - 1 + tabs.length) % tabs.length;
      if (event.key === "Home") nextIndex = 0;
      if (event.key === "End") nextIndex = tabs.length - 1;

      if (nextIndex !== null) {
        event.preventDefault();
        tabs[nextIndex].focus();
        activateTab(tabs[nextIndex]);
      }
    });
  });

  // --- Sign to Text/Speech controls ---
  const btnStart = document.getElementById("btn-start");
  const btnStop = document.getElementById("btn-stop");
  const streamBadge = document.getElementById("stream-badge");
  const videoFeed = document.getElementById("video-feed");
  const videoPlaceholder = document.getElementById("video-placeholder");
  const predictionText = document.getElementById("prediction-text");
  const confidenceText = document.getElementById("confidence-text");
  const captionText = document.getElementById("caption-text");
  const voiceText = document.getElementById("voice-text");
  const statusMessage = document.getElementById("status-message");

  let pollTimer = null;

  function updateStatusUI(data) {
    streamBadge.textContent = data.streaming ? "[LIVE]" : "[STOPPED]";
    predictionText.textContent = data.prediction || "unknown / no sign";
    const pct = Math.round((data.confidence || 0) * 100);
    confidenceText.textContent =
      `Confidence: ${pct}% | Hands: ${data.hand_count}/2 | FPS: ${data.fps} | Model: ${data.model_name}`;
    captionText.textContent = data.last_spoken || "No audio spoken yet.";
    voiceText.textContent = `Voice mode: ${data.voice_language} — ${data.voice_notice}`;
    statusMessage.textContent = `Status: ${data.status_message}`;

    if (!data.streaming) {
      videoFeed.classList.remove("visible");
      videoFeed.removeAttribute("src");
      videoPlaceholder.hidden = false;
    }
  }

  async function pollStatus() {
    try {
      const response = await fetch("/api/status");
      if (!response.ok) return;
      const data = await response.json();
      updateStatusUI(data);
    } catch (_error) {
      statusMessage.textContent = "Status: Lost connection to local Flask server.";
    }
  }

  function startPolling() {
    if (pollTimer === null) {
      pollTimer = window.setInterval(pollStatus, 600);
    }
  }

  function stopPolling() {
    if (pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  btnStart.addEventListener("click", async () => {
    const response = await fetch("/api/start", { method: "POST" });
    const data = await response.json();
    updateStatusUI(data);
    videoPlaceholder.hidden = true;
    videoFeed.src = "/video_feed?t=" + Date.now();
    videoFeed.classList.add("visible");
    startPolling();
  });

  btnStop.addEventListener("click", async () => {
    stopPolling();
    const response = await fetch("/api/stop", { method: "POST" });
    const data = await response.json();
    updateStatusUI(data);
  });

  // --- Text to Sign word lookup ---
  const lookupForm = document.getElementById("lookup-form");
  const lookupInput = document.getElementById("lookup-input");
  const lookupResults = document.getElementById("lookup-results");

  function createResultCard(item) {
    const card = document.createElement("div");
    card.className = "result-card";

    const title = document.createElement("strong");
    if (item.status === "not_available") {
      title.textContent = `[NOT AVAILABLE] "${item.word}" — not available`;
      card.appendChild(title);
      return card;
    }

    const badge = item.verified ? "[VERIFIED]" : "[UNVERIFIED]";
    title.textContent = `${badge} "${item.word}" → ${item.label} (${item.sign_type || "sign"})`;
    card.appendChild(title);

    const detail = document.createElement("p");
    detail.className = "meta-text";
    detail.textContent = item.message;
    card.appendChild(detail);

    if (item.media_url && item.media_type === "image") {
      const img = document.createElement("img");
      img.src = item.media_url;
      img.alt = `Reference image for ${item.label}`;
      card.appendChild(img);
    } else if (item.media_url && item.media_type === "video") {
      const video = document.createElement("video");
      video.src = item.media_url;
      video.controls = true;
      video.setAttribute("aria-label", `Reference clip for ${item.label}`);
      card.appendChild(video);
    }

    return card;
  }

  lookupForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = lookupInput.value.trim();
    lookupResults.innerHTML = "";

    const response = await fetch("/api/lookup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();

    if (data.error) {
      const err = document.createElement("p");
      err.textContent = `[ERROR] ${data.error}`;
      lookupResults.appendChild(err);
      return;
    }

    if (!data.results || data.results.length === 0) {
      const empty = document.createElement("p");
      empty.className = "meta-text";
      empty.textContent = "No words entered. Try: SIGN_01 hello SIGN_11";
      lookupResults.appendChild(empty);
      return;
    }

    data.results.forEach((item) => {
      lookupResults.appendChild(createResultCard(item));
    });
  });

  // Load initial status once when page opens.
  pollStatus();
})();
