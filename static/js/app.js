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

  const heroStart = document.getElementById("hero-start");
  const heroLookup = document.getElementById("hero-lookup");

  heroStart.addEventListener("click", () => {
    activateTab(document.getElementById("tab-sign-to-text"));
    document.getElementById("panel-sign-to-text").scrollIntoView({ behavior: "smooth", block: "start" });
    document.getElementById("btn-start").click();
  });

  heroLookup.addEventListener("click", () => {
    const lookupTab = document.getElementById("tab-text-to-sign");
    activateTab(lookupTab);
    document.getElementById("panel-text-to-sign").scrollIntoView({ behavior: "smooth", block: "start" });
    document.getElementById("lookup-input").focus({ preventScroll: true });
  });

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
  const streamBadgeText = document.getElementById("stream-badge-text");
  const videoFeed = document.getElementById("video-feed");
  const videoPlaceholder = document.getElementById("video-placeholder");
  const predictionText = document.getElementById("prediction-text");
  const confidenceText = document.getElementById("confidence-text");
  const captionText = document.getElementById("caption-text");
  const voiceText = document.getElementById("voice-text");
  const statusMessage = document.getElementById("status-message");

  let pollTimer = null;

  function updateStatusUI(data) {
    streamBadge.classList.toggle("live", data.streaming);
    streamBadgeText.textContent = data.streaming ? "LIVE" : "STOPPED";
    predictionText.textContent = data.prediction || "unknown / no sign";
    const pct = Math.round((data.confidence || 0) * 100);
    confidenceText.textContent =
      `Confidence: ${pct}% | Hands: ${data.hand_count}/2 | FPS: ${data.fps} | Model: ${data.model_name}`;
    captionText.textContent = data.last_spoken || "No audio spoken yet.";
    voiceText.textContent = `Voice mode: ${data.voice_language} — ${data.voice_notice}`;
    statusMessage.textContent = `Status: ${data.status_message}`;
    btnStart.disabled = Boolean(data.streaming);
    btnStop.disabled = !data.streaming;

    if (!data.streaming) {
      stopPolling();
      videoFeed.classList.remove("visible");
      videoFeed.removeAttribute("src");
      videoPlaceholder.hidden = false;
    }
  }

  function showVideoFeed() {
    videoPlaceholder.hidden = true;
    if (!videoFeed.getAttribute("src")) {
      videoFeed.src = "/video_feed?t=" + Date.now();
    }
    videoFeed.classList.add("visible");
  }

  async function pollStatus() {
    try {
      const response = await fetch("/api/status");
      if (!response.ok) return;
      const data = await response.json();
      updateStatusUI(data);
      if (data.streaming) {
        showVideoFeed();
        startPolling();
      }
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

  let startPending = false;

  btnStart.addEventListener("click", async () => {
    if (startPending || streamBadge.classList.contains("live")) return;
    startPending = true;
    btnStart.disabled = true;

    try {
      const response = await fetch("/api/start", { method: "POST" });
      if (!response.ok) throw new Error("start failed");
      const data = await response.json();
      updateStatusUI(data);
      if (!data.streaming) return;

      showVideoFeed();
      startPolling();
    } catch (_error) {
      statusMessage.textContent = "Status: Could not reach local Flask server.";
      btnStart.disabled = false;
      btnStop.disabled = true;
    } finally {
      startPending = false;
    }
  });

  btnStop.addEventListener("click", async () => {
    btnStop.disabled = true;
    stopPolling();

    try {
      const response = await fetch("/api/stop", { method: "POST" });
      if (!response.ok) throw new Error("stop failed");
      const data = await response.json();
      updateStatusUI(data);
    } catch (_error) {
      statusMessage.textContent = "Status: Could not reach local Flask server.";
      btnStop.disabled = false;
      // The stop request may not have reached the server; resume polling so
      // the UI re-syncs as soon as the server is reachable again.
      startPolling();
    }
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

    try {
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
        empty.textContent = "No words entered. Try: hello, water, you";
        lookupResults.appendChild(empty);
        return;
      }

      data.results.forEach((item) => {
        lookupResults.appendChild(createResultCard(item));
      });
    } catch (_error) {
      const err = document.createElement("p");
      err.textContent = "[ERROR] Could not reach the local Flask server.";
      lookupResults.appendChild(err);
    }
  });

  const heroScene = document.getElementById("hero-scene");
  const heroCard = document.getElementById("hero-card");
  const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");

  if (!motionPreference.matches && window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
    heroScene.addEventListener("pointermove", (event) => {
      const bounds = heroScene.getBoundingClientRect();
      const x = (event.clientX - bounds.left) / bounds.width - 0.5;
      const y = (event.clientY - bounds.top) / bounds.height - 0.5;
      heroCard.style.setProperty("--tilt-x", `${(x * 9).toFixed(2)}deg`);
      heroCard.style.setProperty("--tilt-y", `${(-y * 9).toFixed(2)}deg`);
    });

    heroScene.addEventListener("pointerleave", () => {
      heroCard.style.removeProperty("--tilt-x");
      heroCard.style.removeProperty("--tilt-y");
    });
  }

  const revealItems = document.querySelectorAll(".reveal");
  if (!motionPreference.matches && "IntersectionObserver" in window && revealItems.length) {
    const revealObserver = new IntersectionObserver((entries, observer) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -35px 0px" });

    document.body.classList.add("has-scroll-reveal");
    revealItems.forEach((item) => revealObserver.observe(item));
  } else {
    revealItems.forEach((item) => item.classList.add("is-visible"));
  }

  // Load initial status once when page opens.
  pollStatus();
})();
