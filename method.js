const filters = document.querySelector(".study-filters");
const filterButtons = filters.querySelectorAll("[data-filter]");
const gallery = document.getElementById("study-gallery");
const studies = gallery.querySelectorAll("[data-study]");
filters.hidden = false;
for (const button of filterButtons) {
  button.setAttribute("aria-controls", gallery.id);
  button.addEventListener("click", () => {
    const selection = button.dataset.filter;
    for (const option of filterButtons) {
      option.setAttribute("aria-pressed", String(option === button));
    }
    gallery.classList.toggle("filtered", selection !== "all");
    for (const study of studies) {
      study.hidden = selection !== "all" && study.dataset.study !== selection;
    }
  });
}

const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");

function enableAnimation(player) {
  const video = player.querySelector("video");
  const toggle = player.querySelector("[data-play]");
  const replay = player.querySelector("[data-replay]");
  let wantsPlayback = !motionPreference.matches;
  let inView = false;

  function syncPlayback() {
    if (wantsPlayback && inView && !document.hidden) {
      video.play().catch(() => {
        if (video.paused) toggle.textContent = "Play";
      });
    } else {
      video.pause();
    }
  }

  toggle.addEventListener("click", () => {
    wantsPlayback = video.paused;
    syncPlayback();
  });
  replay.addEventListener("click", () => {
    video.currentTime = 0;
    wantsPlayback = true;
    syncPlayback();
  });
  video.addEventListener("play", () => { toggle.textContent = "Pause"; });
  video.addEventListener("pause", () => { toggle.textContent = "Play"; });
  motionPreference.addEventListener("change", () => {
    wantsPlayback = !motionPreference.matches;
    syncPlayback();
  });
  document.addEventListener("visibilitychange", syncPlayback);
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    syncPlayback();
  }).observe(video);

  const enlarge = player.querySelector("[data-enlarge]");
  if (enlarge) video.addEventListener("click", () => enlarge.click());
  video.controls = false;
  toggle.parentElement.hidden = false;
}

if ("IntersectionObserver" in window) {
  document.querySelectorAll("[data-animation]").forEach(enableAnimation);
}

function enableBootstrapWalkthrough(panel) {
  const video = panel.querySelector("video");
  const previous = panel.querySelector("#draw-prev");
  const next = panel.querySelector("#draw-next");
  const status = panel.querySelector("#draw-status");
  const toggle = panel.querySelector("#draw-toggle");
  const enlarge = panel.querySelector("#draw-enlarge");
  // Stop inside each completed frame's hold, before the next scene begins.
  const steps = [
    {label: "Ready", start: 0, stop: 0},
    {label: "Draw 1", start: 0, stop: 1.75},
    {label: "Draw 2", start: 2.5, stop: 4.25},
    {label: "All three draws", start: 5, stop: 6.75},
    {label: "Error distribution", start: 7.5, stop: 9.45},
    {label: "Shared margin", start: 9.9, stop: 10.35}
  ];
  const last = steps.length - 1;
  let index = 0;
  let mode = "paused";
  let revision = 0;

  function updateControls() {
    const label = index + " / " + last + " · " + steps[index].label;
    if (status.textContent !== label) status.textContent = label;
    previous.disabled = index === 0;
    next.disabled = index === last;
    toggle.textContent = mode === "all" ? "Pause" : "Play all";
  }

  function showStep(target, animate) {
    const request = ++revision;
    index = target;
    mode = animate ? "step" : "paused";
    video.pause();
    updateControls();
    function seekToStep() {
      if (revision !== request) return;
      video.currentTime = animate ? steps[target].start : steps[target].stop;
      if (animate) {
        video.play().catch(() => {
          if (revision === request) showStep(target, false);
        });
      }
    }
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) seekToStep();
    else video.addEventListener("loadedmetadata", seekToStep, {once: true});
  }

  function playAll(restart) {
    const request = ++revision;
    mode = "all";
    if (restart) {
      video.currentTime = 0;
      index = 0;
    }
    updateControls();
    video.play().catch(() => {
      if (revision === request) showStep(index, false);
    });
  }

  function pausePlayback() {
    if (mode === "step") {
      showStep(index, false);
    } else if (mode === "all") {
      revision++;
      mode = "paused";
      video.pause();
      updateControls();
    }
  }

  previous.addEventListener("click", () => showStep(index - 1, false));
  next.addEventListener("click", () => showStep(index + 1, !motionPreference.matches));
  toggle.addEventListener("click", () => {
    if (mode === "all") pausePlayback();
    else playAll(index === last);
  });
  panel.querySelector("#draw-replay").addEventListener("click", () => playAll(true));
  video.addEventListener("timeupdate", () => {
    if (video.seeking) return;
    if (mode === "step" && video.currentTime >= steps[index].stop) {
      showStep(index, false);
    } else if (mode === "all") {
      index = steps.findLastIndex(step => video.currentTime >= step.start);
      updateControls();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pausePlayback();
  });
  motionPreference.addEventListener("change", () => {
    if (motionPreference.matches) pausePlayback();
  });
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) pausePlayback();
    }).observe(panel);
  }
  if (panel.requestFullscreen && document.fullscreenEnabled) {
    enlarge.addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (document.fullscreenElement === panel) document.exitFullscreen();
      else panel.requestFullscreen().catch(() => { window.location.href = enlarge.href; });
    });
    document.addEventListener("fullscreenchange", () => {
      const open = document.fullscreenElement === panel;
      enlarge.textContent = open ? "Exit full size" : "Full size ↗";
      enlarge.setAttribute("aria-label", open ? "Exit full-size animation" : "Open full-size bootstrap animation");
    });
  }
  video.controls = false;
  panel.querySelector(".walkthrough-controls").hidden = false;
}

enableBootstrapWalkthrough(document.getElementById("bootstrap-walkthrough"));

const viewer = document.getElementById("figure-viewer");
if (typeof viewer.showModal === "function") {
  const image = document.getElementById("viewer-image");
  const originalLink = document.getElementById("viewer-original");
  const closeButton = document.getElementById("viewer-close");
  let opener;
  for (const link of document.querySelectorAll("a.zoom-figure")) {
    link.addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      opener = link;
      const imageUrl = link.href;
      const description = link.querySelector("img")?.alt || link.dataset.caption;
      const title = link.dataset.caption || link.getAttribute("aria-label")?.replace(/^Enlarge (the )?/i, "") || "Figure";
      document.getElementById("viewer-title").textContent = title.charAt(0).toUpperCase() + title.slice(1);
      image.src = imageUrl;
      image.alt = description || title;
      originalLink.href = imageUrl;
      viewer.showModal();
      closeButton.focus();
    });
  }
  closeButton.addEventListener("click", () => viewer.close());
  viewer.addEventListener("click", event => {
    if (event.target !== viewer) return;
    const bounds = viewer.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX >= bounds.right || event.clientY < bounds.top || event.clientY >= bounds.bottom) viewer.close();
  });
  viewer.addEventListener("close", () => opener?.focus({preventScroll:true}));
}
