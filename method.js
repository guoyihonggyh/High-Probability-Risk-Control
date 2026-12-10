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
