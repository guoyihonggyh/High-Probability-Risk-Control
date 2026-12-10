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

const drawVideo = document.getElementById("bootstrap-draws");
const drawToggle = document.getElementById("draw-toggle");
const drawReplay = document.getElementById("draw-replay");
const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
let wantsDrawPlayback = !motionPreference.matches;
let drawsInView = false;

function syncDrawPlayback() {
  if (wantsDrawPlayback && drawsInView && !document.hidden) {
    drawVideo.play().catch(() => {
      if (drawVideo.paused) drawToggle.textContent = "Play";
    });
  } else {
    drawVideo.pause();
  }
}
drawToggle.addEventListener("click", () => {
  wantsDrawPlayback = drawVideo.paused;
  syncDrawPlayback();
});
drawReplay.addEventListener("click", () => {
  drawVideo.currentTime = 0;
  wantsDrawPlayback = true;
  syncDrawPlayback();
});
drawVideo.addEventListener("play", () => { drawToggle.textContent = "Pause"; });
drawVideo.addEventListener("pause", () => { drawToggle.textContent = "Play"; });
motionPreference.addEventListener("change", () => {
  wantsDrawPlayback = !motionPreference.matches;
  syncDrawPlayback();
});
document.addEventListener("visibilitychange", syncDrawPlayback);
new IntersectionObserver(entries => {
  drawsInView = entries[0].isIntersecting;
  syncDrawPlayback();
}, { threshold: 0.4 }).observe(drawVideo);
drawVideo.controls = false;
drawToggle.parentElement.hidden = false;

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
