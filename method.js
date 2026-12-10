const orders = {
  C: [12, 8],
  B: [24, 6],
  A: [20, 30]
};
const sampleButtons = [...document.querySelectorAll("[data-sample]")];
const modeButtons = [...document.querySelectorAll("[data-mode]")];
let selectedSample = "C";
let selectedMode = "feedback";

function showOrders() {
  const exchangeable = selectedMode === "exchangeable";
  for (const button of modeButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === selectedMode));
  }
  for (const button of sampleButtons) {
    const sample = button.dataset.sample;
    const row = button.closest("tr");
    const selected = sample === selectedSample;
    button.setAttribute("aria-pressed", String(selected));
    row.classList.toggle("selected", selected);
    const probabilities = orders[sample];
    row.querySelectorAll(".order small").forEach((label, index) => {
      label.textContent = exchangeable ? "⅙" : probabilities[index] + "%";
    });
    const mass = probabilities[0] + probabilities[1];
    row.querySelector(".mass").textContent = exchangeable ? "⅓" : mass + "%";
    row.style.setProperty("--bar", exchangeable ? (100 / 3) + "%" : mass + "%");
  }
  const [a,b] = orders[selectedSample];
  document.querySelector("#mode-description").textContent = exchangeable
    ? "All six orders are equally likely."
    : "Illustrative order probabilities for one candidate policy.";
  document.querySelector("#sample-name").textContent = selectedSample + " comes last";
  document.querySelector("#selected-weight").textContent = exchangeable ? "One third of the time" : (a + b) + "% of the time";
}
for (const button of sampleButtons) {
  button.addEventListener("click", () => { selectedSample = button.dataset.sample; showOrders(); });
}
for (const button of modeButtons) {
  button.addEventListener("click", () => { selectedMode = button.dataset.mode; showOrders(); });
}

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
