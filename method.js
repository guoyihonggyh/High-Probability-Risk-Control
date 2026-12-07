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
      label.textContent = exchangeable ? "1/6" : probabilities[index] + "%";
    });
    const mass = probabilities[0] + probabilities[1];
    row.querySelector(".mass").textContent = exchangeable ? "1/3" : mass + "%";
    row.style.setProperty("--bar", exchangeable ? (100 / 3) + "%" : mass + "%");
  }
  const [a,b] = orders[selectedSample];
  document.querySelector("#mode-description").textContent = exchangeable
    ? "Each order has probability 1/6."
    : "Illustrative order probabilities for one candidate policy.";
  document.querySelector("#sample-name").textContent = selectedSample + "’s loss weight";
  document.querySelector("#selected-weight").textContent = exchangeable ? "1/6 + 1/6 = 1/3" : a + "% + " + b + "% = " + (a + b) + "%";
  const coefficients = exchangeable ? ["⅓", "⅓", "⅓"] : ["0.20", "0.30", "0.50"];
  const formula = document.createElement("var");
  ["C", "B", "A"].forEach((sample, index) => {
    formula.append((index ? " + " : "") + coefficients[index] + " L");
    const sub = document.createElement("sub");
    sub.textContent = sample;
    formula.append(sub);
  });
  document.querySelector("#risk-formula").replaceChildren(formula);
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
      const description = link.querySelector("img")?.alt || link.dataset.caption;
      const title = link.dataset.caption || link.getAttribute("aria-label")?.replace(/^Enlarge (the )?/i, "") || "Figure";
      document.getElementById("viewer-title").textContent = title.charAt(0).toUpperCase() + title.slice(1);
      image.src = link.href;
      image.alt = description || title;
      originalLink.href = link.href;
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
