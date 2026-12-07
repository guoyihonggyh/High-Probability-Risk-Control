const orders = [
  { samples: "ABC", probability: 12 },
  { samples: "BAC", probability: 8 },
  { samples: "ACB", probability: 24 },
  { samples: "CAB", probability: 6 },
  { samples: "BCA", probability: 20 },
  { samples: "CBA", probability: 30 }
];

const choices = document.querySelectorAll("[data-sample]");

function showSample(sample) {
  const selected = orders.filter(order => order.samples.endsWith(sample));
  for (const button of choices) {
    button.setAttribute("aria-pressed", String(button.dataset.sample === sample));
  }
  document.getElementById("picked").textContent = sample;
  for (const [index, order] of selected.entries()) {
    const row = document.getElementById("order" + (index + 1));
    const tiles = Array.from(order.samples, (letter, position) => {
      const tile = document.createElement("i");
      tile.className = "tile " + letter.toLowerCase() + (position === 2 ? " last" : "");
      tile.textContent = letter;
      return tile;
    });
    row.replaceChildren(...tiles);
    document.getElementById("prob" + (index + 1)).textContent = order.probability + "%";
  }
  document.getElementById("loss-label").textContent = sample + "’s loss";
  document.getElementById("total").textContent = selected.reduce((sum, order) => sum + order.probability, 0) + "%";
}

for (const button of choices) {
  button.addEventListener("click", () => showSample(button.dataset.sample));
}
