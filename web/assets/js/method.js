// Method: the step dial (select a step; it turns and swaps its drawing) and the numbers counting up into view.
import { $, countUp } from "./core.js";

const STEPS = [
  ["01", "Your ratings become 50 numbers", "Every film has a 50-number profile from matrix factorisation. Your ratings are solved against those profiles to give you one too, without retraining the model."],
  ["02", "2,000 films narrowed to 30", "An item-to-item model (EASE) takes the films you rated 3.5 or more and scores the 2,000 most rated films by how often they are watched together. The top 30 make the shortlist."],
  ["03", "Ten picks, each with a rating", "Your profile ranks the shortlist and the top ten are shown. The predicted rating beside each comes from the same profile; \"closest to\" names your rated film with the most similar profile."],
];

const ticks = $(".ticks"), copy = $(".stepcopy");
let lines = "";
for (let i = 0; i < 72; i++) {
  const a = (i / 72) * 2 * Math.PI, major = i % 24 === 0, r1 = major ? 150 : 158;
  lines += `<line class="${major ? "major" : ""}" x1="${180 + r1 * Math.sin(a)}" y1="${180 - r1 * Math.cos(a)}" x2="${180 + 172 * Math.sin(a)}" y2="${180 - 172 * Math.cos(a)}"/>`;
}
ticks.innerHTML = lines;

function show(k) {
  document.querySelectorAll(".steps button").forEach((b) => b.setAttribute("aria-selected", String(+b.dataset.k === k)));
  document.querySelectorAll(".glyph").forEach((g) => g.classList.toggle("on", +g.dataset.k === k));
  ticks.style.transform = `rotate(${k * 120}deg)`;
  const [n, h, p] = STEPS[k];
  copy.innerHTML = `<div class="big-n">${n}</div><h3>${h}</h3><p>${p}</p>`;
}
document.querySelector(".steps").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) show(+b.dataset.k); });
document.querySelector(".steps").addEventListener("keydown", (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey) return;   // Alt+← and the like are the browser's own ("back")
  const now = +document.querySelector('.steps [aria-selected="true"]').dataset.k;
  const k = e.key === "ArrowDown" || e.key === "ArrowRight" ? (now + 1) % 3 : e.key === "ArrowUp" || e.key === "ArrowLeft" ? (now + 2) % 3 : -1;
  if (k >= 0) { e.preventDefault(); show(k); document.querySelector(`.steps [data-k="${k}"]`).focus(); }
});
show(0);

const io = new IntersectionObserver((es) => es.forEach((e) => {
  if (!e.isIntersecting) return;
  io.unobserve(e.target);
  countUp(e.target, +e.target.dataset.to, +e.target.dataset.d, e.target.dataset.s ?? "");
}), { threshold: .6 });
document.querySelectorAll("[data-to]").forEach((el) => io.observe(el));
