// Rate: the most rated films (by decade, if chosen) or a title search; a star control on every row.
import { $, MIN, clearRatings, esc, fly, meta, model, onChange, paintStars, posterHTML, ratings, restoreRatings, serial, starsHTML, toast, unrate } from "./core.js";
import { deckOpen, openDeck } from "./deck.js";

const STEP = 10, SEARCH_MAX = 12;
const DECADES = [["All", 0, 9999], ["2010s+", 2010, 9999], ["2000s", 2000, 2009], ["1990s", 1990, 1999], ["1980s", 1980, 1989], ["Earlier", 0, 1979]];
const list = $(".list"), more = $(".more"), input = $("#q"), clear = $(".clear"), head = $(".listhead");
let decade = 0, shown = STEP, m;

async function row(id, n, d) {
  const f = m.byId.get(id), on = ratings.has(id) ? " on" : "";
  const thumb = await posterHTML(id, "thumb");
  const pv = await posterHTML(id, "pv");
  return `<div class="row in${on}" data-id="${id}" style="--d:${d}"><span class="no">${String(n).padStart(2, "0")}</span>${thumb}
    <div class="tt">${esc(f[1])}</div><span class="yr">${f[2]}</span>${starsHTML(id, f[1])}${pv}</div>`;
}

const render = serial(renderNow);
async function renderNow() {
  const q = input.value.trim().toLowerCase();
  clear.hidden = !q;
  let ids, label;
  if (q) {
    const hits = m.films.filter((f) => `${f[1]} ${f[2]}`.toLowerCase().includes(q)).map((f) => f[0]);
    hits.sort((a, c) => (m.rank.get(a) ?? 1e9) - (m.rank.get(c) ?? 1e9));
    ids = hits.slice(0, SEARCH_MAX);
    label = `(01) ${hits.length.toLocaleString("en-GB")} match${hits.length === 1 ? "" : "es"} for “${esc(input.value.trim())}”${hits.length > SEARCH_MAX ? ` · ${SEARCH_MAX} most rated shown` : ""}`;
    more.hidden = true;
  } else {
    const [, lo, hi] = DECADES[decade];
    const pool = m.popular.filter((id) => { const y = +m.byId.get(id)[2]; return y >= lo && y <= hi; });
    ids = pool.slice(0, shown);
    label = `(01) Most rated${decade ? ` · ${DECADES[decade][0]}` : ""} · ${ids.length} of ${pool.length.toLocaleString("en-GB")}`;
    more.hidden = shown >= pool.length;
    more.textContent = `Show ${Math.min(STEP, pool.length - shown)} more ↓`;
  }
  head.innerHTML = label;
  list.innerHTML = ids.length ? (await Promise.all(ids.map((id, n) => row(id, n + 1, n % STEP)))).join("")
    : `<p class="empty">No film matches. Try a word from the title, or the year.</p>`;
}

const paintTop = serial(paintTopNow);
async function paintTopNow() {
  const n = ratings.size, count = $(".count");
  $("b", count).textContent = String(Math.min(n, 99)).padStart(2, "0");
  count.classList.toggle("done", n >= MIN);
  $(".cl", count).textContent = n < MIN ? `Rated · ${MIN - n} to go` : n < 15 ? "Rated · more = better" : "Rated · plenty";
  document.querySelectorAll(".go").forEach((a) => a.setAttribute("aria-disabled", String(n < MIN)));
  // the tray holds the first five films rated
  const ids = [...ratings.keys()].slice(0, MIN), slots = document.querySelectorAll(".slot");
  for (const [k, slot] of [...slots].entries()) {
    const id = ids[k], had = +slot.dataset.id || 0;
    if (id === had) continue;
    slot.dataset.id = id ?? "";
    slot.classList.toggle("full", !!id);
    slot.querySelector(".poster")?.remove();
    if (id) slot.insertAdjacentHTML("beforeend", await posterHTML(id, "on"));
  }
  // the rated chips
  const box = $(".rated");
  box.hidden = !n;
  box.innerHTML = `<p class="mono">Rated</p>` + [...ratings].map(([id, r]) =>
    `<span class="chip">${esc(m.byId.get(id)?.[1] ?? id)}<b>${r.toFixed(1)}</b><button type="button" data-rm="${id}" aria-label="Remove ${esc(m.byId.get(id)?.[1] ?? "")}">×</button></span>`).join("") +
    (n >= 2 ? `<button class="clearall mono" type="button" data-clear>Clear all ×</button>` : "");
  // rows: fill the title of a film once it is rated
  list.querySelectorAll(".row").forEach((r) => r.classList.toggle("on", ratings.has(+r.dataset.id)));
  paintStars(list);
  // start the model download once someone begins, so For you opens ready
  if (n >= 2) (window.requestIdleCallback ?? setTimeout)(() => model().catch(() => {}));
}

(async () => {
  m = await meta();
  $(".seg").innerHTML = DECADES.map(([name], k) => `<button type="button" data-k="${k}" aria-pressed="${k === decade}">${name}</button>`).join("");
  await render();
  await paintTop();
})();

onChange(paintTop);
let t;
input.addEventListener("input", () => { clearTimeout(t); t = setTimeout(render, 120); });
clear.addEventListener("click", () => { input.value = ""; render(); input.focus(); });
more.addEventListener("click", () => { shown += STEP; render(); });
$(".seg").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  decade = +b.dataset.k; shown = STEP;
  document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  render();
});
$(".rated").addEventListener("click", (e) => {
  const b = e.target.closest("[data-rm]");
  if (b) unrate(+b.dataset.rm);
  if (e.target.closest("[data-clear]")) {
    const was = clearRatings();
    toast(`${was.length} ratings cleared`, { label: "Undo", run: () => restoreRatings(was) });
  }
});
document.addEventListener("keydown", (e) => {
  if (deckOpen()) return;
  if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); }
  if (e.key === "Escape" && document.activeElement === input) { input.value = ""; render(); }
});

/* ---------- Quick rate ---------- */
$(".quick").addEventListener("click", (e) => openDeck(e.currentTarget));

/* ---------- a newly rated film's poster flies to where the count lives: its tray slot, the counter, or the dock ---------- */
// on screen and not hidden under the sticky top bar (the top bar's own counter is always on screen)
const inView = (el, under = true) => {
  if (!el || getComputedStyle(el).display === "none") return false;
  const r = el.getBoundingClientRect(), top = under ? $(".top").getBoundingClientRect().bottom : 0;
  return r.width > 0 && r.bottom > top + 8 && r.top < innerHeight - 8;
};
function target(n) {
  const slot = document.querySelectorAll(".slot")[n];
  if (n < MIN && inView(slot)) return slot;
  const count = $(".count b");
  if (inView(count)) return count;
  const seg = document.querySelectorAll(".dock .segs i")[Math.min(n, MIN - 1)];
  if (seg && inView($(".dock"))) return seg;
  return [...document.querySelectorAll("[data-count]")].find((el) => inView(el, false)) ?? null;
}
list.addEventListener("click", (e) => {
  const b = e.target.closest(".stars button");
  if (!b) return;
  const id = +b.dataset.id;
  if (ratings.has(id)) return;
  const to = target(ratings.size), thumb = b.closest(".row")?.querySelector(".thumb");
  if (!to || !thumb) return;
  to.classList.add("await");
  fly(thumb, to).then(() => { to.classList.remove("await", "land"); void to.offsetWidth; to.classList.add("land"); });
});
