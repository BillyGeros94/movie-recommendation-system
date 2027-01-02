// Rate: the most rated films (by decade, if chosen) or a title search; a star control on every row.
import { $, MIN, clearRatings, esc, fly, longest, meta, model, onChange, paintStars, posterHTML, ratings, restoreRatings, say, serial, setRating, starsHTML, toast, unrate, track } from "./core.js";
import { deckOpen, openDeck } from "./deck.js";

const STEP = 10, SEARCH_MAX = 12;
const DECADES = [["All", 0, 9999], ["2010s+", 2010, 9999], ["2000s", 2000, 2009], ["1990s", 1990, 1999], ["1980s", 1980, 1989], ["Earlier", 0, 1979]];
const list = $(".list"), more = $(".more"), input = $("#q"), clear = $(".clear"), head = $(".listhead");
let decade = 0, shown = STEP, addFrom = 0, m;

/* ---------- search: accents, punctuation and "&" do not matter, nor the order of the words ---------- */
const SPECIAL = { "æ": "ae", "œ": "oe", "ø": "o", "ß": "ss", "ł": "l", "đ": "d", "&": " and " };
const plain = (s) => s.toLowerCase().replace(/[æœøßłđ&]/g, (c) => SPECIAL[c]).normalize("NFD").replace(/[\u0300-\u036f'’‘`.]/g, "")
  .replace(/[^\p{L}\p{N}]+/gu, " ").trim();
let keys;
function find(text) {
  const q = plain(text);
  if (!q) return [];
  keys ??= m.films.map((f) => [f[0], ` ${plain(`${f[1]} ${f[2]}`)}`]);
  const words = q.split(" ").map((w) => ` ${w}`), popular = (a, c) => (m.rank.get(a) ?? 1e9) - (m.rank.get(c) ?? 1e9);
  const pick = (test) => keys.filter(([, k]) => test(k)).map(([id]) => id).sort(popular);
  const exact = pick((k) => k.includes(q)), seen = new Set(exact);
  const hits = [...exact, ...pick((k) => words.every((w) => k.includes(w))).filter((id) => !seen.has(id))];
  // nothing yet: try it with the spaces taken out, so "spiderman" finds Spider-Man and "walle" finds WALL·E
  const tight = q.replaceAll(" ", "");
  return hits.length || tight.length < 4 ? hits : pick((k) => k.replaceAll(" ", "").includes(tight));
}

async function row(id, n, d) {
  const f = m.byId.get(id), on = ratings.has(id) ? " on" : "";
  const thumb = await posterHTML(id, "thumb");
  const pv = await posterHTML(id, "pv");
  return `<div class="row in${on}" data-id="${id}" style="--d:${d}"><span class="no">${String(n).padStart(2, "0")}</span>${thumb}
    <div class="tt" style="--w:${longest(f[1])}">${esc(f[1])}</div><span class="yr">${f[2]}</span>${starsHTML(id, f[1])}${pv}</div>`;
}

const render = serial(renderNow);
async function renderNow() {
  const q = input.value.trim().toLowerCase();
  const from = addFrom;
  addFrom = 0;
  clear.hidden = !q;
  let ids, label;
  if (q) {
    const hits = find(q);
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
  if (!q && from && list.children.length === from) {   // "Show 10 more" adds its rows; the ones on screen stay put
    list.insertAdjacentHTML("beforeend", (await Promise.all(ids.slice(from).map((id, n) => row(id, from + n + 1, n)))).join(""));
    return;
  }
  list.innerHTML = ids.length ? (await Promise.all(ids.map((id, n) => row(id, n + 1, n % STEP)))).join("")
    : `<div class="none"><p class="empty">No film matches “${esc(input.value.trim())}”</p>
      <p>The list covers ${m.films.length.toLocaleString("en-GB")} films released up to July 2023 that enough people have rated. Newer and lesser-known films are not in it.</p></div>`;
  if (q && !ids.length && !missed) { missed = true; track("search found nothing"); }   // once a visit to the page; what was typed is not sent
  if (q) say(ids.length ? head.textContent.replace("(01) ", "") : `No film matches ${input.value.trim()}`);
}

let missed = false;
const narrow = matchMedia("(max-width: 680px)");
let unfolded = false;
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
  // the rated films: in full while they are few, folded into one line on a phone or once they would push the search away
  const box = $(".rated"), foldable = narrow.matches || n > 12, show = !foldable || unfolded;
  box.hidden = !n;
  box.innerHTML = (foldable ? `<button class="fold mono" type="button" data-fold aria-expanded="${show}">Rated <b>${n}</b> · ${show ? "Hide" : "See and edit"} <i>${show ? "−" : "+"}</i></button>` : `<p class="mono">Rated</p>`) + (show ? [...ratings] : []).map(([id, r]) =>
    `<span class="chip">${esc(m.byId.get(id)?.[1] ?? id)}<b>${r.toFixed(1)}</b><button type="button" data-rm="${id}" aria-label="Remove ${esc(m.byId.get(id)?.[1] ?? "")}">×</button></span>`).join("") +
    (n >= 2 ? `<button class="clearall mono" type="button" data-clear>Clear all ×</button>` : "");
  // rows: fill the title of a film once it is rated
  list.querySelectorAll(".row").forEach((r) => r.classList.toggle("on", ratings.has(+r.dataset.id)));
  paintStars(list);
  // start the model download once someone begins, so For you opens ready
  if (n >= 2) (window.requestIdleCallback ?? setTimeout)(() => model().catch(() => {}));
}

async function start() {
  try { m = await meta(); } catch {
    list.innerHTML = `<div class="none"><p class="empty">The films did not load</p><p>Check the connection, then try again.</p><button class="btn line" type="button" data-again>Try again</button></div>`;
    say("The films did not load");
    return;
  }
  $(".seg").innerHTML = DECADES.map(([name], k) => `<button type="button" data-k="${k}" aria-pressed="${k === decade}">${name}</button>`).join("");
  await render();
  await paintTop();
}
start();
list.addEventListener("click", (e) => { if (e.target.closest("[data-again]")) { list.innerHTML = `<p class="empty">Loading the films…</p>`; start(); } });

// Rating a film can change the height of what is above the list: keep the tapped row where it was on the screen
let held = null;
onChange(async () => {
  if (!m) return;
  await paintTop();
  if (held?.row.isConnected) scrollBy({ top: held.row.getBoundingClientRect().top - held.top, behavior: "instant" });
  held = null;
});
narrow.addEventListener("change", () => { if (m) paintTop(); });
let t;
input.addEventListener("input", () => { clearTimeout(t); t = setTimeout(() => { if (m) render(); }, 120); });
clear.addEventListener("click", () => { input.value = ""; if (m) render(); input.focus(); });
more.addEventListener("click", () => { addFrom = shown; shown += STEP; render(); });
$(".seg").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  decade = +b.dataset.k; shown = STEP;
  document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  render();
});
$(".rated").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-rm]"), box = e.currentTarget;
  if (e.target.closest("[data-fold]")) { unfolded = !unfolded; await paintTop(); $("[data-fold]", box)?.focus({ preventScroll: true }); return; }
  if (b) {
    const id = +b.dataset.rm, was = ratings.get(id), at = [...box.querySelectorAll("[data-rm]")].indexOf(b);
    unrate(id);
    toast(`${m.byId.get(id)[1]} removed`, { label: "Undo", run: () => setRating(id, was) });
    await paintTop();
    const left = box.querySelectorAll("[data-rm]");   // the keyboard stays in the list, on the next film
    (left[Math.min(at, left.length - 1)] ?? input).focus({ preventScroll: true });
  }
  if (e.target.closest("[data-clear]")) {
    const was = clearRatings(), hid = was.skipped.length;
    toast(`${was.ratings.length} rating${was.ratings.length === 1 ? "" : "s"}${hid ? ` and ${hid} hidden pick${hid > 1 ? "s" : ""}` : ""} cleared`, { label: "Undo", run: () => restoreRatings(was) });
    input.focus({ preventScroll: true });
  }
});
document.addEventListener("keydown", (e) => {
  if (deckOpen()) return;
  if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); }
  if (e.key === "Escape" && document.activeElement === input) { input.value = ""; if (m) render(); }
});

/* ---------- Quick rate ---------- */
$(".quick").addEventListener("click", (e) => {
  const b = e.currentTarget;
  openDeck(b).catch(() => toast("The films did not load. Check the connection", { label: "Try again", run: () => b.click() }));
});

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
  const id = +b.dataset.id, tapped = b.closest(".row");
  held = { row: tapped, top: tapped.getBoundingClientRect().top };
  if (ratings.has(id)) return;
  const to = target(ratings.size), thumb = b.closest(".row")?.querySelector(".thumb");
  if (!to || !thumb) return;
  to.classList.add("await");
  fly(thumb, to).then(() => { to.classList.remove("await", "land"); void to.offsetWidth; to.classList.add("land"); });
});
