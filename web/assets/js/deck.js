// Quick rate: one film at a time from the most rated, full screen. Stars rate it (left half of a star = half),
// "Haven't seen" moves on, Back undoes the last step. Keys: 1-5 rate, Shift+1-5 half, right arrow or 0 haven't seen,
// left arrow back, Esc close. On a phone, swipe the card left for haven't seen.
// One lock (busy) covers every step, so fast taps or held keys can never rate twice or skip a card unseen.
import { $, MIN, calm, esc, markUnseen, meta, model, posterHTML, preloadPoster, ratings, setRating, skipped, unseen } from "./core.js";

let m, box, cur = null, steps = [], busy = false, opener = null;
const wait = (ms) => new Promise((r) => setTimeout(r, calm() ? 0 : ms));
const pool = () => m.popular.filter((id) => !ratings.has(id) && !unseen.has(id) && !skipped.has(id));
const backdrop = () => document.querySelectorAll("body > header, body > .ticker, body > main, body > footer, body > .dock");

function build() {
  box = document.createElement("div");
  box.className = "deck";
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-modal", "true");
  box.setAttribute("aria-label", "Quick rate");
  box.tabIndex = -1;
  box.innerHTML = `
    <div class="deck-top wrap">
      <p class="mono slash">Quick rate</p>
      <div class="deck-meter"><div class="segs" aria-hidden="true"></div><span class="mono deck-n" aria-live="polite"></span></div>
      <button class="deck-x mono" type="button">Close ×</button>
    </div>
    <div class="deck-stage"><div class="deck-card"></div></div>
    <div class="deck-foot wrap">
      <button class="btn line deck-back" type="button">← Back</button>
      <p class="mono deck-keys">1–5 rate · Shift for half · → haven't seen · ← back</p>
      <p class="mono deck-swipe">Swipe left: haven't seen</p>
      <a class="btn solid cut deck-go" href="/for-you/" aria-disabled="true">See your ten</a>
    </div>`;
  document.body.append(box);
  $(".deck-x", box).addEventListener("click", close);
  $(".deck-back", box).addEventListener("click", back);
  box.addEventListener("click", (e) => {
    const b = e.target.closest("[data-ds]");
    if (b) give(e.detail === 0 ? +b.dataset.ds : starValue(b, e));   // keyboard Enter/Space gives whole stars
    if (e.target.closest(".deck-unseen")) pass();
  });
  box.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse") return;
    const b = e.target.closest("[data-ds]");
    paint(b ? starValue(b, e) : 0);
  });
  box.addEventListener("pointerleave", () => paint(0));
  swipe();
}

function meter() {
  const n = ratings.size, segs = Math.max(MIN, Math.min(15, Math.ceil((n + 1) / 5) * 5));
  $(".segs", box).innerHTML = Array.from({ length: segs }, (_, k) => `<i class="${k < n ? "on" : ""}${k === MIN - 1 ? " mark" : ""}"></i>`).join("");
  $(".deck-n", box).textContent = n < MIN ? `${n} rated · ${MIN - n} to go` : `${n} rated · add more`;
  $(".deck-go", box).setAttribute("aria-disabled", String(n < MIN));
  $(".deck-back", box).disabled = !steps.length;
}

async function show(id, how) {
  cur = id ?? null;
  const card = $(".deck-card", box);
  card.className = `deck-card cut ${how}`;
  card.style.transform = "";
  const len = id == null ? 0 : (m.byId.get(id)?.[1] ?? "").length;
  card.style.setProperty("--fit", len <= 16 ? 1 : len <= 26 ? 0.9 : len <= 40 ? 0.8 : 0.72);
  if (cur == null) {
    card.innerHTML = `<div class="deck-done"><p class="mono">That is every film in the list. See your ten, or search for more on the Rate page.</p></div>`;
    meter();
    return;
  }
  const f = m.byId.get(cur), r = ratings.get(cur) ?? 0;
  let stars = "";
  for (let s = 1; s <= 5; s++) stars += `<button type="button" data-ds="${s}" aria-label="${s} star${s > 1 ? "s" : ""}">★</button>`;
  card.innerHTML = `${await posterHTML(cur, "deck-poster")}
    <div class="deck-body">
      <p class="mono">Most rated · #${String((m.rank.get(cur) ?? 0) + 1).padStart(2, "0")} · ${f[2]}</p>
      <h2 class="deck-tt" title="${esc(f[1])}">${esc(f[1])}</h2>
      <div class="deck-stars" role="group" aria-label="Rate ${esc(f[1])}">${stars}</div>
      <p class="mono deck-val"></p>
      <button class="deck-unseen mono" type="button">Haven't seen →</button>
    </div>`;
  const img = $("img", card);
  if (img) img.loading = "eager";
  card.classList.toggle("rated", !!r);
  paint(0);
  meter();
  const next = pool().find((id) => id !== cur);
  if (next != null) preloadPoster(next);
}

// stars and the line under them: the rating, or a hover preview of one
function paint(v) {
  const card = $(".deck-card", box);
  if (!card || cur == null) return;
  const r = v || ratings.get(cur) || 0;
  card.classList.toggle("peek", v > 0);
  card.querySelectorAll(".deck-stars button").forEach((b) => {
    const s = +b.dataset.ds;
    b.className = r >= s ? "on" : r >= s - 0.5 ? "half" : "";
    b.setAttribute("aria-pressed", String(r >= s - 0.5));
  });
  const val = $(".deck-val", card);
  if (val) val.textContent = v ? `${v.toFixed(1)} stars` : ratings.get(cur) ? `Your rating ${ratings.get(cur).toFixed(1)}` : "Seen it? Rate it";
}
const starValue = (b, e) => {
  const r = b.getBoundingClientRect();
  return +b.dataset.ds - (e.clientX && e.clientX - r.left < r.width / 2 ? 0.5 : 0);
};

async function leave(dir) {
  $(".deck-card", box).classList.add(dir);
  await wait(320);
  await show(pool()[0], "in");
}

async function give(v) {
  if (busy || cur == null) return;
  busy = true;
  try {
    steps.push({ id: cur, was: ratings.get(cur) ?? 0, unseen: false });
    setRating(cur, v);
    paint(0);
    $(".deck-card", box).classList.add("rated");
    await wait(360);
    await leave("out-r");
  } finally { busy = false; }
}

async function pass() {
  if (busy || cur == null) return;
  busy = true;
  try {
    steps.push({ id: cur, was: ratings.get(cur) ?? 0, unseen: true });
    markUnseen(cur);
    await leave("out-l");
  } finally { busy = false; }
}

async function back() {
  if (busy || !steps.length) return;
  busy = true;
  try {
    const s = steps.pop();
    if (s.unseen) markUnseen(s.id, false); else setRating(s.id, s.was);
    await show(s.id, "back");
  } finally { busy = false; }
}

// phone: drag the card left past 90px for haven't seen; a shorter drag springs back
function swipe() {
  let x0 = null, y0 = 0, dx = 0, card = null;
  box.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse" || busy || e.target.closest("button")) return;
    card = e.target.closest(".deck-card");
    if (!card || cur == null) return;
    x0 = e.clientX; y0 = e.clientY; dx = 0;
  });
  box.addEventListener("pointermove", (e) => {
    if (x0 == null) return;
    if (!dx && Math.abs(e.clientY - y0) > Math.abs(e.clientX - x0) + 6) { x0 = null; return; }  // a vertical move is not a swipe
    dx = Math.min(0, e.clientX - x0);
    card.classList.add("drag");
    card.style.transform = `translateX(${dx}px) rotate(${dx / 30}deg)`;
  });
  const end = () => {
    if (x0 == null) return;
    x0 = null;
    card.classList.remove("drag");
    card.style.transform = "";
    if (dx < -90) pass();
  };
  box.addEventListener("pointerup", end);
  box.addEventListener("pointercancel", end);
}

function onKey(e) {
  if (e.key === "Escape") { e.preventDefault(); return close(); }
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  if (e.target.closest?.("a, .deck-x, .deck-back, .deck-unseen") && (e.key === "Enter" || e.key === " ")) return;
  const n = e.code?.match(/^(?:Digit|Numpad)([0-5])$/)?.[1];
  if (n === "0" || e.key === "ArrowRight") { e.preventDefault(); return pass(); }
  if (e.key === "ArrowLeft") { e.preventDefault(); return back(); }
  if (n) { e.preventDefault(); give(+n - (e.shiftKey ? 0.5 : 0)); }
}

export const deckOpen = () => !!box?.classList.contains("open");

export async function openDeck(from) {
  if (deckOpen()) return;
  m ??= await meta();
  if (!box) build();
  opener = from ?? document.activeElement;
  steps = [];
  busy = false;
  await show(pool()[0], "in");
  backdrop().forEach((el) => { el.inert = true; });
  document.documentElement.classList.add("deck-on");
  box.classList.add("open");
  box.focus({ preventScroll: true });
  document.addEventListener("keydown", onKey);
  history.pushState({ deck: 1 }, "");  // the phone's back button closes the deck instead of leaving the page
  addEventListener("popstate", onPop);
  if (ratings.size >= 2) (window.requestIdleCallback ?? setTimeout)(() => model().catch(() => {}));
}

function onPop() { close(true); }

function close(fromHistory = false) {
  if (!deckOpen()) return;
  box.classList.remove("open");
  document.documentElement.classList.remove("deck-on");
  backdrop().forEach((el) => { el.inert = false; });
  document.removeEventListener("keydown", onKey);
  removeEventListener("popstate", onPop);
  if (fromHistory !== true && history.state?.deck) history.back();
  opener?.focus?.({ preventScroll: true });
}
