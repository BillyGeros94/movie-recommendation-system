// Quick rate: one film at a time, well-known films first in a shuffled order, full screen. Stars rate it (left
// half of a star = half),
// "Haven't seen" moves on, Back undoes the last step. Keys: 1-5 rate, Shift+1-5 half, right arrow or 0 haven't seen,
// left arrow back, Esc close. On a touch screen, swipe the card left for haven't seen, right for back.
// One lock (busy) covers every step, so fast taps or held keys can never rate twice or skip a card unseen.
import { $, MIN, calm, esc, markUnseen, meta, model, posterHTML, preloadPoster, ratings, say, setRating, skipped, unseen, track } from "./core.js";

let m, box, cur = null, steps = [], busy = false, opener = null, rec = null, dealt = 0, curPulled = false;
const wait = (ms) => new Promise((r) => setTimeout(r, calm() ? 0 : ms));
// The order for this visit: a shuffle weighted towards well-known films. Each film's place in the most-rated list is
// scaled by random noise, (rank + 40) * e^(N(0,1)), and the deck follows that. The first ten cards come from around
// the top 150 nine times in ten, yet the opening differs from visit to visit. Fixed for the page visit, so Back works.
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
let order;
const shuffled = () => (order ??= m.popular.map((id, r) => [id, (r + 40) * Math.exp(gauss())]).sort((a, c) => a[1] - c[1]).map((x) => x[0]));
const open = (id) => !ratings.has(id) && !unseen.has(id) && !skipped.has(id);
const pool = () => shuffled().filter(open);

// From 3 ratings, once the model is in, every other card is a film often watched with the ones rated: likely seen,
// so fewer "Haven't seen" taps, while the shuffled cards in between keep the mix broad.
const PULL_FROM = 3;
// the model downloads from 2 ratings, as on the Rate page (usually already loading); the pull starts once it is in
const ensureModel = () => { if (!rec && ratings.size >= 2) model().then((r) => { rec = r; }).catch(() => {}); };
function nextCard() {
  const pulled = rec && ratings.size >= PULL_FROM && dealt % 2 === 1
    ? rec.likelySeen([...ratings.keys()]).find(open) : undefined;
  if (pulled != null) return [pulled, true];
  return [pool()[0], false];
}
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
      <p class="mono deck-swipe"><span>← Haven't seen</span> <span>Back →</span></p>
      <a class="btn solid cut deck-go" href="/for-you/" aria-disabled="true">See your ten</a>
    </div>`;
  document.body.append(box);
  $(".deck-x", box).addEventListener("click", close);
  $(".deck-back", box).addEventListener("click", () => back());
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
  // the new film goes in while the old card is out of sight; then it is put in place at once and only its entrance plays
  const enter = () => {
    card.style.transition = "none";
    card.className = "deck-card cut";
    card.style.transform = "";
    void card.offsetWidth;
    card.style.transition = "";
    card.classList.add(how);
  };
  // a keyboard user on the stars or on "Haven't seen" stays there on the next card
  const on = card.contains(document.activeElement) ? document.activeElement : null, spot = on?.dataset.ds ? `[data-ds="${on.dataset.ds}"]` : on?.matches(".deck-unseen") ? ".deck-unseen" : null;
  const len = id == null ? 0 : (m.byId.get(id)?.[1] ?? "").length;
  card.style.setProperty("--fit", len <= 16 ? 1 : len <= 26 ? 0.9 : len <= 40 ? 0.8 : 0.72);
  if (cur == null) {
    card.innerHTML = `<div class="deck-done"><p class="mono">That is every film in the list. See your ten, or search for more on the Rate page.</p></div>`;
    enter();
    meter();
    return;
  }
  const f = m.byId.get(cur), r = ratings.get(cur) ?? 0, rank = String((m.rank.get(cur) ?? 0) + 1).padStart(2, "0");
  let stars = "";
  for (let s = 1; s <= 5; s++) stars += `<button type="button" data-ds="${s}" aria-label="${s} star${s > 1 ? "s" : ""}">★</button>`;
  const poster = await posterHTML(cur, "deck-poster").catch(() => "");      // no poster list: the card still comes
  card.innerHTML = `${poster}
    <div class="deck-body">
      <p class="mono">${curPulled ? "Often watched with your films" : `Most rated · #${rank}`} · ${f[2]}</p>
      <h2 class="deck-tt" title="${esc(f[1])}">${esc(f[1])}</h2>
      <div class="deck-stars" role="group" aria-label="Rate ${esc(f[1])}">${stars}</div>
      <p class="mono deck-val"></p>
      <button class="deck-unseen mono" type="button">Haven't seen →</button>
    </div>`;
  enter();
  if (spot) $(spot, card).focus({ preventScroll: true });
  const img = $("img", card);
  if (img) img.loading = "eager";
  card.classList.toggle("rated", !!r);
  paint(0);
  meter();
  say(`${f[1]}, ${f[2]}`);
  const next = pool().find((id) => id !== cur);
  if (next != null) preloadPoster(next);
  if (rec && ratings.size >= PULL_FROM) { const p = rec.likelySeen([...ratings.keys()]).find((id) => open(id) && id !== cur); if (p != null) preloadPoster(p); }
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
  await wait(240);
  dealt++;
  [cur, curPulled] = nextCard();
  await show(cur, "in");
}

async function give(v) {
  if (busy || cur == null) return;
  busy = true;
  try {
    steps.push({ id: cur, was: ratings.get(cur) ?? 0, unseen: false });
    track("film rated in quick rate");
    setRating(cur, v);
    ensureModel();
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

async function back(out) {
  if (busy || !steps.length) return;
  busy = true;
  try {
    const s = steps.pop();
    if (s.unseen) markUnseen(s.id, false); else setRating(s.id, s.was);
    curPulled = false;
    if (out) { $(".deck-card", box).classList.add(out); await wait(220); }   // swiped: the card goes the way of the finger
    await show(s.id, "back");
  } finally { busy = false; }
}

// Touch: drag the card left for haven't seen, right for back. Far enough or a quick flick does it when the finger lifts;
// anything less springs back. A label on the card says what letting go would do. A mouse never drags the card.
// Nothing scrolls in here, so the browser leaves every touch to us (touch-action in deck.css) and a thumb that starts
// a little diagonally still swipes. A finger that lands during the last card's exit takes the next card as it arrives.
const FAR = 80, FLICK = 0.3, EDGE = 40;             // px, px per ms, px
let edge = null;                                    // the last touch that began at the side of the screen, see onPop
function swipe() {
  let id = null, x0 = 0, y0 = 0, t0 = 0, dx = 0, on = false, card = null, swallow = 0;
  const reset = () => {
    id = null; on = false;
    if (!card) return;
    card.classList.remove("drag", "will");
    card.style.transform = "";
    delete card.dataset.to;
  };
  const from = (e) => { x0 = e.clientX; y0 = e.clientY; t0 = performance.now(); dx = 0; };
  box.addEventListener("pointerdown", (e) => {
    edge = null;
    if (e.pointerType === "mouse" || !e.isPrimary || !e.target.closest(".deck-stage")) return;
    if (on) reset();
    card = $(".deck-card", box);
    id = e.pointerId; on = false;
    from(e);
    if (e.clientX < EDGE || e.clientX > innerWidth - EDGE) edge = { left: e.clientX < EDGE, at: performance.now() };
  });
  box.addEventListener("pointermove", (e) => {
    if (e.pointerId !== id) return;
    if (busy || cur == null) return from(e);
    const mx = e.clientX - x0, my = e.clientY - y0;
    if (!on) {
      if (Math.abs(mx) < 8) return;                                 // still a tap, perhaps on a star
      if (Math.abs(my) > 2 * Math.abs(mx)) return;                  // up or down so far: wait for a sideways move
      on = true;
      x0 += Math.sign(mx) * 8;                                      // the card starts from the finger, without a jump
      try { box.setPointerCapture(id); } catch { /* the finger is already gone */ }
      card.classList.remove("in", "back");                          // its entrance is over: it must not play again
      card.classList.add("drag");
    }
    dx = e.clientX - x0;
    if (dx > 0 && !steps.length) dx = Math.min(28, dx * 0.2);       // nothing to go back to: the card holds
    card.dataset.to = dx < 0 ? "Haven't seen" : steps.length ? "Back" : "First film";
    card.classList.toggle("will", Math.abs(dx) > FAR);
    card.style.transform = `translateX(${dx}px) rotate(${dx / 30}deg)`;
  });
  const lift = (e) => {
    if (e.pointerId !== id) return;
    const swiped = on, far = Math.abs(dx) > FAR, flick = Math.abs(dx) > 30 && Math.abs(dx) / Math.max(1, performance.now() - t0) > FLICK;
    const go = swiped && (far || (flick && e.type === "pointerup")), left = dx < 0;
    reset();
    if (swiped) swallow = performance.now();                         // the finger may lift on a star: that is not a rating
    if (e.type === "pointerup") edge = null; else if (edge && go) edge.done = true;
    if (go) left ? pass() : back("out-b");
  };
  box.addEventListener("pointerup", lift);
  box.addEventListener("pointercancel", lift);                      // the system took the touch: only a swipe already far enough counts
  box.addEventListener("click", (e) => {
    if (e.detail && performance.now() - swallow < 250) { e.preventDefault(); e.stopPropagation(); }
  }, true);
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

let opening = false;
export async function openDeck(from) {
  if (deckOpen() || opening) return;
  opening = true;
  try { await start(from); } finally { opening = false; }
}
async function start(from) {
  m ??= await meta();
  if (!box) build();
  track("quick rate opened");
  opener = from ?? document.activeElement;
  steps = [];
  busy = false;
  dealt = 0;
  curPulled = false;
  if (!ratings.size) order = undefined;  // nothing rated (first visit, or after Clear all): a fresh shuffle
  ensureModel();
  await show(pool()[0], "in");
  backdrop().forEach((el) => { el.inert = true; });
  document.documentElement.classList.add("deck-on");
  box.classList.add("open");
  box.focus({ preventScroll: true });
  document.addEventListener("keydown", onKey);
  history.pushState({ deck: 1 }, "");  // the phone's back button closes the deck instead of leaving the page
  addEventListener("popstate", onPop);
}

// The phone's back closes the deck. But many phones read a swipe from the very side of the screen as back: when the touch
// that did it began on the card's side of the screen, it was meant for the card.
function onPop() {
  const side = edge && performance.now() - edge.at < 1200 ? edge : null;
  edge = null;
  if (side && cur != null && (side.done || !side.left || steps.length)) {
    history.pushState({ deck: 1 }, "");
    if (!side.done) side.left ? back("out-b") : pass();
    return;
  }
  close(true);
}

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
