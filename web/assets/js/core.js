// Shared by every page: theme, the ratings (kept in this browser only), the film list, the model download with its
// status in the top bar, posters, the star control, the fact ticker, the phone dock and small effects.
import { download, loadRecommender } from "./engine.js";

export const MIN = 5;
const KEY = "rec.ratings", SKIP = "rec.skip", UNSEEN = "rec.unseen";
export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
export const $ = (s, el = document) => el.querySelector(s);
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

/* ---------- theme: system, then dark, then light ---------- */
const themeBtn = $(".theme");
// the phone's browser bar follows the theme chosen here, not only the device's
const bars = [...document.querySelectorAll('meta[name="theme-color"]')].map((el) => [el, el.content]);
function setTheme(t) {
  bars.forEach(([el, own]) => { el.content = t === "dark" ? "#080808" : t === "light" ? "#f3f2ee" : own; });
  if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
  try { t ? localStorage.setItem("theme", t) : localStorage.removeItem("theme"); } catch {}
  themeBtn?.setAttribute("aria-label", `Theme: ${t || "system"}`);
}
themeBtn?.addEventListener("click", () => {
  const order = [undefined, "dark", "light"], now = document.documentElement.dataset.theme;
  setTheme(order[(order.indexOf(now) + 1) % 3]);
});
const kept = document.documentElement.dataset.theme;
setTheme(["dark", "light"].includes(kept) ? kept : undefined);   // a damaged saved value: the device's theme

/* ---------- ratings ---------- */
// Can this browser keep anything? (Some block storage: then the ratings travel between the pages in the link.)
export const canSave = (() => { try { localStorage.setItem("rec.test", "1"); localStorage.removeItem("rec.test"); return true; } catch { return false; } })();
// Saved values are checked on the way in, so a damaged entry is dropped instead of breaking the page
const isId = (v) => Number.isInteger(v) && v > 0;
const isRating = (v) => typeof v === "number" && v >= 0.5 && v <= 5 && Number.isInteger(v * 2);
const list = (k) => { try { const v = JSON.parse(localStorage.getItem(k)); return Array.isArray(v) ? v : []; } catch { return []; } };
const savedRatings = () => new Map(list(KEY).filter((p) => Array.isArray(p) && isId(p[0]) && isRating(p[1])).map(([id, r]) => [id, r]));
const savedIds = (k) => list(k).filter(isId);
export const ratings = savedRatings();
export const skipped = new Set(savedIds(SKIP));
export const unseen = new Set(savedIds(UNSEEN));  // "Haven't seen" in Quick rate: not shown there again
function load() {
  ratings.clear(); skipped.clear(); unseen.clear();
  savedRatings().forEach((r, id) => ratings.set(id, r));
  savedIds(SKIP).forEach((id) => skipped.add(id)); savedIds(UNSEEN).forEach((id) => unseen.add(id));
}
const listeners = new Set();
export const onChange = (fn) => listeners.add(fn);
const changed = () => { listeners.forEach((fn) => fn()); updateCount(); };
function save() {
  // a shared list is only being looked at: nothing is written over the visitor's own ratings
  if (!sharedView) try {
    localStorage.setItem(KEY, JSON.stringify([...ratings])); localStorage.setItem(SKIP, JSON.stringify([...skipped]));
    localStorage.setItem(UNSEEN, JSON.stringify([...unseen]));
  } catch {}
  changed();
}
// Another tab changed the ratings: take its copy, so this tab never writes back an older one
addEventListener("storage", (e) => {
  if (e.key !== null && ![KEY, SKIP, UNSEEN].includes(e.key)) return;
  if (sharedView) return updateCount();
  load();
  changed();
});
// counts an action that matters (never which film): nothing happens when counting is off
export const track = (name, ms) => window.track?.(name, ms);
// next_rating: tapping a star gives that many; again takes off half; a third tap clears
const rateListeners = new Set();
export const onRate = (fn) => rateListeners.add(fn);  // fn(id, the new rating or 0), after a tap on the stars
export function rate(id, star) {
  const now = ratings.get(id);
  if (now === undefined) track("film rated");
  if (now === star) ratings.set(id, star - 0.5);
  else if (now === star - 0.5) ratings.delete(id);
  else ratings.set(id, star);
  skipped.delete(id);
  save();
  rateListeners.forEach((fn) => fn(id, ratings.get(id) ?? 0));
}
export function setRating(id, v) { if (v) ratings.set(id, v); else ratings.delete(id); skipped.delete(id); unseen.delete(id); save(); }
export function unrate(id) { ratings.delete(id); save(); }
// Clear every rating and every "Not for me" at once; returns them so an Undo can put them back in the same order
export function clearRatings() {
  const was = { ratings: [...ratings], skipped: [...skipped] };
  ratings.clear(); skipped.clear(); save();
  return was;
}
export function restoreRatings(was) {
  for (const [id, r] of was.ratings) if (!ratings.has(id)) ratings.set(id, r);
  for (const id of was.skipped) if (!ratings.has(id)) skipped.add(id);
  save();
}
export function skip(id) { skipped.add(id); save(); }
export function unskip(ids) { ids.forEach((id) => skipped.delete(id)); save(); }
export function markUnseen(id, on = true) { on ? unseen.add(id) : unseen.delete(id); save(); }
export function reset() { ratings.clear(); skipped.clear(); unseen.clear(); save(); }

// A shared list arrives as #r=movieId-rating,...&x=skipped,... . A visitor with no ratings of their own starts from it.
// Anyone else only looks at it: their own ratings stay as they are unless they choose "Use these ratings".
// "&own" marks the visitor's own ratings, carried between the pages when the browser blocks storage.
export let sharedView = false;
const LINK = /^#r=([\d.,-]+)(?:&x=([\d,]+))?(&own)?$/;
const ownCount = () => (sharedView ? savedRatings().size : ratings.size);
const tidy = () => history.replaceState(null, "", location.pathname);
const shared = location.hash.match(LINK);
if (shared) {
  const got = new Map(shared[1].split(",").map((p) => p.split("-").map(Number)).filter(([id, r]) => isId(id) && isRating(r)));
  const hide = (shared[2] ?? "").split(",").map(Number).filter((id) => isId(id) && !got.has(id));
  const same = got.size === ratings.size && [...got].every(([id, r]) => ratings.get(id) === r);
  if (!got.size || same) tidy();
  else {
    if (!shared[3]) track("shared list opened");
    sharedView = ratings.size > 0 && !shared[3];
    ratings.clear(); skipped.clear();
    got.forEach((r, id) => ratings.set(id, r)); hide.forEach((id) => skipped.add(id));
    if (!sharedView) { save(); tidy(); if (!shared[3]) queueMicrotask(() => toast(`${got.size} rating${got.size === 1 ? "" : "s"} loaded from the link`)); }
  }
}
// a shared link opened while the page is already open changes only the part after #
addEventListener("hashchange", () => { if (LINK.test(location.hash)) location.reload(); });
export function leaveShared() { sharedView = false; load(); tidy(); changed(); }
export function keepShared() {
  const own = [KEY, SKIP].map((k) => localStorage.getItem(k));
  sharedView = false; tidy(); save();
  return () => { [KEY, SKIP].forEach((k, i) => (own[i] === null ? localStorage.removeItem(k) : localStorage.setItem(k, own[i]))); load(); changed(); };
}
const linkPart = () => `#r=${[...ratings].map(([id, r]) => `${id}-${r}`).join(",")}${skipped.size ? `&x=${[...skipped].join(",")}` : ""}`;
export const shareUrl = () => `${location.origin}/for-you/${linkPart()}`;
if (!canSave) {
  document.addEventListener("click", (e) => {
    const a = e.target.closest?.('a[href^="/"]');
    if (a && ratings.size) a.href = a.pathname + linkPart() + "&own";
  }, true);
  const p = document.createElement("p");
  p.className = "mono notice";
  p.textContent = "This browser blocks saved data. Your ratings last until you close or reload the page.";
  $(".hero")?.append(p);
}

// Run an async redraw one at a time: calls that arrive while one is running fold into a single follow-up run,
// so a slow earlier redraw can never land on top of a newer one.
export function serial(fn) {
  let running = null, again = false;
  return function run() {
    if (running) { again = true; return running; }
    running = (async () => { do { again = false; try { await fn(); } catch (e) { console.error(e); } } while (again); })()
      .finally(() => { running = null; });
    return running;
  };
}

/* ---------- the film list ---------- */
let metaP, films;
export const meta = () => (metaP ??= download("/model/meta.json").then((b) => JSON.parse(new TextDecoder().decode(b))).then((m) => {
  m.byId = new Map(m.films.map((f) => [f[0], f]));
  m.popular = m.candidates.map((i) => m.films[i][0]);
  m.rank = new Map(m.popular.map((id, n) => [id, n]));
  films = m.byId;
  // a rating for a film the app does not have (an old or altered link) cannot count
  const before = ratings.size;
  for (const id of [...ratings.keys()]) if (!films.has(id)) ratings.delete(id);
  if (ratings.size !== before) updateCount();
  return m;
}).catch((e) => { metaP = null; throw e; }));  // so "Try again" really tries again
let postersP;
const posters = () => (postersP ??= download("/data/posters.json", { stall: 8000 }).then((b) => JSON.parse(new TextDecoder().decode(b)) ?? {}).catch(() => ({})));
// Warm the browser cache for a poster that is about to be shown (the next Quick rate card)
export async function preloadPoster(id) {
  const p = await posters();
  if (p[id]) { const img = new Image(); img.decoding = "async"; img.src = `https://image.tmdb.org/t/p/w342${p[id]}`; }
}

/* ---------- the model, downloaded once per visit, status in the top bar ---------- */
const status = $(".status");
let recP;
export function model() {
  if (!recP) {
    const t0 = performance.now();
    let failed = false;  // the other files may still be arriving after one has failed
    setStatus("loading", 0);
    recP = meta().then((m) => loadRecommender(m, (got, total) => { if (!failed) setStatus("loading", got / total); }))
      .then((rec) => { setStatus("ready"); track("model loaded", performance.now() - t0); return rec; })
      .catch((e) => { failed = true; track("model did not load"); setStatus("error"); recP = null; throw e; });
  }
  return recP;
}
function setStatus(state, p = 0) {
  if (!status) return;
  status.dataset.state = state;
  status.style.setProperty("--p", p);
  document.querySelectorAll("[data-load]").forEach((el) => { el.textContent = state === "loading" ? `${Math.round(p * 100)}%` : ""; });
  $(".txt", status).textContent = { idle: "Model", loading: `Loading ${Math.round(p * 100)}%`, ready: "Model ready", error: "Model failed" }[state];
}
setStatus("idle");

/* ---------- posters ---------- */
const hue = (id) => (id * 47) % 360;
const standIn = (id, f) => `<div class="ph" style="--h:${hue(id)}"><b>${esc(f[1])}</b><i>${f[2]}</i></div>`;
// an image that fails to load gives way to the title card (images do not bubble errors, so listen on the way down)
document.addEventListener("error", (e) => {
  const box = e.target.tagName === "IMG" && e.target.closest(".poster[data-film]"), f = box && films?.get(+box.dataset.film);
  if (f) box.innerHTML = standIn(f[0], f);
}, true);
export async function posterHTML(id, extra = "") {
  const [m, p] = await Promise.all([meta(), posters()]);
  const f = m.byId.get(id) ?? [id, "", "", 0];
  const inner = p[id] ? `<img src="https://image.tmdb.org/t/p/w342${esc(p[id])}" alt="" loading="lazy" decoding="async">`
    : standIn(id, f);
  return `<div class="poster ${extra}" data-film="${id}">${inner}</div>`;
}

/* ---------- stars ---------- */
export function starsHTML(id, label) {
  const v = ratings.get(id) ?? 0;
  let h = `<div class="stars" role="group" aria-label="Rate ${esc(label)}">`;
  for (let s = 1; s <= 5; s++) {
    const c = v >= s ? "on" : v >= s - 0.5 ? "half" : "";
    h += `<button type="button" class="${c}" data-id="${id}" data-star="${s}" aria-label="${s} star${s > 1 ? "s" : ""}" aria-pressed="${v >= s - 0.5}">★</button>`;
  }
  return h + "</div>";
}
export function paintStars(root = document) {
  root.querySelectorAll(".stars").forEach((g) => {
    const id = +g.querySelector("button").dataset.id, v = ratings.get(id) ?? 0;
    g.querySelectorAll("button").forEach((b) => {
      const s = +b.dataset.star;
      b.className = v >= s ? "on" : v >= s - 0.5 ? "half" : "";
      b.setAttribute("aria-pressed", String(v >= s - 0.5));
    });
  });
}
document.addEventListener("click", (e) => {
  const b = e.target.closest(".stars button");
  if (!b) return;
  rate(+b.dataset.id, +b.dataset.star);
  const g = b.parentElement;
  g.classList.remove("bump"); void g.offsetWidth; g.classList.add("bump");
});

/* ---------- counts: the nav badge and the phone dock ---------- */
function updateCount() {
  const n = ownCount();
  document.querySelectorAll("[data-count]").forEach((el) => { el.textContent = n ? String(n).padStart(2, "0") : ""; });
  const dock = $(".dock");
  if (dock) {
    dock.classList.toggle("show", n > 0);
    dock.querySelectorAll(".segs i").forEach((i, k) => i.classList.toggle("on", k < Math.min(n, MIN)));
    $(".mono", dock).textContent = n >= MIN ? `${n} rated · add more` : `${n} rated · ${MIN - n} to go`;
    const a = $("a", dock);
    a.setAttribute("aria-disabled", String(n < MIN));
    document.body.classList.add("has-dock");
  }
}
updateCount();

/* ---------- ticker ---------- */
const tick = $(".ticker .run");
if (tick) {
  const facts = ["25.9M ratings", "81,612 users", "11,943 films", "Runs in your browser", "No account", "Ratings stay on this device",
    "Predicted rating with every pick", "Rate at least five films", "The more you rate, the better"];
  tick.innerHTML = [...facts, ...facts].map((f) => `<span>${f}</span>`).join("");
}

/* ---------- small effects ---------- */
const io = "IntersectionObserver" in window ? new IntersectionObserver((es) => es.forEach((e) => {
  if (e.isIntersecting) { e.target.classList.add("seen"); io.unobserve(e.target); }
}), { rootMargin: "0px 0px -8% 0px" }) : null;
export const reveal = (root = document) => root.querySelectorAll(".rv:not(.seen)").forEach((el) => (io ? io.observe(el) : el.classList.add("seen")));
reveal();

export function countUp(el, to, digits = 0, suffix = "") {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { el.textContent = to.toFixed(digits) + suffix; return; }
  const t0 = performance.now(), d = 1100;
  const step = (t) => {
    const k = Math.min(1, (t - t0) / d), e = 1 - (1 - k) ** 3;
    el.textContent = (to * e).toLocaleString("en-GB", { minimumFractionDigits: digits, maximumFractionDigits: digits }) + suffix;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// The longest word sets the size of a film's title, so no word is ever split across two lines
export const longest = (t) => Math.max(...t.split(/[\s-]+/).map((w) => w.length));

// For screen readers: one short sentence about what changed, instead of a whole list read out again
let live;
export function say(text) {
  if (!live) { live = document.createElement("div"); live.className = "sr"; live.setAttribute("role", "status"); document.body.append(live); }
  setTimeout(() => { live.textContent = text; }, 60);
}

let toastT;
// A short message at the bottom; with actions (e.g. Undo) it gets buttons and stays longer
export function toast(msg, ...actions) {
  let t = $(".toast");
  if (!t) { t = document.createElement("div"); t.className = "toast cut"; t.setAttribute("role", "status"); document.body.append(t); }
  const text = document.createElement("span");
  text.textContent = msg;
  t.replaceChildren(text, ...actions.map((action) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = action.label;
    b.addEventListener("click", () => { clearTimeout(toastT); t.classList.remove("show"); action.run(); }, { once: true });
    return b;
  }));
  requestAnimationFrame(() => t.classList.add("show"));
  clearTimeout(toastT);
  const hide = () => { toastT = setTimeout(() => (t.matches(":hover, :focus-within") ? hide() : t.classList.remove("show")), actions.length ? 7000 : 2600); };
  hide();
}

// Tween a number from one value to another (re-ranked scores glide instead of jumping)
export function tween(el, from, to, digits = 2, d = 700) {
  if (calm() || from === to) { el.textContent = to.toFixed(digits); return; }
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / d), e = 1 - (1 - k) ** 3;
    el.textContent = (from + (to - from) * e).toFixed(digits);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// Fly a copy of one element onto another along a short arc (a rated poster dropping into the tray)
export function fly(from, to, { spin = 8, ms = 720 } = {}) {
  if (calm() || !from || !to || !from.animate) return Promise.resolve();
  const a = from.getBoundingClientRect(), b = to.getBoundingClientRect();
  if (!a.width || !b.width) return Promise.resolve();
  const ghost = from.cloneNode(true);
  ghost.classList.add("ghost");
  Object.assign(ghost.style, { position: "fixed", left: `${a.left}px`, top: `${a.top}px`, width: `${a.width}px`, height: `${a.height}px`,
    margin: 0, zIndex: 90, pointerEvents: "none", transformOrigin: "0 0" });
  document.body.append(ghost);
  const dx = b.left - a.left, dy = b.top - a.top, sx = b.width / a.width, sy = b.height / a.height;
  const lift = Math.min(160, Math.abs(dx) * 0.25 + 40);
  const anim = ghost.animate([
    { transform: "translate(0,0) scale(1) rotate(0)", opacity: 1 },
    { transform: `translate(${dx * 0.5}px, ${Math.min(dy, 0) * 0.5 - lift}px) scale(${(1 + sx) / 1.6}) rotate(${-spin}deg)`, opacity: 1, offset: 0.45 },
    { transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy}) rotate(0)`, opacity: 0.9 },
  ], { duration: ms, easing: "cubic-bezier(.45,.05,.25,1)" });
  return anim.finished.catch(() => {}).then(() => ghost.remove());
}
