// Shared by every page: theme, the ratings (kept in this browser only), the film list, the model download with its
// status in the top bar, posters, the star control, the fact ticker, the phone dock and small effects.
import { loadRecommender } from "./engine.js";

export const MIN = 5;
const KEY = "rec.ratings", SKIP = "rec.skip", UNSEEN = "rec.unseen";
export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
export const $ = (s, el = document) => el.querySelector(s);
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

/* ---------- theme: system, then dark, then light ---------- */
const themeBtn = $(".theme");
function setTheme(t) {
  if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
  try { t ? localStorage.setItem("theme", t) : localStorage.removeItem("theme"); } catch {}
  themeBtn?.setAttribute("aria-label", `Theme: ${t || "system"}`);
}
themeBtn?.addEventListener("click", () => {
  const order = [undefined, "dark", "light"], now = document.documentElement.dataset.theme;
  setTheme(order[(order.indexOf(now) + 1) % 3]);
});
setTheme(document.documentElement.dataset.theme);

/* ---------- ratings ---------- */
const read = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
export const ratings = new Map(read(KEY, []));
export const skipped = new Set(read(SKIP, []));
export const unseen = new Set(read(UNSEEN, []));  // "Haven't seen" in Quick rate: not shown there again
const listeners = new Set();
export const onChange = (fn) => listeners.add(fn);
function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify([...ratings])); localStorage.setItem(SKIP, JSON.stringify([...skipped]));
    localStorage.setItem(UNSEEN, JSON.stringify([...unseen]));
  } catch {}
  listeners.forEach((fn) => fn());
  updateCount();
}
// Another tab changed the ratings: take its copy, so this tab never writes back an older one
addEventListener("storage", (e) => {
  if (![KEY, SKIP, UNSEEN].includes(e.key)) return;
  const fill = (target, k, d) => { target.clear(); for (const v of read(k, d)) Array.isArray(v) ? target.set(v[0], v[1]) : target.add(v); };
  fill(ratings, KEY, []); fill(skipped, SKIP, []); fill(unseen, UNSEEN, []);
  listeners.forEach((fn) => fn());
  updateCount();
});
// next_rating: tapping a star gives that many; again takes off half; a third tap clears
export function rate(id, star) {
  const now = ratings.get(id);
  if (now === star) ratings.set(id, star - 0.5);
  else if (now === star - 0.5) ratings.delete(id);
  else ratings.set(id, star);
  skipped.delete(id);
  save();
}
export function setRating(id, v) { if (v) ratings.set(id, v); else ratings.delete(id); skipped.delete(id); unseen.delete(id); save(); }
export function unrate(id) { ratings.delete(id); save(); }
// Clear every rating at once; returns them so an Undo can put them back in the same order
export function clearRatings() { const was = [...ratings]; ratings.clear(); save(); return was; }
export function restoreRatings(was) { for (const [id, r] of was) if (!ratings.has(id)) ratings.set(id, r); save(); }
export function skip(id) { skipped.add(id); save(); }
export function markUnseen(id, on = true) { on ? unseen.add(id) : unseen.delete(id); save(); }
export function reset() { ratings.clear(); skipped.clear(); unseen.clear(); save(); }

// A shared list arrives as #r=movieId-rating,... : load it, then tidy the address
const shared = location.hash.match(/^#r=([\d.,-]+)$/);
if (shared) {
  const got = shared[1].split(",").map((p) => p.split("-").map(Number)).filter(([id, r]) => id > 0 && r >= 0.5 && r <= 5 && r * 2 === Math.round(r * 2));
  if (got.length) { ratings.clear(); got.forEach(([id, r]) => ratings.set(id, r)); save(); queueMicrotask(() => toast(`${got.length} ratings loaded from the link`)); }
  history.replaceState(null, "", location.pathname);
}
export const shareUrl = () => `${location.origin}/for-you/#r=${[...ratings].map(([id, r]) => `${id}-${r}`).join(",")}`;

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
let metaP;
export const meta = () => (metaP ??= fetch("/model/meta.json").then((r) => r.json()).then((m) => {
  m.byId = new Map(m.films.map((f) => [f[0], f]));
  m.popular = m.candidates.map((i) => m.films[i][0]);
  m.rank = new Map(m.popular.map((id, n) => [id, n]));
  return m;
}));
let postersP;
const posters = () => (postersP ??= fetch("/data/posters.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({})));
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
    setStatus("loading", 0);
    recP = meta().then((m) => loadRecommender(m, (got, total) => setStatus("loading", got / total)))
      .then((rec) => { setStatus("ready"); return rec; })
      .catch((e) => { setStatus("error"); recP = null; throw e; });
  }
  return recP;
}
function setStatus(state, p = 0) {
  if (!status) return;
  status.dataset.state = state;
  status.style.setProperty("--p", p);
  $(".txt", status).textContent = { idle: "Model", loading: `Loading ${Math.round(p * 100)}%`, ready: "Model ready", error: "Model failed" }[state];
}
setStatus("idle");

/* ---------- posters ---------- */
const hue = (id) => (id * 47) % 360;
export async function posterHTML(id, extra = "") {
  const [m, p] = await Promise.all([meta(), posters()]);
  const f = m.byId.get(id) ?? [id, "", "", 0];
  const inner = p[id] ? `<img src="https://image.tmdb.org/t/p/w342${esc(p[id])}" alt="" loading="lazy" decoding="async">`
    : `<div class="ph" style="--h:${hue(id)}"><b>${esc(f[1])}</b><i>${f[2]}</i></div>`;
  return `<div class="poster ${extra}">${inner}</div>`;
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
  const n = ratings.size;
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

let toastT;
// A short message at the bottom; with an action (e.g. Undo) it gets a button and stays longer
export function toast(msg, action) {
  let t = $(".toast");
  if (!t) { t = document.createElement("div"); t.className = "toast cut"; t.setAttribute("role", "status"); document.body.append(t); }
  t.textContent = msg;
  if (action) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = action.label;
    b.addEventListener("click", () => { clearTimeout(toastT); t.classList.remove("show"); action.run(); }, { once: true });
    t.append(b);
  }
  requestAnimationFrame(() => t.classList.add("show"));
  clearTimeout(toastT);
  toastT = setTimeout(() => t.classList.remove("show"), action ? 6000 : 2600);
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
