// For you: the ten picks, best first. The first list deals in one film at a time with its predicted rating counting
// up; after that, rating a pick (seen it) or skipping it re-ranks the list and the rows glide to their new places.
// "Why this?" opens the rated films whose profiles point the same way as the pick. The taste profile strip shows
// the 50 numbers the model placed you with.
import { $, MIN, calm, esc, keepShared, leaveShared, longest, meta, model, onChange, onRate, paintStars, posterHTML, ratings, reset, reveal, say, setRating, shareUrl, sharedView, skip, skipped, serial, starsHTML, toast, tween, unskip, track } from "./core.js";

const picks = $(".picks"), intro = $(".intro"), need = $(".need"), based = $(".based");
let m, rec, last = [], dealt = false;
const open = new Set();  // "Why this?" panels left open across re-ranks

function needMore() {
  const left = MIN - ratings.size;
  based.textContent = `${ratings.size} rated · at least ${MIN} needed`;
  intro.textContent = `Rate ${left === 1 ? "one more film" : `${left} more films`} to get recommendations. The model needs at least five to place your taste among its 81,612 users; more ratings give better picks.`;
  need.hidden = false;
  document.body.classList.remove("filling");
  picks.innerHTML = "";
  last = []; dealt = false;
}

const COUNT = ["", "", "other one", "other two", "other three", "other four", "other five", "other six", "other seven", "other eight", "other nine"];

// Someone else's list, opened from a link: shown, never saved over the visitor's own ratings
function banner() {
  const box = $(".sharedbar");
  box.hidden = !sharedView;
  if (sharedView) box.innerHTML = `<p>You are looking at a shared list. Your own ratings are unchanged.</p>
    <div><button class="btn solid cut" type="button" data-mine>Back to my list</button><button class="btn line" type="button" data-keep>Use these ratings</button></div>`;
}

const name = (id) => m.byId.get(id)?.[1] ?? String(id);

function why(r) {
  const rows = rec.explain(ratings, r.movieId, 3).map((x) => {
    const sim = Math.max(0, x.sim);
    return `<li><span class="w-tt">${esc(name(x.movieId))}</span><span class="mono">You rated ${x.rating.toFixed(1)}</span>
      <span class="w-bar" style="--w:${sim.toFixed(2)}"><i></i></span><span class="mono w-pct">Similarity ${sim.toFixed(2)}</span></li>`;
  }).join("");
  return `<div class="why${open.has(r.movieId) ? " open" : ""}" id="why-${r.movieId}"><div class="why-in">
    <p class="mono">Your ratings that point the same way · similarity 0–1</p><ol>${rows}</ol></div></div>`;
}
const whyBtn = (id) => `<button class="whyb mono" type="button" data-why="${id}" aria-expanded="${open.has(id)}" aria-controls="why-${id}">Why this? <i>+</i></button>`;

async function feature(r) {
  const f = m.byId.get(r.movieId);
  return `<article class="feature cut" data-id="${r.movieId}">
    ${await posterHTML(r.movieId)}
    <div class="body">
      <span class="num" aria-hidden="true">01</span>
      <div class="ttl"><p class="mono">Top pick · ${f[2]}</p><h2 class="tt" style="--w:${longest(f[1])}">${esc(f[1])}</h2></div>
      <div class="facts">
        <div><b data-to="${r.predicted}">${r.predicted.toFixed(2)}</b><p class="mono">Predicted rating</p></div>
        <div><p class="mono">Closest to</p><p class="mono" style="font-weight:600">${esc(name(r.because))}</p></div>
      </div>
      <div class="act"><span class="mono">Seen it?</span>${starsHTML(r.movieId, f[1])}<button class="skip" type="button" data-skip="${r.movieId}">Not for me ×</button>${whyBtn(r.movieId)}</div>
      ${why(r)}
    </div>
  </article>`;
}

async function line(r, n) {
  const f = m.byId.get(r.movieId);
  return `<article class="rec" data-id="${r.movieId}" style="--d:${n - 2}">
    ${await posterHTML(r.movieId, "pv")}
    <span class="no">${String(n).padStart(2, "0")}</span>${await posterHTML(r.movieId, "thumb")}
    <div class="body"><h3 class="tt" style="--w:${longest(f[1])}">${esc(f[1])}</h3><p class="mono meta">${f[2]} · <span>closest to ${esc(name(r.because))}</span></p></div>
    <div class="score"><b data-to="${r.predicted}">${r.predicted.toFixed(2)}</b><p class="mono">Predicted</p></div>
    <div class="side">${starsHTML(r.movieId, f[1])}<div class="sbtn">${whyBtn(r.movieId)}<button class="skip" type="button" data-skip="${r.movieId}">Not for me ×</button></div></div>
    ${why(r)}
  </article>`;
}

function profile(still) {
  const p = rec.profile(ratings), max = Math.max(...p.map(Math.abs)) || 1;
  const order = [...p.keys()].sort((a, c) => Math.abs(p[c]) - Math.abs(p[a])).slice(0, 5);
  return `<section class="profile${still ? "" : " rv"}"><div class="sect" style="padding-top:0;border:0">
      <h2>// Your taste profile</h2><p class="mono">50 numbers · brightest = strongest</p></div>
    <div class="bars${still ? " still" : ""}" role="img" aria-label="Your 50-number taste profile">${[...p].map((v, i) =>
      `<i class="${v < 0 ? "neg" : ""}${order.includes(i) ? " top" : ""}" style="--v:${(Math.abs(v) / max).toFixed(3)};--i:${i}"></i>`).join("")}</div>
    <div class="axis"><span class="mono">Factor 01</span><span class="mono">Your ratings, solved against every film's profile</span><span class="mono">Factor 50</span></div>
  </section>`;
}

async function draw() {
  banner();
  if (ratings.size < MIN) return needMore();
  m = await meta();
  if (ratings.size < MIN) return needMore();   // the list held films the app does not have
  need.hidden = true;
  based.textContent = `Based on ${ratings.size} ratings`;
  intro.textContent = "Best match first. The number is the rating you are predicted to give. Rate a pick you have seen, or skip it, and the list updates. The more you rate, the sharper it gets.";
  if (!rec) picks.innerHTML = `<p class="empty">Loading the model… <span data-load></span></p>`;
  rec = await model();
  const t0 = performance.now(), list = rec.recommend(ratings, 10, skipped), ms = performance.now() - t0;
  const same = list.length === last.length && list.every((r, i) => r.movieId === last[i]?.movieId && r.predicted === last[i].predicted);
  if (same && list.length && !$("[data-again]", picks)) return paintStars(picks);

  // remember where every pick sits and what it scored, to glide from there after the re-rank
  const before = new Map([...picks.querySelectorAll("article[data-id]")].map((a) =>
    [+a.dataset.id, { top: a.getBoundingClientRect().top, score: +($("b[data-to]", a)?.dataset.to ?? 0), kind: a.className.split(" ")[0] }]));
  const first = !dealt;
  // where the keyboard is, to put it back on the same control of the pick that takes that place
  const on = picks.contains(document.activeElement) ? document.activeElement : null, art = on?.closest("article");
  const spot = art && [[...picks.querySelectorAll("article")].indexOf(art), on.dataset.star ? `[data-star="${on.dataset.star}"]` : on.dataset.why ? "[data-why]" : "[data-skip]"];
  last = list;
  track("recommendations made", ms);
  const rest = await Promise.all(list.slice(1).map((r, i) => line(r, i + 2)));
  picks.innerHTML = (list.length ? await feature(list[0]) : `<div class="none"><p class="empty">No picks left</p><p>Rate more films, or bring back the ones you hid.</p></div>`) +
    (rest.length ? `<div class="sect"><h2>// The ${COUNT[list.length]}</h2><p class="mono">Ranked in ${ms < 1 ? "under 1" : ms.toFixed(0)} ms on this device</p></div>` : "") +
    rest.join("") + profile(!first) +
    `<div class="actions">${sharedView ? "" : `<a class="btn solid cut" href="/">Rate more</a>`}<button class="btn line" type="button" data-share>Copy link to this list</button>
     ${skipped.size ? `<button class="skip" type="button" data-unhide>Bring back ${skipped.size} hidden</button>` : ""}
     ${sharedView ? "" : `<button class="skip" type="button" data-reset>Start over</button>`}</div>`;
  dealt = true;
  document.body.classList.remove("filling");
  if (spot) (picks.querySelectorAll("article")[Math.min(spot[0], list.length - 1)]?.querySelector(spot[1]) ?? $("[data-share]", picks)).focus({ preventScroll: true });
  if (list.length) say(`${first ? "Your list is ready" : "List updated"}. Top pick: ${name(list[0].movieId)}`);

  if (first) deal(); else glide(before);
  reveal(picks);
}

// First list: the top pick wipes in, then the other nine deal in one by one; every predicted rating counts up
function deal() {
  if (calm()) return;
  picks.classList.add("dealing");
  picks.querySelectorAll("b[data-to]").forEach((b, k) => {
    b.textContent = "0.00";
    setTimeout(() => tween(b, 0, +b.dataset.to, 2, 900), 250 + k * 80);
  });
  setTimeout(() => picks.classList.remove("dealing"), 2000);
}

// Re-rank: each pick glides from its old place to its new one, scores tween, newcomers slide in
function glide(before) {
  if (calm()) return;
  picks.querySelectorAll("article[data-id]").forEach((a) => {
    const id = +a.dataset.id, was = before.get(id), b = $("b[data-to]", a);
    if (!was || was.kind !== a.className.split(" ")[0]) {
      a.animate([{ opacity: 0, transform: "translateX(-28px)" }, { opacity: 1, transform: "none" }],
        { duration: 520, delay: 120, easing: "cubic-bezier(.2,.8,.2,1)", fill: "backwards" });
      return;
    }
    const dy = was.top - a.getBoundingClientRect().top;
    if (Math.abs(dy) > 1) a.animate([{ transform: `translateY(${dy}px)` }, { transform: "none" }], { duration: 620, easing: "cubic-bezier(.2,.8,.2,1)" });
    if (b && was.score !== +b.dataset.to) tween(b, was.score, +b.dataset.to);
  });
}

picks.addEventListener("click", async (e) => {
  const w = e.target.closest("[data-why]");
  if (w) {
    const id = +w.dataset.why, panel = document.getElementById(`why-${id}`), on = !open.has(id);
    on ? open.add(id) : open.delete(id);
    if (on) track("asked why a film was picked");
    panel?.classList.toggle("open", on);
    w.setAttribute("aria-expanded", String(on));
    return;
  }
  const s = e.target.closest("[data-skip]");
  if (s) { s.closest("article")?.classList.add("leave"); const id = +s.dataset.skip; track("pick hidden");
    setTimeout(() => { skip(id); toast(`${name(id)} hidden`, { label: "Undo", run: () => unskip([id]) }); }, 300); }
  if (e.target.closest("[data-share]")) {
    try { await navigator.clipboard.writeText(shareUrl()); toast("Link copied"); track("list link copied"); } catch {
      // the browser refuses to copy: show the link, already selected
      let box = $(".linkbox", picks);
      if (!box) {
        $(".actions", picks).insertAdjacentHTML("beforeend", `<label class="linkbox mono">Copy this link <input type="text" readonly></label>`);
        box = $(".linkbox", picks);
      }
      const field = $("input", box);
      field.value = shareUrl(); field.focus(); field.select();
    }
  }
  if (e.target.closest("[data-unhide]")) unskip([...skipped]);
  if (e.target.closest("[data-again]")) { picks.innerHTML = ""; redraw(); }
  if (e.target.closest("[data-reset]") && confirm("Clear all your ratings?")) { reset(); location.href = "/"; }
});
$(".sharedbar").addEventListener("click", (e) => {
  const fresh = () => { last = []; dealt = false; open.clear(); };
  if (e.target.closest("[data-mine]")) { fresh(); leaveShared(); scrollTo({ top: 0 }); }
  if (e.target.closest("[data-keep]")) { const undo = keepShared(); toast("These ratings are now yours", { label: "Undo", run: () => { fresh(); undo(); } }); }
});
// a rated pick leaves the list at once, so the half star and the way back are offered here
onRate((id, r) => {
  if (!r) return;
  const undo = { label: "Undo", run: () => setRating(id, 0) };
  const half = { label: `Make it ${(r - 0.5).toFixed(1)}`, run: () => { setRating(id, r - 0.5); toast(`${name(id)} rated ${(r - 0.5).toFixed(1)}`, undo); } };
  toast(`${name(id)} rated ${r.toFixed(1)}`, half, undo);
});
const redraw = serial(() => draw().catch((e) => {
  console.warn(e);
  last = []; dealt = false;
  document.body.classList.remove("filling");
  picks.innerHTML = `<div class="none"><p class="empty">The model did not load</p><p>Check the connection, then try again. Your ratings are safe.</p><button class="btn line" type="button" data-again>Try again</button></div>`;
  say("The model did not load");
}));
onChange(redraw);
redraw();
