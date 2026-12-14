"""The app's look: big type on near-black (or near-white), with the films as the only colour. Posters stay grey and
titles stay outlined until a film is rated. One accent, signal orange, for ratings and the active page. Archivo
(wide and heavy for headings) with JetBrains Mono for small labels; hairlines instead of boxes."""
import streamlit as st

PALETTE = {
    "light": {"bg": "#F5F5F4", "surface": "#FFFFFF", "line": "#E0E0DE", "ink": "#0A0A0A", "ink2": "#3C3C3A",
              "muted": "#666664", "dim": "#C8C8C6", "ghost": "#8E8E8C", "acc": "#D23A1A", "shadow": "rgba(0, 0, 0, .18)"},
    "dark": {"bg": "#080808", "surface": "#121212", "line": "#1F1F1F", "ink": "#F2F2F0", "ink2": "#A6A6A3",
             "muted": "#8A8A87", "dim": "#3A3A3A", "ghost": "#6E6E6B", "acc": "#FF5533", "shadow": "rgba(0, 0, 0, .55)"},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,100..900&family=JetBrains+Mono:wght@400;500&display=swap');
:root { --bg: {bg}; --surface: {surface}; --line: {line}; --ink: {ink}; --ink2: {ink2}; --muted: {muted}; --dim: {dim};
  --ghost: {ghost}; --acc: {acc}; --shadow: {shadow};
  --head: 'Archivo', system-ui, sans-serif; --mono: 'JetBrains Mono', ui-monospace, monospace; }
.stApp { background: var(--bg); color: var(--ink); }
.stApp, .stApp p, .stApp li, .stApp input, .stApp button p, .stApp label p, .stApp [data-testid="stMarkdownContainer"] { font-family: var(--head); }
.block-container { max-width: 1280px; padding: 0 40px 0; }
/* Streamlit's header is invisible but lies over the page: let clicks through, except on its own menu */
header[data-testid="stHeader"] { background: transparent; pointer-events: none; height: 0; }
header[data-testid="stHeader"] * { pointer-events: none; }
header[data-testid="stHeader"] button, header[data-testid="stHeader"] a { pointer-events: auto; }
[data-testid="stToolbarActions"], [data-testid="stToolbar"] div:has(> [data-testid="stMainMenu"]) > :not([data-testid="stMainMenu"]) { display: none !important; }
.stApp h1 a, .stApp h2 a, [data-testid="stHeaderActionElements"] { display: none !important; }
/* Streamlit pulls each markdown block 1rem into the next one; this app spaces its blocks itself */
.stApp [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.mono, .stApp p.mono { font-family: var(--mono) !important; font-size: 12px; letter-spacing: .02em; text-transform: uppercase; color: var(--muted); margin: 0; }
.acc { color: var(--acc) !important; }

/* top bar, pinned */
[data-testid="stLayoutWrapper"]:has(> .st-key-topbar) { position: sticky; top: 0; z-index: 1000; background: var(--bg);
  box-shadow: 0 0 0 100vmax var(--bg); clip-path: inset(0 -100vmax); }
[data-testid="stLayoutWrapper"]:has(> .st-key-topbar)::after { content: ""; position: absolute; left: -100vmax; right: -100vmax; bottom: 0;
  height: 1px; background: var(--line); }
/* that hairline reaches 100vmax past each side, so every page could scroll sideways (2026-12-15): the main area
   scrolls only up and down (tables keep their own sideways scroll) */
[data-testid="stMain"] { overflow-x: hidden; }
.st-key-topbar { padding: 0; min-height: 64px; justify-content: center; }
.st-key-topbar [data-testid="stHorizontalBlock"] { align-items: center; }
.brand { font-family: var(--head); font-weight: 800; font-stretch: 125%; font-size: 14px; letter-spacing: -.01em; color: var(--ink); white-space: nowrap; }
.st-key-nav { gap: 28px !important; justify-content: center; }
.st-key-nav [data-testid="stPageLink"] a { padding: 6px 0; border-radius: 0; background: none !important; }
.st-key-nav [data-testid="stPageLink"] a p, .st-key-nav [data-testid="stPageLink"] a span { font-family: var(--mono) !important;
  font-size: 12px; text-transform: uppercase; color: var(--muted); }
.st-key-nav [class*="st-key-nav-on"] a p::before { content: "// "; color: var(--acc); }
.st-key-nav [class*="st-key-nav-on"] a p { color: var(--ink); }
.st-key-nav [data-testid="stPageLink"] a:hover p { color: var(--ink); }
.st-key-topbar .count { text-align: right; }

/* type */
.hero { padding: 56px 0 40px; border-bottom: 1px solid var(--line); }
.stApp h1.big { font-family: var(--head); font-weight: 900; font-stretch: 125%; font-size: 112px; line-height: .9;
  letter-spacing: -.03em; margin: 0; padding: 0; color: var(--ink); text-transform: uppercase; }
.hero-row { display: flex; justify-content: space-between; align-items: flex-end; gap: 40px; margin-top: 36px; flex-wrap: wrap; }
.stApp p.lead { color: var(--ink2); font-size: 16px; line-height: 1.55; margin: 0; max-width: 470px; }
.counter { display: flex; align-items: flex-end; gap: 10px; }
.counter b { font-family: var(--head); font-size: 150px; line-height: .8; font-weight: 300; font-stretch: 100%; color: transparent;
  -webkit-text-stroke: 1px var(--ink); }
.counter.done b { color: var(--acc); -webkit-text-stroke: 0; }
.counter span { padding-bottom: 6px; }

/* the films you have rated, under the hero */
.st-key-rated { gap: 6px 18px !important; flex-wrap: wrap !important; padding: 16px 0; border-bottom: 1px solid var(--line); align-items: center; }
.st-key-rated > * { width: auto !important; flex: 0 0 auto !important; }
[class*="st-key-chip-"] { gap: 0 !important; align-items: center; }
.st-key-rated p { margin: 0 !important; }
.chip { display: block; font-family: var(--mono); font-size: 12px; line-height: 32px; text-transform: uppercase; color: var(--ink2); white-space: nowrap; }
.chip b { font-weight: 500; color: var(--acc); margin-left: 6px; }
[class*="st-key-rm-"] button { border: 0; background: transparent !important; box-shadow: none !important; min-height: 32px; height: 32px; width: 28px; padding: 0; }
[class*="st-key-rm-"] button p { line-height: 32px; }
[class*="st-key-rm-"] button p { font-size: 16px; color: var(--muted); }
[class*="st-key-rm-"] button:hover p { color: var(--ink); }

/* search */
.st-key-search { gap: 18px !important; align-items: center; padding: 18px 0; border-bottom: 1px solid var(--line); flex-wrap: nowrap !important; }
.st-key-search > [data-testid="stLayoutWrapper"] { flex: 1 1 0 !important; width: auto !important; min-width: 0; }
.st-key-search > [data-testid="stElementContainer"] { flex: 0 0 auto !important; width: auto !important; }
.st-key-search [data-baseweb="input"], .st-key-search [data-testid="stTextInputRootElement"], .st-key-search [data-baseweb="base-input"] {
  background: transparent !important; border: 0 !important; border-radius: 0; box-shadow: none !important; }
.st-key-search input { background: transparent; color: var(--ink); caret-color: var(--acc); padding: 4px 0;
  font-family: var(--head) !important; font-size: 28px; font-weight: 700; font-stretch: 110%; text-transform: uppercase; }
.st-key-search input::placeholder { color: var(--ghost); text-transform: uppercase; }
.search-label { width: 90px; white-space: nowrap; }
.search-hint { white-space: nowrap; }
.list-head { display: flex; justify-content: space-between; align-items: center; gap: 16px; padding: 26px 0 8px; }
.st-key-listhead { justify-content: space-between; align-items: center; padding: 26px 0 8px; gap: 16px; flex-wrap: wrap; }
.st-key-listhead .list-head { padding: 0; }
.st-key-clearq button, .st-key-more button { border: 0; background: transparent !important; box-shadow: none !important; min-height: 32px; padding: 0; }
.st-key-clearq button p { font-family: var(--mono) !important; font-size: 12px; text-transform: uppercase; color: var(--ink); }
.stApp p.empty { font-size: 22px; font-weight: 700; font-stretch: 110%; text-transform: uppercase; color: var(--muted); padding: 32px 0;
  border-bottom: 1px solid var(--line); margin: 0; }

/* a film row: number, poster, title, year, stars; hovering raises the poster behind the title */
[class*="st-key-row-"] { position: relative; gap: 20px !important; align-items: center; padding: 16px 0; border-bottom: 1px solid var(--line);
  flex-wrap: nowrap !important; }
[class*="st-key-row-"] > [data-testid="stElementContainer"] { flex: 1 1 0 !important; width: auto !important; min-width: 0; }
[class*="st-key-row-"] > [data-testid="stElementContainer"] .stMarkdown { width: 100% !important; }
.film { position: relative; display: grid; grid-template-columns: 40px 60px minmax(0, 1fr) 56px; gap: 20px; align-items: center; }
.film .no { font-family: var(--mono); font-size: 12px; color: var(--muted); position: relative; z-index: 1; }
.thumb { position: relative; z-index: 1; width: 60px; aspect-ratio: 2 / 3; background: var(--surface); border: 1px solid var(--line);
  overflow: hidden; box-sizing: border-box; }
.thumb img, .pv img { width: 100%; height: 100%; object-fit: cover; display: block; }
.thumb img, .pv img { filter: grayscale(1) brightness(.78); transition: filter .7s ease; }
.on .thumb img, .on .pv img, .rec .thumb img, .rec .pv img { filter: none; }
.film .tt { position: relative; z-index: 1; font-family: var(--head); font-size: 46px; line-height: 1; font-weight: 800; font-stretch: 112%;
  letter-spacing: -.02em; text-transform: uppercase; color: transparent; -webkit-text-stroke: 1px var(--ghost);
  overflow-wrap: break-word; transition: color .5s ease; }
.film.on .tt { color: var(--ink); -webkit-text-stroke: 0; }
.film .yr { font-family: var(--mono); font-size: 12px; color: var(--muted); position: relative; z-index: 1; }
.pv { position: absolute; left: 66%; top: 50%; width: 150px; aspect-ratio: 2 / 3; z-index: 0; pointer-events: none; opacity: 0;
  transform: translate(-50%, -42%) rotate(-5deg) scale(.9); filter: blur(10px); box-shadow: 0 30px 60px var(--shadow);
  transition: opacity .45s ease, transform .6s cubic-bezier(.2, .8, .2, 1), filter .5s ease; }
[class*="st-key-row-"]:hover .pv { opacity: 1; transform: translate(-50%, -50%) rotate(-5deg) scale(1); filter: blur(0); }
.pv.blank { display: none; }

/* stars: tap for that many, tap again for a half, again to clear */
[class*="st-key-stars-"] { gap: 8px !important; flex-wrap: nowrap !important; width: 150px !important; justify-content: flex-end; }
[class*="st-key-row-"] > [data-testid="stLayoutWrapper"] { flex: 0 0 auto !important; width: auto !important; position: relative; z-index: 2; }
[class*="st-key-star-"] { width: auto !important; }
[class*="st-key-star-"] button { border: 0; background: none !important; min-height: 32px; height: 32px; width: 22px; padding: 0; box-shadow: none; }
[class*="st-key-star-"] button p { font-size: 19px; line-height: 1; color: var(--dim); }
[class*="st-key-star-"] button:hover p { color: var(--ink2); }
[class*="st-key-star-on-"] button p, [class*="st-key-star-on-"] button:hover p { color: var(--acc); }
[class*="st-key-star-half-"] button p { background: linear-gradient(90deg, var(--acc) 50%, var(--dim) 50%);
  -webkit-background-clip: text; background-clip: text; color: transparent !important; }
.st-key-more { margin-top: 18px; }
.st-key-more button p { font-family: var(--mono) !important; font-size: 12px; text-transform: uppercase; color: var(--ink); }

/* your ten */
.rec { position: relative; display: grid; grid-template-columns: 40px 60px minmax(0, 1fr) auto; gap: 24px; align-items: center;
  padding: 24px 0; border-bottom: 1px solid var(--line); }
.rec:hover .pv { opacity: 1; transform: translate(-50%, -50%) rotate(0deg) scale(1); filter: blur(0); }
.rec .pv { left: 58%; width: 170px; transform: translate(-50%, -40%) scale(.88); filter: blur(12px); }
.rec .no { font-family: var(--mono); font-size: 13px; color: var(--acc); position: relative; z-index: 1; }
.rec .body { position: relative; z-index: 1; min-width: 0; }
.rec .tt { font-family: var(--head); font-size: 56px; line-height: .95; font-weight: 800; letter-spacing: -.025em; text-transform: uppercase;
  color: var(--ink); overflow-wrap: break-word; }
.rec .meta { margin-top: 10px; }
.rec .meta span { color: var(--ink2); }
.rec .score { position: relative; z-index: 1; text-align: right; }
.rec .score b { display: block; font-family: var(--head); font-size: 56px; line-height: 1; font-weight: 300; letter-spacing: -.03em; color: var(--ink); }
.rec .score .mono { font-size: 10px; margin-top: 4px; }
.mine { flex: 1 1 100%; line-height: 1.9; }
.mine span { color: var(--ink2); }
.st-key-actions { gap: 28px !important; align-items: center; margin-top: 36px; }
.st-key-actions [data-testid="stPageLink"] a { padding: 0; background: none !important; }
.st-key-actions [data-testid="stPageLink"] a p, .st-key-actions [data-testid="stPageLink"] a span, .st-key-go a p, .st-key-go a span {
  font-family: var(--head) !important; font-size: 22px; font-weight: 800; font-stretch: 125%; text-transform: uppercase; color: var(--ink); }
.st-key-actions button { border: 0; background: none; min-height: 32px; padding: 0; }
.st-key-actions button p { font-family: var(--mono) !important; font-size: 12px; text-transform: uppercase; color: var(--muted); }
.st-key-actions button:hover p { color: var(--ink); }
.st-key-go a { padding: 0; background: none !important; }
.st-key-go a p, .st-key-go a span { color: var(--acc) !important; }

/* method */
.steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); border-bottom: 1px solid var(--line); }
.steps > div { padding: 28px 28px 32px; border-right: 1px solid var(--line); }
.steps > div:first-child { padding-left: 0; } .steps > div:last-child { padding-right: 0; border-right: 0; }
.stApp .steps h3 { font-family: var(--head); font-weight: 800; font-stretch: 110%; font-size: 26px; line-height: 1.05; text-transform: uppercase;
  margin: 12px 0 10px; padding: 0; color: var(--ink); letter-spacing: -.01em; }
.stApp .steps p:not(.mono), .stApp .two p:not(.mono) { margin: 0; color: var(--ink2); font-size: 15px; line-height: 1.6; }
.nums { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-bottom: 1px solid var(--line); }
.nums > div { padding: 28px 20px 28px 0; }
.nums b { display: block; font-family: var(--head); font-weight: 300; font-size: 64px; line-height: 1; letter-spacing: -.03em; color: var(--ink); }
.nums span { display: block; margin-top: 10px; color: var(--muted); font-size: 14px; line-height: 1.5; }
.two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 40px; padding: 40px 0; }
.stApp .two p:not(.mono) { font-size: 17px; color: var(--ink); }
.sect { padding: 26px 0 0; }

.foot { margin: 56px 0 0; padding: 20px 0; border-top: 1px solid var(--line); box-shadow: 0 0 0 100vmax var(--bg); clip-path: inset(0 -100vmax); }
.foot span { font-family: var(--mono); font-size: 11px; color: var(--muted); line-height: 1.6; text-transform: uppercase; }

@media (max-width: 900px) {
  .stApp h1.big { font-size: 80px; }
  .film .tt { font-size: 34px; } .rec .tt { font-size: 40px; } .rec .score b { font-size: 40px; }
  .counter b { font-size: 110px; }
  .steps, .two { grid-template-columns: minmax(0, 1fr); }
  .steps > div { padding: 24px 0; border-right: 0; border-bottom: 1px solid var(--line); }
  .steps > div:last-child { border-bottom: 0; }
  .nums { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
  .block-container { padding: 0 20px; }
  .st-key-topbar { min-height: 0; padding: 12px 0 8px; }
  .st-key-topbar [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 4px 12px; }
  .st-key-topbar [data-testid="stColumn"] { width: auto !important; flex: 1 1 auto !important; min-width: 0; }
  .st-key-topbar [data-testid="stColumn"]:nth-child(2) { order: 3; width: 100% !important; flex: 1 1 100% !important; }
  .st-key-nav { justify-content: flex-start; gap: 20px !important; }
  .brand { font-size: 13px; }
  .hero { padding: 28px 0 24px; }
  .stApp h1.big { font-size: 50px; font-stretch: 110%; }
  .hero-row { margin-top: 18px; gap: 18px; }
  .stApp p.lead { font-size: 14px; }
  .counter b { font-size: 72px; }
  .st-key-search { gap: 12px !important; padding: 14px 0; }
  .search-hint { display: none; }
  .search-label { width: auto; }
  .st-key-search input { font-size: 16px; }
  .list-head, .st-key-listhead { padding: 14px 0 4px; }
  [class*="st-key-row-"] { flex-wrap: wrap !important; gap: 0 !important; padding: 14px 0 6px; }
  [class*="st-key-row-"] > [data-testid="stElementContainer"] { flex: 1 1 100% !important; }
  .film { grid-template-columns: 48px minmax(0, 1fr); gap: 4px 14px; }
  .film .no, .pv { display: none; }
  .thumb { width: 48px; grid-row: span 2; }
  .film .tt { font-size: 22px; font-stretch: 100%; align-self: end; }
  .film .yr { font-size: 10px; align-self: start; }
  [class*="st-key-row-"] > [data-testid="stLayoutWrapper"] { margin: -36px 0 0 auto; }
  [class*="st-key-stars-"] { width: auto !important; gap: 4px !important; }
  [class*="st-key-star-"] button { width: 30px; height: 38px; min-height: 38px; }
  [class*="st-key-star-"] button p { font-size: 20px; }
  .rec { grid-template-columns: 18px 44px minmax(0, 1fr) auto; gap: 12px; padding: 14px 0; }
  .rec .thumb { width: 44px; }
  .rec .tt { font-size: 20px; line-height: 1; font-stretch: 100%; }
  .rec .meta { margin-top: 6px; font-size: 10px; } .rec .meta .yr2 { display: none; }
  .rec .score b { font-size: 24px; } .rec .score .mono { display: none; }
  .rec .no { font-size: 11px; }
  .st-key-actions { gap: 20px !important; }
  .st-key-actions [data-testid="stPageLink"] a p, .st-key-go a p { font-size: 18px; }
  .nums b { font-size: 40px; }
  .foot { margin-top: 40px; }
}
{extra}
</style>
"""


def apply(extra: str = ""):
    """The page's styles. Each colour is light-dark(light, dark): the browser picks by the theme Streamlit is showing
    (the device's, or Light / Dark chosen in Streamlit's menu), at once and without a rerun."""
    css = CSS
    tokens = {k: f"light-dark({PALETTE['light'][k]}, {PALETTE['dark'][k]})" for k in PALETTE["light"]}
    for k, v in {**tokens, "extra": extra}.items():
        css = css.replace("{" + k + "}", v)
    st.markdown(css, unsafe_allow_html=True)


def html(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


def top_bar(pages: dict, active: str, count: int):
    """The pinned bar: the name, a link to each page, and how many films are rated. pages: name -> st.Page."""
    with st.container(key="topbar"):
        left, mid, right = st.columns([1, 1.2, 1], vertical_alignment="center")
        left.markdown('<div class="brand">MOVIE RECOMMENDER</div>', unsafe_allow_html=True)
        with mid, st.container(key="nav", horizontal=True, gap=None):
            for name, page in pages.items():
                with st.container(key=f"nav-{'on' if name == active else 'off'}-{page.url_path or 'home'}", width="content"):
                    st.page_link(page, label=name)
        right.markdown(f'<p class="mono count">{min(count, 5):02d} / 05 rated</p>', unsafe_allow_html=True)


def foot():
    html('<div class="foot"><span>Ratings: MovieLens, GroupLens Research · Posters: TMDB. This product uses the TMDB API '
         'but is not endorsed or certified by TMDB.</span></div>')
