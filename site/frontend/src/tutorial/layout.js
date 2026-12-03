// Drag the borders between the three columns, as in Overleaf. Drag a column narrow enough and it closes;
// double-click a border (or click its arrow) to close or reopen that column. Kept in this browser.
const main = document.querySelector("main");
const KEY = "tt-layout";
const TOC = { min: 150, max: 420, def: 230 };
const PANEL = { min: 280, def: () => Math.max(360, 0.34 * innerWidth) };
const NOTEBOOK_MIN = 360;

let s = { toc: TOC.def, panel: null, tocOpen: true, panelOpen: true };
try { Object.assign(s, JSON.parse(localStorage.getItem(KEY)) || {}); } catch {}

const tocW = () => (s.tocOpen ? s.toc : 0);
const panelW = () => (s.panelOpen ? Math.max(PANEL.min, s.panel ?? PANEL.def()) : 0);

function apply() {
  main.style.setProperty("--toc-w", `${tocW()}px`);
  main.style.setProperty("--panel-w", `${panelW()}px`);
  // the notebook's text keeps its 800 px width unless the reader gives the column more room (up to 1100 px)
  const grown = innerWidth - tocW() - panelW() - (innerWidth - TOC.def - PANEL.def());
  main.style.setProperty("--nb-max", `${Math.min(1100, 800 + Math.max(0, grown))}px`);
  // likewise the arena: it can fill a widened panel, leaving room for the stats and the log
  if (s.panel != null) main.style.setProperty("--arena-max", "calc(100vh - 230px)");
  main.classList.toggle("toc-closed", !s.tocOpen);
  main.classList.toggle("panel-closed", !s.panelOpen);
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch {}
}

function gutter(side) {
  const g = document.createElement("div");
  g.className = `gutter ${side}`;
  const b = document.createElement("button");
  b.title = side === "l" ? "Show or hide the contents" : "Show or hide the robot";
  g.append(b);
  const toggle = () => { side === "l" ? (s.tocOpen = !s.tocOpen) : (s.panelOpen = !s.panelOpen); apply(); };
  b.addEventListener("click", (e) => { e.stopPropagation(); toggle(); });
  b.addEventListener("pointerdown", (e) => e.stopPropagation());
  g.addEventListener("dblclick", toggle);
  g.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    g.setPointerCapture(e.pointerId);
    main.classList.add("dragging");
    const before = { toc: s.toc, panel: s.panel };
    const move = (ev) => {
      if (side === "l") {
        const w = Math.min(ev.clientX, TOC.max, innerWidth - panelW() - NOTEBOOK_MIN);
        s.tocOpen = w >= TOC.min / 2;
        if (s.tocOpen) s.toc = Math.max(TOC.min, w);
      } else {
        const w = Math.min(innerWidth - ev.clientX, innerWidth - tocW() - NOTEBOOK_MIN);
        s.panelOpen = w >= PANEL.min / 2;
        if (s.panelOpen) s.panel = Math.max(PANEL.min, w);
      }
      apply();
    };
    const up = () => {
      main.classList.remove("dragging");
      // dragged shut: reopening brings back the width it had
      if (!s.tocOpen) s.toc = before.toc;
      if (!s.panelOpen) s.panel = before.panel;
      apply();
      g.removeEventListener("pointermove", move);
      g.removeEventListener("pointerup", up);
    };
    g.addEventListener("pointermove", move);
    g.addEventListener("pointerup", up);
  });
  main.append(g);
}

gutter("l");
gutter("r");
addEventListener("resize", apply);
apply();
