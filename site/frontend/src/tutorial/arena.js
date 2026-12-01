// Draws a Push-T frame the way gym-pusht renders it (the Colab GIFs): 512 x 512 px, y pointing down.
// Frames carry the block's polygons (the T, or the A in the last section); BAR and STEM are the T's.
const BAR = [[-60, 30], [60, 30], [60, 0], [-60, 0]];
const STEM = [[-15, 30], [-15, 120], [15, 120], [15, 30]];
// gym-pusht fills shapes with their color x 1.2 and outlines them in the color itself; the floor and walls follow
// the site's dark theme instead of gym-pusht's white
const C = { goal: "#90ee90", block: "#8fa3b8", blockEdge: "#778899", agent: "#4169e1", agentIn: "#4e7eff", wall: "#30363d", floor: "#161b22", action: "#ff0000",
  keepOut: "rgba(220, 60, 60, 0.18)", keepOutEdge: "#d23c3c" };

function tee(g, [x, y, a], fill, edge, polys = [BAR, STEM]) {     // pymunk: world = position + R(angle) · vertex
  const c = Math.cos(a), s = Math.sin(a);
  for (const poly of polys) {
    g.beginPath();
    poly.forEach(([u, v], i) => {
      g[i ? "lineTo" : "moveTo"](x + u * c - v * s, y + u * s + v * c);
    });
    g.closePath();
    g.fillStyle = fill;
    g.fill();
    if (edge) {
      g.strokeStyle = edge;
      g.lineWidth = 4;
      g.lineJoin = "round";
      g.stroke();
    }
  }
}

export function draw(canvas, f) {
  const px = canvas.clientWidth * devicePixelRatio;
  if (canvas.width !== px) canvas.width = canvas.height = px;
  const g = canvas.getContext("2d");
  g.setTransform(px / 512, 0, 0, px / 512, 0, 0);
  g.fillStyle = C.floor;
  g.fillRect(0, 0, 512, 512);
  g.strokeStyle = C.wall;
  g.lineWidth = 4;
  g.strokeRect(5, 5, 501, 501);
  if (!f) return;
  if (f.keep_out) {
    const [x, y, r] = f.keep_out;
    g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI);
    g.fillStyle = C.keepOut; g.fill();
    g.strokeStyle = C.keepOutEdge; g.lineWidth = 3; g.setLineDash([8, 6]); g.stroke(); g.setLineDash([]);
  }
  tee(g, f.goal, C.goal, null, f.polys);
  const [ax, ay] = f.agent;               // gym-pusht draws the pusher, then the block over it
  g.fillStyle = C.agent;
  g.beginPath(); g.arc(ax, ay, 15, 0, 2 * Math.PI); g.fill();
  g.fillStyle = C.agentIn;
  g.beginPath(); g.arc(ax, ay, 11, 0, 2 * Math.PI); g.fill();
  tee(g, f.block, C.block, C.blockEdge, f.polys);
  if (f.action) {
    const [x, y] = f.action;
    g.strokeStyle = C.action;          // OpenCV's MARKER_CROSS, scaled like gym-pusht's render
    g.lineWidth = 6;
    g.lineCap = "round";
    g.beginPath(); g.moveTo(x - 21, y); g.lineTo(x + 21, y); g.moveTo(x, y - 21); g.lineTo(x, y + 21); g.stroke();
  }
}
