/* ✏️ Drawing tools on the chart: trend line, horizontal line, rectangle, circle.
   Drawings are anchored to TIME and PRICE (not pixels), so they stay in place when you zoom
   or scroll, and are remembered per market in this browser. */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  let tool = null;                 // null = normal chart (scroll/zoom), or "line" | "hline" | "rect" | "circle"
  let drawings = [];
  let draft = null;
  let measure = null;              // 📏 the ruler: shown until the next click, never saved
  const flag = (k) => { try { return localStorage.getItem(k) === "1"; } catch { return false; } };
  const setFlag = (k, v) => { try { localStorage.setItem(k, v ? "1" : "0"); } catch {} };
  let magnet = flag("drawMagnet"), locked = flag("drawLocked"), hidden = flag("drawHidden");
  let svg = null;
  let patterns = [];
  let forming = [];
  let plan = null;
  let analog = null;
  let autoZones = [], autoRanges = [];    // 🟧 zones and ▒ ranges the code found for your strategy
  let boxes = [];                  // 📦 past signals drawn as trades: entry, stop, target, result               // 🔮 analog forecast: where price went after look-alike moments                 // the model's current call: entry, stop, targets, forecast cone
  let showPatterns = (() => { try { return localStorage.getItem("showPatterns") !== "0"; } catch { return true; } })();

  const key = () => `drawings:${SETTINGS.market}`;
  const load = () => { try { drawings = JSON.parse(localStorage.getItem(key()) || "[]"); } catch { drawings = []; } };
  const save = () => { try { localStorage.setItem(key(), JSON.stringify(drawings)); } catch {}
    if (typeof window.onDrawingsChanged === "function") window.onDrawingsChanged(); };
  const tfSec = () => TF_SEC[SETTINGS.timeframe] || 300;
  const times = () => (lastSuggestion?.candles || []).map((c) => c.time);

  // time ⇄ x through the chart's logical index (works for future time too)
  function logicalOf(t) {
    const ts = times(); if (!ts.length) return null;
    if (t >= ts[ts.length - 1]) return ts.length - 1 + (t - ts[ts.length - 1]) / tfSec();
    if (t <= ts[0]) return (t - ts[0]) / tfSec();
    let lo = 0, hi = ts.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (ts[mid] <= t) lo = mid; else hi = mid; }
    return lo + (t - ts[lo]) / Math.max(1, ts[hi] - ts[lo]);
  }
  function timeOfLogical(l) {
    const ts = times(); if (!ts.length) return null;
    const n = ts.length - 1;
    if (l >= n) return ts[n] + (l - n) * tfSec();
    if (l <= 0) return ts[0] + l * tfSec();
    const i = Math.floor(l);
    return ts[i] + (l - i) * (ts[i + 1] - ts[i]);
  }
  const x = (t) => { const l = logicalOf(t); return l == null ? null : chart.timeScale().logicalToCoordinate(l); };
  const y = (p) => candleSeries.priceToCoordinate(p);
  const toPoint = (px, py) => {
    const p = { time: timeOfLogical(chart.timeScale().coordinateToLogical(px)), price: candleSeries.coordinateToPrice(py) };
    if (!magnet || p.time == null || p.price == null) return p;
    const cs = lastSuggestion?.candles || [];
    let best = null;
    for (let i = cs.length - 1; i >= 0; i--) {              // the candle this time falls in
      if (cs[i].time <= p.time + tfSec() / 2) { best = cs[i]; break; }
    }
    if (!best || Math.abs(best.time - p.time) > tfSec()) return p;
    let snap = null, gap = 14;                              // only snap when within 14 pixels
    for (const v of [best.open, best.high, best.low, best.close]) {
      const yy = candleSeries.priceToCoordinate(v);
      if (yy != null && Math.abs(yy - py) < gap) { gap = Math.abs(yy - py); snap = v; }
    }
    return snap == null ? p : { time: p.time, price: snap };
  };

  let dragging = null;                                     // { d: drawing, key: "a" | "b" | "move" } while an end is dragged
  document.addEventListener("pointermove", (e) => {
    if (!dragging || !svg || locked) return;
    const r = svg.getBoundingClientRect();
    const p = toPoint(e.clientX - r.left, e.clientY - r.top);
    if (p.price == null) return;
    if (dragging.key === "move") dragging.d.a = { ...dragging.d.a, price: p.price };      // a level only moves up / down
    else if (dragging.key === "t") dragging.d.t = p.price;                                // trade box: the target line
    else if (p.time != null) dragging.d[dragging.key] = p;
    render();
  });
  document.addEventListener("pointerup", () => { if (dragging) { dragging = null; save(); render(); } });

  function el(name, attrs) { const e = document.createElementNS(NS, name); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; }

  function render() {
    if (!svg || !chart || !candleSeries) return;
    svg.innerHTML = "";
    // only cover the candle area: not the price scale on the right or the time axis below
    const paneW = chart.timeScale().width(), paneH = svg.parentElement.clientHeight - (chart.timeScale().height ? chart.timeScale().height() : 26);
    svg.style.width = paneW + "px"; svg.style.height = Math.max(0, paneH) + "px";
    svg.setAttribute("viewBox", `0 0 ${paneW} ${Math.max(0, paneH)}`);
    const color = getComputedStyle(document.getElementById("chart")).getPropertyValue("--accent").trim() || "#7c6cff";
    const W = svg.clientWidth;
    if (showPatterns) {
      const cs = getComputedStyle(document.getElementById("chart"));
      const placed = [];                                 // keep labels from sitting on top of each other
      for (const p of patterns) {
        const col = p.direction === "BUY" ? cs.getPropertyValue("--buy").trim() : cs.getPropertyValue("--sell").trim();
        const pts = p.points.map(([t, pr]) => [x(t), y(pr)]).filter(([a, b]) => a != null && b != null);
        if (pts.length >= 2) svg.appendChild(el("polyline", { points: pts.map((q) => q.join(",")).join(" "), stroke: col,
          "stroke-width": 1.5, fill: "none", "stroke-dasharray": "4 3", opacity: 0.9 }));
        for (const [[t1, p1], [t2, p2]] of p.lines) {
          const a1 = x(t1), b1 = y(p1), a2 = x(t2), b2 = y(p2);
          if ([a1, b1, a2, b2].every((v) => v != null)) svg.appendChild(el("line", { x1: a1, y1: b1, x2: a2, y2: b2, stroke: col, "stroke-width": 1.5, opacity: 0.8 }));
        }
        const bx = x(p.time), last = p.points[p.points.length - 1];
        const by = last ? y(last[1]) : null;
        if (bx != null && by != null) {
          let ly = by - 8;
          while (placed.some(([px, py]) => Math.abs(px - bx) < 170 && Math.abs(py - ly) < 14)) ly -= 14;
          placed.push([bx, ly]);
          const label = el("text", { x: bx + 4, y: ly, fill: col, "font-size": 11, "font-weight": 700,
            stroke: cs.getPropertyValue("--surface").trim(), "stroke-width": 3, "paint-order": "stroke" });
          label.textContent = `${p.name} → ${p.direction}`;
          svg.appendChild(label);
        }
      }
    }
    if (showPatterns) {
      const cs = getComputedStyle(document.getElementById("chart"));
      for (const p of forming) {
        const col = p.lean === "BUY" ? cs.getPropertyValue("--buy").trim() : p.lean === "SELL" ? cs.getPropertyValue("--sell").trim() : "#d89b00";
        const pts = p.points.map(([t, pr]) => [x(t), y(pr)]).filter(([a, b]) => a != null && b != null);
        if (pts.length >= 2) svg.appendChild(el("polyline", { points: pts.map((q) => q.join(",")).join(" "), stroke: col,
          "stroke-width": 1.2, fill: "none", "stroke-dasharray": "2 4", opacity: 0.75 }));
        p.lines.forEach(([[t1, p1], [t2, p2]], i) => {
          const a1 = x(t1), b1 = y(p1), a2 = x(t2), b2 = y(p2);
          if ([a1, b1, a2, b2].every((v) => v != null)) svg.appendChild(el("line", { x1: a1, y1: b1, x2: a2, y2: b2, stroke: col,
            "stroke-width": i === 0 ? 2 : 1.2, "stroke-dasharray": "7 5", opacity: i === 0 ? 0.95 : 0.6 }));
        });
        const ty = y(p.trigger), lx = x(p.time);
        if (ty != null && lx != null) {
          const label = el("text", { x: Math.max(4, Math.min(lx - 230, svg.clientWidth - 240)), y: ty + (p.side === "below" ? 14 : -6), fill: col,
            "font-size": 11, "font-weight": 700, stroke: cs.getPropertyValue("--surface").trim(), "stroke-width": 3, "paint-order": "stroke" });
          label.textContent = `⏳ ${p.name}? → ${p.lean === "EITHER" ? "?" : p.lean} ${p.side} this line`;
          svg.appendChild(label);
        }
      }
    }
    if (autoZones.length || autoRanges.length) {
      const g = el("g", {});
      const band = (z, fill, op, label) => {
        const xa = x(z.from), xb = x(z.to), ya = y(z.high), yb = y(z.low);
        if ([xa, xb, ya, yb].some((v) => v == null)) return;
        g.appendChild(el("rect", { x: Math.min(xa, xb), y: Math.min(ya, yb), width: Math.max(2, Math.abs(xb - xa)),
          height: Math.max(2, Math.abs(yb - ya)), fill, "fill-opacity": op, stroke: "none" }));
        if (label && Math.abs(xb - xa) > 90) {
          const t = el("text", { x: Math.min(xa, xb) + 5, y: Math.min(ya, yb) + 12, fill: "#6b7280", "font-size": 10, "font-weight": 700, stroke: "none" });
          t.textContent = label; g.appendChild(t);
        }
      };
      for (const r of autoRanges) band(r, "#6b7280", 0.13, "range: no trades");
      for (const z of autoZones) band(z, "#f59e0b", z.active ? 0.20 + 0.08 * Math.min(z.touches, 3) : 0.10);
      svg.appendChild(g);
    }
    if (boxes.length) drawBoxes(boxes);
    if (analog) drawAnalog(analog);
    if (plan) drawPlan(plan);
    // a small ✕ on every drawing removes just that one
    const closeBtn = (cx, cy, d) => {
      const g = el("g", { class: "draw-x" });
      g.style.pointerEvents = "auto"; g.style.cursor = "pointer";
      g.appendChild(el("circle", { cx, cy, r: 8, fill: "#ffffff", stroke: color, "stroke-width": 1.5 }));
      const t = el("text", { x: cx, y: cy + 3.6, fill: color, "font-size": 11, "font-weight": 800, "text-anchor": "middle", stroke: "none" });
      t.textContent = "✕"; g.appendChild(t);
      const tip = el("title", {}); tip.textContent = "Remove this drawing"; g.appendChild(tip);
      g.addEventListener("pointerdown", (e) => {            // pointerdown: the layer is redrawn many times a second
        e.stopPropagation(); e.preventDefault();
        const k = drawings.indexOf(d);
        if (k >= 0) { drawings.splice(k, 1); save(); render(); }
      });
      svg.appendChild(g);
    };
    // a round handle on each end: drag it to stretch or move that end
    const handle = (cx, cy, d, key) => {
      const g = el("circle", { cx, cy, r: 6.5, fill: "#ffffff", stroke: color, "stroke-width": 2, class: "draw-handle" });
      g.style.pointerEvents = "auto"; g.style.cursor = key === "move" || key === "t" ? "ns-resize" : "grab";
      const tip = el("title", {}); tip.textContent = key === "move" ? "Drag to move this level" : "Drag to stretch this end"; g.appendChild(tip);
      g.addEventListener("pointerdown", (e) => { e.stopPropagation(); e.preventDefault(); dragging = { d, key }; });
      svg.appendChild(g);
    };
    const inView = (v, max) => Math.max(12, Math.min(max - 12, v));
    for (const d of [...(hidden ? [] : drawings), ...(draft ? [draft] : []), ...(measure ? [measure] : [])]) {
      const x1 = x(d.a.time), y1 = y(d.a.price);
      const mine = d !== draft && d !== measure && !locked;
      const style = { stroke: color, "stroke-width": 2, fill: "none" };
      if (d.type === "hline") {
        if (y1 == null) continue;
        svg.appendChild(el("line", { x1: 0, x2: W, y1, y2: y1, ...style, "stroke-dasharray": "6 4" }));
        if (mine) { closeBtn(Math.max(20, W - 120), y1, d); handle(Math.max(20, W - 150), y1, d, "move"); }   // left of the price scale
        continue;
      }
      if (x1 == null || y1 == null) continue;
      if (d.type === "text") {                              // 🅣 a note on the chart
        const surf = getComputedStyle(document.getElementById("chart")).getPropertyValue("--surface").trim() || "#fff";
        const t = el("text", { x: x1 + 10, y: y1 + 4, fill: color, "font-size": 13, "font-weight": 700,
          stroke: surf, "stroke-width": 3, "paint-order": "stroke" });
        t.textContent = d.text; svg.appendChild(t);
        if (mine) { handle(x1, y1, d, "a"); closeBtn(x1, y1 - 18, d); }
        continue;
      }
      const x2 = x(d.b.time), y2 = y(d.b.price);
      if (x2 == null || y2 == null) continue;
      if (d.type === "measure") { drawMeasure(d, x1, y1, x2, y2); continue; }
      if (d.type === "fib") {                               // Fibonacci retracement between the two points
        const L = Math.min(x1, x2), Rr = Math.max(x1, x2, L + 60);
        const cols = ["#8a93a6", "#e5484d", "#f59e0b", "#22a06b", "#0ea5e9", "#6b7cff", "#8a93a6"];
        [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1].forEach((f, i) => {
          const pr = d.b.price + (d.a.price - d.b.price) * f, yy = y(pr);
          if (yy == null) return;
          svg.appendChild(el("line", { x1: L, x2: Rr, y1: yy, y2: yy, stroke: cols[i], "stroke-width": 1.4 }));
          const t = el("text", { x: Rr + 4, y: yy + 4, fill: cols[i], "font-size": 10.5, "font-weight": 700, stroke: "none" });
          t.textContent = `${f} (${px(SETTINGS.market, pr)})`; svg.appendChild(t);
        });
        svg.appendChild(el("line", { x1, y1, x2, y2, stroke: "#8a93a6", "stroke-width": 1, "stroke-dasharray": "3 3" }));
        if (mine) { closeBtn(inView((x1 + x2) / 2, W - 96), inView(Math.min(y1, y2) - 12, svg.clientHeight || 400), d); handle(x1, y1, d, "a"); handle(x2, y2, d, "b"); }
        continue;
      }
      if (d.type === "pos") {                               // 📦 trade box: entry (a), stop + right edge (b), target (t)
        const tp = d.t != null ? d.t : d.a.price - 2 * (d.b.price - d.a.price);
        const yt = y(tp);
        if (yt == null || d.b.price === d.a.price) continue;
        drawPosition(d, tp, Math.min(x1, x2), Math.max(x1, x2), y1, y2, yt);
        if (mine) {
          const L = Math.min(x1, x2), R = Math.max(x1, x2);
          closeBtn(inView(R, W - 96), inView(yt, svg.clientHeight || 400), d);          // ✕ on the target's right corner
          handle(L, y1, d, "a"); handle(R, y2, d, "b"); handle(L, yt, d, "t");
        }
        continue;
      }
      if (d.type === "line") svg.appendChild(el("line", { x1, y1, x2, y2, ...style }));
      if (d.type === "rect") svg.appendChild(el("rect", { x: Math.min(x1, x2), y: Math.min(y1, y2), width: Math.abs(x2 - x1),
        height: Math.abs(y2 - y1), ...style, fill: color, "fill-opacity": 0.1 }));
      if (d.type === "circle") svg.appendChild(el("ellipse", { cx: (x1 + x2) / 2, cy: (y1 + y2) / 2, rx: Math.abs(x2 - x1) / 2,
        ry: Math.abs(y2 - y1) / 2, ...style, fill: color, "fill-opacity": 0.08 }));
      if (!mine) continue;
      const H = svg.clientHeight || 400;
      if (d.type === "line") closeBtn(inView((x1 + x2) / 2, W - 96), inView((y1 + y2) / 2, H), d);     // ✕ in the middle
      else if (d.type === "rect") closeBtn(inView((x1 + x2) / 2, W - 96), inView(Math.min(y1, y2), H), d);
      else if (d.type === "circle") closeBtn(inView((x1 + x2) / 2, W - 96), inView(Math.min(y1, y2), H), d);
      handle(x1, y1, d, "a"); handle(x2, y2, d, "b");       // both ends can be dragged
    }
  }

  // 📏 Ruler: price change, %, number of candles and time between two points
  function drawMeasure(d, x1, y1, x2, y2) {
    const up = d.b.price >= d.a.price, col = up ? "#2f6bff" : "#e5484d";
    const g = el("g", {});
    g.appendChild(el("rect", { x: Math.min(x1, x2), y: Math.min(y1, y2), width: Math.abs(x2 - x1), height: Math.abs(y2 - y1),
      fill: col, "fill-opacity": 0.14, stroke: col, "stroke-width": 1 }));
    const diff = d.b.price - d.a.price, bars = Math.round(Math.abs(d.b.time - d.a.time) / tfSec());
    const mins = Math.abs(d.b.time - d.a.time) / 60;
    const dur = mins >= 2880 ? `${(mins / 1440).toFixed(1)} days` : mins >= 120 ? `${(mins / 60).toFixed(1)} h` : `${Math.round(mins)} min`;
    const txt = `${diff >= 0 ? "+" : "−"}${px(SETTINGS.market, Math.abs(diff))} (${diff >= 0 ? "+" : "−"}${(Math.abs(diff) / d.a.price * 100).toFixed(2)}%) · ${bars} candles · ${dur}`;
    const tw = txt.length * 6.4 + 14, cx = (x1 + x2) / 2, ly = up ? Math.min(y1, y2) - 24 : Math.max(y1, y2) + 6;
    g.appendChild(el("rect", { x: cx - tw / 2, y: ly, width: tw, height: 20, rx: 5, fill: col, stroke: "none" }));
    const t = el("text", { x: cx, y: ly + 14, fill: "#fff", "font-size": 11.5, "font-weight": 700, "text-anchor": "middle", stroke: "none" });
    t.textContent = txt; g.appendChild(t);
    svg.appendChild(g);
  }

  const posAmount = () => { try { return parseFloat(localStorage.getItem("posAmount")) || 1000; } catch { return 1000; } };
  // 📦 Trade box you draw yourself: red = risk, green = reward, with stop, target, risk/reward and how it ended
  function drawPosition(d, tp, L, R, ye, ys, yt) {
    const cs = getComputedStyle(document.getElementById("chart"));
    const buyC = cs.getPropertyValue("--buy").trim(), sellC = cs.getPropertyValue("--sell").trim();
    const entry = d.a.price, stop = d.b.price, short = stop > entry;
    const risk = Math.abs(stop - entry), reward = Math.abs(tp - entry);
    const wrong = (tp > entry) === (stop > entry);          // target on the same side as the stop
    const w = Math.max(40, R - L), g = el("g", {});
    g.appendChild(el("rect", { x: L, y: Math.min(ye, ys), width: w, height: Math.abs(ys - ye), fill: sellC, "fill-opacity": 0.16, stroke: "none" }));
    g.appendChild(el("rect", { x: L, y: Math.min(ye, yt), width: w, height: Math.abs(yt - ye), fill: buyC, "fill-opacity": 0.16, stroke: "none" }));
    g.appendChild(el("line", { x1: L, x2: L + w, y1: ye, y2: ye, stroke: "#8a93a6", "stroke-width": 1.2 }));
    // how it ended: walk the candles inside the box; if stop and target fall in the same candle, count the stop
    const t0 = Math.min(d.a.time, d.b.time), t1 = Math.max(d.a.time, d.b.time);
    let how = "open", exit = null, last = null;
    for (const c of (lastSuggestion?.candles || [])) {
      if (c.time < t0 - tfSec() / 2) continue;
      if (c.time > t1) break;
      last = c;
      const hitS = short ? c.high >= stop : c.low <= stop, hitT = short ? c.low <= tp : c.high >= tp;
      if (hitS) { how = "stop"; exit = stop; break; }
      if (hitT) { how = "target"; exit = tp; break; }
    }
    if (exit == null && last) exit = last.close;
    const pnl = exit == null ? null : (short ? entry - exit : exit - entry);
    const fmt = (v) => px(SETTINGS.market, v), pct = (v) => (v / entry * 100).toFixed(2) + "%";
    const tag = (cy, text, bg, onClick) => {
      const tw = text.length * 6.4 + 14, lx = L + 14;       // starts right of the round handle
      const box = el("g", {});
      box.appendChild(el("rect", { x: lx, y: cy - 10, width: tw, height: 20, rx: 5, fill: bg, stroke: "none", opacity: 0.95 }));
      const t = el("text", { x: lx + tw / 2, y: cy + 4, fill: "#fff", "font-size": 11.5, "font-weight": 700, "text-anchor": "middle", stroke: "none" });
      t.textContent = text; box.appendChild(t);
      if (onClick && !tool && !locked) {
        box.style.pointerEvents = "auto"; box.style.cursor = "pointer";
        const tip = el("title", {}); tip.textContent = "Click to change the amount of this trade"; box.appendChild(tip);
        box.addEventListener("pointerdown", (e) => { e.stopPropagation(); e.preventDefault(); onClick(); });
      }
      g.appendChild(box);
    };
    // the amount YOU put into this trade: how many units, and the money lost at the stop / won at the target
    const amt = d.amt > 0 ? d.amt : posAmount();
    const qty = amt / entry, usd = (v) => "$" + (Math.abs(v) * qty).toLocaleString(undefined, { maximumFractionDigits: 2 });
    const qtyTxt = qty >= 100 ? qty.toFixed(0) : qty >= 1 ? qty.toFixed(2) : qty.toPrecision(3);
    tag(ys + (short ? -12 : 12), `Stop: ${fmt(stop)} (${pct(risk)}) · lose ${usd(risk)}`, sellC);
    tag(yt + (short ? 12 : -12), `Target: ${fmt(tp)} (${pct(reward)}) · win ${usd(reward)}`, buyC);
    const res = pnl == null ? "" : how === "target" ? ` · Hit target +${usd(reward)}` : how === "stop" ? ` · Hit stop −${usd(risk)}`
      : ` · Open ${pnl >= 0 ? "+" : "−"}${usd(pnl)}`;
    const mid = wrong ? "Move the target to the other side of the entry"
      : `${short ? "Sell" : "Buy"} ${fmt(entry)} · $${amt.toLocaleString()} ✎ · Qty ${qtyTxt} · Risk/Reward 1:${(reward / risk).toFixed(2)}${res}`;
    tag(ye, mid, wrong ? "#6b7280" : how === "target" ? buyC : how === "stop" ? sellC : "#4b5563", d === draft ? null : () => {
      const v = parseFloat(prompt("Amount you put into this trade ($):", String(amt)));
      if (v > 0) { d.amt = v; try { localStorage.setItem("posAmount", String(v)); } catch {} save(); render(); }
    });
    svg.appendChild(g);
  }

  // Entry / Stop loss / TP boxes with shaded zones, and the "where price might land" cone (like a forecast)
  function drawPlan(p) {
    const cs = getComputedStyle(document.getElementById("chart"));
    const buyC = cs.getPropertyValue("--buy").trim(), sellC = cs.getPropertyValue("--sell").trim();
    const surf = cs.getPropertyValue("--surface").trim() || "#fff";
    const x0 = x(p.time), x1 = x(p.time + p.window_candles * tfSec());
    const ye = y(p.entry), ys = y(p.stop);
    if ([x0, x1, ye, ys].some((v) => v == null)) return;
    const op = p.confident ? 1 : 0.55;
    const far = p.targets[p.targets.length - 1];
    const yf = y(far.price);
    const g = el("g", { opacity: op });
    // shaded zones: profit side green, loss side red
    if (yf != null) g.appendChild(el("rect", { x: x0, y: Math.min(ye, yf), width: Math.max(0, x1 - x0), height: Math.abs(yf - ye), fill: buyC, "fill-opacity": 0.12, stroke: "none" }));
    g.appendChild(el("rect", { x: x0, y: Math.min(ye, ys), width: Math.max(0, x1 - x0), height: Math.abs(ys - ye), fill: sellC, "fill-opacity": 0.14, stroke: "none" }));
    // forecast cone: 10–90% (light) and 25–75% (darker) of where price ended up after similar calls
    if (p.cone && p.cone.length && !analog) {
      const pts = (k) => [[x0, ye], ...p.cone.map((c) => [x(c.time), y(c[k])])].filter(([a, b]) => a != null && b != null);
      const band = (lo, hi, o) => {
        const a = pts(hi), b = pts(lo).reverse();
        if (a.length > 1) g.appendChild(el("polygon", { points: [...a, ...b].map((q) => q.join(",")).join(" "), fill: "#6b7cff", "fill-opacity": o, stroke: "none" }));
      };
      band("p10", "p90", 0.07); band("p25", "p75", 0.15);
      const mid = pts("p50");
      if (mid.length > 1) g.appendChild(el("polyline", { points: mid.map((q) => q.join(",")).join(" "), stroke: "#4b55d6", "stroke-width": 2, fill: "none", "stroke-dasharray": "5 4" }));
    }
    // dashed level lines + label boxes on the right end of the zone
    const W = svg.clientWidth;
    const label = (yy, text, bg, fg) => {
      const w = text.length * 6.6 + 14, lx = Math.min(x1 + 6, W - w - 4);
      g.appendChild(el("line", { x1: x0, x2: lx, y1: yy, y2: yy, stroke: bg, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
      g.appendChild(el("rect", { x: lx, y: yy - 10, width: w, height: 20, rx: 5, fill: bg, stroke: "none" }));
      const t = el("text", { x: lx + 7, y: yy + 4, fill: fg, "font-size": 11.5, "font-weight": 700, stroke: "none" });
      t.textContent = text; g.appendChild(t);
    };
    const fmt = (v) => px(SETTINGS.market, v);
    p.targets.forEach((t, i) => { const yy = y(t.price); if (yy != null) label(yy, `TP ${i + 1}: ${fmt(t.price)} · ${t.reach_pct ?? "?"}%`, buyC, "#fff"); });
    label(ye, `Entry: ${fmt(p.entry)}`, "#f2c94c", "#1b1f27");
    label(ys, `Stop loss: ${fmt(p.stop)}`, sellC, "#fff");
    const sig = el("text", { x: x0 - 4, y: p.action === "BUY" ? ys + 16 : ys - 8, fill: p.action === "BUY" ? buyC : sellC,
      "font-size": 12, "font-weight": 800, "text-anchor": "end", stroke: surf, "stroke-width": 3, "paint-order": "stroke" });
    sig.textContent = `${p.action === "BUY" ? "▲ Buy" : "▼ Sell"} ${p.p}%${p.confident ? "" : " (weak)"}`;
    g.appendChild(sig);
    svg.appendChild(g);
  }

  function drawBoxes(list) {
    const cs = getComputedStyle(document.getElementById("chart"));
    const buyC = cs.getPropertyValue("--buy").trim(), sellC = cs.getPropertyValue("--sell").trim();
    const g = el("g", {});
    for (const b of list) {
      const x0 = x(b.time), x1 = x(b.exit_time || b.time + (b.window_candles || 1) * tfSec());
      const ye = y(b.price), yt = y(b.target), ys = y(b.stop);
      if ([x0, x1, ye, yt, ys].some((v) => v == null)) continue;
      const w = Math.max(3, x1 - x0);
      g.appendChild(el("rect", { x: x0, y: Math.min(ye, yt), width: w, height: Math.abs(yt - ye), fill: buyC, "fill-opacity": 0.13, stroke: "none" }));
      g.appendChild(el("rect", { x: x0, y: Math.min(ye, ys), width: w, height: Math.abs(ys - ye), fill: sellC, "fill-opacity": 0.13, stroke: "none" }));
      g.appendChild(el("line", { x1: x0, x2: x0 + w, y1: ye, y2: ye, stroke: "#8a93a6", "stroke-width": 1, opacity: 0.8 }));
      const open = b.exit_how === "open";
      const win = b.exit_pct > 0;
      const col = open ? "#6b7280" : win ? buyC : sellC;
      const side = b.action === "BUY" ? "Long" : "Short";
      const txt = open ? `Open (${side})` : `${win ? "Win" : "Loss"} (${side}) ${b.exit_pct > 0 ? "+" : ""}${b.exit_pct.toFixed(2)}%`;
      const tw = txt.length * 6.3 + 12, lx = x0 + w / 2 - tw / 2;
      const ly = win ? Math.min(ye, yt) - 24 : Math.max(ye, ys) + 4;           // label beside the side that was hit
      g.appendChild(el("rect", { x: lx, y: ly, width: tw, height: 18, rx: 4, fill: col, stroke: "none", opacity: 0.92 }));
      const t = el("text", { x: lx + tw / 2, y: ly + 12.5, fill: "#fff", "font-size": 10.5, "font-weight": 700, "text-anchor": "middle", stroke: "none" });
      t.textContent = txt; g.appendChild(t);
    }
    svg.appendChild(g);
  }

  function drawAnalog(a) {
    const x0 = x(a.start.time), y0 = y(a.start.price);
    if (x0 == null || y0 == null) return;
    const g = el("g", {});
    const pts = (k) => [[x0, y0], ...a.steps.map((s) => [x(s.time), y(s[k])])].filter(([p, q]) => p != null && q != null);
    const band = (lo, hi, fill, o) => {
      const top = pts(hi), bot = pts(lo).reverse();
      if (top.length > 1) g.appendChild(el("polygon", { points: [...top, ...bot].map((q) => q.join(",")).join(" "), fill, "fill-opacity": o, stroke: "none" }));
    };
    band("p5", "p95", "#3b6fd8", 0.10);
    band("p25", "p75", "#3b6fd8", 0.22);
    const line = (k, attrs) => { const p = pts(k); if (p.length > 1) g.appendChild(el("polyline", { points: p.map((q) => q.join(",")).join(" "), fill: "none", ...attrs })); };
    line("rw05", { stroke: "#8a93a6", "stroke-width": 1.3, "stroke-dasharray": "5 4" });
    line("rw95", { stroke: "#8a93a6", "stroke-width": 1.3, "stroke-dasharray": "5 4" });
    line("p50", { stroke: "#2f6bff", "stroke-width": 2.4 });
    g.appendChild(el("line", { x1: x0, x2: x0, y1: 0, y2: svg.clientHeight, stroke: "#d4a017", "stroke-width": 1.2, opacity: 0.8 }));
    g.appendChild(el("circle", { cx: x0, cy: y0, r: 4, fill: "#f2c94c", stroke: "none" }));
    // the call: how many look-alikes ended higher vs lower → ▲ UP / ▼ DOWN / ↔ no clear side
    const end = a.steps[a.steps.length - 1], ex = x(end.time), ey = y(end.p50);
    if (ex != null && ey != null) {
      const up = a.up_share, side = up >= 55 ? "UP" : up <= 45 ? "DOWN" : "FLAT";
      const cs = getComputedStyle(document.getElementById("chart"));
      const col = side === "UP" ? cs.getPropertyValue("--buy").trim() : side === "DOWN" ? cs.getPropertyValue("--sell").trim() : "#6b7280";
      const txt = side === "UP" ? `Look-alikes ▲ UP ${up}%` : side === "DOWN" ? `Look-alikes ▼ DOWN ${100 - up}%` : `Look-alikes ↔ no clear side`;
      const w = txt.length * 7.4 + 16, bx = Math.min(ex - w / 2, svg.clientWidth - w - 4), by = side === "DOWN" ? ey + 14 : ey - 34;
      g.appendChild(el("rect", { x: bx, y: by, width: w, height: 22, rx: 6, fill: col, stroke: "none" }));
      const t = el("text", { x: bx + w / 2, y: by + 15.5, fill: "#fff", "font-size": 13, "font-weight": 800, "text-anchor": "middle", stroke: "none" });
      t.textContent = txt; g.appendChild(t);
    }
    svg.appendChild(g);
  }

  function paintToggles() {
    const on = { "draw-magnet": magnet, "draw-lock": locked, "draw-hide": hidden };
    for (const id in on) document.getElementById(id)?.classList.toggle("on", on[id]);
  }

  let lastTool = (() => { try { return localStorage.getItem("drawLastTool") || "line"; } catch { return "line"; } })();
  function setTool(t) {
    tool = tool === t ? null : t;
    if (tool) { lastTool = tool; try { localStorage.setItem("drawLastTool", tool); } catch {} }
    // the tool that the Shift key switches on / off gets a thin outline
    document.querySelectorAll("#draw-tools [data-tool]").forEach((b) => b.classList.toggle("armed", !tool && b.dataset.tool === lastTool));
    document.querySelectorAll("#draw-tools [data-tool]").forEach((b) => b.classList.toggle("on", b.dataset.tool === tool));
    const cur = document.getElementById("draw-cursor"); if (cur) cur.classList.toggle("on", !tool);
    svg.style.pointerEvents = tool ? "auto" : "none";            // when no tool: the chart scrolls/zooms as normal
    svg.style.cursor = tool ? "crosshair" : "default";
  }

  function init() {
    const host = document.getElementById("chart");
    if (!host || svg) return;
    host.style.position = "relative";
    svg = el("svg", { class: "draw-layer" });
    host.appendChild(svg);
    load();
    svg.addEventListener("pointerdown", (e) => {
      if (!tool) return;
      const r = svg.getBoundingClientRect();
      const p = toPoint(e.clientX - r.left, e.clientY - r.top);
      if (p.time == null || p.price == null) return;
      measure = null;
      if (hidden) { hidden = false; setFlag("drawHidden", false); paintToggles(); }      // drawing again shows the drawings
      if (tool === "hline") { drawings.push({ type: "hline", a: p }); save(); render(); return; }
      if (tool === "text") {
        const txt = (prompt("Text to put on the chart:") || "").trim();
        if (txt) { drawings.push({ type: "text", a: p, text: txt.slice(0, 80) }); save(); }
        setTool("text"); render(); return;
      }
      draft = tool === "long" || tool === "short" ? { type: "pos", side: tool, a: p, b: p } : { type: tool, a: p, b: p };
      svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener("pointermove", (e) => {
      if (!draft) return;
      const r = svg.getBoundingClientRect();
      const p = toPoint(e.clientX - r.left, e.clientY - r.top);
      if (p.time != null && p.price != null) {
        if (draft.side) {                                   // buy: stop always below the entry · sell: always above
          const gap = Math.abs(p.price - draft.a.price);
          p.price = draft.a.price + (draft.side === "short" ? gap : -gap);
        }
        draft.b = p; render();
      }
    });
    svg.addEventListener("pointerup", () => {
      if (!draft) return;
      if (draft.type === "measure") { measure = draft; draft = null; render(); return; }
      if (draft.type === "pos") {                           // target starts at 1:2; drag its handle to change it
        if (Math.abs(y(draft.b.price) - y(draft.a.price)) < 4) {      // just a click: start with a normal-sized box
          const H = svg.clientHeight || 400;
          const gap = Math.abs(candleSeries.coordinateToPrice(0) - candleSeries.coordinateToPrice(H)) * 0.08;
          if (!(gap > 0)) { draft = null; render(); return; }
          draft.b = { time: draft.a.time + 20 * tfSec(), price: draft.a.price + (draft.side === "short" ? gap : -gap) };
        }
        const risk = draft.b.price - draft.a.price;
        delete draft.side;
        draft.t = draft.a.price - 2 * risk;
        draft.amt = posAmount();
        if (Math.abs(x(draft.b.time) - x(draft.a.time)) < 40) draft.b = { ...draft.b, time: draft.a.time + 20 * tfSec() };
      }
      drawings.push(draft); draft = null; save(); render();
    });
    document.querySelectorAll("#draw-tools [data-tool]").forEach((b) => b.addEventListener("click", () => setTool(b.dataset.tool)));
    document.getElementById("draw-cursor")?.addEventListener("click", () => { if (tool) setTool(tool); measure = null; render(); });
    const toggles = { "draw-magnet": () => { magnet = !magnet; setFlag("drawMagnet", magnet); },
                      "draw-lock": () => { locked = !locked; setFlag("drawLocked", locked); },
                      "draw-hide": () => { hidden = !hidden; setFlag("drawHidden", hidden); } };
    for (const id in toggles) document.getElementById(id)?.addEventListener("click", () => { toggles[id](); paintToggles(); render(); });
    paintToggles();
    document.getElementById("draw-cursor")?.classList.add("on");
    document.querySelectorAll("#draw-tools [data-tool]").forEach((b) => b.classList.toggle("armed", b.dataset.tool === lastTool));
    const pb = document.getElementById("draw-patterns");
    const paintPb = () => pb.classList.toggle("on", showPatterns);
    pb.addEventListener("click", () => { showPatterns = !showPatterns; try { localStorage.setItem("showPatterns", showPatterns ? "1" : "0"); } catch {} paintPb(); render(); });
    paintPb();
    document.getElementById("draw-undo").addEventListener("click", () => { if (!locked) { drawings.pop(); save(); render(); } });
    document.getElementById("draw-clear").addEventListener("click", () => {
      if (!locked && drawings.length && confirm("Remove all drawings on this market?")) { drawings = []; save(); render(); }
    });
    // ⇧ Shift (pressed on its own) switches the last drawing tool ON, Shift again switches it OFF → the chart slides again
    let shiftAlone = false;
    const typing = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName || "") || e.target?.isContentEditable;
    document.addEventListener("keydown", (e) => { shiftAlone = e.key === "Shift" && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey && !typing(e) ? true : (e.key === "Shift" ? shiftAlone : false); });
    document.addEventListener("keyup", (e) => {
      if (e.key !== "Shift" || !shiftAlone) return;
      shiftAlone = false;
      if (document.body.dataset.tab && document.body.dataset.tab !== "trade") return;
      draft = null; setTool(tool || lastTool); render();
    });
    window.addEventListener("blur", () => { shiftAlone = false; });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") { draft = null; measure = null; if (tool) setTool(tool); render(); } });
    setInterval(render, 150);                                     // follow zoom / scroll / new candles
  }

  // the levels you drew, for your strategies: [price] for a horizontal level, [t1, p1, t2, p2] for a line
  const lines = () => drawings.flatMap((x) => x.type === "hline" ? [[x.a.price]]
    : x.type === "line" ? [[Math.round(x.a.time), x.a.price, Math.round(x.b.time), x.b.price]]
    : x.type === "rect" ? [[Math.max(x.a.price, x.b.price)], [Math.min(x.a.price, x.b.price)]]       // a zone: its top and bottom
    : []);
  window.TradyDraw = { init, lines, reload: () => { load(); render(); }, render, setPatterns: (p, f) => { patterns = p || []; forming = f || []; render(); },
    setPlan: (p) => { plan = p || null; render(); },
    setAnalog: (a) => { analog = a || null; render(); },
    setZones: (z, r) => { autoZones = z || []; autoRanges = r || []; render(); },
    setBoxes: (b) => { boxes = b || []; render(); } };
})();
