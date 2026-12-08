/* CV-algo site: live homography scene, in-browser photo measurement, accuracy chart.
 * The geometry mirrors src/cv_algo/geometry.py: a 4-point homography from the
 * marker corners maps image pixels to millimetres on the marker's plane. */
(() => {
  "use strict";
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SVGNS = "http://www.w3.org/2000/svg";

  // ------------------------------------------------------------------ math
  function solve(A, b) {               // Gaussian elimination, partial pivoting
    const n = b.length;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-12) return null;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = M[r][n];
      for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
      x[r] = s / M[r][r];
    }
    return x;
  }

  // Homography src -> dst from exactly 4 correspondences (h33 = 1). Null if degenerate.
  function homography(src, dst) {
    const A = [], b = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
    }
    const h = solve(A, b);
    if (!h || h.some((v) => !Number.isFinite(v))) return null;
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  }

  function apply(H, p) {
    const w = H[2][0] * p[0] + H[2][1] * p[1] + H[2][2];
    return [(H[0][0] * p[0] + H[0][1] * p[1] + H[0][2]) / w, (H[1][0] * p[0] + H[1][1] * p[1] + H[1][2]) / w];
  }
  const wOf = (H, p) => H[2][0] * p[0] + H[2][1] * p[1] + H[2][2];

  function inv3(m) {
    const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
            [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
            [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
  }
  const mul3 = (X, Y) => X.map((r) => [0, 1, 2].map((j) => r[0] * Y[0][j] + r[1] * Y[1][j] + r[2] * Y[2][j]));
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const area = (P) => Math.abs(P.reduce((s, p, i) => { const q = P[(i + 1) % P.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
  function convex(P) {
    let sign = 0;
    for (let i = 0; i < P.length; i++) {
      const a = P[i], b = P[(i + 1) % P.length], c = P[(i + 2) % P.length];
      const cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
      if (Math.abs(cr) < 1e-9) return false;
      if (!sign) sign = Math.sign(cr); else if (Math.sign(cr) !== sign) return false;
    }
    return true;
  }
  // Order 4 points clockwise on screen, starting at the visually top-left one.
  function orderQuad(P) {
    const cx = P.reduce((s, p) => s + p[0], 0) / 4, cy = P.reduce((s, p) => s + p[1], 0) / 4;
    const s = [...P].sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
    let k = 0;
    s.forEach((p, i) => { if (p[0] + p[1] < s[k][0] + s[k][1]) k = i; });
    return [...s.slice(k), ...s.slice(0, k)];
  }
  const fmt = (v, d = 1) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

  // ------------------------------------------------------------------ live scene
  const MARKER_BITS = [[0, 0, 0, 0, 0, 0], [0, 1, 0, 1, 1, 0], [0, 0, 1, 0, 1, 0],
                       [0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0]]; // DICT_4X4_50 id 0, 1 = white
  const CARD = { cx: 118, cy: 30, w: 85.6, h: 53.98, ang: 8 * Math.PI / 180 };
  const S = 50; // marker side, mm

  function cardCorners() {
    const c = Math.cos(CARD.ang), s = Math.sin(CARD.ang);
    return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => {
      const x = u * CARD.w / 2, y = v * CARD.h / 2;
      return [CARD.cx + x * c - y * s, CARD.cy + x * s + y * c];
    });
  }
  function cardLocal(x, y) {
    const c = Math.cos(CARD.ang), s = Math.sin(CARD.ang);
    return [CARD.cx + x * c - y * s, CARD.cy + x * s + y * c];
  }

  // Pinhole camera looking at the plane Z = 0 (same model as synthetic.py).
  function cameraH(pitchDeg, yawDeg) {
    const f = 1080, cx = 450, cy = 300, D = 440, look = [62, 22];
    const p = pitchDeg * Math.PI / 180, y = yawDeg * Math.PI / 180;
    const Rx = [[1, 0, 0], [0, Math.cos(p), -Math.sin(p)], [0, Math.sin(p), Math.cos(p)]];
    const Ry = [[Math.cos(y), 0, Math.sin(y)], [0, 1, 0], [-Math.sin(y), 0, Math.cos(y)]];
    const R = mul3(Rx, Ry);
    const t = [0, 1, 2].map((i) => (i === 2 ? D : 0) - (R[i][0] * look[0] + R[i][1] * look[1]));
    const K = [[f, 0, cx], [0, f, cy], [0, 0, 1]];
    const M = [[R[0][0], R[0][1], t[0]], [R[1][0], R[1][1], t[1]], [R[2][0], R[2][1], t[2]]];
    const H = mul3(K, M);
    return H.map((r) => r.map((v) => v / H[2][2]));
  }

  const scene = document.getElementById("scene");
  if (scene) initScene();

  function initScene() {
    const g = (id) => document.getElementById(id);
    const tilt = g("tilt"), turn = g("turn");
    const state = { pitch: +tilt.value, yaw: +turn.value, handles: cardCorners(), H: null, Hinv: null };

    const el = (tag, attrs, parent) => {
      const n = document.createElementNS(SVGNS, tag);
      for (const k in attrs) n.setAttribute(k, attrs[k]);
      if (parent) parent.appendChild(n);
      return n;
    };
    const pts = (P) => P.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ");
    const clear = (n) => { while (n.firstChild) n.removeChild(n.firstChild); };

    // Draw a plane segment, clipped where it would cross the camera's vanishing line.
    function segment(a, b, cls, parent) {
      const H = state.H, eps = 0.25;
      let wa = wOf(H, a), wb = wOf(H, b);
      if (wa < eps && wb < eps) return;
      if (wa < eps) { const t = (eps - wa) / (wb - wa); a = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]; }
      if (wb < eps) { const t = (eps - wb) / (wa - wb); b = [b[0] + t * (a[0] - b[0]), b[1] + t * (a[1] - b[1])]; }
      const p = apply(H, a), q = apply(H, b);
      el("line", { x1: p[0].toFixed(1), y1: p[1].toFixed(1), x2: q[0].toFixed(1), y2: q[1].toFixed(1), class: cls }, parent);
    }

    function drawStatic() {
      const H = state.H;
      const gg = g("g-grid"); clear(gg);
      for (let x = -400; x <= 560; x += 10) segment([x, -320], [x, 420], x % 50 === 0 ? "sc-grid-major" : "sc-grid", gg);
      for (let y = -320; y <= 420; y += 10) segment([-400, y], [560, y], y % 50 === 0 ? "sc-grid-major" : "sc-grid", gg);

      const gp = g("g-paper"); clear(gp);
      el("polygon", { points: pts([[-45, -45], [45, -45], [45, 45], [-45, 45]].map((p) => apply(H, p))), class: "sc-paper" }, gp);

      const gm = g("g-marker"); clear(gm);
      const m = S / 6, o = -S / 2;
      el("polygon", { points: pts([[o, o], [-o, o], [-o, -o], [o, -o]].map((p) => apply(H, p))), fill: "#121a17" }, gm);
      MARKER_BITS.forEach((row, i) => row.forEach((bit, j) => {
        if (!bit) return;
        const x = o + j * m, y = o + i * m;
        el("polygon", { points: pts([[x, y], [x + m, y], [x + m, y + m], [x, y + m]].map((p) => apply(H, p))), fill: "#f7f7f2" }, gm);
      }));
      el("polygon", { points: pts(markerImg()), class: "sc-marker-outline" }, gm);

      const gc = g("g-card"); clear(gc);
      el("polygon", { points: pts(cardCorners().map((p) => apply(H, p))), class: "sc-card", rx: 4 }, gc);
      const chip = [[-34, -9], [-22, -9], [-22, 0], [-34, 0]].map(([x, y]) => apply(H, cardLocal(x, y)));
      el("polygon", { points: pts(chip), fill: "#d8b55a" }, gc);
      [[-34, 12, 40], [-34, 18, 26]].forEach(([x, y, w]) => {
        el("polygon", { points: pts([[x, y], [x + w, y], [x + w, y + 2.4], [x, y + 2.4]].map(([a, b]) => apply(H, cardLocal(a, b)))), class: "sc-card-stripe" }, gc);
      });
    }

    const markerPlane = [[-S / 2, -S / 2], [S / 2, -S / 2], [S / 2, S / 2], [-S / 2, S / 2]];
    const markerImg = () => markerPlane.map((p) => apply(state.H, p));

    // Handles
    const gh = g("g-handles");
    const handleEls = state.handles.map((_, i) => {
      const h = el("g", { class: "handle", tabindex: "0", role: "button",
        "aria-label": `Card corner ${i + 1}. Drag, or use the arrow keys to move it.` }, gh);
      el("circle", { r: 22, class: "h-hit" }, h);
      el("circle", { r: 11, class: "h-ring" }, h);
      el("circle", { r: 3.5, class: "h-dot" }, h);
      const t = el("text", { class: "h-num", x: 14, y: -12 }, h);
      t.textContent = String(i + 1);
      return h;
    });

    function svgPoint(evt) {
      const p = scene.createSVGPoint();
      p.x = evt.clientX; p.y = evt.clientY;
      const q = p.matrixTransform(scene.getScreenCTM().inverse());
      return [q.x, q.y];
    }
    const clampPlane = ([x, y]) => [Math.max(-200, Math.min(330, x)), Math.max(-160, Math.min(220, y))];

    handleEls.forEach((h, i) => {
      h.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        h.setPointerCapture(e.pointerId);
        h.focus({ preventScroll: true });
        const move = (ev) => {
          const ip = svgPoint(ev);
          if (wOf(state.Hinv, ip) <= 0) return;
          state.handles[i] = clampPlane(apply(state.Hinv, ip));
          update();
        };
        const up = () => { h.removeEventListener("pointermove", move); h.removeEventListener("pointerup", up); h.removeEventListener("pointercancel", up); };
        h.addEventListener("pointermove", move);
        h.addEventListener("pointerup", up);
        h.addEventListener("pointercancel", up);
      });
      h.addEventListener("keydown", (e) => {
        const step = e.shiftKey ? 5 : 1;
        const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
        if (!d) return;
        e.preventDefault();
        // Move along the image axes, expressed on the plane.
        const ip = apply(state.H, state.handles[i]);
        state.handles[i] = clampPlane(apply(state.Hinv, [ip[0] + d[0] * 2, ip[1] + d[1] * 2]));
        update();
      });
    });

    function dimension(a, b, label, parent, centroid) {
      // Dimension line offset outward from edge a-b, with extension lines.
      const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
      let nx = -(b[1] - a[1]), ny = b[0] - a[0];
      const L = Math.hypot(nx, ny) || 1; nx /= L; ny /= L;
      if ((mx - centroid[0]) * nx + (my - centroid[1]) * ny < 0) { nx = -nx; ny = -ny; }
      const off = 26;
      const A = [a[0] + nx * off, a[1] + ny * off], B = [b[0] + nx * off, b[1] + ny * off];
      el("line", { x1: a[0] + nx * 6, y1: a[1] + ny * 6, x2: a[0] + nx * (off + 6), y2: a[1] + ny * (off + 6), class: "sc-dim-ext" }, parent);
      el("line", { x1: b[0] + nx * 6, y1: b[1] + ny * 6, x2: b[0] + nx * (off + 6), y2: b[1] + ny * (off + 6), class: "sc-dim-ext" }, parent);
      el("line", { x1: A[0], y1: A[1], x2: B[0], y2: B[1], class: "sc-dim", "marker-start": "url(#tick)", "marker-end": "url(#tick)" }, parent);
      const t = el("text", { class: "sc-dim-label", x: (A[0] + B[0]) / 2 + nx * 16, y: (A[1] + B[1]) / 2 + ny * 16 + 6, "text-anchor": "middle" }, parent);
      t.textContent = label;
    }

    function update() {
      const img = state.handles.map((p) => apply(state.H, p));
      // Keep handles at least ~44 CSS px to grab when the scene renders small (phones).
      const k = Math.min(2.6, Math.max(1, 900 / (scene.clientWidth || 900)));
      handleEls.forEach((h, i) => h.setAttribute("transform", `translate(${img[i][0].toFixed(1)},${img[i][1].toFixed(1)}) scale(${k.toFixed(2)})`));

      // Measurement exactly as the app does it: homography from the 4 marker corners.
      const mImg = markerImg();
      const Hm = homography(mImg, [[0, 0], [S, 0], [S, S], [0, S]]);
      const gq = g("g-quad"), gd = g("g-dims"); clear(gq); clear(gd);
      el("polygon", { points: pts(img), class: "sc-quad" }, gq);
      if (!Hm || !convex(img)) {
        g("ro-w").textContent = "--"; g("ro-h").textContent = "--";
        g("ro-area").textContent = "corners must form a convex shape";
        return;
      }
      const P = img.map((p) => apply(Hm, p));
      const s = P.map((p, i) => dist(p, P[(i + 1) % 4]));
      const W = (s[0] + s[2]) / 2, Hh = (s[1] + s[3]) / 2;
      const c = [img.reduce((a, p) => a + p[0], 0) / 4, img.reduce((a, p) => a + p[1], 0) / 4];
      dimension(img[0], img[1], `${fmt(s[0])} mm`, gd, c);
      dimension(img[1], img[2], `${fmt(s[1])} mm`, gd, c);

      // Naive: one pixels-per-mm factor from the marker's mean side length.
      const ppm = mImg.reduce((a, p, i) => a + dist(p, mImg[(i + 1) % 4]), 0) / 4 / S;
      const is = img.map((p, i) => dist(p, img[(i + 1) % 4]));
      const nW = (is[0] + is[2]) / 2 / ppm, nH = (is[1] + is[3]) / 2 / ppm;
      const err = Math.max(Math.abs(nW / W - 1), Math.abs(nH / Hh - 1)) * 100;

      g("ro-w").textContent = fmt(W); g("ro-h").textContent = fmt(Hh);
      g("ro-area").textContent = `area ${fmt(area(P) / 100)} cm²`;
      g("ro-nw").textContent = fmt(nW); g("ro-nh").textContent = fmt(nH);
      const ne = g("ro-nerr");
      ne.textContent = `off by up to ${fmt(err)} %`;
      ne.classList.toggle("ok", err < 1);

      const sides = mImg.map((p, i) => dist(p, mImg[(i + 1) % 4]));
      const ratio = Math.min(...sides) / Math.max(...sides);
      const st = g("scene-status");
      if (ratio < 0.6) { st.textContent = "Strong perspective: view more head-on"; st.classList.add("warn"); }
      else { st.textContent = `Marker id 0 found, ${Math.round(Math.min(...sides))} px wide`; st.classList.remove("warn"); }
    }

    function setCamera(p, y) {
      state.pitch = p; state.yaw = y;
      state.H = cameraH(p, y);
      state.Hinv = inv3(state.H);
      g("tilt-out").textContent = `${Math.round(p)}°`;
      g("turn-out").textContent = `${Math.round(y)}°`;
      drawStatic();
      update();
    }

    tilt.addEventListener("input", () => setCamera(+tilt.value, +turn.value));
    turn.addEventListener("input", () => setCamera(+tilt.value, +turn.value));
    g("snap").addEventListener("click", () => { state.handles = cardCorners(); update(); });
    window.addEventListener("resize", update);

    // One orchestrated moment: the camera eases from head-on to the default tilt.
    const target = [+tilt.value, +turn.value];
    if (reduceMotion) { setCamera(...target); return; }
    const t0 = performance.now(), dur = 1600;
    setCamera(0, 0);
    const step = (now) => {
      const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      setCamera(target[0] * e, target[1] * e);
      if (k < 1) requestAnimationFrame(step);
    };
    setTimeout(() => requestAnimationFrame(step), 350);
  }

  // ------------------------------------------------------------------ photo tool
  const canvas = document.getElementById("tool-canvas");
  if (canvas) initTool();

  function initTool() {
    const ctx = canvas.getContext("2d");
    const loupe = document.getElementById("loupe");
    const lctx = loupe.getContext("2d");
    const stepEl = document.getElementById("tool-step");
    const resEl = document.getElementById("tool-result");
    const sizeEl = document.getElementById("tool-size");
    const SAMPLE = {
      src: "assets/sample-scene.jpg",
      marker: [[401.0, 240.6], [519.6, 233.3], [521.1, 335.0], [409.2, 344.7]],
      obj: [[631.5, 203.1], [809.4, 205.4], [787.9, 309.7], [618.8, 312.9]],
    };
    const st = { img: null, marker: [], obj: [], mode: "rect", drag: null, sample: false };
    const need = () => (st.mode === "rect" ? 4 : 2);

    function loadImage(src, preset) {
      const im = new Image();
      im.onload = () => {
        st.img = im;
        canvas.width = im.naturalWidth; canvas.height = im.naturalHeight;
        st.marker = preset ? preset.marker.map((p) => [...p]) : [];
        st.obj = preset ? preset.obj.map((p) => [...p]) : [];
        st.sample = !!preset;
        if (preset) { st.mode = "rect"; document.querySelector('input[name="tmode"][value="rect"]').checked = true; sizeEl.value = 50; }
        render();
      };
      im.onerror = () => { stepEl.textContent = "That file couldn't be opened as an image. Try a JPEG or PNG."; };
      im.src = src;
    }

    const scale = () => canvas.width / canvas.getBoundingClientRect().width; // image px per CSS px
    function toImg(e) {
      const r = canvas.getBoundingClientRect();
      return [(e.clientX - r.left) * canvas.width / r.width, (e.clientY - r.top) * canvas.height / r.height];
    }
    function nearest(p) {
      const tol = (matchMedia("(pointer: coarse)").matches ? 24 : 14) * scale();
      let best = null, bd = tol;
      [["marker", st.marker], ["obj", st.obj]].forEach(([k, arr]) => arr.forEach((q, i) => {
        const d = dist(p, q); if (d < bd) { bd = d; best = { arr: k, i }; }
      }));
      return best;
    }

    canvas.addEventListener("pointerdown", (e) => {
      if (!st.img) return;
      e.preventDefault();
      canvas.setPointerCapture(e.pointerId);
      const p = toImg(e);
      const hit = nearest(p);
      if (hit) st.drag = hit;
      else {
        if (st.marker.length < 4) { st.marker.push(p); st.drag = { arr: "marker", i: st.marker.length - 1 }; }
        else {
          if (st.obj.length >= need()) st.obj = [];
          st.obj.push(p); st.drag = { arr: "obj", i: st.obj.length - 1 };
        }
      }
      showLoupe(p, e);
      render();
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!st.drag) return;
      const p = toImg(e);
      p[0] = Math.max(0, Math.min(canvas.width, p[0])); p[1] = Math.max(0, Math.min(canvas.height, p[1]));
      st[st.drag.arr][st.drag.i] = p;
      showLoupe(p, e);
      render();
    });
    const end = () => { st.drag = null; loupe.classList.remove("on"); };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);

    function showLoupe(p, e) {
      const r = canvas.getBoundingClientRect();
      const left = e.clientX - r.left < r.width / 2;
      loupe.style.left = left ? "auto" : "12px";
      loupe.style.right = left ? "12px" : "auto";
      loupe.classList.add("on");
      const z = 4, sz = 160, src = sz / z;
      lctx.imageSmoothingEnabled = false;
      lctx.fillStyle = "#000"; lctx.fillRect(0, 0, sz, sz);
      lctx.drawImage(canvas, p[0] - src / 2, p[1] - src / 2, src, src, 0, 0, sz, sz);
      lctx.strokeStyle = "#f4c431"; lctx.lineWidth = 1.5;
      lctx.beginPath(); lctx.moveTo(sz / 2, 0); lctx.lineTo(sz / 2, sz); lctx.moveTo(0, sz / 2); lctx.lineTo(sz, sz / 2); lctx.stroke();
    }

    function drawPoly(P, stroke, fill, close) {
      if (P.length < 2) return;
      ctx.beginPath(); ctx.moveTo(...P[0]); P.slice(1).forEach((p) => ctx.lineTo(...p));
      if (close) { ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } }
      ctx.strokeStyle = stroke; ctx.stroke();
    }
    function drawPts(P, color, k) {
      P.forEach((p, i) => {
        ctx.beginPath(); ctx.arc(p[0], p[1], 6 * k, 0, Math.PI * 2);
        ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 2 * k; ctx.strokeStyle = "#0e2a22"; ctx.stroke();
        ctx.font = `700 ${15 * k}px "Barlow Condensed", sans-serif`;
        ctx.lineWidth = 4 * k; ctx.strokeStyle = "#0e2a22"; ctx.strokeText(String(i + 1), p[0] + 9 * k, p[1] - 9 * k);
        ctx.fillText(String(i + 1), p[0] + 9 * k, p[1] - 9 * k);
      });
    }

    function compute() {
      if (st.marker.length < 4) return { step: `Click corner ${st.marker.length + 1} of 4 on the printed marker, going around it.` };
      const size = parseFloat(sizeEl.value);
      if (!(size > 0)) return { step: "Enter the printed marker size in millimetres.", error: true };
      const m = orderQuad(st.marker);
      if (!convex(m)) return { step: "The marker corners don't form a convex square. Drag a point or undo it.", error: true };
      const H = homography(m, [[0, 0], [size, 0], [size, size], [0, size]]);
      if (!H) return { step: "Those marker corners are degenerate. Click four distinct corners.", error: true };
      const n = need();
      if (st.obj.length < n) {
        const what = st.mode === "rect" ? "corner" : "point";
        return { step: `Marker set. Now click ${what} ${st.obj.length + 1} of ${n} on the object.` };
      }
      if (st.mode === "dist") {
        const a = apply(H, st.obj[0]), b = apply(H, st.obj[1]);
        return { step: "Measured. Drag any point to refine it.", dist: dist(a, b) };
      }
      const q = orderQuad(st.obj);
      if (!convex(q)) return { step: "The object corners don't form a convex shape. Drag a point or undo it.", error: true };
      const P = q.map((p) => apply(H, p));
      const s = P.map((p, i) => dist(p, P[(i + 1) % 4]));
      return { step: "Measured. Drag any point to refine it.", w: (s[0] + s[2]) / 2, h: (s[1] + s[3]) / 2, a: area(P), sides: s };
    }

    function render() {
      if (!st.img) return;
      const k = Math.max(1, canvas.width / 900);
      ctx.drawImage(st.img, 0, 0);
      ctx.lineWidth = 2.5 * k;
      drawPoly(st.marker, "#43d18b", "rgba(67,209,139,.12)", st.marker.length === 4);
      drawPoly(st.obj, "#f4c431", "rgba(244,196,49,.16)", st.mode === "rect" && st.obj.length === 4);
      drawPts(st.marker, "#43d18b", k);
      drawPts(st.obj, "#f4c431", k);

      const r = compute();
      stepEl.textContent = r.step;
      if (r.dist !== undefined) {
        resEl.innerHTML = `<div class="big">${fmt(r.dist)} <small>mm</small></div><div class="sub">${fmt(r.dist / 10, 2)} cm straight-line distance</div>`;
      } else if (r.w !== undefined) {
        const truth = st.sample ? `<div class="sub">The sample card is 85.60 × 53.98 mm.</div>` : "";
        resEl.innerHTML = `<div class="big">${fmt(r.w)} × ${fmt(r.h)} <small>mm</small></div>
          <div class="sub">${fmt(r.w / 10, 2)} × ${fmt(r.h / 10, 2)} cm, area ${fmt(r.a / 100, 2)} cm²</div>
          <div class="sub">Sides: ${r.sides.map((v) => fmt(v)).join(", ")} mm</div>${truth}`;
      } else {
        resEl.innerHTML = r.error ? `<p class="err">${r.step}</p>` : "";
      }
      document.getElementById("tool-undo").disabled = !(st.marker.length || st.obj.length);
    }

    document.querySelectorAll('input[name="tmode"]').forEach((r) => r.addEventListener("change", () => {
      st.mode = r.value; st.obj = []; render();
    }));
    sizeEl.addEventListener("input", render);
    document.getElementById("tool-undo").addEventListener("click", () => {
      if (st.obj.length) st.obj.pop(); else st.marker.pop();
      render();
    });
    document.getElementById("tool-clear").addEventListener("click", () => { st.marker = []; st.obj = []; st.sample = false; render(); });
    document.getElementById("tool-sample").addEventListener("click", () => loadImage(SAMPLE.src, SAMPLE));
    document.getElementById("tool-file").addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      loadImage(URL.createObjectURL(f), null);
      stepEl.textContent = "Click corner 1 of 4 on the printed marker, going around it.";
    });
    window.addEventListener("resize", render);
    loadImage(SAMPLE.src, SAMPLE);
  }

  // ------------------------------------------------------------------ accuracy chart
  // Held-out synthetic evaluation (examples/evaluate_synthetic.py, 40 scenes per difficulty).
  const DATA = [
    { d: "Ideal", rows: [["Manual, exact corners", 0.030, 0.018, 0.108, 0.201], ["Manual, ±1 px clicks", 0.719, 0.509, 1.818, 4.120], ["Automatic", 0.278, 0.221, 0.770, 1.684]] },
    { d: "Moderate", rows: [["Manual, exact corners", 0.091, 0.054, 0.293, 0.629], ["Manual, ±1 px clicks", 0.973, 0.722, 2.950, 4.953], ["Automatic", 0.386, 0.272, 0.961, 2.106]] },
    { d: "Hard", rows: [["Manual, exact corners", 0.150, 0.115, 0.384, 0.580], ["Manual, ±1 px clicks", 1.049, 0.751, 3.152, 6.067], ["Automatic", 0.499, 0.382, 1.297, 2.492]] },
  ];
  const chartBody = document.getElementById("chart-body");
  if (chartBody) initChart();

  function initChart() {
    const colors = ["var(--s1)", "var(--s2)", "var(--s3)"];
    const W = 640, left = 92, right = 150, barH = 16, gap = 2, groupGap = 30, top = 8;
    const maxX = 1.2, x = (v) => left + (v / maxX) * (W - left - right);
    const groupH = 3 * barH + 2 * gap;
    const Hh = top + DATA.length * groupH + (DATA.length - 1) * groupGap + 34;
    const svg = document.createElementNS(SVGNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${Hh}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Grouped bar chart of mean relative size error by scene difficulty and mode. Full numbers are in the table below.");
    const add = (tag, attrs, parent = svg) => { const n = document.createElementNS(SVGNS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); parent.appendChild(n); return n; };

    const plotBottom = Hh - 30;
    [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
      add("line", { x1: x(v), x2: x(v), y1: top - 4, y2: plotBottom, class: v === 0 ? "c-base" : "c-grid" });
      const t = add("text", { x: x(v), y: plotBottom + 20, "text-anchor": "middle", class: "c-axis" });
      t.textContent = `${v} %`;
    });
    const bars = add("g", { class: "c-bars" });
    const tip = document.getElementById("tip");
    const fig = document.getElementById("chart");

    DATA.forEach((grp, gi) => {
      const gy = top + gi * (groupH + groupGap);
      const lab = add("text", { x: 0, y: gy + groupH / 2 + 6, class: "c-group" });
      lab.textContent = grp.d;
      grp.rows.forEach((r, si) => {
        const y = gy + si * (barH + gap), w = Math.max(2, x(r[1]) - left), rr = Math.min(4, w / 2);
        // Bar anchored to the baseline, 4px rounded data end.
        const d = `M${left},${y} h${w - rr} a${rr},${rr} 0 0 1 ${rr},${rr} v${barH - 2 * rr} a${rr},${rr} 0 0 1 ${-rr},${rr} h${-(w - rr)} Z`;
        const p = add("path", { d, class: "c-bar", fill: colors[si], tabindex: "0",
          "aria-label": `${grp.d}, ${r[0]}: mean ${r[1]} %, median ${r[2]} %, 95th percentile ${r[3]} %, max ${r[4]} %` }, bars);
        const show = () => {
          tip.innerHTML = `<b>${grp.d}, ${r[0]}</b>
            <div class="tip-row"><span>Mean</span><span>${r[1].toFixed(3)} %</span></div>
            <div class="tip-row"><span>Median</span><span>${r[2].toFixed(3)} %</span></div>
            <div class="tip-row"><span>95th percentile</span><span>${r[3].toFixed(3)} %</span></div>
            <div class="tip-row"><span>Worst case</span><span>${r[4].toFixed(3)} %</span></div>`;
          tip.hidden = false;
          const fr = fig.getBoundingClientRect(), br = p.getBoundingClientRect();
          let lx = br.right - fr.left + 10;
          if (lx + 210 > fr.width) lx = Math.max(0, br.left - fr.left - 220);
          tip.style.left = `${lx}px`;
          tip.style.top = `${br.top - fr.top - 30}px`;
        };
        const hide = () => { tip.hidden = true; };
        p.addEventListener("pointerenter", show); p.addEventListener("pointerleave", hide);
        p.addEventListener("focus", show); p.addEventListener("blur", hide);
        if (gi === 0) {  // direct labels on the first group only
          const t = add("text", { x: x(r[1]) + 8, y: y + barH - 4, class: "c-direct" });
          t.textContent = r[0];
        }
      });
    });
    chartBody.appendChild(svg);

    const tb = document.getElementById("chart-tbody");
    DATA.forEach((grp) => grp.rows.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${grp.d}</td><td>${r[0]}</td>${r.slice(1).map((v) => `<td>${v.toFixed(3)}</td>`).join("")}`;
      tb.appendChild(tr);
    }));
  }

  // ------------------------------------------------------------------ copy buttons
  document.querySelectorAll(".copy").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = btn.parentElement.querySelector("code").innerText;
      try {
        await navigator.clipboard.writeText(text);
        btn.textContent = "Copied"; btn.classList.add("done");
      } catch {
        btn.textContent = "Select and copy";
      }
      setTimeout(() => { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1800);
    });
  });
})();
