// The viewport stores the top-left corner in fractions of the full map.
// Resizing a panel never resizes a tile selection or changes its coordinates.
class MapViewport {
  constructor(canvas, redraw, onPick, personal = false) {
    this.canvas = canvas;
    this.redraw = redraw;
    this.onPick = onPick;
    this.personal = personal;
    this.tools = document.getElementById("map-tools").content.firstElementChild.cloneNode(true);
    (canvas.closest(".map-stage") || canvas.parentElement).before(this.tools);
    this.find = selector => this.tools.querySelector(selector);
    this.layer = this.find("[data-layer]");
    this.track = this.find("[data-track]");
    this.info = this.find(".overlay-info");
    this.readout = this.find(".map-readout");
    this.find("[data-in]").onclick = () => this.zoomBy(2);
    this.find("[data-out]").onclick = () => this.zoomBy(.5);
    this.find("[data-fit]").onclick = () => this.fit();
    if (personal) {
      // Agent maps never request or render observer overlays.
      this.layer.remove();
      this.track.remove();
    } else {
      this.layer.onchange = () => {
        this.clearHeat();
        this.sync(this.data, this.seq);
        this.redraw();
      };
      this.track.onchange = () => {
        this.tile = null;
        this.follow();
        this.describe();
        if (this.tile && this.zoom === 1) this.zoomBy(2);
        this.onPick?.(this.tile);
        this.redraw();
      };
    }
    this.reset();
    canvas.tabIndex = 0;
    canvas.addEventListener("keydown", event => this.key(event));
    canvas.addEventListener("pointerdown", event => {
      if (!this.data || event.button !== 0 || !event.isPrimary) return;
      canvas.focus({preventScroll: true});
      canvas.setPointerCapture(event.pointerId);
      this.drag = {id: event.pointerId, x: event.clientX, y: event.clientY, left: this.left, top: this.top};
    });
    canvas.addEventListener("pointermove", event => {
      const d = this.drag;
      if (!d || d.id !== event.pointerId) return;
      const x = event.clientX - d.x, y = event.clientY - d.y;
      if (!d.moved && Math.hypot(x, y) < 5) return;
      d.moved = true;
      if (this.zoom === 1) return;
      this.track.value = "";
      this.pan(d.left - x / (canvas.clientWidth * this.zoom), d.top - y / (canvas.clientHeight * this.zoom));
      if (!this.pending) this.pending = requestAnimationFrame(() => {
        this.pending = null;
        this.redraw();
      });
    });
    canvas.addEventListener("lostpointercapture", () => { this.drag = null; });
    canvas.addEventListener("pointerup", event => {
      const d = this.drag;
      if (!d || d.id !== event.pointerId) return;
      this.drag = null;
      if (d.moved) return;
      const rect = canvas.getBoundingClientRect();
      const x = this.left + (event.clientX - rect.left) / (rect.width * this.zoom);
      const y = this.top + (event.clientY - rect.top) / (rect.height * this.zoom);
      this.pick(this.point(x, y), true);
    });
  }

  reset() {
    this.drag = this.data = this.tile = null;
    this.layer.value = this.track.value = "";
    this.readout.hidden = this.info.hidden = true;
    this.clearHeat();
    this.zoom = 1;
    this.pan(0, 0);
    this.buttons();
  }

  buttons() {
    this.find("[data-zoom]").textContent = this.zoom + "×";
    this.find("[data-out]").disabled = this.zoom === 1;
    this.find("[data-in]").disabled = this.zoom === 16;
    this.canvas.classList.toggle("zoomed", this.zoom > 1);
  }

  pan(x, y) {
    const bound = n => Math.max(0, Math.min(n, 1 - 1 / this.zoom));
    this.left = bound(x);
    this.top = bound(y);
  }

  point(x, y) {
    const {width, height, origin = [0, 0]} = this.data;
    return [origin[0] + Math.min(width - 1, Math.max(0, Math.floor(x * width))),
      origin[1] + Math.min(height - 1, Math.max(0, Math.floor(y * height)))];
  }

  reveal(tile, center = false) {
    if (!this.data || !tile) return;
    const {width, height, origin = [0, 0]} = this.data;
    const x = (tile[0] - origin[0] + .5) / width;
    const y = (tile[1] - origin[1] + .5) / height;
    const span = 1 / this.zoom;
    if (center || x < this.left || y < this.top || x >= this.left + span || y >= this.top + span) {
      this.pan(x - span / 2, y - span / 2);
    }
  }

  zoomBy(factor) {
    const z = Math.min(16, Math.max(1, this.zoom * factor));
    const offset = .5 / this.zoom - .5 / z;
    this.zoom = z;
    this.pan(this.left + offset, this.top + offset);
    this.reveal(this.tile || this.data?.map?.position, true);
    this.buttons();
    this.redraw();
  }

  fit() {
    this.zoom = 1;
    this.pan(0, 0);
    this.buttons();
    this.redraw();
  }

  pick(tile, pointer = false) {
    this.track.value = "";
    this.tile = tile;
    this.reveal(tile);
    if (!this.personal) this.describe();
    this.onPick?.(tile, pointer);
    if (!this.personal) this.redraw();
  }

  key(event) {
    if (!this.data || event.altKey || event.metaKey || event.ctrlKey) return;
    const delta = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
    if (delta) {
      const [dx, dy] = delta;
      if (event.shiftKey) {
        this.track.value = "";
        this.pan(this.left + dx * .25 / this.zoom, this.top + dy * .25 / this.zoom);
        this.redraw();
      } else {
        const {width, height, origin = [0, 0]} = this.data;
        const [x, y] = this.tile || this.data.map?.position ||
          this.point(this.left + .5 / this.zoom, this.top + .5 / this.zoom);
        this.pick(this.point((x + dx - origin[0] + .5) / width, (y + dy - origin[1] + .5) / height));
      }
    } else if (event.key === "+" || event.key === "=") this.zoomBy(2);
    else if (event.key === "-") this.zoomBy(.5);
    else if (event.key === "Home") this.fit();
    else if (event.key === "Escape" && this.tile) this.pick(null);
    else return;
    event.preventDefault();
  }

  follow() {
    const agent = this.data.agents.find(a => a.id === this.track.value);
    if (!agent) return;
    this.tile = [agent.x, agent.y];
    this.reveal(this.tile, true);
  }

  sync(data, seq) {
    this.data = data;
    this.seq = seq;
    const ids = data.agents.map(a => a.id);
    if (this.roster !== ids.join()) {
      this.roster = ids.join();
      const old = this.track.value;
      this.track.replaceChildren(new Option("Free view", ""), ...ids.map(a => new Option("Follow @" + a, a)));
      if (ids.includes(old)) this.track.value = old;
      else if (old) this.tile = null;
      this.track.disabled = !ids.length;
    }
    this.follow();
    this.layer.disabled = !data.id;
    this.info.hidden = !this.layer.value;
    if (this.layer.value === "activity") this.loadHeat();
    if (this.layer.value === "contacts") {
      const pairs = data.agents.reduce((n, a) => n + a.contacts.length, 0) / 2;
      this.info.textContent = pairs + " known contact pairs · Lines connect current positions";
    }
    this.describe();
  }

  describe() {
    this.readout.hidden = !this.tile;
    if (!this.tile) return;
    const s = this.data, [x, y] = this.tile;
    const here = item => item.x === x && item.y === y;
    const value = valueAt(x, y, s.seed);
    const parts = ["(" + x + ", " + y + ")", value < -1.05 ? "Marsh" : value < .25 ? "Meadow" :
      value < 1.27 ? "Woodland" : "Ridge"];
    const agents = s.agents.filter(here).map(a => "@" + a.id);
    if (agents.length) parts.push(agents.join(", "));
    const marks = s.marks.filter(here).length;
    if (marks) parts.push(marks + (marks === 1 ? " mark" : " marks"));
    if (s.environment) {
      const site = siteAt(s.environment, x, y, s.width);
      parts.push(materialText(site));
      if (site.structure) parts.push(site.structure + " by @" + site.owner);
    }
    if (this.heat) parts.push((this.heat.tiles.find(t => t[0] === x && t[1] === y)?.[2] || 0) + " observations");
    const text = parts.join(" · ");
    if (this.readout.textContent !== text) this.readout.textContent = text;
  }

  clearHeat() {
    clearTimeout(this.timer);
    this.timer = this.heat = this.loaded = null;
    this.controller?.abort();
    this.controller = null;
  }

  loadHeat() {
    if (!this.seq || this.loaded === this.seq) return;
    if (this.canvas.id !== "map") this.clearHeat();
    if (this.timer || this.controller) return;
    if (!this.heat) this.info.textContent = "Reading recent observations…";
    this.timer = setTimeout(async () => {
      this.timer = null;
      const controller = this.controller = new AbortController();
      const seq = this.seq;
      try {
        const heat = await api("/api/runs/" + this.data.id + "/activity?through=" + seq, undefined, controller.signal);
        if (controller.signal.aborted) return;
        this.loaded = seq;
        this.heat = heat;
        this.info.textContent = heat.attempts + " observations in the last " + heat.scanned
          + " events · Brighter tiles have more attempts, including retries";
        this.describe();
        this.redraw();
      } catch (error) {
        if (!controller.signal.aborted) this.info.textContent = error.message;
      } finally {
        if (!controller.signal.aborted) {
          this.controller = null;
          if (seq !== this.seq) this.loadHeat();
        }
      }
    }, this.heat ? 800 : 0);
  }

  overlay(ctx, dx, dy, dpr) {
    if (this.heat) {
      ctx.fillStyle = "#0b1527a3";
      ctx.fillRect(0, 0, dx * this.data.width, dy * this.data.height);
      const max = Math.max(1, ...this.heat.tiles.map(t => t[2]));
      for (const [x, y, count] of this.heat.tiles) {
        const weight = Math.sqrt(count / max);
        ctx.fillStyle = "hsl(" + (185 - 144 * weight) + " 87% " + (43 + 30 * weight) + "%)";
        ctx.fillRect(x * dx, y * dy, Math.max(dx, dpr * 2), Math.max(dy, dpr * 2));
      }
    } else if (this.layer.value === "contacts") {
      const byId = new Map(this.data.agents.map(a => [a.id, a]));
      ctx.lineWidth = 1.6 * dpr;
      ctx.strokeStyle = "#fff1bfca";
      for (const a of this.data.agents) {
        for (const id of a.contacts) {
          const b = byId.get(id);
          if (!b || id <= a.id) continue;
          ctx.beginPath();
          ctx.moveTo((a.x + .5) * dx, (a.y + .5) * dy);
          ctx.lineTo((b.x + .5) * dx, (b.y + .5) * dy);
          ctx.stroke();
        }
      }
    }
  }
}
