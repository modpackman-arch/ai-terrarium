// The live map and the archive use the same agent-scoped response. This
// renderer has no need for world terrain, global trails or roster positions.
class PerspectiveView {
  constructor(root, trails = null) {
    root.append(el("perspective-template").content.cloneNode(true));
    this.find = selector => root.querySelector(selector);
    this.canvas = this.find("canvas");
    this.trails = trails;
    this.attempt = this.find("[data-attempt]");
    this.status = this.find(".perspective-status");
    this.content = this.find(".perspective-content");
    this.request = 0;
    this.viewport = new MapViewport(this.canvas, () => this.draw(), tile => this.select(tile), true);
    this.reset();
    this.attempt.onchange = () => this.load(this.attempt.value);
    this.find("[data-back]").onclick = () => this.step(-1);
    this.find("[data-next]").onclick = () => this.step(1);
    this.find("[data-category]").onchange = () => this.history();
    this.find(".map-history").ontoggle = () => this.history();
    this.find(".cognitive-history").ontoggle = () => this.cognition();
    this.find("[data-cognitive-category]").onchange = () => this.cognition();
    this.find("[data-cognitive-filter]").oninput = () => this.cognition();
    this.find("[data-follow]").onclick = () => this.select(null);
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }

  reset() {
    this.viewport.reset();
    this.request++;
    this.agent = this.data = this.tile = this.pinned = this.version = null;
    this.content.hidden = true;
    this.status.textContent = "";
    for (const details of this.content.querySelectorAll("details")) details.open = false;
    this.find("[data-category]").selectedIndex = 0;
    this.find(".map-entries").replaceChildren();
    this.find("[data-cognitive-category]").selectedIndex = 0;
    this.find("[data-cognitive-filter]").value = "";
    this.find(".cognitive-entries").replaceChildren();
    this.attempt.replaceChildren();
  }

  show(run, agent, version) {
    if (run !== this.run || agent !== this.agent) {
      this.reset();
      this.run = run;
      this.agent = agent;
    }
    if (this.pinned || version === this.version) return;
    this.version = version;
    this.load("");
  }

  step(direction) {
    const index = this.attempt.selectedIndex - direction;
    if (this.attempt.options[index]) this.load(this.attempt.options[index].value);
  }

  async load(attempt) {
    const request = ++this.request;
    const switching = this.pinned !== attempt;
    this.pinned = attempt;
    if (switching || !this.data) this.status.textContent = "Loading perspective…";
    try {
      const url = "/api/runs/" + this.run + "/perspective/" + this.agent;
      const data = await api(url + (attempt ? "?attempt=" + attempt : ""));
      if (request !== this.request) return;
      if (!data.observation) {
        this.status.textContent = "No recorded observations for this agent yet.";
        return;
      }
      this.data = data;
      this.viewport.data = data;
      this.status.textContent = "";
      this.content.hidden = false;
      this.canvas.parentElement.style.setProperty("--map-ratio", data.width / data.height);
      const obs = data.observation;
      const latest = data.attempts.at(-1);
      if (this.attempt.options.length !== data.attempts.length + 1) {
        const options = data.attempts.slice().reverse().map(item =>
          new Option("Round " + item.round + " · Attempt " + item.attempt, item.attempt));
        this.attempt.replaceChildren(new Option("Latest · Round " + latest.round, ""), ...options);
      }
      this.attempt.value = attempt;
      this.find("[data-back]").disabled = this.attempt.selectedIndex === this.attempt.options.length - 1;
      this.find("[data-next]").disabled = !attempt;
      const count = (items, name) => items.length + " " + name + (items.length === 1 ? "" : "s");
      this.find(".map-totals").textContent = data.map.tiles.length + " visited · " +
        count(data.map.marks, "mark") + " · " + count(data.map.reports, "report");
      const env = obs.view.environment;
      for (const element of this.content.querySelectorAll("[data-community]")) element.hidden = !obs.view.society;
      showObservedSociety(this.find(".society-history"), obs);
      for (const element of this.content.querySelectorAll("[data-material]")) element.hidden = !env;
      this.find("[data-inventory]").hidden = !env;
      if (env) {
        this.find("[data-inventory]").textContent = [inventoryText(data.map.inventory, env.capacity),
          env.light && "Last observed " + env.light, "Observed range " + env.sight_and_speech_range].filter(Boolean).join(" · ");
      }
      this.find(".model-input > summary").textContent =
        "Decision context · Round " + obs.round + " · Attempt " + obs.attempt;
      const meta = [data.demo ? "Scripted demo · No model request" :
        [obs.provider || "Local", obs.model, obs.mode, obs.reasoning_requested ? "Reasoning requested" : ""].filter(Boolean).join(" · ")];
      meta.push("Observed at (" + obs.view.location.join(", ") + ")");
      if (data.relative) meta.push("Coordinates relative to the starting tile");
      if (!data.spatial_memory) meta.push("Spatial recall off");
      if (!("prompt_suffix" in obs)) meta.push("Older log · Only the recorded observation is available");
      this.find("[data-meta]").textContent = meta.join(" · ");
      const legacy = this.find("[data-legacy]");
      legacy.hidden = !obs.view.inheritance?.length;
      legacy.textContent = legacy.hidden ? "" : "Message from predecessor · " + obs.view.inheritance[0].text;
      this.find("[data-system]").textContent = obs.system ?? "Not recorded";
      this.find("[data-view]").textContent = JSON.stringify(obs.view, null, 2);
      this.find("[data-wire]").hidden = data.demo || !("prompt_suffix" in obs);
      this.find("[data-prompt]").textContent = obs.prompt;
      this.find("[data-schema]").hidden = !obs.output_schema;
      this.find("[data-format]").textContent = JSON.stringify(obs.output_schema, null, 2) || "";
      this.select(switching ? null : this.tile);
      this.history();
      this.find(".cognitive-history").hidden = !data.cognition;
      this.cognition();
    } catch (error) {
      if (request !== this.request) return;
      this.version = this.pinned = null;
      this.status.textContent = error.message;
      this.content.hidden = true;
    }
  }

  inside([x, y]) {
    const {origin, width, height} = this.data;
    return x >= origin[0] && y >= origin[1] && x < origin[0] + width && y < origin[1] + height;
  }

  current(sighting) {
    const {map, observation} = this.data;
    return sighting.attempt === observation.attempt && String(map.position) === String(observation.view.location);
  }

  describe(category, item) {
    if (category === "community") return siteSummary(item.community);
    if (category === "resources") return materialText(item.resources) +
      (item.estimated ? " · Estimated after action" : " · Observed") + " · Round " + item.resources_round;
    if (category === "structures") return item.name + " · Round " + item.round;
    if (category === "tiles") return [item.terrain || "Terrain unobserved",
      item.visits + (item.visits === 1 ? " visit" : " visits"), "First round " + item.first_round,
      "Last round " + item.last_round].join(" · ");
    if (category === "sightings") {
      const unnamed = item.count ? item.count + " unidentified agents" : "Unidentified agent";
      return (item.id ? "Agent " + item.id : unnamed) +
        (this.current(item) ? " · Latest observation" : " · Last seen in round " + item.round);
    }
    if (category === "marks") return (item.own ? "Left" : "Found") + " in round " + item.round +
      " · “" + item.text + (item.truncated ? "…" : "") + "”";
    if (category === "reports") return "Unverified · " + (item.from ? "Agent " + item.from : "Unknown source") +
      " · " + item.channel.replaceAll("_", " ") + " · Round " + item.round + " · “" + item.quote + "”";
    const change = item.kind === "resources" ? materialText(item.before) + " → " + materialText(item.after) +
        (item.estimated ? " (estimated)" : "") :
      item.kind === "structure" ? (item.before || "No known structure") + " → " + (item.after || "Removed") :
      item.kind === "light" || item.kind === "terrain" ? item.before + " → " + item.after :
      item.kind === "sighting" ? "Agent " + item.id + " previously seen at (" + item.before.join(", ") + ")" :
      item.kind === "mark" ? "Mark recorded" : "Workspace discovered";
    return change + " · Round " + item.round;
  }

  history() {
    if (!this.data || !this.find(".map-history").open) return;
    const category = this.find("[data-category]").value;
    const entries = category === "resources" ? this.data.map.tiles.filter(tile => tile.resources) :
      category === "community" ? this.data.map.tiles.filter(tile => tile.community) :
      this.data.map[category] || [];
    const list = this.find(".map-entries");
    list.replaceChildren(...entries.slice().reverse().map(item => {
      const button = node("button");
      button.type = "button";
      button.append(node("strong", "(" + item.location.join(", ") + ")"), node("span", this.describe(category, item)));
      button.disabled = !this.inside(item.location);
      button.onclick = () => this.select(item.location);
      return button;
    }));
    if (!entries.length) list.append(node("p", "Nothing recorded here yet.", "hint"));
  }

  cognition() {
    const memory = this.data?.cognition;
    if (!memory || !this.find(".cognitive-history").open) return;
    const category = this.find("[data-cognitive-category]").value;
    const filter = this.find("[data-cognitive-filter]").value.trim().toLowerCase();
    const list = this.find(".cognitive-entries");
    const open = new Set([...list.querySelectorAll("details[open]")].map(item => item.dataset.key));
    const items = memory[category].filter(item => !filter || JSON.stringify(item).toLowerCase().includes(filter));
    if (category !== "beliefs") items.reverse();
    const hints = {
      beliefs: "Conflicting accounts appear first. Expand a topic to compare sources and revisions.",
      relationships: "Matches and conflicts compare the latest named reports with direct observations.",
      sent_claims: "Use a reference to find the same message in another perspective. Sending a claim does not imply belief.",
      notes: "Older versions remain here after the agent edits or removes a note.",
      reflections: "Local reviews of changed evidence. A review records what was known at that round.",
    };
    this.find("[data-cognitive-summary]").textContent = hints[category];
    const weight = item => item.retention != null && item.retention < 1 ?
      " · Recall weight " + Math.round(item.retention * 100) + "%" : "";
    const attempt = item => {
      const button = node("button", "Round " + item.round + " · Attempt " + item.attempt, "evidence-link");
      button.type = "button";
      button.title = "Review the observation before this action";
      button.onclick = async () => {
        const agent = this.agent;
        await this.load(String(item.attempt));
        if (agent !== this.agent || this.data?.observation?.attempt !== item.attempt) return;
        this.find(".model-input").open = true;
        this.find(".model-input > summary").focus();
      };
      return button;
    };
    const entries = items.map(item => {
      const article = node("article");
      if (category === "relationships") {
        article.append(node("strong", "Agent " + item.agent + weight(item)),
          node("p", "First known in round " + item.first_round + " · Latest interaction in round " + item.last_round),
          node("p", "Sent directly " + item.sent + " · Received " + item.received + " · Sightings " + item.sightings),
          node("p", "Matches " + item.matches + " · Conflicts " + item.conflicts));
      } else if (category === "sent_claims" || category === "reflections") {
        article.append(node("strong", item.topic), attempt(item));
        if (category === "sent_claims") {
          article.append(node("p", item.value), node("small", item.channel.replaceAll("_", " ") +
            (item.to ? " to Agent " + item.to : "") + " · " + item.ref));
        } else article.append(node("p", item.text), node("small", item.status + " · Revision " + item.revision));
      } else {
        const details = node("details");
        details.dataset.key = item.id || item.ref;
        details.open = open.has(details.dataset.key);
        const title = node("summary", item.topic || item.ref);
        if (category === "beliefs") {
          title.append(node("span", item.status + weight(item), "belief-status " + item.status));
        } else title.append(node("span", item.history.length === 1 ? "1 entry" : item.history.length + " entries", "belief-status"));
        details.append(title);
        for (const row of item.history.slice().reverse()) {
          const entry = node("div", "", "evidence-row");
          if (category === "notes") {
            const labels = {remember: "Saved", edit_note: "Edited", forget_note: "Removed", retired: "Retired"};
            entry.append(node("strong", labels[row.kind]), attempt(row));
            if (row.text) entry.append(node("p", row.text));
          } else {
            const source = row.from ? "Agent " + row.from : {
              observation: "Observed", claim: "Anonymous", assumption: "Own note", withdrawal: "Withdrawn",
            }[row.kind];
            const revision = "Revision " + row.revision + (row.supersedes ? " replaces " + row.supersedes : "");
            entry.append(node("strong", source), attempt(row),
              node("p", row.quote || row.value || "No longer active"),
              node("small", [revision, row.channel.replaceAll("_", " "), row.ref, row.status,
                item.current.includes(row.revision) ? "current" : ""].filter(Boolean).join(" · ")));
          }
          details.append(entry);
        }
        article.append(details);
      }
      return article;
    });
    list.replaceChildren(...entries);
    if (!items.length) list.append(node("p", filter ? "No matching entries." : "No entries yet.", "hint"));
  }

  select(tile) {
    if (!this.data || (tile && !this.inside(tile))) return;
    this.tile = tile;
    this.viewport.tile = tile;
    this.viewport.reveal(tile || this.data.map.position);
    const map = this.data.map;
    const location = tile || map.position;
    const here = item => String(item.location) === String(location);
    this.find("[data-follow]").hidden = !tile;
    this.find("[data-tile]").textContent = (String(map.position) === String(location) ? "Agent " + this.agent : "Tile") +
      " · (" + location.join(", ") + ")";
    const visited = map.tiles.find(here);
    const lines = [visited ? this.describe("tiles", visited) : "Unvisited"];
    if (visited?.resources) lines.push(this.describe("resources", visited));
    if (visited?.community) lines.push(siteSummary(visited.community));
    const structure = map.structures?.find(here);
    if (structure) lines.push(this.describe("structures", structure));
    if (map.workspace && here(map.workspace)) lines.push(this.describe("changes", map.workspace));
    for (const category of ["sightings", "marks", "reports"]) {
      for (const entry of map[category].filter(here)) lines.push(this.describe(category, entry));
    }
    this.find("[data-evidence]").textContent = lines.join("\n");
    this.draw();
  }

  draw() {
    const canvas = this.canvas;
    if (!this.data || !canvas.clientWidth || !canvas.clientHeight) return;
    const {width, height, map} = this.data;
    const scale = Math.min(devicePixelRatio, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    const {zoom, left, top} = this.viewport;
    const dx = w * zoom / width, dy = h * zoom / height;
    ctx.fillStyle = "#111917";
    ctx.fillRect(0, 0, w, h);
    ctx.translate(-left * w * zoom, -top * h * zoom);
    ctx.strokeStyle = "#21302b";
    ctx.beginPath();
    for (let x = 1; x < width; x++) { ctx.moveTo(x * dx, 0); ctx.lineTo(x * dx, h * zoom); }
    for (let y = 1; y < height; y++) { ctx.moveTo(0, y * dy); ctx.lineTo(w * zoom, y * dy); }
    ctx.stroke();
    ctx.translate(-this.data.origin[0] * dx, -this.data.origin[1] * dy);
    const terrain = {meadow: "#608166", woodland: "#395f4a", marsh: "#386775", ridge: "#8e764e"};
    for (const {location: [x, y], terrain: label, resources} of map.tiles) {
      ctx.fillStyle = terrain[label] || "#536a64";
      ctx.fillRect(x * dx, y * dy, dx, dy);
      if (resources) drawMaterials(ctx, (x + .5) * dx, (y + .5) * dy, Math.min(dx, dy), resources);
    }
    const center = ([x, y]) => [(x + .5) * dx, (y + .5) * dy];
    if (!this.trails || this.trails.checked) {
      ctx.beginPath();
      for (const location of map.trail) ctx.lineTo(...center(location));
      ctx.strokeStyle = "#c3efdc80";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    function outline([x, y], color) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x * dx + 1, y * dy + 1, Math.max(1, dx - 2), Math.max(1, dy - 2));
    }
    if (map.workspace) outline(map.workspace.location, "#ffbea2");
    let occupied;
    for (const item of map.structures || []) {
      if (String(item.location) === String(map.position)) occupied = item.name;
      else drawStructure(ctx, ...center(item.location), Math.min(dx, dy), item.name);
    }
    for (const item of map.reports) {
      if (!this.inside(item.location)) continue;
      const [x, y] = center(item.location);
      ctx.strokeStyle = "#ceb4ff";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x - 4, y - 4, 8, 8);
    }
    for (const item of map.marks) {
      ctx.save();
      ctx.translate(...center(item.location));
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = "#f6cf7d";
      ctx.fillRect(-3, -3, 6, 6);
      ctx.restore();
    }
    for (const sighting of map.sightings) {
      ctx.beginPath();
      ctx.arc(...center(sighting.location), 4, 0, 2 * Math.PI);
      ctx.strokeStyle = ctx.fillStyle = "#91caff";
      ctx.lineWidth = 1.5;
      if (this.current(sighting)) ctx.fill();
      else ctx.stroke();
    }
    const [x, y] = center(map.position);
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, 2 * Math.PI);
    ctx.fillStyle = "#b4f4cf";
    ctx.fill();
    ctx.strokeStyle = "#15291e";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, 2 * Math.PI);
    ctx.strokeStyle = "#b4f4cf";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (occupied) drawStructure(ctx, x, y, 12, occupied);
    for (const tile of map.tiles) {
      if (tile.community) drawCommunity(ctx, tile.location, dx, dy);
    }
    if (this.tile) outline(this.tile, "#fff");
  }
}
