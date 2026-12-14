// The report uses observer data only. Each run keeps its own SQLite sequence numbers.
const analysisTopics = {
  Exploration: {
    guide: "Distinct tiles include the last successful move. A revisit is a move back to a tile that agent has occupied. Repeated observations do not add visits.",
    metrics: {tiles: "Distinct tiles", moves: "Moves", revisits: "Return moves", inspections: "Inspections"},
    agents: {tiles: "Tiles", moves: "Moves", revisits: "Returns"},
  },
  Networks: {
    guide: "Pairs include past contacts. Possible pairs count agents whose time in the habitat overlapped. Group and link introductions can connect agents who never met on a tile.",
    metrics: {contacts: "Contact pairs", introductions: "Through groups or links", groups_joined: "Group joins"},
    agents: {contacts: "Contacts"},
  },
  Communication: {
    guide: "One message may reach several inboxes. Shown counts a message once per other agent whose fitted input contained it. Replies require an explicit reply reference. See Experiment summary for observer signals.",
    metrics: {sent: "Messages sent", deliveries: "Recipient deliveries", shown: "Messages shown", replies: "Linked replies"},
    agents: {sent: "Sent", shown: "Shown", replies: "Replies"},
  },
  "Knowledge transfer": {
    guide: "An explicit statement must appear in another agent’s input. A later match is a possible transfer. The agent might have known it already. Open an example to compare the source, observation and later wording.",
    metrics: {publications: "Marks, signs and library entries", readings: "Library texts shown to others",
      claims: "Statements shown to others", echoes: "Later matches · possible transfer"},
    agents: {claims: "Statements shown", echoes: "Later matches"},
  },
  "Tool use": {
    guide: "A pipeline counts as one execution. Cross-author use compares the caller with the writer of the exact revision, including a tested draft. Failed executions are excluded.",
    metrics: {versions: "Published tool revisions", executions: "Successful executions", cross_author: "Another author’s revision",
      pipelines: "Pipelines executed", documented: "Usage notes added"},
    agents: {versions: "Revisions", executions: "Executions"},
  },
  Resources: {
    guide: "Balances reflect the saved world at analysis time. Each wood or stone unit is counted once. Transfer counts include only completed gifts and swaps. Evidence shows events affecting each balance.",
    metrics: {gathered: "Units gathered", trades: "Gifts and swaps", deposits: "Units deposited", withdrawals: "Units withdrawn",
      available: "On tiles", carried: "In inventories", stored: "In stores", built: "In structures"},
    agents: {gathered: "Gathered", wood: "Wood held", stone: "Stone held"},
  },
  Generations: {
    guide: "A message counts as shown only if it reached the successor’s input. Earlier sources include messages, marks, signs and library texts from older generations. A later match may also reflect independent discovery.",
    metrics: {departures: "Departures", arrivals: "Successors", legacies: "Messages written for successors",
      inherited_messages: "Messages shown to successors", inherited_workspace: "Workspace access inherited",
      inherited_units: "Material units inherited", earlier_sources: "Earlier sources shown",
      generation_matches: "Later matches across generations", earlier_tools: "Earlier tool revisions used"},
  },
  "Experiment summary": {
    guide: "These counts cover the whole recorded history. For a branch this includes the inherited events. Use the other topics for measurements linked to individual records.",
  },
};

let evidenceRequest = 0;

function openAnalysis(ids) {
  el("analysis-scope").textContent = ids.map(id => "Run " + id).join(" compared with ")
    + " · Full history · Select a measure marked › to see its evidence";
  el("analysis-topics").replaceChildren();
  el("analysis-guide").textContent = "Reading recorded events…";
  el("behaviour-results").replaceChildren();
  el("run-analysis").replaceChildren();
  el("analysis-dialog").showModal();
}

function renderAnalysis(ids, reports) {
  const nav = el("analysis-topics"), results = el("behaviour-results");
  const summary = el("run-analysis");
  for (const [topic, config] of Object.entries(analysisTopics)) {
    if (topic === "Generations" && !reports.some(r => r.behaviour.generations)) continue;
    const button = node("button", topic, "button small secondary");
    button.onclick = () => {
      for (const option of nav.children) option.setAttribute("aria-pressed", option === button);
      const overview = !config.metrics;
      el("analysis-guide").textContent = config.guide;
      summary.hidden = !overview;
      results.hidden = overview;
      results.replaceChildren();
      if (!overview) {
        reports.forEach((report, i) => results.append(analysisCard(ids[i], report, topic, config)));
      }
    };
    nav.append(button);
  }
  nav.firstElementChild.click();
}

function analysisTable(title, headers, rows) {
  const wrap = node("div", undefined, "analysis-table");
  const table = node("table");
  table.createCaption().textContent = title;
  const header = table.createTHead().insertRow();
  for (const name of headers) header.append(node("th", name));
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().append(value);
  }
  wrap.append(table);
  return wrap;
}

function analysisCard(id, report, topic, config) {
  const data = report.behaviour;
  const card = node("article", undefined, "analysis-card");
  const header = node("header");
  header.append(node("h3", "Run " + id),
    node("span", report.rounds_completed + " completed rounds · " + data.turns + " turns"));
  card.append(header);
  if (data.branch) {
    card.append(node("p", "Includes run " + data.branch.run_id + " through turn " + data.branch.turns, "hint"));
  }
  if (topic === "Resources" && !data.materials) {
    card.append(node("p", "Interactive environment was off for this run.", "hint"));
    return card;
  }
  if (topic === "Generations" && !data.generations) {
    card.append(node("p", "Generations were off for this run.", "hint"));
    return card;
  }
  const measures = node("div", undefined, "measurements");
  for (const [key, title] of Object.entries(config.metrics)) {
    const metric = data.metrics[key];
    const linked = metric.examples.length > 0;
    const row = node(linked ? "button" : "div", undefined, "measure" + (["echoes", "generation_matches"].includes(key) ? " interpretation" : ""));
    let amount = String(metric.value);
    if (key === "tiles") {
      const total = data.width * data.height;
      amount += " / " + total + " · " + (100 * metric.value / total).toFixed(2) + "%";
    }
    if (key === "contacts") amount += " / " + report.contact_pairs.possible;
    row.append(node("span", title), node("strong", amount));
    if (linked) {
      row.title = "View recorded evidence";
      row.onclick = () => showEvidence(id, title, metric);
    }
    measures.append(row);
  }
  card.append(measures);
  if (topic === "Generations") {
    const rows = Object.keys(data.agents).sort().map(id => {
      const a = data.agents[id];
      return ["@" + id, a.generation, a.predecessor ? "@" + a.predecessor : "—", a.joined,
        a.departed ?? "—", a.generation_matches ?? 0];
    });
    card.append(analysisTable("Agent history", ["Agent", "Gen.", "After", "Joined", "Last round", "Matches"], rows));
    return card;
  }
  if (topic === "Exploration") card.append(explorationMap(data));
  if (topic === "Networks") card.append(contactDiagram(id, data));
  if (topic === "Communication" && Object.keys(data.channels).length) {
    card.append(analysisTable("Channels", ["Channel", "Sent", "Delivered", "Shown", "Replies"],
      Object.entries(data.channels).map(([kind, c]) => [kind.replaceAll("_", " "), c.sent, c.deliveries, c.shown, c.replies])));
  }
  if (topic === "Tool use" && Object.keys(data.tools).length) {
    card.append(analysisTable("Tools", ["File", "Revisions", "Runs", "By others"],
      Object.entries(data.tools).map(([name, t]) => [name, t.versions, t.executions, t.cross_author])));
  }
  if (topic === "Resources") {
    card.append(analysisTable("Material balance", ["Units", "Start", "Regrown", "Tiles", "Held", "Stored", "Built"],
      Object.entries(data.materials).map(([name, m]) =>
        [name, m.initial, m.regrown, m.available, m.carried, m.stored || 0, m.built])));
  }
  const rows = Object.keys(data.agents).sort().map(agent => {
    const stats = data.agents[agent];
    const who = node("strong", "@" + agent);
    who.style.color = color(agent);
    return [who, ...Object.keys(config.agents).map(key => stats[key] ?? stats.inventory?.[key] ?? 0)];
  });
  card.append(analysisTable("By agent", ["Agent", ...Object.values(config.agents)], rows));
  return card;
}

function explorationMap(data) {
  const block = node("div", undefined, "analysis-plot");
  const picker = node("select");
  picker.setAttribute("aria-label", "Show path for");
  picker.append(new Option("All agents", ""), ...Object.keys(data.agents).map(a => new Option("Agent " + a, a)));
  const map = node("canvas");
  map.setAttribute("aria-label", "Paths between occupied tiles");
  const {width, height} = data;
  const scale = Math.min(900 / width, 430 / height);
  map.width = Math.ceil(width * scale);
  map.height = Math.ceil(height * scale);
  const ctx = map.getContext("2d");
  picker.onchange = () => {
    ctx.clearRect(0, 0, map.width, map.height);
    ctx.fillStyle = "#111c18";
    ctx.fillRect(0, 0, map.width, map.height);
    ctx.fillStyle = "#b8e7cd18";
    for (let i = 0; i < width; i += 4) ctx.fillRect(i * scale, 0, 1, map.height);
    for (let i = 0; i < height; i += 4) ctx.fillRect(0, i * scale, map.width, 1);
    for (const [a, points] of Object.entries(data.paths)) {
      if (!points.length || (picker.value && picker.value !== a)) continue;
      ctx.strokeStyle = color(a);
      ctx.fillStyle = color(a);
      ctx.lineWidth = Math.max(2, Math.min(scale * .42, 8));
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.beginPath();
      for (const [x, y] of points) ctx.lineTo((x + .5) * scale, (y + .5) * scale);
      ctx.stroke();
      const [x, y] = points.at(-1);
      ctx.beginPath();
      ctx.arc((x + .5) * scale, (y + .5) * scale, Math.min(12, Math.max(3.5, scale * .36)), 0, 2 * Math.PI);
      ctx.fill();
    }
  };
  picker.onchange();
  block.append(picker, map, node("small", width + " × " + height + " tiles · Dots show last recorded positions"));
  if (data.relative) block.append(node("small", "Legacy coordinates aligned to starting tiles."));
  return block;
}

function contactDiagram(id, data) {
  const block = node("div", undefined, "analysis-plot");
  const graph = node("canvas");
  graph.width = 780;
  graph.height = 420;
  graph.setAttribute("aria-label", "Registered contacts. Pair list follows the diagram.");
  const ctx = graph.getContext("2d");
  const agents = Object.keys(data.agents).sort();
  const points = {};
  agents.forEach((agent, i) => {
    const angle = 2 * Math.PI * i / agents.length - Math.PI / 2;
    points[agent] = agents.length === 1 ? [390, 210] : [390 + 280 * Math.cos(angle), 210 + 164 * Math.sin(angle)];
  });
  const list = node("details");
  list.append(node("summary", "Contact pairs · " + data.edges.length));
  ctx.lineWidth = 3;
  for (const edge of data.edges) {
    ctx.strokeStyle = ["group", "link"].includes(edge.via) ? "#e5bd85" : "#a6cabb88";
    ctx.beginPath();
    ctx.moveTo(...points[edge.a]);
    ctx.lineTo(...points[edge.b]);
    ctx.stroke();
    const label = "@" + edge.a + " ↔ @" + edge.b + " · " + edge.via.replaceAll("_", " ");
    if (edge.seq) {
      const button = node("button", label + " · #" + edge.seq, "evidence-link");
      button.onclick = () => showEvidence(id, "Contact pair", {examples: [{label, events: [edge.seq]}], records: 1});
      list.append(button);
    } else list.append(node("p", label));
  }
  ctx.font = "bold 25px monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const [agent, [x, y]] of Object.entries(points)) {
    ctx.beginPath();
    ctx.arc(x, y, 28, 0, Math.PI * 2);
    ctx.fillStyle = color(agent);
    ctx.fill();
    ctx.fillStyle = "#15201c";
    ctx.fillText(agent, x, y);
  }
  if (agents.length <= 16) block.append(graph, node("small", "Amber lines show introductions through groups or links."));
  else list.open = true;
  block.append(list);
  return block;
}

function showEvidence(id, title, metric) {
  const dialog = el("evidence-dialog"), examples = el("evidence-example");
  const links = el("evidence-events"), record = el("evidence-record"), status = el("evidence-status");
  el("evidence-heading").textContent = "Run " + id + " · " + title;
  el("evidence-note").textContent = metric.examples.length < metric.records
    ? "First " + metric.examples.length + " of " + metric.records + " supporting records"
    : "Event numbers match this run’s JSONL export.";
  examples.replaceChildren(...metric.examples.map((item, i) => new Option((i + 1) + " · " + item.label, i)));
  examples.onchange = () => {
    const item = metric.examples[examples.selectedIndex];
    links.replaceChildren();
    for (const seq of item.events) {
      const button = node("button", "Event #" + seq, "button secondary small");
      button.onclick = async () => {
        const token = ++evidenceRequest;
        el("evidence-search").onclick = () => openEventSearch(id, "#" + seq);
        for (const link of links.children) link.setAttribute("aria-pressed", link === button);
        record.textContent = "";
        status.textContent = "Loading event…";
        try {
          const event = await api("/api/runs/" + id + "/events/" + seq);
          if (token !== evidenceRequest) return;
          const parts = [event.kind.replaceAll("_", " ")];
          if (event.agent) parts.push("Agent " + event.agent);
          if (event.turn != null) parts.push("Turn " + event.turn);
          if (event.attempt) parts.push("Attempt " + event.attempt);
          status.textContent = parts.join(" · ");
          record.textContent = JSON.stringify(event, null, 2);
          record.scrollTop = 0;
        } catch (error) {
          if (token === evidenceRequest) status.textContent = error.message;
        }
      };
      links.append(button);
    }
    links.firstElementChild.click();
  };
  dialog.showModal();
  examples.onchange();
}

el("evidence-dialog").onclose = () => {
  evidenceRequest++;
  el("evidence-record").textContent = "";
};
el("analysis-dialog").onclose = () => { analysisRequest++; };
