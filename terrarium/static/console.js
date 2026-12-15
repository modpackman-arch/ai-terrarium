const el = id => document.getElementById(id);
const canvas = el("map");
const background = document.createElement("canvas");
const liveMap = new PerspectiveView(el("live-perspective"), el("trails"));
const archiveMap = new PerspectiveView(el("saved-perspective"));
const palette = ["#9ef2d1", "#f1cd91", "#9dcff9", "#e0aef4", "#f9989b", "#d1e993", "#ffa989", "#aeb5fb", "#9de8ee", "#faafd8", "#eddfba", "#78deaf"];
const workActions = ["propose_work", "volunteer", "request_review", "review_work", "offer_handoff", "accept_handoff", "decline_handoff", "finish_work"];
const workspaceActions = new Set(["read_file", "write_file", "append_file", "share_workspace", "read_revision", "list_revisions",
  "comment_revision", "merge_draft", "workspace_conflict", "watch_file", "unwatch_file",
  ...toolActivity, ...workActions]);
const socialActions = new Set(["meet", "share_group", "invite_group", "accept_group", "bridge_post", "post_public"]);
const communication = new Set(["signal", "answer_signal", "mark", "answer_mark", "direct", "say_nearby", "create_group", "group_post", "invite", "join_group", "leave_group"]);
const actionNames = {
  leave_legacy: "Left a message", clear_legacy: "Withdrew a message",
  ...toolActions,
  ...societyActions,
  gather: "Gathered", drop: "Dropped", build: "Built", dismantle: "Dismantled",
  share_group: "Shared a group", invite_group: "Invited another group", accept_group: "Linked two groups",
  bridge_post: "Linked group message", post_public: "Public forum post",
  read_file: "Read a file", write_file: "Saved a file", append_file: "Appended to a file",
  read_text: "Read a text page", make_tool: "Made a tool", run_tool: "Ran a tool", run_tool_on_file: "Ran a tool on a file",
  read_tool_result: "Read a tool result",
  say_nearby: "Spoke nearby", workspace_conflict: "Saved a conflicting edit as a draft",
  read_revision: "Read a revision", comment_revision: "Commented on a revision", merge_draft: "Merged a draft",
  list_revisions: "Browsed revision history",
  propose_work: "Proposed work", request_review: "Requested a review", review_work: "Reviewed work",
  offer_handoff: "Offered a handoff", accept_handoff: "Accepted a handoff", decline_handoff: "Declined a handoff",
  move: "Exploring", mark: "Left a mark", answer_mark: "Replied to a mark", direct: "Private message",
  model_response: "Model response",
  remember: "Saved a memory", edit_note: "Revised a note", forget_note: "Removed a note",
  answer_signal: "Signal reply", inspect: "Inspected a tile", wait: "Waiting",
  reasoning_attempt: "Thinking pass", group_post: "Group message", create_group: "Created a group", invite: "Invited to a group",
  join_group: "Joined a group", leave_group: "Left a group", offline: "Offline", invalid: "Invalid action"
};
const abilityLabels = {
  direct: "Private messages", say_nearby: "Nearby speech", answer_mark: "Reply to a mark",
  answer_signal: "Reply to a signal", bridge_post: "Post to a linked chat", post_public: "Post to the public forum",
};
let state = {width: 64, height: 40, seed: 41, status: "ready", agents: [], marks: [], groups: []};
let events = [];
let cursor = 0;
let feedNeedsRefresh = false;
let selected = null;
const worldMap = new MapViewport(canvas, draw, selectWorldTile);
let trails = {};
let reconnect = null;
let agentList = "";
let rosterKey = "";
let discoveriesKey = "";
let workspaceKey = "";
let selectedFile = null;
let versionKey = "";
let fileHistory = null;
let revisionCompareKey = "";
let diffRequest = 0;
let signalRequest = 0;
let threadRequest = 0;
let signalPending = false;
let scheduledKey = "";
let analysisRequest = 0;
let copyingSetup = false;
let channelKey = "";
let channelRequest = 0;
let memoryKey = "";
let memoryRequest = 0;
let selectedMemoryAgent = null;
const providerNames = {openai: "OpenAI", anthropic: "Anthropic", gemini: "Google Gemini", xai: "xAI Grok", openrouter: "OpenRouter", deepseek: "DeepSeek"};
let providers = {};
let localModel = "qwen3.5:9b";
let localEngine = "ollama";
let localCatalog = [];
const clock = new Intl.DateTimeFormat([], {hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false});

function color(id) {
  return palette[(Number(id) - 1) % palette.length] || palette[0];
}

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function valueAt(x, y, seed) {
  const phase = (seed % 1024) / 111;
  return Math.sin(x / 8 + y / 13 + phase) + Math.cos(y / 7 - x / 16 + phase)
    + .42 * Math.sin((x + y) / 3 + phase) + .17 * Math.cos((2 * x - y) / 2 + phase);
}

function paintTerrain(w, h, state, background) {
  const key = [state.seed, state.width, state.height, w, h].join("/");
  if (key === background.dataset.terrain) return;
  background.dataset.terrain = key;
  background.width = w;
  background.height = h;
  const ctx = background.getContext("2d");
  const dx = w / state.width;
  const dy = h / state.height;

  for (let y = 0; y < state.height; y++) {
    for (let x = 0; x < state.width; x++) {
      const v = valueAt(x, y, state.seed);
      const hash = Math.abs(Math.sin(x * 17.124 + y * 73.31) * 18637.31) % 1;
      const rgb = v < -1.05 ? [43, 81, 88] : v < .25 ? [99, 127, 91] : v < 1.27 ? [59, 88, 67] : [133, 119, 73];
      const grain = (hash - .5) * 10 + Math.abs(v) * 3;
      ctx.fillStyle = "rgb(" + rgb.map(c => Math.round(c + grain)).join(",") + ")";
      const cx = x * dx, cy = y * dy;
      ctx.fillRect(Math.floor(cx), Math.floor(cy), Math.ceil(dx) + 1, Math.ceil(dy) + 1);
      if (hash < .57 && (v > .25 || v < -1.05)) {
        ctx.fillStyle = v < -1.05 ? "#95d1c51b" : "#d2e6b51a";
        ctx.fillRect(cx + dx * .26, cy + dy * hash, dx * (v < -1.05 ? .47 : .14), Math.max(1, dy * .12));
      }
      ctx.strokeStyle = "#a7c5aa0d";
      ctx.strokeRect(cx, cy, dx, dy);
      if (x === 0 || y === 0) continue;
      if (Math.floor(v * 4) !== Math.floor(valueAt(x - 1, y, state.seed) * 4)) {
        ctx.fillStyle = "#cde5be19";
        ctx.fillRect(cx, cy, Math.max(1, dx * .065), dy);
      }
      if (Math.floor(v * 4) !== Math.floor(valueAt(x, y - 1, state.seed) * 4)) {
        ctx.fillStyle = "#cde5be19";
        ctx.fillRect(cx, cy, dx, Math.max(1, dy * .065));
      }
    }
  }

  ctx.strokeStyle = "#a7c5aa44";
  ctx.lineWidth = 1;
  for (let x = 8; x < state.width; x += 8) {
    ctx.beginPath(); ctx.moveTo(dx * x, 0); ctx.lineTo(dx * x, h); ctx.stroke();
  }
  for (let y = 8; y < state.height; y += 8) {
    ctx.beginPath(); ctx.moveTo(0, dy * y); ctx.lineTo(w, dy * y); ctx.stroke();
  }
}

function drawAgentLabels(ctx, markers, w, h, scale, selected) {
  const labels = [];
  ctx.font = "600 " + (11 * scale) + "px monospace";
  ctx.textBaseline = "middle";
  const labelHeight = 16 * scale;
  const margin = 4 * scale;
  const distance = 10 * scale;
  const prioritized = [...markers].sort((a, b) => Number(b.id === selected) - Number(a.id === selected));
  for (const {id, x, y} of prioritized) {
    const width = Math.ceil(ctx.measureText(id).width + 8 * scale);
    const candidates = [[x + distance, y - labelHeight / 2], [x - distance - width, y - labelHeight / 2],
      [x - width / 2, y + distance], [x - width / 2, y - distance - labelHeight]];
    const place = candidates.find(([left, top]) => {
      const right = left + width;
      const bottom = top + labelHeight;
      if (left < margin || top < margin || right > w - margin || bottom > h - margin) return false;
      if (top < 36 * scale && (left < 112 * scale || right > w - 40 * scale)) return false;
      if (markers.some(marker => marker.id !== id && marker.x >= left - margin && marker.x <= right + margin
        && marker.y >= top - margin && marker.y <= bottom + margin)) return false;
      return !labels.some(label => left < label.right + margin && right > label.left - margin
        && top < label.bottom + margin && bottom > label.top - margin);
    });
    if (!place) continue;
    const [left, top] = place;
    labels.push({left, top, right: left + width, bottom: top + labelHeight});
    ctx.fillStyle = "#17221cf0";
    ctx.fillRect(left, top, width, labelHeight);
    ctx.fillStyle = color(id);
    ctx.fillText(id, left + 4 * scale, top + labelHeight / 2);
  }
}

function draw() {
  if (!worldMap.data) return;
  drawWorld(canvas, background, state, worldMap, selected, el("trails").checked ? trails : null);
}

function drawWorld(canvas, background, state, view, selected = null, trails = null) {
  const dpr = Math.min(devicePixelRatio, 2);
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (!w || !h) return;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  // Only the visible canvas and a small terrain cache need backing pixels,
  // even at 16× on a high-density display.
  paintTerrain(Math.max(w, state.width * 4), Math.max(h, state.height * 4), state, background);
  const {left, top, zoom, tile: worldTile} = view;
  const offsetX = left * w * zoom, offsetY = top * h * zoom;
  ctx.save();
  ctx.translate(-offsetX, -offsetY);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(background, 0, 0, w * zoom, h * zoom);
  const dx = w * zoom / state.width, dy = h * zoom / state.height;
  if (state.environment) {
    ctx.save();
    ctx.scale(dpr, dpr);
    paintEnvironment(ctx, state, dx / dpr, dy / dpr, view);
    ctx.restore();
  }
  if (state.workspace) {
    const {x, y, radius} = state.workspace;
    const {left, top, width, height} = state.workspace.bounds ||
      {left: x - radius, top: y - radius, width: 2 * radius + 1, height: 2 * radius + 1};
    ctx.fillStyle = "#edc58e16";
    ctx.fillRect(left * dx, top * dy, width * dx, height * dy);
    ctx.strokeStyle = "#edc58ec4";
    ctx.lineWidth = dpr;
    ctx.setLineDash([4 * dpr, 3 * dpr]);
    ctx.strokeRect(left * dx, top * dy, width * dx, height * dy);
    ctx.setLineDash([]);
  }
  if (trails) {
    for (const [id, path] of Object.entries(trails)) {
      ctx.globalAlpha = id === selected ? .88 : .42;
      ctx.beginPath();
      for (const [x, y] of path) ctx.lineTo((x + .5) * dx, (y + .5) * dy);
      ctx.strokeStyle = color(id);
      ctx.lineWidth = 1.5 * dpr;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  for (const mark of state.marks) {
    ctx.save();
    ctx.translate((mark.x + .5) * dx, (mark.y + .5) * dy);
    ctx.rotate(Math.PI / 4);
    ctx.fillStyle = "#eac889";
    ctx.fillRect(-2.5 * dpr, -2.5 * dpr, 5 * dpr, 5 * dpr);
    ctx.restore();
  }
  view.overlay(ctx, dx, dy, dpr);
  const markers = state.agents.map(agent => ({
    id: agent.id, x: (agent.x + .5) * dx, y: (agent.y + .5) * dy,
    structure: state.environment?.tiles[agent.x + "," + agent.y]?.structure,
  }));
  for (const {id, x, y, structure} of markers) {
    const radius = (id === selected ? 7 : 5) * dpr;
    ctx.beginPath(); ctx.arc(x, y, radius + 3 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "#092421cc"; ctx.fill();
    ctx.lineWidth = (id === selected ? 2 : 1) * dpr;
    ctx.strokeStyle = color(id); ctx.stroke();
    if (structure) {
      ctx.save();
      ctx.scale(dpr, dpr);
      drawStructure(ctx, x / dpr, y / dpr, 10, structure);
      ctx.restore();
    } else {
      ctx.beginPath(); ctx.arc(x, y, radius - 2 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = color(id); ctx.fill();
    }
  }
  ctx.save();
  ctx.translate(offsetX, offsetY);
  drawAgentLabels(ctx, markers.map(a => ({...a, x: a.x - offsetX, y: a.y - offsetY})), w, h, dpr, selected);
  ctx.restore();
  if (state.society) {
    ctx.save();
    ctx.scale(dpr, dpr);
    drawSites(ctx, state.society, dx / dpr, dy / dpr);
    ctx.restore();
  }
  if (worldTile) {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2 * dpr;
    ctx.strokeRect(worldTile[0] * dx, worldTile[1] * dy, dx, dy);
  }
  ctx.restore();
}

function selectAgent(id) {
  selected = id;
  renderRoster();
  renderFeed();
  draw();
}

function showPerspective() {
  const picker = el("map-perspective");
  const agents = historyIds();
  const roster = agents.join(",") + "/" + (state.generations?.current ?? 0);
  if (picker.dataset.roster !== roster) {
    const before = picker.value;
    picker.dataset.roster = roster;
    picker.replaceChildren(new Option("World overview", ""),
      ...agents.map(id => new Option("Agent " + id + (state.generations?.departed[id] ? " · Departed" : ""), id)));
    picker.value = agents.includes(before) ? before : "";
  }
  picker.disabled = !agents.length;
  if (el("habitat").classList.contains("panel-off")) return;
  const id = picker.value;
  el("world-map").hidden = Boolean(id);
  el("live-perspective").hidden = !id;
  if (!id) worldMap.sync(state, cursor);
  showEnvironment(state, worldMap.tile, !id);
  showSociety(state.society, worldMap.tile, !id);
  el("map-info").textContent = id ? "Agent perspective · Other panels show the full run" :
    state.width + " × " + state.height + " cells · Seed " + state.seed;
  if (id) liveMap.show(state.id, id, state.turns + "/" + state.attempts);
  else if (liveMap.agent) liveMap.reset();
}

function renderRoster() {
  const key = JSON.stringify([selected, state.agents]);
  if (key === rosterKey) return;
  rosterKey = key;
  const list = el("roster-list");
  const focusedAgent = document.activeElement.dataset.agent;
  const scroll = list.scrollTop;
  const elements = state.agents.map(a => {
    const row = node("button", undefined, "roster-row" + (a.id === selected ? " selected" : ""));
    row.type = "button";
    row.dataset.agent = a.id;
    row.setAttribute("aria-pressed", String(a.id === selected));
    const dot = node("i", undefined, "dot");
    dot.style.setProperty("--dot", color(a.id));
    const name = node("strong", "Agent " + a.id + (a.generation ? " · G" + a.generation : ""));
    const current = a.joined > state.round ? "Next round" : a.provider && !a.connected ? "Offline" : actionNames[a.last] || a.last;
    row.append(dot, name, node("span", current));
    row.onclick = () => selectAgent(a.id);
    return row;
  });
  list.replaceChildren(...(elements.length ? elements : [node("p", "Start a model run or demo to see agents here.", "empty")]));
  list.scrollTop = scroll;
  if (focusedAgent) list.querySelector('[data-agent="' + focusedAgent + '"]')?.focus({preventScroll: true});
  const agent = state.agents.find(a => a.id === selected);
  const detail = el("agent-detail");
  detail.hidden = !agent;
  if (!agent) return;
  const elementsDetail = [
    node("strong", "Agent " + agent.id + " · " + (providerNames[agent.provider] || (state.mode === "demo" ? "Demo" : "Local"))),
    node("p", "Position " + agent.x + ", " + agent.y + " · " + agent.contacts.length + " known contacts"),
    node("p", "Spawn tile " + agent.origin.join(", ")),
    node("p", agent.notes.length ? "Latest memory · " + agent.notes.at(-1) : "No saved memory")
  ];
  if (agent.model) elementsDetail.push(node("p", agent.model));
  if (agent.generation) elementsDetail.push(node("p", "Generation " + agent.generation + " · Joined in round " + agent.joined
    + (agent.predecessor ? " · Predecessor @" + agent.predecessor : "")
    + (agent.workspace_inherited ? " · Inherited workspace access" : "")));
  if (agent.inventory) elementsDetail.push(node("p", inventoryText(agent.inventory, state.environment.config.capacity)));
  const perspective = node("button", "View agent perspective", "button small subtle");
  perspective.type = "button";
  perspective.onclick = () => {
    el("map-perspective").value = agent.id;
    showPerspective();
    focusHabitat();
  };
  elementsDetail.push(perspective);
  if (agent.provider) {
    elementsDetail.push(node("p", agent.calls + (agent.budget ? " / " + agent.budget : "") + " API calls"));
    if (!agent.connected && (!agent.budget || agent.calls < agent.budget) && ["running", "paused"].includes(state.status)) {
      const button = node("button", "Reconnect", "button small secondary");
      button.onclick = () => guestDialog(agent);
      elementsDetail.push(button);
    }
  }
  detail.replaceChildren(...elementsDetail);
}

function renderDiscoveries() {
  const found = new Set(state.workspace?.discovered || []);
  const rows = state.agents.map(agent => [agent.id, agent.entered, [...agent.contacts].sort(), found.has(agent.id)]);
  const key = JSON.stringify(rows);
  if (key === discoveriesKey) return;
  discoveriesKey = key;
  el("agent-discoveries").hidden = !rows.length;
  el("discovery-list").replaceChildren(...rows.map(([id, entered, contacts, workspace]) => {
    const row = node("article");
    row.append(node("strong", "Agent " + id));
    if (entered === false) row.append(node("p", "Arrives next round"));
    else {
      row.append(
        node("p", contacts.length ? "Met " + contacts.map(contact => "@" + contact).join(", ") : "No contacts yet"),
        node("small", workspace ? "Workspace discovered or shared" : "Workspace undiscovered"),
      );
    }
    return row;
  }));
}

function renderWorkspace() {
  const workspace = state.workspace;
  const key = JSON.stringify([workspace, selectedFile]);
  if (workspaceKey === key) return;
  workspaceKey = key;
  showToolData(workspace);
  const files = workspace?.files || [];
  const list = el("workspace-files");
  const file = files.find(item => item.name === selectedFile) || files[0];
  const found = workspace?.discovered.length || 0;
  el("workspace-meta").textContent = workspace
    ? (found ? found + (found === 1 ? " agent has access" : " agents have access") : "Hidden site · Undiscovered")
    : "Start a run to see the hidden site.";
  el("file-count").hidden = !workspace;
  el("file-count").textContent = files.length + (files.length === 1 ? " file" : " files");
  list.hidden = !files.length;
  const focus = document.activeElement.dataset.file;
  const buttons = files.map(item => {
    const button = node("button", (item.tool ? "Tool · " : "") + item.name, "button subtle file-button");
    button.type = "button";
    button.dataset.file = item.name;
    button.setAttribute("aria-pressed", String(item === file));
    button.onclick = () => {
      selectedFile = item.name;
      renderWorkspace();
    };
    return button;
  });
  list.replaceChildren(...buttons);
  if (focus) buttons.find(button => button.dataset.file === focus)?.focus({preventScroll: true});
  el("workspace-document").hidden = !file;
  el("file-name").textContent = file?.name || "";
  el("file-author").textContent = file ? "Last edit by Agent " + file.writer : "";
  if (file) renderFileHistory(file);
  const work = workspace?.work || [];
  el("work-board").hidden = !found;
  el("work-list").replaceChildren(...(work.length ? work.map(task => {
    const entry = node("article");
    entry.append(node("strong", task.state + " · Agent " + task.author), node("p", task.text));
    if (task.lead) entry.append(node("small", "Lead " + task.lead + " · Volunteers " + task.volunteers.join(", ")));
    if (task.offer) entry.append(node("p", "Handoff offered to Agent " + task.offer));
    if (task.request) entry.append(node("p", "Review request · " + task.request));
    if (task.latest_review) entry.append(node("p", "Review from Agent " + task.latest_review.from + " · " + task.latest_review.text));
    return entry;
  }) : [node("p", "No proposals yet.", "empty")]));
}

function renderRevision() {
  const revision = fileHistory?.revisions.find(item => item.ref === el("file-revisions").value);
  if (!revision) return;
  el("file-text").textContent = revision.text;
  showToolRevision(revision);
  el("file-author").textContent = "Edited by Agent " + revision.writer;
  renderComments("file-comments", revision.comments || []);
  const picker = el("file-compare");
  const key = JSON.stringify([state.id, revision.file, revision.ref]);
  const previous = revisionCompareKey === key ? picker.value : revision.parent;
  revisionCompareKey = key;
  const options = fileHistory.revisions.filter(item => item.ref !== revision.ref);
  el("revision-compare").hidden = !options.length;
  picker.replaceChildren(...options.map(item =>
    new Option("Agent " + item.writer + " · " + item.ref, item.ref)));
  if (options.some(item => item.ref === previous)) picker.value = previous;
  if (options.length && el("revision-compare").open) renderRevisionDiff();
}

function renderComments(id, comments) {
  el(id).hidden = !comments.length;
  el(id).replaceChildren(...comments.map(comment => {
    const entry = node("article");
    const turn = comment.turn ? " · Turn " + comment.turn : "";
    entry.append(node("strong", "Agent " + comment.from + turn), node("p", comment.text));
    return entry;
  }));
}

async function renderRevisionDiff() {
  const request = ++diffRequest;
  const id = state.id;
  const before = el("file-compare").value;
  const after = fileHistory?.revisions.find(item => item.ref === el("file-revisions").value);
  if (!before || !after) return;
  el("file-diff").textContent = "Loading comparison…";
  el("revision-provenance").textContent = "";
  renderComments("earlier-comments", []);
  try {
    const params = new URLSearchParams({file: after.file, before, after: after.ref});
    const result = await api("/api/runs/" + id + "/workspace-diff?" + params);
    if (id !== state.id || request !== diffRequest) return;
    el("file-diff").textContent = result.diff || "The file text is identical.";
    const merged = fileHistory.revisions.find(item => item.ref === result.merged_from);
    el("revision-provenance").textContent = merged
      ? "Merged draft " + merged.ref + " by Agent " + merged.writer
      : result.earlier_comments.length ? "Comments on the compared revision" : "";
    renderComments("earlier-comments", result.earlier_comments);
  } catch (error) {
    if (id === state.id && request === diffRequest) el("file-diff").textContent = error.message;
  }
}

async function renderFileHistory(file) {
  const id = state.id;
  const key = JSON.stringify([id, file.name, file.revision, file.revisions, file.drafts, file.comments, file.docs]);
  if (key === versionKey) {
    renderRevision();
    return;
  }
  const picker = el("file-revisions");
  const previous = picker.value === fileHistory?.current ? null : picker.value;
  fileHistory = null;
  diffRequest += 1;
  el("revision-compare").hidden = true;
  versionKey = key;
  picker.disabled = true;
  el("file-text").textContent = file.text;
  showToolRevision(null);
  el("file-comments").hidden = true;
  try {
    const history = await api("/api/runs/" + id + "/workspace-history?" + new URLSearchParams({file: file.name}));
    if (key !== versionKey || id !== state.id) return;
    fileHistory = history;
    picker.replaceChildren(...history.revisions.map(item => new Option(
      (item.ref === history.current ? "Current" : item.draft ? "Draft" : item.merged ? "Merged draft" : "Revision")
      + " · Agent " + item.writer + " · " + item.ref, item.ref,
    )));
    picker.value = history.revisions.some(item => item.ref === previous) ? previous : history.current;
    picker.disabled = false;
    renderRevision();
  } catch (error) {
    if (key === versionKey && id === state.id) el("file-author").textContent = error.message;
  }
}

async function loadSignalThreads() {
  const id = state.id;
  const request = ++signalRequest;
  const picker = el("signal-thread");
  const before = picker.value;
  try {
    const {threads} = await api("/api/runs/" + id + "/signal-threads");
    if (request !== signalRequest || id !== state.id) return;
    picker.replaceChildren(new Option("New signal", ""), ...threads.map(thread =>
      new Option("Agent " + thread.agent + (state.generations?.departed[thread.agent] ? " · Departed" : "")
        + " · " + thread.label, thread.agent + "/" + thread.ref)));
    if ([...picker.options].some(option => option.value === before)) picker.value = before;
    picker.hidden = el("signal-thread-label").hidden = !threads.length;
    renderSignalThread();
  } catch (error) {
    if (request === signalRequest && id === state.id) el("signal-status").textContent = error.message;
  }
}

function renderSignalAddressing() {
  const [recipient, thread] = el("signal-thread").value.split("/");
  const departed = state.generations?.departed[recipient];
  const open = !departed && ["running", "paused"].includes(state.status);
  const selectRecipients = !thread && el("signal-audience").value === "selected";
  el("signal-audience-config").hidden = Boolean(thread);
  el("signal-audience").disabled = Boolean(thread) || !open;
  el("signal-recipient-config").hidden = !selectRecipients;
  el("recipient").disabled = el("recipient-picker").disabled = !selectRecipients || !open;
  el("recipient").required = selectRecipients && open;
  el("signal-followup-target").hidden = !thread;
  el("signal-followup-target").textContent = departed ? "Agent " + recipient + " has left · Read only"
    : thread ? "Replying to @" + recipient : "";
  el("message").disabled = !open;
  el("signal-round").disabled = !open;
  el("signal-round").min = Math.max(2, state.round + 1);
  el("signal-round").max = state.round_limit ?? state.limits?.turns ?? 2400;
  el("send").disabled = !open || signalPending;
  el("send").textContent = el("signal-round").value ? "Schedule signal" : thread ? "Send follow-up" : "Send signal";
}

function renderScheduledSignals() {
  const items = state.scheduled_signals || [];
  const open = ["running", "paused"].includes(state.status);
  const key = JSON.stringify([state.id, open, items]);
  if (key === scheduledKey) return;
  scheduledKey = key;
  el("scheduled-signals").hidden = !items.length;
  const id = state.id;
  el("scheduled-list").replaceChildren(...items.map(item => {
    const entry = node("article");
    const audience = item.recipients ? item.recipients.map(agent => "@" + agent).join(", ") : "All agents";
    entry.append(node("strong", "Round " + item.round + " · " + audience), node("p", item.text));
    if (open) {
      const button = node("button", "Cancel", "button small subtle");
      button.type = "button";
      button.onclick = async () => {
        button.disabled = true;
        try {
          await api("/api/runs/" + id + "/scheduled-signals/" + item.ref + "/cancel", {});
        } catch (error) {
          if (state.id === id) el("signal-status").textContent = error.message;
          button.disabled = false;
        }
      };
      entry.append(button);
    } else {
      entry.append(node("small", "Pending when the run ended"));
    }
    return entry;
  }));
}

async function renderMemory() {
  const id = state.id;
  el("memory").hidden = !id;
  if (!id) return;
  const key = JSON.stringify([id, state.turns, state.attempts, state.generations?.current, selectedMemoryAgent]);
  if (key === memoryKey) return;
  memoryKey = key;
  const request = ++memoryRequest;
  try {
    const data = await api("/api/runs/" + id + "/memory");
    if (request !== memoryRequest || id !== state.id) return;
    const {agents: agentStats, config} = data;
    const agentIds = historyIds();
    const cognitive = config.cognitive_memory && config.auto_create && ["full", "semantic"].includes(config.mode);
    // Memory config
    const configDiv = el("memory-config");
    const modeLabel = {
      disabled: "Disabled", original: "Original (notes only)", working: "Working memory",
      history: "Full conversation history", episodic: "Automatic episodic memory",
      semantic: "Semantic retrieval", full: "Full memory architecture",
    };
    configDiv.hidden = false;
    configDiv.replaceChildren(
      node("dt", "Mode"), node("dd", modeLabel[config.mode] || config.mode),
      node("dt", "Token budget"), node("dd", config.token_budget + " tokens"),
      node("dt", "Retrieval count"), node("dd", config.retrieval_count + " memories"),
      node("dt", "Retrieval budget"), node("dd", config.retrieval_token_budget + " tokens"),
      node("dt", "Consolidation"), node("dd", config.consolidation_frequency + " rounds"),
      node("dt", "Cognitive memory"), node("dd", cognitive ? "On" : "Off"),
      ...(cognitive ? [
        node("dt", "Reflection"), node("dd", config.reflection_interval ? "Every " + config.reflection_interval + " rounds" : "Off"),
        node("dt", "Recall half-life"), node("dd", config.decay_half_life ? config.decay_half_life + " rounds" : "Off"),
      ] : []),
    );
    // Agent picker
    const picker = el("memory-agent-picker");
    picker.hidden = false;
    picker.replaceChildren(...agentIds.map(agentId => {
      const stats = agentStats[agentId] || {};
      const entry = node("article");
      entry.tabIndex = 0;
      entry.setAttribute("role", "button");
      entry.onkeydown = event => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); entry.click(); }
      };
      entry.dataset.agent = agentId;
      if (selectedMemoryAgent === agentId) entry.classList.add("selected");
      entry.onclick = () => {
        if (selectedMemoryAgent === agentId) return;
        selectedMemoryAgent = agentId;
        el("memory-agent-detail").hidden = true;
        renderMemory();
      };
      const totalTokens = stats.total_tokens || 0;
      const totalRet = stats.total_retrievals || 0;
      entry.append(
        node("strong", "Agent " + agentId + (state.generations?.departed[agentId] ? " · Departed" : "")),
        node("p", "Stored memories · " + (stats.total_memories || 0) + " · Tokens · " + totalTokens + " · Retrievals · " + totalRet),
        node("small", Object.entries(stats.by_type || {}).map(([t, c]) => t + ": " + c).join(", ")),
      );
      return entry;
    }));
    if (!agentIds.length) picker.append(node("p", "No memories yet.", "memory-empty"));
    // Selected agent detail
    const detail = el("memory-agent-detail");
    if (!selectedMemoryAgent || !agentIds.includes(selectedMemoryAgent)) {
      detail.hidden = true;
      return;
    }
    try {
      const agentData = await api("/api/runs/" + id + "/memory/" + selectedMemoryAgent);
      if (request !== memoryRequest || id !== state.id) return;
      const {memories, stats, cognition} = agentData;
      const evidence = [];
      if (cognition) {
        const button = node("button", "Review cognitive memory", "button small secondary");
        button.type = "button";
        button.onclick = () => {
          el("map-perspective").value = selectedMemoryAgent;
          showPerspective();
          liveMap.find(".cognitive-history").open = true;
          focusHabitat();
        };
        const contested = cognition.beliefs.filter(b => b.status === "contested").length;
        evidence.push(node("p", cognition.beliefs.length + " topics · " + contested + " contested · " +
          cognition.relationships.length + " relationships"), button);
      }
      const byProvenance = Object.entries(stats.by_provenance || {}).map(([p, c]) => p + ": " + c).join(", ");
      const earliest = stats.earliest_round;
      const latest = stats.latest_round;
      detail.hidden = false;
      detail.replaceChildren(
        node("strong", "Agent " + selectedMemoryAgent + " · Memory detail"),
        ...evidence,
        node("p", "Total · " + stats.total_memories + " · Tokens · " + stats.total_tokens + " · Retrievals · " + stats.total_retrievals),
        node("p", "Provenance · " + byProvenance),
        node("p", "Rounds · " + (earliest !== null ? earliest + " → " + latest : "none")),
        ...memories.map(mem => {
          const entry = node("article");
          const typeLabel = {
            working: "Working", episodic: "Episodic", semantic: "Semantic", voluntary: "Voluntary",
          }[mem.memory_type] || mem.memory_type;
          const provLabel = memoryProvenanceLabel(mem.provenance);
          const summaryTag = mem.is_summary ? " · summary" : "";
          entry.append(
            node("div", typeLabel + summaryTag, "memory-type"),
            node("p", mem.content, "memory-content"),
            node("div",
              "Round " + mem.round + " · " + provLabel + " · " + mem.involved_agents.join(", ") +
              " · Retrieved " + mem.retrieval_count + "× · " + mem.token_count + " tokens",
              "memory-provenance",
            ),
          );
          return entry;
        }),
      );
      if (!memories.length) detail.append(node("p", "No stored memories.", "memory-empty"));
    } catch (error) {
      if (request === memoryRequest && id === state.id) {
        memoryKey = "";
        detail.hidden = false;
        detail.replaceChildren(node("p", error.message, "error"));
      }
    }
  } catch (error) {
    if (request === memoryRequest && id === state.id) {
      memoryKey = "";
      el("memory-agent-picker").hidden = false;
      el("memory-agent-picker").replaceChildren(node("p", error.message, "error"));
    }
  }
}

function memoryProvenanceLabel(prov) {
  const labels = {
    observation: "Direct observation", assumption: "Agent assumption",
    claim: "Claim by another agent", summary: "Consolidated summary",
  };
  return labels[prov] || prov;
}

function mentionTokens() {
  return el("recipient").value.trim().split(/[\s,]+/).filter(Boolean);
}

function addressSignal() {
  const [recipient, thread] = el("signal-thread").value.split("/");
  if (thread) return {recipient, thread};
  if (el("signal-audience").value === "all") return {};
  const tokens = mentionTokens();
  if (!tokens.length) throw new Error("Enter at least one recipient, such as @01.");
  const known = new Set(state.agents.map(agent => agent.id));
  const recipients = tokens.map(token => {
    const match = /^@(\d{1,2})$/.exec(token);
    const id = match?.[1].padStart(2, "0");
    if (!known.has(id)) throw new Error("Unknown recipient " + token + ". Use an agent's @ number.");
    return id;
  });
  return {recipients: [...new Set(recipients)]};
}

async function renderSignalThread() {
  const id = state.id;
  const request = ++threadRequest;
  const [recipient, ref] = el("signal-thread").value.split("/");
  const transcript = el("signal-transcript");
  transcript.hidden = !ref;
  renderSignalAddressing();
  if (!ref) {
    transcript.replaceChildren();
    return;
  }
  try {
    const {thread} = await api("/api/runs/" + id + "/signal-threads?" + new URLSearchParams({recipient, ref}));
    if (request !== threadRequest || id !== state.id) return;
    transcript.replaceChildren(...thread.messages.map(message => {
      const entry = node("article");
      const status = message.replies.length ? "Replied" : message.seen ? "Included in observation" : "Delivered";
      entry.append(node("strong", status), node("p", message.text));
      for (const reply of message.replies) {
        entry.append(node("small", "Agent " + thread.agent + " · Turn " + reply.turn), node("p", reply.text));
      }
      return entry;
    }));
  } catch (error) {
    if (request === threadRequest && id === state.id) transcript.replaceChildren(node("p", error.message, "empty"));
  }
}

function describe(item) {
  if (generationActions.has(item.kind)) return describeGeneration(item);
  if (item.data_key) return "Agent " + item.agent + " · " + actionNames[item.kind] +
    (item.file ? " · " + item.file : "") + " · " + item.data_key;
  if (societyActions[item.kind]) return describeSociety(item);
  if (item.released) return "Agent " + item.agent + " · Left group · " + item.released + " units released";
  if (environmentActions.has(item.kind)) return describeEnvironment(item);
  if (item.kind === "signal") {
    if (item.recipients?.length === 0) return "Scheduled signal · No remaining recipients";
    if (item.scope === "selected") return "Selected signal → " + item.recipients.map(id => "@" + id).join(", ");
    return item.scope === "private" ? "Private signal → Agent " + item.recipients[0] : "Broadcast signal";
  }
  if (item.kind === "answer_signal") return "Agent " + item.agent + " · Signal reply";
  if (item.kind === "ability_unlocked") return "Agent " + item.agent + " · New " + (item.abilities.length === 1 ? "ability" : "abilities");
  if (item.workspace_found) return "Agent " + item.agent + " · Found the workspace";
  let title = actionNames[item.kind] || item.kind.replaceAll("_", " ");
  if (item.kind === "meet") title = "Met Agent " + item.to + " on the same tile";
  if (item.contact) title = "First contact with Agent " + item.to;
  if (item.kind === "share_workspace") title = "Shared the workspace with Agent " + item.to;
  const destination = item.to && item.kind === "direct" ? " → " + item.to : "";
  const board = item.board_change ? " · Public forum " + item.board_change : "";
  return (item.agent ? "Agent " + item.agent + " · " : "") + title + destination + (item.file ? " · " + item.file : "") + board;
}

function renderFeed() {
  feedNeedsRefresh = false;
  const mode = el("filter").value;
  const feed = el("feed");
  const position = feed.scrollTop;
  const open = new Set([...feed.querySelectorAll("details[open]")].map(detail => detail.dataset.seq));
  const responses = new Map(events.filter(item => item.kind === "model_response").map(item => [item.attempt, item]));
  const items = events.filter(item => {
    if (item.kind === "observation") return false;
    if (mode === "reasoning") return Boolean(item.reasoning);
    if (mode === "abilities") return item.kind === "ability_unlocked";
    if (mode === "generations") return generationActions.has(item.kind);
    if (mode === "tools") return toolActivity.has(item.kind) || toolActivity.has(item.requested) || item.file?.endsWith(".tool");
    if (mode === "society") return societyActions[item.kind] || societyActions[item.requested] || item.released;
    if (mode === "environment") return environmentActions.has(item.kind) || environmentActions.has(item.requested);
    if (item.kind === "model_response") return false;
    if (mode === "comms") return communication.has(item.kind) || socialActions.has(item.kind);
    if (mode === "social") return socialActions.has(item.kind) || societyActions[item.kind] || Boolean(item.board_change);
    if (mode === "workspace") return item.workspace_found || workspaceActions.has(item.kind) || Boolean(item.file);
    if (mode === "agent") return selected && (item.agent === selected || item.to === selected || item.recipients?.includes(selected));
    return true;
  }).slice(-75).reverse();
  feed.replaceChildren(...(items.length ? items.map(item => {
    const record = node("article", undefined, "feed-item");
    if (item.kind === "signal" || item.kind === "answer_signal") record.classList.add("intervention");
    const heading = node("div", undefined, "feed-head");
    heading.append(node("strong", describe(item)), node("time", clock.format(item.time * 1000)));
    record.append(heading);
    if (item.text || item.direction) record.append(node("p", item.text || "Moved " + item.direction + "."));
    if (item.evaluator) {
      const verify = node("button", "Check execution", "button small subtle");
      verify.type = "button";
      verify.onclick = () => showToolRuns(state.id, item.seq);
      record.append(verify);
    }
    if (item.kind === "ability_unlocked") {
      record.classList.add("ability-unlock");
      const list = node("dl", undefined, "unlocked-abilities");
      for (const ability of item.abilities) {
        const label = abilityLabels[ability.action] || ability.action.replaceAll("_", " ");
        const explanation = node("dd");
        explanation.append(node("p", ability.what), node("p", ability.why, "ability-reason"));
        list.append(node("dt", label), explanation);
      }
      record.append(list);
    }
    if (item.quoted) record.append(node("p", "In reply to “" + item.quoted + "”"));
    const response = responses.get(item.attempt) || item;
    if (response.reasoning) {
      const details = node("details");
      details.dataset.seq = String(item.seq);
      details.open = mode === "reasoning" || open.has(String(item.seq));
      details.append(node("summary", response.reasoning_label || "Model reasoning"), node("p", response.reasoning));
      record.append(details);
    }
    return record;
  }) : [node("p", mode === "reasoning" ? "Reasoning appears when a model returns it." : "No matching events yet.", "empty")]));
  feed.scrollTop = position;
}

function refreshFeedAtTop() {
  // Keep the visible entries in place while the reader is away from the top.
  if (feedNeedsRefresh && el("feed").scrollTop <= 0) renderFeed();
}

function channelChoices() {
  const picker = el("channel-picker");
  const groups = state.groups || [];
  const ids = new Map(groups.map(group => [group.ref, group.name]));
  const choices = [
    ["public", "Public forum"],
    ...groups.map(group => ["group/" + group.ref, "Group · " + group.name]),
    ...(state.group_links || []).map(link => [
      "link/" + link.ref, "Link · " + link.groups.map(id => ids.get(id) || id).join(" + "),
    ]),
  ];
  const key = JSON.stringify([state.id, choices, state.board?.members.length || 0]);
  if (key === channelKey) return false;
  channelKey = key;
  const before = picker.value;
  picker.replaceChildren(...choices.map(([value, label]) => new Option(label, value)));
  if (choices.some(([value]) => value === before)) picker.value = before;
  return true;
}

async function renderChannel() {
  const request = ++channelRequest;
  const [type, ref] = el("channel-picker").value.split("/");
  const log = el("channel-log");
  const open = state.board?.open;
  const admitted = state.board?.members.length || 0;
  el("channel-meta").textContent = type === "public"
    ? (open ? admitted + " agents have forum access" : "Opens once all agents discover each other")
    : type === "group" ? "Private group transcript" : "Shared transcript between linked groups";
  if (!state.id || (type === "public" && !open)) {
    log.replaceChildren(node("p", state.id ? "The forum is locked." : "Start a run to see its conversations.", "empty"));
    return;
  }
  const params = new URLSearchParams({channel: type});
  if (ref) params.set("ref", ref);
  const previousScroll = log.scrollTop;
  try {
    const {messages} = await api("/api/runs/" + state.id + "/channels?" + params);
    if (request !== channelRequest) return;
    const entries = messages.slice().reverse().map(message => {
      const article = node("article", undefined, "feed-item");
      const head = node("div", undefined, "feed-head");
      head.append(node("strong", "Agent " + message.agent), node("time", clock.format(message.time * 1000)));
      article.append(head, node("p", message.text));
      return article;
    });
    log.replaceChildren(...(entries.length ? entries : [node("p", "No messages yet.", "empty")]));
    log.scrollTop = previousScroll;
  } catch (error) {
    if (request === channelRequest) log.replaceChildren(node("p", error.message, "empty"));
  }
}

function update(payload) {
  const runChanged = state.id !== payload.state.id;
  const statusChanged = state.status !== payload.state.status;
  if (runChanged) {
    el("map-perspective").value = "";
    worldMap.reset();
    el("society-category").selectedIndex = 0;
    events = [];
    cursor = 0;
    el("feed").scrollTop = 0;
    selected = null;
    selectedMemoryAgent = null;
    memoryKey = "";
    el("memory-agent-picker").hidden = true;
    el("memory-config").hidden = true;
    el("memory-agent-detail").hidden = true;
    selectedFile = null;
    fileHistory = null;
    versionKey = "";
    el("signal-thread").replaceChildren(new Option("New signal", ""));
    el("signal-thread").hidden = el("signal-thread-label").hidden = true;
    el("signal-transcript").hidden = true;
    el("signal-audience").value = "selected";
    el("signal-round").value = "";
    el("recipient").value = "";
    el("signal-status").textContent = "";
    trails = {};
  }
  state = payload.state;
  if (state.generations) {
    for (const id of Object.keys(state.generations.departed)) delete trails[id];
    if (state.generations.departed[selected]) selected = null;
  }
  if (statusChanged && el("replay-dialog").open) el("replay-dialog").dispatchEvent(new Event("run-status"));
  const newEvents = (payload.events || []).filter(item => item.seq > cursor);
  if (newEvents.length) {
    cursor = newEvents.at(-1).seq;
    events = events.concat(newEvents).slice(-1200);
  }
  for (const a of state.agents) {
    const path = trails[a.id] ||= [];
    const last = path.at(-1);
    if (!last || a.x !== last[0] || a.y !== last[1]) {
      path.push([a.x, a.y]);
      if (path.length > 100) path.shift();
    }
  }
  const open = ["running", "paused"].includes(state.status);
  const tags = {ready: "Field preview", running: "Live run", paused: "Paused", finished: "Run ended"};
  el("map-status").textContent = tags[state.status];
  el("map-status").dataset.state = state.status;
  canvas.parentElement.style.setProperty("--map-ratio", state.width / state.height);
  const labels = {demo: "Scripted demo", api: "Hosted APIs only", model: "Local models", mixed: "Local + hosted APIs"};
  el("run-name").textContent = state.id ? "Run " + String(state.id).padStart(3, "0") + " · " + labels[state.mode] : "No active run";
  if (state.branch) el("run-name").textContent += " · From run " + state.branch.run_id + " at turn " + state.branch.turns;
  if (state.batch) el("run-name").textContent += " · Batch " + state.batch.id + " · " + state.batch.position + "/" + state.batch.total;
  el("agent-count").textContent = state.agents.length;
  el("round-count").textContent = state.round_limit
    ? Math.min(state.round, state.round_limit) + " / " + state.round_limit
    : state.round || "—";
  el("turn-count").textContent = state.turns || "0";
  el("group-count").textContent = state.groups.length;
  el("notice").hidden = !state.reason;
  el("notice").textContent = state.reason;
  el("new-run").disabled = open;
  el("new-guest").disabled = !open || state.mode === "demo" || state.agents.length >= 12 || state.generations?.has_free_id === false;
  const localNames = [...new Set(state.agents.filter(a => !a.provider && a.model).map(a => a.model))];
  el("engine").textContent = state.mode === "api" ? "Hosted APIs" : state.mode === "demo" ? "Scripted agents"
    : localNames.length > 1 ? localNames.length + " local models" : localNames[0] || localModel;
  if (state.mode === "mixed") el("engine").textContent += " + hosted APIs";
  if (state.parallel) el("engine").textContent += ["model", "mixed"].includes(state.mode)
    ? " · " + state.local_slots + " local slots"
    : " · Parallel rounds";
  el("play-pause").hidden = !open;
  el("play-pause").textContent = state.status === "paused" ? "Resume" : "Pause";
  el("end").hidden = !open;
  el("run-logs").hidden = !state.id;
  el("search-live").disabled = el("replay-live").disabled = !state.id;
  const arrived = state.agents.filter(agent => agent.entered !== false);
  const list = arrived.map(a => a.id).join(",");
  if (agentList !== list) {
    agentList = list;
    el("recipient-picker").replaceChildren(new Option("Add @", ""),
      ...arrived.map(agent => new Option("@" + agent.id, agent.id)));
  }
  el("copy-run").disabled = !el("saved-runs").value || open || copyingSetup;
  refreshPanels(newEvents, runChanged);
}

function refreshPanels(newEvents, refresh) {
  const visible = id => !el(id).classList.contains("panel-off");
  // Keep the perspective picker current for links from the roster and memory.
  showPerspective();
  if (visible("habitat")) draw();
  if (visible("agents")) {
    renderRoster();
    renderGenerations();
    renderDiscoveries();
  }
  if (visible("workspace")) renderWorkspace();
  if (visible("memory")) renderMemory();
  if (visible("signals")) {
    renderSignalAddressing();
    renderScheduledSignals();
    const changed = newEvents.some(item => item.kind === "signal" || item.kind === "departure");
    if (state.signals && (refresh || changed || el("signal-thread").hidden)) loadSignalThreads();
    else if (el("signal-thread").value && newEvents.some(item => item.kind === "answer_signal" ||
      (item.kind === "observation" && item.view.signals?.length))) renderSignalThread();
  }
  if (visible("chats") && (channelChoices() || refresh ||
    newEvents.some(item => ["group_post", "bridge_post", "post_public"].includes(item.kind)))) renderChannel();
  if (visible("activity") && (refresh || newEvents.some(event => event.kind !== "observation") || !events.length)) {
    feedNeedsRefresh = true;
    refreshFeedAtTop();
  }
}

async function api(path, data, signal) {
  const response = await fetch(path, data === undefined ? {signal} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data), signal,
  });
  const value = await response.json();
  if (!response.ok) throw new Error(value.detail || "Request failed.");
  return value;
}

function connect() {
  const log = new URLSearchParams({run: state.id || "", after: cursor});
  const ws = new WebSocket("ws://" + location.host + "/ws?" + log);
  ws.onopen = () => { el("connection").classList.add("connected"); el("connection").lastElementChild.textContent = "Connected"; };
  ws.onmessage = message => update(JSON.parse(message.data));
  ws.onclose = () => {
    el("connection").classList.remove("connected");
    el("connection").lastElementChild.textContent = "Reconnecting";
    setTimeout(connect, 1300);
  };
}

async function control(command) {
  try {
    update({state: await api("/api/runs/" + state.id + "/" + command, {})});
  } catch (error) {
    el("notice").hidden = false;
    el("notice").textContent = error.message;
  }
}

function bindModels(provider, key, model, list, catalog, status) {
  function reset(name) {
    model.value = name || providers[provider.value] || "";
    catalog.replaceChildren();
    catalog.hidden = true;
    status.textContent = "";
  }
  provider.onchange = () => reset();
  catalog.onchange = () => { model.value = catalog.value; };
  list.onclick = async () => {
    if (!key.value.trim()) {
      status.textContent = "Enter an API key first.";
      return;
    }
    const selectedProvider = provider.value;
    const selectedKey = key.value;
    list.disabled = true;
    status.textContent = "Loading models…";
    try {
      const data = await api("/api/models", {provider: selectedProvider, api_key: selectedKey});
      if (provider.value !== selectedProvider || key.value !== selectedKey) return;
      const placeholder = new Option("Choose a returned model", "", true, true);
      placeholder.disabled = true;
      catalog.replaceChildren(placeholder, ...data.models.map(name => new Option(name, name)));
      catalog.hidden = data.models.length === 0;
      status.textContent = data.models.length ? "Choose a conversational text model." : "This key returned no models.";
    } catch (error) { status.textContent = error.message; }
    finally { list.disabled = false; }
  };
  reset();
  return reset;
}

const resetGuestModel = bindModels(el("provider"), el("key"), el("guest-model"), el("guest-list"),
                                 el("guest-catalog"), el("guest-model-status"));

const starterCount = '[data-local="count"], [data-field="count"]';

function startingSpawnGroups() {
  if (!el("demo-spawns").hidden) return [[el("demo-spawns").querySelector("[data-spawn-list]"), el("initial")]];
  return ["local-setup", "api-setup"].flatMap(name => {
    const section = el(name);
    return section.hidden ? [] : [...section.querySelectorAll(".starter")].map(row =>
      [row.querySelector("[data-spawn-list]"), row.querySelector(starterCount)]);
  });
}

function startingSpawnRows() {
  return startingSpawnGroups().flatMap(([list]) => [...list.children].filter(row => !row.hidden));
}

function refreshStartingSpawns() {
  const width = el("map-width").valueAsNumber;
  const height = el("map-height").valueAsNumber;
  let index = 1;
  for (const [list, count] of startingSpawnGroups()) {
    const size = count.validity.valid ? count.valueAsNumber : list.querySelectorAll(":scope > :not([hidden])").length;
    while (list.children.length < size) {
      list.append(el("spawn-position-template").content.cloneNode(true));
    }
    for (const [offset, row] of [...list.children].entries()) {
      row.hidden = row.disabled = offset >= size;
      if (row.hidden) continue;
      row.querySelector("legend").textContent = "Agent " + String(index++).padStart(2, "0");
      row.querySelector('[data-spawn-axis="x"]').max = width - 1;
      row.querySelector('[data-spawn-axis="y"]').max = height - 1;
    }
  }
}

function readSpawn(row) {
  const [x, y] = row.querySelectorAll("[data-spawn-axis]");
  if (x.value === "" && y.value === "") return null;
  if (x.value === "" || y.value === "") {
    const settings = row.closest("details");
    if (settings) settings.open = true;
    throw new Error("Enter both X and Y for a spawn location, or leave both blank.");
  }
  return [x.valueAsNumber, y.valueAsNumber];
}

function addStarter(profile = null) {
  const container = el("starters");
  if (container.children.length >= 12) return;
  const row = el("starter-template").content.firstElementChild.cloneNode(true);
  const field = name => row.querySelector('[data-field="' + name + '"]');
  const reset = bindModels(field("provider"), field("key"), field("model"), field("list"), field("catalog"), field("status"));
  if (profile) {
    field("provider").value = profile.provider;
    reset(profile.model);
    field("count").value = profile.count;
    field("budget").value = profile.budget;
    field("prompt").value = profile.system_prompt;
  }
  field("remove").onclick = () => { row.remove(); setRunMode(); };
  container.append(row);
}

function updateLocalCatalog(row) {
  const picker = row.querySelector('[data-local="catalog"]');
  const placeholder = new Option("Choose an installed or served model", "", true, true);
  placeholder.disabled = true;
  picker.replaceChildren(placeholder, ...localCatalog.map(name => new Option(name, name)));
  picker.hidden = !localCatalog.length;
}

function addLocal(profile = null) {
  const container = el("local-starters");
  if (container.children.length >= 10) return;
  const row = el("local-template").content.firstElementChild.cloneNode(true);
  const field = name => row.querySelector('[data-local="' + name + '"]');
  field("model").value = profile?.model || localModel;
  field("count").value = profile?.count ?? (container.children.length ? 1 : 10);
  field("prompt").value = profile?.system_prompt ?? "";
  field("catalog").onchange = () => { field("model").value = field("catalog").value; };
  field("remove").onclick = () => { row.remove(); setRunMode(); };
  updateLocalCatalog(row);
  container.append(row);
}

function localProfiles() {
  return [...el("local-starters").children].map(row => ({
    model: row.querySelector('[data-local="model"]').value.trim(),
    count: Number(row.querySelector('[data-local="count"]').value),
    system_prompt: row.querySelector('[data-local="prompt"]').value,
  }));
}

function setCognitiveOptions() {
  const checkbox = el("cognitive-memory");
  checkbox.disabled = !["full", "semantic"].includes(el("memory-mode").value);
  const off = checkbox.disabled || !checkbox.checked;
  el("cognitive-options").hidden = off;
  el("reflection-interval").disabled = el("decay-half-life").disabled = off;
}
el("memory-mode").onchange = el("cognitive-memory").onchange = setCognitiveOptions;
el("interactive-environment").onchange = setEnvironmentOptions;

function setRunMode() {
  setCognitiveOptions();
  const mode = el("mode").value;
  const hasLocal = mode === "model" || mode === "mixed";
  const hasHosted = mode === "api" || mode === "mixed";
  if (hasHosted && !el("starters").children.length) addStarter();
  if (hasLocal && !el("local-starters").children.length) addLocal();
  el("local-setup").hidden = !hasLocal;
  for (const field of el("local-starters").querySelectorAll("input,select,textarea")) field.disabled = !hasLocal;
  el("add-local").disabled = el("local-starters").children.length >= 10;
  el("api-setup").hidden = !hasHosted;
  el("warm-local").hidden = localEngine !== "ollama";
  el("initial-field").hidden = mode !== "demo";
  el("demo-spawns").hidden = mode !== "demo";
  for (const field of el("demo-spawns").querySelectorAll("input")) field.disabled = mode !== "demo";
  el("slots-field").hidden = !hasLocal || el("schedule").value !== "parallel";
  el("initial").disabled = mode !== "demo";
  el("slots").disabled = el("slots-field").hidden;
  el("thinking-field").hidden = !hasLocal || !el("reason").checked;
  el("thinking-tokens").disabled = el("thinking-field").hidden;
  for (const field of el("starters").querySelectorAll("input,select,textarea")) field.disabled = !hasHosted;
  el("add-starter").disabled = el("starters").children.length >= 12;
  refreshStartingSpawns();
  configureGenerations();
  previewLimits();
}

function hostedProfiles() {
  return [...el("starters").children].map(row => {
    const value = field => row.querySelector('[data-field="' + field + '"]').value;
    return {provider: value("provider"), model: value("model").trim(), api_key: value("key"),
            budget: Number(value("budget")), count: Number(value("count")), system_prompt: value("prompt")};
  });
}

function openSetup(id) {
  const dialog = el(id);
  dialog.showModal();
  dialog.querySelector(".dialog-content").scrollTop = 0;
}

function guestDialog(agent = null) {
  reconnect = agent?.id || null;
  el("guest-title").textContent = agent ? "Reconnect Agent " + agent.id : "Add an agent";
  el("guest-submit").textContent = agent ? "Reconnect agent" : "Add agent";
  el("provider").disabled = Boolean(agent);
  if (agent) el("provider").value = agent.provider;
  resetGuestModel(agent?.model);
  el("guest-model").disabled = Boolean(agent);
  el("guest-lookup").hidden = Boolean(agent);
  el("budget-field").hidden = Boolean(agent);
  el("guest-prompt-field").hidden = Boolean(agent);
  el("guest-prompt").disabled = Boolean(agent);
  el("guest-prompt").value = "";
  const spawn = el("guest-spawn");
  spawn.hidden = spawn.disabled = Boolean(agent);
  for (const axis of spawn.querySelectorAll("[data-spawn-axis]")) {
    axis.value = "";
    axis.max = (axis.dataset.spawnAxis === "x" ? state.width : state.height) - 1;
  }
  el("guest-error").textContent = "";
  el("key").value = "";
  openSetup("guest-dialog");
}

el("new-run").onclick = () => {
  batchMode(false);
  el("run-error").textContent = "";
  el("copied-setup").hidden = true;
  setRunMode();
  openSetup("run-dialog");
};
el("saved-runs").onchange = () => {
  const id = el("saved-runs").value;
  showSavedUsage(id);
  el("export").hidden = !id;
  if (id) el("export").href = "/api/runs/" + id + "/export";
  el("load-analysis").disabled = !id;
  el("review-perspectives").disabled = !id;
  el("review-tools").disabled = !id;
  el("review-replay").disabled = !id;
  el("search-saved").disabled = !id;
  el("copy-run").disabled = !id || ["running", "paused"].includes(state.status) || copyingSetup;
  analysisRequest += 1;
  el("run-analysis").replaceChildren();
};
el("compare-run").onchange = () => {
  analysisRequest += 1;
  el("run-analysis").replaceChildren();
};
el("run-logs").onclick = async () => {
  const picker = el("saved-runs");
  picker.replaceChildren();
  picker.disabled = true;
  const compare = el("compare-run");
  compare.disabled = true;
  compare.replaceChildren(new Option("No comparison", ""));
  picker.onchange();
  const status = el("logs-status");
  status.textContent = "Loading runs…";
  el("logs-dialog").showModal();
  try {
    const {runs} = await api("/api/runs");
    const modes = {demo: "Demo", api: "Hosted APIs", model: "Local models", mixed: "Local + hosted APIs"};
    picker.replaceChildren(...runs.map(run => new Option(
      "Run " + run.id + (run.parent ? " ← " + run.parent : "") + " · " + modes[run.mode] + " · " + run.turns + " turns · " + run.status, run.id,
    )));
    picker.disabled = !runs.length;
    compare.replaceChildren(new Option("No comparison", ""), ...runs.map(run => new Option("Run " + run.id, run.id)));
    compare.disabled = runs.length < 2;
    picker.onchange();
    status.textContent = runs.length ? "" : "No saved runs.";
  } catch (error) {
    status.textContent = error.message;
  }
};
el("review-tools").onclick = () => showToolRuns(el("saved-runs").value);
el("inspect-tools").onclick = () => showToolRuns(state.id);
el("review-perspectives").onclick = async () => {
  const run = el("saved-runs").value;
  try {
    const {agents} = await api("/api/runs/" + run + "/perspectives");
    if (!el("logs-dialog").open || el("saved-runs").value !== run || el("perspective-dialog").open) return;
    const picker = el("review-agent");
    picker.replaceChildren(...agents.map(id => new Option("Agent " + id, id)));
    el("review-heading").textContent = "Run " + run + " · Agent perspectives";
    picker.onchange = () => archiveMap.show(run, picker.value, "archive");
    el("perspective-dialog").showModal();
    picker.onchange();
  } catch (error) { el("logs-status").textContent = error.message; }
};
el("perspective-dialog").onclose = () => archiveMap.reset();
el("copy-run").onclick = async () => {
  const id = el("saved-runs").value;
  if (copyingSetup || !id || ["running", "paused"].includes(state.status)) return;
  copyingSetup = true;
  el("copy-run").disabled = true;
  try {
    const {setup, current_build: build, current_engine: engine} = await api("/api/runs/" + id + "/setup");
    if (el("saved-runs").value !== id || !el("logs-dialog").open) return;
    if (["running", "paused"].includes(state.status)) {
      el("logs-status").textContent = "End the active run before starting a copy.";
      return;
    }
    el("mode").value = setup.mode;
    el("seed").value = setup.seed;
    el("map-width").value = setup.width;
    el("map-height").value = setup.height;
    el("workspace-width").value = setup.workspace_width ?? "";
    el("workspace-height").value = setup.workspace_height ?? "";
    copyEnvironment(setup.environment_config);
    copyGenerations(setup.generation_config);
    el("societies").checked = Boolean(setup.societies);
    el("agent-tools").checked = Boolean(setup.agent_tools);
    el("initial").value = Math.min(setup.agents, Number(el("initial").max));
    el("schedule").value = setup.parallel ? "parallel" : "serial";
    el("slots").value = setup.local_slots;
    el("reason").checked = setup.reasoning;
    el("disable-inspect-terrain").checked = setup.disable_inspect_terrain ?? false;
    el("spatial-memory").checked = setup.spatial_memory ?? false;
    el("show-wait-count").checked = setup.show_wait_count ?? setup.wait_feedback ?? true;
    el("show-tile-count").checked = setup.show_tile_count ?? true;
    el("round-limit").value = setup.round_limit ?? "";
    batchMode(false);
    copyLimits(setup.limits);
    el("thinking-tokens").value = setup.thinking_tokens ?? 256;
    el("memory-mode").value = setup.memory_config?.mode ?? "full";
    el("cognitive-memory").checked = setup.memory_config?.cognitive_memory ?? false;
    el("reflection-interval").value = setup.memory_config?.reflection_interval ?? 0;
    el("decay-half-life").value = setup.memory_config?.decay_half_life ?? 0;
    el("memory-retrieval").value = setup.memory_config?.retrieval_count ?? 6;
    el("context-window-tokens").value = setup.memory_config?.context_window_tokens ?? 4096;
    el("working-memory-tokens").value =
      setup.memory_config?.working_token_budget ?? setup.memory_config?.token_budget ?? 768;
    el("retrieved-memory-tokens").value = setup.memory_config?.retrieval_token_budget ?? 512;
    el("memory-embedding-backend").value = setup.memory_config?.embedding_backend ?? "tfidf";
    el("local-starters").replaceChildren();
    el("starters").replaceChildren();
    el("demo-spawns").querySelector("[data-spawn-list]").replaceChildren();
    setup.local.forEach(addLocal);
    setup.hosted.forEach(addStarter);
    setRunMode();
    if (setup.spawns) {
      startingSpawnRows().forEach((row, index) => {
        const spawn = setup.spawns[index];
        if (!spawn) return;
        const [x, y] = row.querySelectorAll("[data-spawn-axis]");
        x.value = spawn[0];
        y.value = spawn[1];
        row.closest("details").open = true;
      });
    }
    const copy = el("copied-setup");
    const notes = ["Copied starting settings from Run " + id + "."];
    if (setup.build?.fingerprint && setup.build.fingerprint !== build.fingerprint) notes.push("The app build has changed.");
    if (setup.engine && setup.engine !== engine) notes.push("Original inference server was " + setup.engine + ". This server uses " + engine + ".");
    if (setup.hosted.length) notes.push("Enter API keys for the hosted models.");
    copy.textContent = notes.join(" ");
    copy.hidden = false;
    el("run-error").textContent = "";
    el("logs-dialog").close();
    openSetup("run-dialog");
  } catch (error) {
    el("logs-status").textContent = error.message;
  } finally {
    copyingSetup = false;
    el("copy-run").disabled = !el("saved-runs").value || ["running", "paused"].includes(state.status);
  }
};

function describeEvidence(title, items, describe) {
  const details = node("details");
  details.append(node("summary", title + " · " + items.length));
  details.append(...items.map(item => node("p", describe(item))));
  return details;
}

el("load-analysis").onclick = async () => {
  const request = ++analysisRequest;
  const panel = el("run-analysis");
  const ids = [...new Set([el("saved-runs").value, el("compare-run").value].filter(Boolean))];
  openAnalysis(ids);
  try {
    const metrics = await Promise.all(ids.map(id => api("/api/runs/" + id + "/analysis")));
    if (request !== analysisRequest) return;
    panel.replaceChildren(...metrics.map((data, index) => {
      const card = node("article");
      const replies = Object.entries(data.reply_opportunities).map(([channel, result]) => {
        const name = actionNames[channel] || channel.replaceAll("_", " ");
        const latency = data.first_replies[channel];
        return name + " · " + result.replied + "/" + result.exposed + " replied · " + result.unanswered + " unanswered"
          + (result.replyable < result.exposed ? " · " + result.replyable + " with a reply option" : "")
          + (latency ? " · median " + latency.median_turns + " recipient turns" : "");
      });
      const collaborators = Object.entries(data.collaborative_files).map(([file, agents]) => file + " (" + agents.join(", ") + ")");
      const {nearby, workspace, both_channels: channels} = data.opportunities;
      const {first_contact_turn: contact, forum_open_turn: forum} = data.discovery;
      const {known, possible} = data.contact_pairs;
      const {thinking_passes: passes, retries, responses_at_limit: capped, timeouts} = data.inference;
      card.append(
        node("strong", "Run " + ids[index]),
        node("p", data.rounds_completed + " completed rounds · " + known + "/" + possible + " contact pairs formed"),
        node("p", "First contact · " + (contact === null ? "none" : "turn " + contact)
          + " · Forum opened · " + (forum === null ? "never" : "turn " + forum)),
        node("p", "Nearby speech · " + nearby.spoken + "/" + nearby.eligible + " eligible decisions"
          + " · Workspace used · " + workspace.used + "/" + workspace.eligible),
        node("p", "Both channels available · " + channels.eligible + " decisions · " + channels.public
          + " forum posts · " + channels.private + " private messages"),
        node("p", "Invalid, failed, or skipped turns · " + (data.decisions.invalid + data.decisions.error + data.decisions.skipped)),
        node("p", "Inference · " + retries + "/" + passes + " thinking passes retried · " + capped
          + " reported output limits reached · " + timeouts + " timeouts"),
        node("p", "Signals · " + data.signals.delivered + " delivered · " + data.signals.observed + " in observations · "
          + data.signals.replied + " deliveries answered · " + data.repeat_signal_replies + " repeat replies · "
          + data.signal_outcomes.unseen + " unseen · "
          + data.signal_outcomes.other_action_on_first_exposure + " followed by a different action"),
        describeEvidence("Reply outcomes", replies, item => item),
        node("p", collaborators.length ? "Collaborative files · " + collaborators.join(", ") : "No files with multiple contributors"),
        describeEvidence("Cross-author merges", data.cross_author_merges, item =>
          item.file + " · " + item.draft + " by Agent " + item.author + " merged by Agent " + item.merged_by),
        describeEvidence("Edits following review", data.edits_after_review, item =>
          item.file + " · " + item.reviewed_revision + " → " + item.revision + " · Reviewers " + item.reviewers.join(", ")
          + (item.review_visible ? " · Review in editing observation" : "")),
        node("p", "Work completed · " + data.finished_work),
      );
      return card;
    }));
    renderAnalysis(ids, metrics);
  } catch (error) {
    if (request === analysisRequest) el("analysis-guide").textContent = error.message;
  }
};
el("add-starter").onclick = () => { addStarter(); setRunMode(); };
el("add-local").onclick = () => { addLocal(); setRunMode(); };
el("list-local").onclick = async () => {
  const button = el("list-local");
  const status = el("local-model-status");
  button.disabled = true;
  status.textContent = "Loading…";
  try {
    const data = await api("/api/local-models");
    localCatalog = data.models;
    for (const row of el("local-starters").children) updateLocalCatalog(row);
    status.textContent = localCatalog.length ? localCatalog.length + " models available" : "No local models were found.";
  } catch (error) { status.textContent = error.message; }
  finally { button.disabled = false; }
};
el("warm-local").onclick = async () => {
  const button = el("warm-local");
  const start = el("start-run");
  const status = el("local-model-status");
  button.disabled = start.disabled = true;
  status.textContent = "Loading selected models into Ollama…";
  try {
    const models = localProfiles().map(profile => profile.model);
    const result = await api("/api/local-models/warm", {models});
    status.textContent = "Warmed " + result.models.length + " model(s) in " + (result.duration_ms / 1000).toFixed(1) + " s.";
  } catch (error) { status.textContent = error.message; }
  finally { button.disabled = start.disabled = false; }
};
el("mode").onchange = setRunMode;
el("schedule").onchange = setRunMode;
el("reason").onchange = setRunMode;
el("run-form").addEventListener("input", event => {
  if (event.target.matches(starterCount + ", #initial, #map-width, #map-height")) refreshStartingSpawns();
  configureGenerations();
});
el("run-form").addEventListener("invalid", event => {
  const settings = event.target.closest("[data-start-spawns], #run-limits");
  if (settings) settings.open = true;
}, true);
el("channel-picker").onchange = renderChannel;
el("run-dialog").addEventListener("close", () => {
  for (const key of el("starters").querySelectorAll('input[type="password"]')) key.value = "";
});
el("new-guest").onclick = () => guestDialog();
el("guest-dialog").addEventListener("close", () => { el("key").value = ""; });
for (const button of document.querySelectorAll("[data-close]")) button.onclick = () => el(button.dataset.close).close();
el("play-pause").onclick = () => control(state.status === "paused" ? "resume" : "pause");
el("end").onclick = () => {
  const message = state.batch ? "End this run and let the queue continue? To stop the whole batch, use Queue."
    : "End this run? Its activity log will still be available to export.";
  if (window.confirm(message)) control("end");
};
el("filter").onchange = renderFeed;
el("feed").addEventListener("scroll", refreshFeedAtTop, {passive: true});
el("file-revisions").onchange = renderRevision;
el("file-compare").onchange = renderRevisionDiff;
el("revision-compare").ontoggle = () => { if (el("revision-compare").open) renderRevisionDiff(); };
el("signal-thread").onchange = renderSignalThread;
el("signal-audience").onchange = renderSignalAddressing;
el("signal-round").oninput = renderSignalAddressing;
el("recipient-picker").onchange = () => {
  const picker = el("recipient-picker");
  const id = picker.value;
  if (!id) return;
  const tokens = mentionTokens();
  if (tokens.at(-1) === "@") tokens.pop();
  if (!tokens.some(token => token === "@" + id || token === "@" + Number(id))) tokens.push("@" + id);
  el("recipient").value = tokens.join(" ");
  picker.value = "";
};
el("map-perspective").onchange = () => { showPerspective(); draw(); };
el("trails").onchange = () => { draw(); liveMap.draw(); };
el("message").oninput = () => { el("counter").textContent = el("message").value.length + " characters"; };
el("run-form").onsubmit = async event => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  try {
    const setup = {
      mode: el("mode").value, seed: Number(el("seed").value),
      limits: readLimits(),
       width: Number(el("map-width").value), height: Number(el("map-height").value),
       workspace_width: el("workspace-width").valueAsNumber || null,
       workspace_height: el("workspace-height").valueAsNumber || null,
      agents: Number(el("initial").value), reasoning: el("reason").checked,
      disable_inspect_terrain: el("disable-inspect-terrain").checked,
      spatial_memory: el("spatial-memory").checked,
      show_wait_count: el("show-wait-count").checked,
      show_tile_count: el("show-tile-count").checked,
      environment_config: environmentConfig(),
      generation_config: generationConfig(),
      societies: el("societies").checked,
      agent_tools: el("agent-tools").checked,
      round_limit: el("round-limit").value ? el("round-limit").valueAsNumber : null,
      thinking_tokens: el("thinking-tokens").valueAsNumber || 256,
      parallel: el("schedule").value === "parallel", local_slots: Number(el("slots").value),
      hosted: el("api-setup").hidden ? [] : hostedProfiles(),
      local: el("local-setup").hidden ? [] : localProfiles(),
      spawns: startingSpawnRows().map(readSpawn),
      memory_config: {
        mode: el("memory-mode").value,
        cognitive_memory: el("cognitive-memory").checked,
        reflection_interval: el("reflection-interval").valueAsNumber || 0,
        decay_half_life: el("decay-half-life").valueAsNumber || 0,
        retrieval_count: Number(el("memory-retrieval").value) || 0,
        context_window_tokens: el("context-window-tokens").valueAsNumber || 4096,
        working_token_budget: el("working-memory-tokens").valueAsNumber || 0,
        retrieval_token_budget: el("retrieved-memory-tokens").valueAsNumber || 0,
        embedding_backend: el("memory-embedding-backend").value,
      },
    };
    const queued = el("queue-batch").checked;
    if (queued) {
      await api("/api/batches", {setup, count: el("batch-count").valueAsNumber, seed_step: el("seed-step").valueAsNumber});
    } else update({state: await api("/api/runs", setup)});
    el("run-dialog").close();
    if (queued) openQueue();
  } catch (error) { el("run-error").textContent = error.message; }
  finally { button.disabled = false; }
};
el("guest-form").onsubmit = async event => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  try {
    const next = await api("/api/guests", {
      run_id: state.id, provider: el("provider").value, api_key: el("key").value,
      model: el("guest-model").value.trim(), budget: Number(el("budget").value), reconnect,
      ...(reconnect ? {} : {system_prompt: el("guest-prompt").value, spawn: readSpawn(el("guest-spawn"))}),
    });
    update({state: next});
    el("guest-dialog").close();
  } catch (error) { el("guest-error").textContent = error.message; }
  finally { el("key").value = ""; button.disabled = false; }
};
el("signal").onsubmit = async event => {
  event.preventDefault();
  if (signalPending) return;
  signalPending = true;
  renderSignalAddressing();
  const runId = state.id;
  const message = el("message").value;
  const roundField = el("signal-round");
  const atRound = roundField.value ? Number(roundField.value) : null;
  try {
    const address = addressSignal();
    const result = await api("/api/signals", {run_id: runId, text: message, ...address, at_round: atRound});
    if (state.id !== runId) return;
    if (el("message").value === message) {
      el("message").value = "";
      el("message").oninput();
    }
    if (result.scheduled) {
      if (Number(roundField.value) === atRound) roundField.value = "";
      el("signal-status").textContent = "Scheduled for round " + result.scheduled.round + ".";
      return;
    }
    const audience = address.recipient || address.recipients
      ? result.recipients.map(id => "@" + id).join(", ")
      : "all " + result.recipients.length + " agents";
    el("signal-status").textContent = "Queued for " + audience + ".";
    if (address.thread) renderSignalThread();
  } catch (error) {
    if (state.id === runId) el("signal-status").textContent = error.message;
  } finally {
    signalPending = false;
    renderSignalAddressing();
  }
};
el("society-category").onchange = () => showSociety(state.society, worldMap.tile, true);
function selectWorldTile(tile, pointer) {
  showEnvironment(state, tile, true);
  if (state.society) {
    el("society-category").value = tile ? "tile" : "all";
    showSociety(state.society, tile, true);
  }
  if (pointer && tile) {
    const agent = state.agents.find(a => a.x === tile[0] && a.y === tile[1]);
    if (agent) selectAgent(agent.id);
  }
}
new ResizeObserver(draw).observe(canvas);
api("/api/state").then(payload => {
  localModel = payload.model;
  localEngine = payload.engine;
  providers = payload.providers;
  const defaults = payload.local_defaults;
  if (defaults && !el("local-starters").children.length) {
    addLocal({count: defaults.agents});
    el("schedule").value = "parallel";
    el("slots").value = defaults.local_slots;
    el("context-window-tokens").value = defaults.context_window_tokens;
    el("reason").checked = defaults.reasoning;
  }
  update(payload);
}).catch(() => {}).finally(connect);
