// Long experiments are managed by the server, even when the console is closed.
const limitInputs = {
  turns: "limit-turns", attempts: "limit-attempts", minutes: "limit-minutes", storage_mib: "limit-storage",
  hosted_calls: "limit-calls", cents_per_call: "call-rate", budget_cents: "limit-cents",
};
function readLimits() {
  const limits = {};
  for (const [key, id] of Object.entries(limitInputs)) {
    if (el(id).value) limits[key] = el(id).valueAsNumber;
  }
  return limits;
}

function copyLimits(limits = {}) {
  for (const [key, id] of Object.entries(limitInputs)) el(id).value = limits[key] ?? el(id).defaultValue;
}

function batchMode(on) {
  el("queue-batch").checked = on;
  el("batch-settings").disabled = el("batch-settings").hidden = !on;
  el("start-run").textContent = on ? "Add to queue" : "Start run";
  el("run-heading").textContent = on ? "New batch" : "New run";
  previewLimits();
}

function previewLimits() {
  const batch = el("queue-batch").checked;
  const count = batch ? el("batch-count").valueAsNumber : 1;
  const start = el("seed").valueAsNumber, step = el("seed-step").valueAsNumber;
  const end = start + (count - 1) * step;
  const hosted = ["api", "mixed"].includes(el("mode").value);
  const limits = readLimits();
  const {turns, minutes, attempts, storage_mib, hosted_calls, cents_per_call, budget_cents} = limits;
  el("batch-preview").textContent = (step && count > 1 ? "Seeds " + start + " to " + end : "Seed " + start)
    + " · Each run starts fresh. The first starts as soon as the simulator is idle.";
  el("seed-step").setCustomValidity(batch && end > 2147483647 ? "Final seed exceeds 2147483647." : "");
  el("call-rate").required = Boolean(budget_cents);
  el("limit-cents").min = cents_per_call || 1;
  el("limit-calls").required = batch && hosted && !budget_cents;
  const auto = Math.max(2500, turns + 100)
    + (["model", "mixed"].includes(el("mode").value) && el("reason").checked ? turns : 0);
  const cap = Math.min(hosted_calls ?? Infinity, budget_cents && cents_per_call ? Math.floor(budget_cents / cents_per_call) : Infinity);
  const info = [(turns || 0).toLocaleString() + " turns", (attempts || auto).toLocaleString() + " attempts",
    minutes + " min", storage_mib + " MiB"];
  if (isFinite(cap)) info.push(cap + " hosted calls");
  const line = el("limit-preview");
  line.textContent = info.join(" · ") + (batch ? " per run" : "");
  if (batch && hosted && !isFinite(cap)) line.textContent += ". Set a hosted cap in Run limits and cost controls.";
  if (isFinite(cap) && (batch || cents_per_call)) {
    line.textContent += ". Up to " + (cap * count).toLocaleString() + " hosted calls total";
    if (cents_per_call) line.textContent += " · estimated " + (cap * count * cents_per_call).toLocaleString() + "¢";
  }
}

el("queue-batch").onchange = () => batchMode(el("queue-batch").checked);
el("run-form").addEventListener("input", previewLimits);

function byteLabel(bytes) {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let index = 0;
  while (bytes >= 1024 && index < units.length - 1) { bytes /= 1024; index++; }
  return Number(bytes.toFixed(1)) + " " + units[index];
}

function usageSummary(u) {
  const cost = u.estimated_cents == null ? "" : " · estimated " + u.estimated_cents.toLocaleString() + "¢";
  return u.attempts + " / " + u.limits.attempts + " attempts · " + u.hosted_calls
    + (u.call_cap ? " / " + u.call_cap : "") + " hosted calls" + cost
    + " · " + byteLabel(u.storage_bytes) + " / " + u.limits.storage_mib + " MiB";
}

async function showSavedUsage(id) {
  const line = el("saved-usage");
  line.textContent = "";
  if (!id) return;
  try {
    const data = await api("/api/runs/" + id + "/usage");
    if (el("saved-runs").value === id) line.textContent = usageSummary(data);
  } catch (error) {
    if (el("saved-runs").value === id) line.textContent = error.message;
  }
}

function showUsage(u, disk) {
  const section = el("current-usage");
  const space = el("disk-usage");
  space.textContent = "Database " + byteLabel(disk.database_bytes) + " · Write-ahead log " + byteLabel(disk.wal_bytes)
    + " · " + byteLabel(disk.free_bytes) + " free · " + byteLabel(disk.reserve_bytes) + " reserve";
  space.classList.toggle("warning", disk.free_bytes < disk.reserve_bytes * 2);
  section.replaceChildren();
  section.hidden = !u;
  if (!u) return;
  const head = node("div", undefined, "dialog-head");
  head.append(node("h3", "Run " + u.id + " · " + u.status),
    node("small", u.status === "finished" ? "Final totals" : Math.ceil(u.remaining_seconds / 60) + " min left"));
  section.append(head);
  const grid = node("div", undefined, "usage-grid");
  function meter(label, value, max, format = n => n.toLocaleString()) {
    const block = node("div");
    const bar = node("progress");
    bar.setAttribute("aria-label", label);
    bar.max = max;
    bar.value = value;
    if (value >= max * .9) bar.className = "warning";
    block.append(node("span", label), node("strong", format(value) + " / " + format(max)), bar);
    grid.append(block);
  }
  meter("Turns", u.turns, u.limits.turns);
  meter("Attempts", u.attempts, u.limits.attempts);
  meter("Run storage", u.storage_bytes, u.limits.storage_mib * 1048576, byteLabel);
  if (u.call_cap) meter("Hosted calls", u.hosted_calls, u.call_cap);
  section.append(grid);
  let details = byteLabel(u.log_bytes) + " events · " + byteLabel(u.replay_bytes) + " replay";
  if (!u.call_cap) details += " · " + u.hosted_calls + " hosted calls";
  if (u.estimated_cents != null) details += " · Estimated " + u.estimated_cents + "¢"
    + (u.limits.budget_cents ? " of " + u.limits.budget_cents + "¢" : "");
  section.append(node("p", details, "hint"));
  if (u.reason) section.append(node("p", u.reason, "hint"));
}

let queueTimer, queueVersion = 0, queueContent;
async function refreshQueue() {
  const request = ++queueVersion;
  clearTimeout(queueTimer);
  try {
    const {batches, usage, disk} = await api("/api/batches");
    if (request !== queueVersion) return;
    showUsage(usage, disk);
    const content = JSON.stringify(batches);
    if (queueContent !== content) {
      queueContent = content;
      const open = batches.filter(b => !["finished", "cancelled"].includes(b.status)).length;
      el("queue-scope").textContent = open + " active or waiting · Latest 10 closed batches";
      const list = el("batch-list");
      list.replaceChildren(...batches.map(batchCard));
      if (!batches.length) list.append(node("p", "No batches yet. Create one to repeat an experiment or vary its seed.", "hint"));
    }
  } catch (error) {
    if (request === queueVersion) el("queue-error").textContent = error.message;
  } finally {
    if (request === queueVersion && el("queue-dialog").open) queueTimer = setTimeout(refreshQueue, 2000);
  }
}

function openQueue() {
  el("queue-error").textContent = "";
  el("queue-dialog").showModal();
  refreshQueue();
}

function batchCard(b) {
  const card = node("article", undefined, "batch");
  const head = node("div", undefined, "dialog-head");
  const modes = {demo: "Scripted demo", api: "Hosted APIs", model: "Local models", mixed: "Local + hosted"};
  head.append(node("h3", "Batch " + b.id + " · " + modes[b.mode]), node("strong", b.status));
  const summary = [b.runs.length + " / " + b.total + " started", b.agents + (b.agents === 1 ? " agent" : " agents"),
    "Seed " + b.seed + (b.total > 1 ? " (+" + b.step + ")" : "")];
  if (b.round_limit) summary.push(b.round_limit + " rounds");
  card.append(head, node("p", summary.join(" · ")));
  if (b.runs.length) card.append(node("p", "Run IDs " + b.runs.join(", "), "hint"));
  if (b.reason) card.append(node("p", b.reason, "hint"));
  if (["finished", "cancelled"].includes(b.status)) return card;
  const actions = node("div", undefined, "top-actions");
  const paused = b.status === "paused";
  const reconnect = Object.keys(b.needs_keys).length > 0;
  const change = node("button", paused ? (reconnect ? "Reconnect batch" : "Resume batch") : "Pause batch", "button secondary small");
  const cancel = node("button", "Cancel batch", "button subtle small");
  change.onclick = () => reconnect ? batchAccess(b) : sendBatch(b, paused ? "resume" : "pause", change);
  cancel.onclick = () => {
    if (window.confirm("Cancel batch " + b.id + " including its current run? Saved runs and events will remain.")) {
      sendBatch(b, "cancel", cancel);
    }
  };
  actions.append(change, cancel);
  card.append(actions);
  return card;
}

async function sendBatch(batch, command, button, credentials) {
  button.disabled = true;
  const status = el(credentials ? "access-error" : "queue-error");
  status.textContent = "";
  try {
    await api("/api/batches/" + batch.id + "/" + command, credentials ? {credentials} : {});
    if (credentials) el("batch-access").close();
  } catch (error) { status.textContent = error.message; }
  finally {
    button.disabled = false;
    refreshQueue();
  }
}

function batchAccess(b) {
  const fields = el("batch-keys");
  fields.replaceChildren();
  el("access-heading").textContent = "Reconnect batch " + b.id;
  el("access-error").textContent = "";
  for (const [agent, provider] of Object.entries(b.needs_keys)) {
    const label = node("label", "Agent " + agent + " · " + provider + " API key");
    const input = node("input");
    input.type = "password";
    input.required = true;
    input.dataset.agent = agent;
    label.append(input);
    fields.append(label);
  }
  el("access-form").onsubmit = event => {
    event.preventDefault();
    const credentials = {};
    for (const input of fields.querySelectorAll("input")) {
      const agent = input.dataset.agent;
      credentials[agent] = {provider: b.needs_keys[agent], api_key: input.value};
    }
    sendBatch(b, "resume", event.submitter, credentials);
  };
  el("batch-access").showModal();
}

el("open-queue").onclick = openQueue;
el("batch-access").onclose = () => el("batch-keys").replaceChildren();
el("queue-dialog").onclose = () => { queueVersion++; clearTimeout(queueTimer); };
el("new-batch").onclick = () => {
  el("queue-dialog").close();
  el("run-error").textContent = "";
  el("copied-setup").hidden = true;
  batchMode(true);
  setRunMode();
  openSetup("run-dialog");
};
