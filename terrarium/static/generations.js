const generationActions = new Set(["departure", "arrival", "leave_legacy", "clear_legacy", "stores_released"]);

function configureGenerations() {
  const enabled = el("generations").checked;
  el("generation-options").disabled = el("generation-options").hidden = !enabled;
  el("inherit-inventory").disabled = !el("interactive-environment").checked;
  if (!enabled) return;
  const count = startingSpawnRows().length;
  const {interval, cycles, replace} = generationConfig();
  const total = count + cycles * replace;
  const label = el("generation-preview");
  el("generation-count").max = Math.max(1, count);
  el("generation-cycles").max = Math.min(98, Math.floor((99 - count) / (replace || 1)));
  if (![interval, cycles, replace].every(n => n > 0 && Number.isInteger(n))) {
    label.textContent = "Enter a positive whole number in each field.";
    return;
  }
  const last = interval * cycles + 1;
  const stop = Math.min(el("round-limit").valueAsNumber || Infinity,
    Math.ceil(el("limit-turns").valueAsNumber / Math.max(1, count)));
  const warning = replace > count ? "Choose at most " + count + " replacements."
    : total > 99 ? "This schedule exceeds 99 distinct agents."
    : stop < interval + 1 ? "The run will stop before the first change."
    : stop < last ? "Some changes fall after the run ends." : "";
  label.textContent = "First change at round " + (interval + 1)
    + (cycles > 1 ? " · Last at round " + last : "") + " · " + total + " identities planned. " + warning;
  label.classList.toggle("warning", Boolean(warning));
}

function generationConfig() {
  if (!el("generations").checked) return null;
  return {
    interval: el("generation-interval").valueAsNumber, cycles: el("generation-cycles").valueAsNumber,
    replace: el("generation-count").valueAsNumber, messages: el("inherit-messages").checked,
    workspace: el("inherit-workspace").checked,
    inventory: !el("inherit-inventory").disabled && el("inherit-inventory").checked,
  };
}

function copyGenerations(config) {
  el("generations").checked = Boolean(config);
  el("generation-interval").value = config?.interval ?? 10;
  el("generation-cycles").value = config?.cycles ?? 1;
  el("generation-count").value = config?.replace ?? 1;
  for (const key of ["messages", "workspace", "inventory"]) el("inherit-" + key).checked = Boolean(config?.[key]);
}

function describeGeneration(item) {
  if (item.kind === "stores_released") return "Group stores released · " + item.released + " units";
  const agent = "Agent " + item.agent;
  if (item.kind === "departure") return agent + " left after round " + (item.round - 1)
    + (Object.keys(item.dropped).length ? " · Dropped " + materialText(item.dropped) : "");
  if (item.kind === "arrival") {
    const info = [agent + " arrived in round " + item.round, "Generation " + item.generation,
      "After Agent " + item.predecessor];
    if (item.workspace) info.push("Workspace access");
    if (item.message_ref) info.push("Message available");
    if (Object.keys(item.inventory).length) info.push(materialText(item.inventory));
    return info.join(" · ");
  }
  return agent + (item.kind === "leave_legacy" ? " left a message for a successor" : " withdrew the message");
}

function historyIds() {
  return [...state.agents.map(a => a.id), ...Object.keys(state.generations?.departed ?? {}).sort()];
}

function renderGenerations() {
  const g = state.generations;
  const history = el("generation-history");
  history.hidden = !g;
  if (!g) {
    history.dataset.version = "";
    return;
  }
  const version = [state.id, g.current, state.status].join("/");
  if (version === history.dataset.version) return;
  history.dataset.version = version;
  const old = Object.entries(g.departed).sort(([a, first], [b, second]) =>
    second.departed - first.departed || Number(b) - Number(a));
  el("generation-label").textContent = "Generation " + g.current + " · " + old.length + " departed";
  el("generation-schedule").textContent = state.status === "finished" ? "Run ended"
    : g.next_round ? "Next change in round " + g.next_round + " · " + g.config.replace + " to replace"
    : "All scheduled changes complete";
  el("generation-list").replaceChildren(...old.map(([id, person]) => {
    const row = node("article");
    const label = node("div");
    label.append(node("strong", "Agent " + id + " → " + person.successor),
      node("p", "Generation " + person.generation + " · Rounds " + person.joined + "–" + person.departed));
    const review = node("button", "Review @" + id, "button small secondary");
    review.onclick = () => {
      el("map-perspective").value = id;
      showPerspective();
      focusHabitat();
    };
    row.append(label, review);
    return row;
  }));
}
