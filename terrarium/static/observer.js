// Layout is browser-local. Only fixed panel IDs and column choices are stored.
(() => {
  const key = "terrarium.panels.v1";
  const grid = document.querySelector("#console .grid");
  const stacks = {main: grid.querySelector(".main-stack"), side: grid.querySelector(".side-stack")};
  const panels = [...grid.querySelectorAll("section.panel")];
  const defaults = Object.fromEntries(panels.map(p => [p.id, p.parentElement === stacks.main ? "main" : "side"]));
  const dialog = el("panels-dialog"), layout = el("desk-layout"), choices = new Map();
  const columns = [["Main", "main"], ["Sidebar", "side"], ["Hidden", "hide"]];
  let config;

  function arrange(saved, persist) {
    const mode = ["split", "stack", "focus"].includes(saved?.mode) ? saved.mode : "split";
    const positions = {...defaults};
    for (const panel of panels) {
      const place = saved?.positions?.[panel.id];
      if (columns.some(([, value]) => place === value)) positions[panel.id] = place;
    }
    if (!Object.values(positions).some(p => p !== "hide")) Object.assign(positions, defaults);
    config = {mode, positions};
    grid.dataset.layout = mode;
    for (const panel of panels) {
      const place = mode === "focus" ? (panel.id === "habitat" ? "main" : "hide") : positions[panel.id];
      panel.classList.toggle("panel-off", place === "hide");
      document.querySelector('.section-nav a[href="#' + panel.id + '"]').classList.toggle("muted-link", place === "hide");
      (stacks[place] || stacks[defaults[panel.id]]).append(panel);
    }
    for (const stack of Object.values(stacks)) stack.hidden = !stack.querySelector(".panel:not(.panel-off)");
    grid.classList.toggle("one-column", mode !== "split" || stacks.main.hidden || stacks.side.hidden);
    if (persist) {
      if ("round" in state) refreshPanels([], true);
      try { localStorage.setItem(key, JSON.stringify(config)); }
      catch { el("layout-status").textContent = "Layout applied for this page. Browser storage is unavailable."; }
    }
  }

  for (const panel of panels) {
    const label = node("label", panel.querySelector("h2").textContent);
    const choice = node("select");
    choice.append(...columns.map(([name, value]) => new Option(name, value)));
    choices.set(panel.id, choice);
    label.append(choice);
    el("panel-placements").append(label);
    const link = document.querySelector('.section-nav a[href="#' + panel.id + '"]');
    link.onclick = () => {
      if (!panel.classList.contains("panel-off")) return;
      if (config.positions[panel.id] === "hide") config.positions[panel.id] = defaults[panel.id];
      if (config.mode === "focus") config.mode = "split";
      arrange(config, true);
    };
  }
  function fill(mode, positions) {
    layout.value = mode;
    for (const [id, choice] of choices) choice.value = positions[id];
    layout.onchange();
  }
  layout.onchange = () => {
    el("panel-placements").hidden = layout.value === "focus";
    el("panel-error").textContent = "";
  };
  el("edit-panels").onclick = () => {
    fill(config.mode, config.positions);
    dialog.showModal();
  };
  el("reset-panels").onclick = () => fill("split", defaults);
  el("panels-form").onsubmit = event => {
    event.preventDefault();
    const positions = Object.fromEntries([...choices].map(([id, field]) => [id, field.value]));
    if (layout.value !== "focus" && Object.values(positions).every(p => p === "hide")) {
      el("panel-error").textContent = "Choose at least one visible panel.";
      return;
    }
    arrange({mode: layout.value, positions}, true);
    dialog.close();
  };
  let saved;
  try { saved = JSON.parse(localStorage.getItem(key)); } catch { /* Use defaults. */ }
  arrange(saved, false);
})();

function focusHabitat() {
  if (el("habitat").classList.contains("panel-off")) document.querySelector('.section-nav a[href="#habitat"]').click();
  el("habitat").focus();
}

// Search stays pinned to the run that was opened, even as the queue advances.
const openEventSearch = (() => {
  const dialog = el("search-dialog"), status = el("search-status"), results = el("search-results");
  const text = el("search-text"), kind = el("search-kind"), actor = el("search-agent");
  const older = el("search-next"), newer = el("search-back");
  const types = new Set(["observation", "model_response", "signal", "arrival", "departure", "memory_created",
    "environment_change", "ability_unlocked", "started", "finished", ...Object.keys(actionNames)]);
  el("event-types").append(...[...types].sort().map(value => new Option(value, value)));
  let run, query, controller, next, pages;

  function row(item, term, signal) {
    const card = node("article"), heading = node("div", undefined, "result-head");
    const title = ["#" + item.seq, item.kind.replaceAll("_", " ")];
    if (item.agent) title.push("@" + item.agent);
    if (item.turn != null) title.push("Turn " + item.turn);
    else if (item.round != null) title.push("Round " + item.round);
    if (item.attempt) title.push("Attempt " + item.attempt);
    heading.append(node("strong", title.join(" · ")));
    if (item.frame) {
      const jump = node("button", "Replay turn " + item.frame.turns, "button small secondary");
      jump.onclick = () => openReplay(run, item);
      heading.append(jump);
    } else heading.append(node("small", "No recorded checkpoint"));
    card.append(heading);
    if (item.snippet) {
      const p = node("p");
      const start = term ? item.snippet.toLowerCase().indexOf(term.toLowerCase()) : -1;
      if (start < 0) p.textContent = item.snippet;
      else p.append(item.snippet.slice(0, start), node("mark", item.snippet.slice(start, start + term.length)),
        item.snippet.slice(start + term.length));
      card.append(p);
    }
    const details = node("details"), raw = node("pre");
    raw.tabIndex = 0;
    details.append(node("summary", "Event #" + item.seq + " · Recorded JSON"), raw);
    details.ontoggle = async () => {
      if (!details.open || raw.textContent) return;
      raw.textContent = "Loading…";
      try {
        const event = await api("/api/runs/" + run + "/events/" + item.seq, undefined, signal);
        raw.textContent = JSON.stringify(event, null, 2);
      } catch (error) {
        if (!signal.aborted) raw.textContent = error.message;
      }
    };
    card.append(details);
    return card;
  }

  async function page() {
    controller?.abort();
    controller = new AbortController();
    const {signal} = controller;
    newer.disabled = older.disabled = true;
    next = pages.at(-1);
    let scanned = 0;
    results.replaceChildren();
    status.textContent = "Searching…";
    try {
      // For a rare term, keep scanning small pages without monopolising the server.
      const matches = [];
      do {
        const result = await api("/api/runs/" + run + "/events/search",
          {...query, before: next, limit: 25 - matches.length}, signal);
        if (signal.aborted) return;
        next = result.before;
        scanned += result.scanned;
        matches.push(...result.matches);
        status.textContent = "Checked " + scanned.toLocaleString() + " events…";
      } while (next && matches.length < 25 && (!matches.length || scanned < 5000));
      if (pages[0] === undefined && matches.length) pages[0] = matches[0].seq + 1;
      results.replaceChildren(...matches.map(item => row(item, query.q, signal)));
      results.scrollTop = 0;
      status.textContent = matches.length ? "Page " + pages.length + " · " + matches.length
        + (matches.length === 1 ? " match" : " matches") + (next ? "" : " · End") :
        pages.length === 1 ? "No matching events." : "No older matches.";
      older.disabled = !next;
    } catch (error) {
      if (!signal.aborted) status.textContent = error.message;
    } finally {
      if (!signal.aborted) newer.disabled = pages.length < 2;
    }
  }

  function start() {
    pages = [undefined];
    query = {q: text.value.trim(), kind: kind.value.trim().toLowerCase().replaceAll(" ", "_"), agent: actor.value};
    page();
  }
  el("search-form").onsubmit = event => { event.preventDefault(); start(); };
  older.onclick = () => { pages.push(next); page(); };
  newer.onclick = () => { pages.pop(); page(); };
  dialog.onclose = () => {
    controller?.abort();
    results.replaceChildren();
    text.value = "";
  };
  function open(id, term = "") {
    run = Number(id);
    text.value = term;
    kind.value = "";
    actor.replaceChildren(new Option("Any agent", ""));
    el("search-scope").textContent = "Run " + run + " · Newest first · Includes private records";
    dialog.showModal();
    text.focus();
    start();
    const current = run;
    api("/api/runs/" + run + "/perspectives").then(({agents}) => {
      if (dialog.open && current === run) actor.replaceChildren(new Option("Any agent", ""),
        ...agents.map(id => new Option("Agent " + id, id)));
    }).catch(() => { /* A missing roster does not prevent text search. */ });
  }
  el("search-live").onclick = () => open(state.id);
  el("search-saved").onclick = () => open(el("saved-runs").value);
  document.addEventListener("keydown", event => {
    if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey || !state.id ||
        event.target.closest("input, textarea, select, [contenteditable]") || document.querySelector("dialog[open]")) return;
    event.preventDefault();
    open(state.id);
  });
  return open;
})();
