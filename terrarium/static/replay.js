// The replay dialog owns its canvases, requests and playback clock. Live updates
// continue in the background and never supply a historical map or event.
const openReplay = (() => {
  const dialog = el("replay-dialog"), controls = el("replay-controls");
  const play = el("replay-play"), seek = el("replay-seek"), compare = el("replay-compare");
  const panes = el("replay-panes"), message = el("replay-message");
  const create = el("create-branch"), limit = el("branch-limit");
  const turn = el("replay-turn"), target = el("replay-target");
  let loadFrame, scrub;
  let run, frames, source, other, current;
  let request = 0, timer, playing = false, saving = false, edited = false;

  class Pane {
    constructor(id) {
      this.id = id;
      this.path = "/api/runs/" + id + "/replay";
      this.root = el("replay-pane").content.firstElementChild.cloneNode(true);
      this.root.hidden = true;
      this.canvas = this.root.querySelector("canvas");
      this.view = new MapViewport(this.canvas, () => this.draw());
      this.background = document.createElement("canvas");
      this.root.querySelector("h3").textContent = "Run " + id;
      this.record = this.root.querySelector(":scope > details");
      this.record.ontoggle = () => this.details();
      this.resize = new ResizeObserver(() => this.draw());
      this.resize.observe(this.canvas);
      panes.append(this.root);
    }

    remove() {
      this.view.clearHeat();
      this.resize.disconnect();
      this.root.remove();
    }

    draw() {
      if (this.data) drawWorld(this.canvas, this.background, this.data.state, this.view);
    }

    details() {
      this.root.querySelector("pre").textContent = this.data && this.record.open
        ? JSON.stringify(this.data, null, 2) : "";
    }

    show(data) {
      this.data = data;
      this.root.hidden = !data;
      if (!data) return;
      const s = data.state;
      this.view.sync(s, data.events.at(-1)?.seq);
      const phase = s.status === "finished" ? "Ended" : s.status === "paused" ? "Paused" : "Recorded";
      this.root.querySelector("header span").textContent = "Turn " + s.turns + " · " + (s.round - 1)
        + (s.round === 2 ? " round complete" : " rounds complete") + " · " + phase;
      this.canvas.setAttribute("aria-label", "Run " + this.id + " habitat at turn " + s.turns);
      this.canvas.parentElement.style.setProperty("--ratio", s.width / s.height);
      const count = (n, label) => n + " " + label + (n === 1 ? "" : "s");
      const stats = [count(s.agents.length, "agent"), count(s.marks.length, "mark"), count(s.groups.length, "group"),
        count(s.signals, "signal"), count(s.workspace.files.length, "file")];
      if (s.environment?.light) stats.push(s.environment.light);
      if (s.generations) stats.unshift("Generation " + s.generations.current);
      if (s.society) stats.push(count(s.society.agreements.length, "agreement"));
      this.root.querySelector(".replay-summary").textContent = stats.join(" · ");
      const actions = this.root.querySelector(".replay-actions");
      actions.replaceChildren(...data.events.map(item => {
        const row = node("p");
        row.append(node("strong", describe(item)));
        const detail = item.text || item.direction;
        if (detail) row.append(document.createTextNode(" · " + String(detail).slice(0, 250)));
        return row;
      }));
      actions.scrollTop = 0;
      this.details();
      this.draw();
    }
  }

  function compareStates(a, b) {
    const parts = [];
    if (a.turns !== b.turns) parts.push("Closest earlier checkpoint in run " + b.id + " is turn " + b.turns);
    const positions = a.agents.filter(agent => {
      const peer = b.agents.find(x => x.id === agent.id);
      return peer && (peer.x !== agent.x || peer.y !== agent.y);
    });
    if (positions.length) parts.push("Different positions for " + positions.map(a => "@" + a.id).join(", "));
    const fields = {seed: "seed", width: "width", height: "height", signals: "signals",
      scheduled_signals: "scheduled signals", workspace: "workspace", environment: "environment",
      society: "society", agents: "agent records", marks: "marks", groups: "groups",
      board: "forum", group_links: "group links"};
    const changed = Object.keys(fields).filter(key => JSON.stringify(a[key]) !== JSON.stringify(b[key]));
    if (changed.length) parts.push("Changes in " + changed.map(key => fields[key]).join(", "));
    return parts.length ? "Run " + a.id + " compared with run " + b.id + " · " + parts.join(" · ")
      : "Matching positions, agent records, signals, marks, groups, workspace and world resources.";
  }

  function stop() {
    playing = false;
    clearTimeout(timer);
    play.textContent = "Play";
  }

  function branchControls() {
    const busy = ["running", "paused"].includes(state.status);
    const exhausted = current?.turns >= (current?.turnLimit ?? 2400);
    const disabled = busy || saving || !current || playing || exhausted;
    create.disabled = limit.disabled = disabled;
    el("branch-hint").textContent = busy ? "End the active run before creating a branch."
      : exhausted ? "This run reached its turn limit. Choose an earlier checkpoint."
      : playing ? "Pause playback to branch here."
      : "Opens paused with its own history. Hosted agents need to reconnect.";
  }
  el("replay-dialog").addEventListener("run-status", branchControls);

  function transport(loading) {
    play.disabled = loading || frames.length === 1;
    seek.disabled = loading;
    turn.disabled = el("jump-replay").querySelector("button").disabled = loading;
    el("replay-prev").disabled = loading || seek.valueAsNumber === 0;
    el("replay-next").disabled = loading || seek.valueAsNumber === frames.length - 1;
  }

  async function show(index) {
    clearTimeout(scrub);
    loadFrame?.abort();
    loadFrame = new AbortController();
    const {signal} = loadFrame;
    const token = ++request;
    clearTimeout(timer);
    current = null;
    branchControls();
    message.textContent = el("branch-error").textContent = "";
    const frame = frames[index];
    seek.value = index;
    transport(false);
    el("replay-position").textContent = (index + 1) + " / " + frames.length;
    seek.setAttribute("aria-valuetext", "Checkpoint " + (index + 1) + ", turn " + frame.turns);
    const comparison = other?.frames;
    // The parent's exact frame wins over other edits at the same turn.
    const peer = (index === 0 && run.branch && run.branch.run_id === other?.id
      ? comparison?.find(f => f.id === run.branch?.frame) : null)
      || comparison?.findLast(f => f.turns <= frame.turns);
    try {
      const [data, paired] = await Promise.all([
        api(source.path + "/" + frame.id, undefined, signal),
        peer ? api(other.path + "/" + peer.id, undefined, signal) : null,
      ]);
      if (token !== request) return;
      current = {...frame, turnLimit: data.state.limits?.turns ?? 2400};
      source.show(data);
      other?.show(paired);
      const s = data.state;
      el("replay-difference").textContent = paired ? compareStates(s, paired.state)
        : other ? comparison.length ? "The comparison begins at turn " + comparison[0].turns + "."
          : "No checkpoints recorded for the comparison run." : "";
      el("branch-heading").textContent = "Branch from run " + s.id + " at turn " + s.turns;
      limit.min = s.round;
      if (!edited) limit.value = s.round_limit ? (s.round_limit >= s.round ? s.round_limit : Math.min(current.turnLimit, s.round + 9)) : "";
      if (playing && index + 1 < frames.length) {
        timer = setTimeout(() => show(index + 1), Number(el("replay-speed").value));
      } else stop();
      branchControls();
    } catch (error) {
      if (token !== request) return;
      stop();
      source.show(null);
      other?.show(null);
      message.textContent = error.message;
    }
  }

  function seekTo(index) {
    stop();
    target.textContent = "";
    show(index);
  }

  play.onclick = () => {
    if (playing) {
      stop();
      branchControls();
    } else {
      playing = true;
      target.textContent = "";
      play.textContent = "Pause";
      show((seek.valueAsNumber + 1) % frames.length);
    }
  };
  seek.oninput = () => {
    stop();
    current = null;
    request++;
    loadFrame?.abort();
    branchControls();
    clearTimeout(scrub);
    const index = seek.valueAsNumber;
    el("replay-position").textContent = (index + 1) + " / " + frames.length;
    transport(false);
    scrub = setTimeout(() => seekTo(index), 60);
  };
  el("jump-replay").onsubmit = event => {
    event.preventDefault();
    const number = turn.valueAsNumber;
    const index = frames.findIndex(f => f.turns >= number);
    if (index < 0 || saving) return;
    seekTo(index);
    target.textContent = frames[index].turns === number ? "Turn " + number
      : "Turn " + number + " settles with the batch at turn " + frames[index].turns;
  };
  el("replay-prev").onclick = () => seekTo(seek.valueAsNumber - 1);
  el("replay-next").onclick = () => seekTo(seek.valueAsNumber + 1);
  limit.oninput = () => { edited = true; };

  compare.onchange = async () => {
    stop();
    clearTimeout(scrub);
    loadFrame?.abort();
    const token = ++request;
    current = null;
    branchControls();
    transport(true);
    other?.remove();
    other = null;
    if (compare.value) {
      const pane = new Pane(Number(compare.value));
      other = pane;
      try {
        const result = await api(pane.path);
        if (token !== request) return;
        pane.frames = result.frames;
      } catch (error) {
        if (token !== request) return;
        pane.remove();
        other = null;
        compare.value = "";
        await show(seek.valueAsNumber);
        if (other === null) message.textContent = error.message;
        return;
      }
    }
    show(seek.valueAsNumber);
  };

  async function open(id, match = null, selected = "") {
    if (dialog.open || saving) return;
    const token = ++request;
    edited = false;
    target.textContent = turn.value = "";
    controls.hidden = true;
    message.textContent = "Loading checkpoints…";
    el("replay-heading").textContent = "Run " + id + " · Replay";
    el("replay-origin").textContent = "";
    dialog.showModal();
    source = new Pane(id);
    try {
      const [result, {runs}] = await Promise.all([api(source.path), api("/api/runs")]);
      if (token !== request) return;
      run = result;
      frames = run.frames;
      if (!frames.length) {
        message.textContent = "This run has no recorded checkpoints. Its original logs are still available.";
        return;
      }
      el("replay-origin").textContent = (run.branch
        ? "From run " + run.branch.run_id + " at turn " + run.branch.turns + " · " : "")
        + "Recorded checkpoints · No model calls";
      seek.max = frames.length - 1;
      turn.min = frames[0].turns;
      turn.max = frames.at(-1).turns;
      turn.placeholder = turn.min + "–" + turn.max;
      const index = match ? frames.findIndex(f => f.id === match.frame.id) : 0;
      if (index < 0) throw new Error("This event’s checkpoint is unavailable.");
      seek.value = index;
      if (match) target.textContent = "Event #" + match.seq +
        (match.frame.settled ? " · Recorded checkpoint" : " · Next settled checkpoint");
      compare.replaceChildren(new Option("No comparison", ""),
        ...runs.filter(r => r.id !== id).map(r => new Option("Run " + r.id, r.id)));
      compare.value = selected && Number(selected) !== id ? selected : run.branch?.run_id || "";
      controls.hidden = false;
      compare.onchange();
    } catch (error) {
      if (token === request) message.textContent = error.message;
    }
  }
  el("review-replay").onclick = () => open(Number(el("saved-runs").value), null, el("compare-run").value);
  el("replay-live").onclick = () => open(state.id);

  el("replay-branch").onsubmit = async event => {
    event.preventDefault();
    if (!current || saving || playing) return;
    saving = true;
    transport(true);
    compare.disabled = true;
    branchControls();
    try {
      const child = await api(source.path + "/" + current.id + "/branch", {round_limit: limit.valueAsNumber || null});
      dialog.close();
      el("search-dialog").close();
      el("evidence-dialog").close();
      el("analysis-dialog").close();
      el("logs-dialog").close();
      update({state: child});
    } catch (error) {
      el("branch-error").textContent = error.message;
    } finally {
      saving = false;
      transport(false);
      compare.disabled = false;
      branchControls();
    }
  };

  dialog.onclose = () => {
    request++;
    clearTimeout(scrub);
    loadFrame?.abort();
    stop();
    source?.remove();
    other?.remove();
    source = other = current = null;
  };
  return open;
})();
