const toolActions = {
  store_data: "Stored JSON", delete_data: "Deleted data", read_data: "Read data",
  save_tool_result: "Saved tool output", document_tool: "Documented a tool",
  read_tool_docs: "Read usage notes", run_tool_on_data: "Ran tool on data",
  run_tool_version: "Ran tool revision",
};
const toolActivity = new Set(["make_tool", "run_tool", "run_tool_on_file", "read_tool_result", ...Object.keys(toolActions)]);

function toolSteps(steps) {
  const list = node("ol", undefined, "tool-steps");
  for (const step of steps) {
    const row = node("li");
    row.append(node("strong", step.file), node("code", step.revision));
    list.append(row);
  }
  return list;
}

function showToolRevision(revision) {
  const panel = el("tool-revision");
  panel.hidden = !revision?.pipeline && !revision?.docs;
  panel.replaceChildren();
  if (revision?.pipeline) panel.append(node("h3", "Pinned steps"), toolSteps(revision.pipeline));
  if (revision?.docs) {
    panel.append(node("h3", "Usage notes"));
    for (const note of revision.docs) {
      panel.append(node("p", note.text), node("small", "Agent " + note.from + " · Turn " + note.turn));
    }
  }
}

function showToolData(workspace) {
  el("tool-panel").hidden = !workspace?.data || !workspace.discovered.length;
  const rows = workspace?.data || [];
  el("tool-data").querySelector("summary").textContent = "Stored JSON · " + rows.length;
  el("tool-slots").replaceChildren(...rows.map(slot => {
    const row = node("article");
    row.append(node("strong", slot.key), node("pre", slot.text),
      node("small", "Agent " + slot.owner + " · Turn " + slot.turn + " · " + slot.ref));
    return row;
  }));
  if (!rows.length) el("tool-slots").append(node("p", "No JSON stored yet.", "hint"));
}

let toolRequest = 0;
async function showToolRuns(id, selected = null) {
  const request = ++toolRequest;
  const dialog = el("tool-dialog"), picker = el("tool-runs");
  const status = el("tool-status"), result = el("tool-check");
  el("tool-heading").textContent = "Run " + id + " · Tool runs";
  result.hidden = true;
  status.textContent = "Loading recorded executions…";
  status.className = "hint";
  picker.disabled = true;
  picker.replaceChildren();
  dialog.onclose = () => { toolRequest++; };
  dialog.showModal();
  try {
    const {executions} = await api("/api/runs/" + id + "/tool-runs");
    if (request !== toolRequest) return;
    if (!executions.length) {
      status.textContent = "No recorded executions. Enable Agent tools in New run to capture them.";
      return;
    }
    picker.replaceChildren(...executions.map(row => new Option(
      "Turn " + row.turn + " · Agent " + row.agent + " · " + row.file + " · " + row.revision, row.seq)));
    if (selected !== null && executions.some(row => row.seq === selected)) picker.value = String(selected);
    picker.disabled = false;
    picker.onchange = async () => {
      const ticket = ++toolRequest;
      result.hidden = true;
      status.textContent = "Checking execution…";
      status.className = "hint";
      try {
        const data = await api("/api/runs/" + id + "/tool-check/" + picker.value);
        if (ticket !== toolRequest) return;
        const source = data.data_key || data.input_file || "Direct JSON";
        status.textContent = data.matches ? "Verified · Output and steps match" : "Mismatch · Review this execution";
        status.className = data.matches ? "verified" : "error";
        result.replaceChildren(node("h3", "Input"), node("small", [source, data.input_revision].filter(Boolean).join(" · ")),
          node("pre", data.input), node("h3", "Pinned steps"), toolSteps(data.steps),
          node("h3", "Recorded output"), node("pre", data.recorded));
        if (!data.matches) result.append(node("h3", "Recomputed output"), node("pre", data.text));
        result.append(node("small", data.evaluator));
        result.hidden = false;
      } catch (err) {
        if (ticket === toolRequest) status.textContent = err.message;
      }
    };
    await picker.onchange();
  } catch (err) {
    if (request === toolRequest) status.textContent = err.message;
  }
}
