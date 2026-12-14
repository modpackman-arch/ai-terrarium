import json
import random
from difflib import unified_diff

from .habitat import HEIGHT, WIDTH, dimensions
from .text import PAGE_NUMBER, page_count, page_text
from . import tool_data, workboard, workspace_tools

SITE_RADIUS = 2
FILE_LIMIT = 12
NAME_LIMIT = tool_data.NAME_LIMIT
HISTORY_PAGE_SIZE = 5
DOC_LIMIT = 4
DOC_LENGTH = 640
TOOL_HELP = {
    **tool_data.HELP,
    "run_tool_version": "Run an exact tool revision with JSON text, including its pinned steps.",
    "document_tool": "Add shared usage notes to a specific tool revision.",
    "read_tool_docs": "Read a page of the notes for a tool revision.",
}
TOOL_RUNS = {"run_tool", "run_tool_on_file", "run_tool_on_data", "run_tool_version"}
ACTIONS = {"read_file", "write_file", "append_file", "share_workspace", "read_revision", "make_tool",
           "run_tool", "run_tool_on_file", "read_tool_result",
           "list_revisions", "comment_revision", "merge_draft", "watch_file", "unwatch_file"} | workboard.ACTIONS | TOOL_HELP.keys()
FILE_NAME = tool_data.NAME


def site(seed, width=WIDTH, height=HEIGHT):
    rng = random.Random(seed ^ 0x57A9)
    # Keep the discovery area clear of the inner spawn columns on compact maps.
    max_jitter = max(0, width // 8 - SITE_RADIUS - 1)
    dx = max(-max_jitter, min(max_jitter, rng.randint(-2, 2)))
    return width // 2 + dx, max(0, min(height - 1, height // 2 + rng.randint(-2, 2)))


def bounds(run):
    width, height = dimensions(run)
    x, y = site(run["seed"], width, height)
    size_x = min(width, run.get("workspace_width") or 2 * SITE_RADIUS + 1)
    size_y = min(height, run.get("workspace_height") or 2 * SITE_RADIUS + 1)
    left = min(max(0, x - size_x // 2), width - size_x)
    top = min(max(0, y - size_y // 2), height - size_y)
    return left, top, size_x, size_y


def discover(run, person):
    if person.get("workspace_found"):
        return False
    left, top, width, height = bounds(run)
    if not (left <= person["x"] < left + width and top <= person["y"] < top + height):
        return False
    person["workspace_found"] = True
    return True


def share_targets(run, person):
    return [agent for agent in person["contacts"] if not run["agents"][agent].get("workspace_found")]


def heads(run):
    return {name: file.get("revision", "initial:" + name) for name, file in run.get("files", {}).items()}


def versions(run):
    result = {}
    for name, file in run.get("files", {}).items():
        records = file.get("versions")
        if records is None:
            records = {"initial:" + name: {"file": name, "text": file["text"], "writer": file["writer"],
                                            "parent": None, "draft": False,
                                            **({"tool": True} if file.get("tool") else {})}}
        result.update(records)
    return result


def visible_versions(run, agent):
    records = versions(run)
    person = run["agents"][agent]
    pinned = person.get("workspace_result", {}).get("revision")
    drafts = [ref for ref, revision in records.items() if revision.get("draft")]
    recent = list(run.get("file_updates", []))[-4:]
    watched = [ref for ref in run.get("file_updates", []) if records[ref]["file"] in person.get("watching", [])]
    selection = person.get("history_selection")
    history_refs = []
    if selection:
        refs_for_file = [ref for ref, revision in reversed(records.items()) if revision["file"] == selection["name"]]
        offset = (selection["page"] - 1) * HISTORY_PAGE_SIZE
        history_refs = refs_for_file[offset:offset + HISTORY_PAGE_SIZE]
    refs = list(dict.fromkeys([*recent, *list(heads(run).values())[-4:], *watched[-3:],
                              *drafts[-4:], *history_refs, pinned]))
    return {ref: records[ref] for ref in refs if ref in records}


def describe_version(ref, revision, enhanced=False):
    view = {"ref": ref, "file": revision["file"], "writer": revision["writer"], "parent": revision["parent"],
            "draft": revision["draft"], **({"merged": True} if revision.get("merged") else {})}
    if comments := revision.get("comments"):
        view["comment"] = {"from": comments[-1]["from"], "text": comments[-1]["text"][:120]}
    if enhanced and revision.get("tool"):
        view["tool"] = True
        if steps := revision.get("steps"):
            view["steps"] = steps.copy()
        if docs := revision.get("docs"):
            view["docs"] = len(docs)
            view["usage"] = docs[-1]["text"][:96]
    return view


def tool_snapshot(run, agent):
    if run.get("agent_tools") and run["agents"][agent].get("workspace_found"):
        return {"data": tool_data.snapshot(run, agent),
                "docs": {ref: len(row["docs"]) for ref, row in versions(run).items() if row.get("docs")}}
    return None


def available_actions(run, agent, text_limit):
    person = run["agents"][agent]
    if not person.get("workspace_found"):
        return {}
    files = run.get("files", {})
    actions = {"write_file": {"name": NAME_LIMIT, "text": text_limit},
               "make_tool": {"name": NAME_LIMIT, "text": text_limit}}
    if person.get("tool_result", {}).get("pages", 0) > 1:
        actions["read_tool_result"] = {"page": PAGE_NUMBER}
    if targets := share_targets(run, person):
        actions["share_workspace"] = {"to": targets}
    tools = sorted(name for name, file in files.items() if file.get("tool"))
    if run.get("agent_tools"):
        actions.update(tool_data.options(run, agent, tools))
    if files:
        if tools:
            actions["run_tool"] = {"name": tools, "text": text_limit}
            actions["run_tool_on_file"] = {"name": tools, "input_file": sorted(files)}
        actions["read_file"] = {"name": sorted(files), "page": PAGE_NUMBER}
        actions["append_file"] = {"name": sorted(files), "text": text_limit}
        watching = person.get("watching", [])
        unwatched = [name for name in files if name not in watching]
        if unwatched:
            actions["watch_file"] = {"name": unwatched}
        if watching:
            actions["unwatch_file"] = {"name": watching}
        actions["list_revisions"] = {"name": list(files), "page": PAGE_NUMBER}
        revisions = visible_versions(run, agent)
        if revisions:
            actions["read_revision"] = {"revision": list(revisions), "page": PAGE_NUMBER}
            actions["comment_revision"] = {"revision": list(revisions), "text": text_limit}
            if drafts := [ref for ref, version in revisions.items() if version["draft"]]:
                actions["merge_draft"] = {"revision": drafts, "text": text_limit}
            if run.get("agent_tools"):
                executable = {ref: record for ref, record in revisions.items() if record.get("tool")}
                if executable:
                    actions["run_tool_version"] = {"revision": list(executable), "text": text_limit}
                if writable := [ref for ref, row in executable.items() if len(row.get("docs", [])) < DOC_LIMIT]:
                    actions["document_tool"] = {"revision": writable, "text": DOC_LENGTH}
                if documented := [ref for ref, row in executable.items() if row.get("docs")]:
                    actions["read_tool_docs"] = {"revision": documented, "page": PAGE_NUMBER}
    actions.update(workboard.actions_for(run, agent, text_limit))
    return actions


def view_for(run, agent, person):
    if not person.get("workspace_found"):
        return None
    files = run.get("files", {})
    view = {"files": sorted(files), "tool_help": workspace_tools.HELP}
    enhanced = run.get("agent_tools", False)
    if enhanced:
        view["tool_help"] += (' Chain 2-4 steps with pipe("first.tool", "second.tool"). '
                              'Saving pins the current revisions. JSON is limited to 8192 bytes. '
                              'Slots use private/name (6 per agent) or shared/name (8 per workspace).')
        view["data"] = tool_data.index(tool_data.snapshot(run, agent))
        view["tool_heads"] = {name: ref for name, ref in heads(run).items() if files[name].get("tool")}
        if result := person.get("tool_result"):
            view["last_tool_result"] = {k: result[k] for k in ("name", "revision", "ref", "pages")}
    if tools := sorted(name for name, file in files.items() if file.get("tool")):
        view["tools"] = tools
    if shared_by := person.get("workspace_shared_by"):
        view["shared_by"] = shared_by
    if person.get("workspace_inherited"):
        view["inherited"] = True
    if result := person.get("workspace_result"):
        view["result"] = result.copy()
    recent = visible_versions(run, agent)
    if recent:
        view["revisions"] = [describe_version(ref, revision, enhanced) for ref, revision in recent.items()]
    if watching := person.get("watching"):
        view["watching"] = watching
        records = versions(run)
        updates = [ref for ref in run.get("file_updates", []) if records[ref]["file"] in watching]
        if updates:
            view["watched_updates"] = [describe_version(ref, records[ref]) for ref in updates[-3:]]
    if selection := person.get("history_selection"):
        view["history"] = selection.copy()
    if tasks := workboard.visible(run, agent):
        view["work"] = [workboard.preview(ref, task) for ref, task in tasks.items()]
    return view


def read(run, agent, person, name, content, page, ref=None):
    pages = page_count(content)
    if not 1 <= page <= pages:
        error = f"This file has {pages} page(s)."
        person["workspace_result"] = {"name": name, "error": error}
        return {"kind": "invalid", "agent": agent, "file": name, "text": error}
    person["workspace_result"] = {
        "name": name, "page": page, "pages": pages, "text": page_text(content, page),
    }
    event = {"kind": "read_file", "agent": agent, "file": name, "page": page}
    if ref:
        person["workspace_result"]["revision"] = ref
        event.update(kind="read_revision", revision=ref)
    return event


def edit(run, agent, person, kind, name, ref, text, bases, draft_ref=None):
    files = run.setdefault("files", {})
    current = heads(run).get(name)
    base = bases.get(name) if bases is not None else current
    records = versions(run)
    source = records.get(base, {})
    content = source.get("text", "") + text if kind == "append_file" else text
    if not FILE_NAME.fullmatch(name) or ".." in name:
        error = "Use a plain file name with letters, digits, periods, underscores, or hyphens."
    elif current is None and len(files) >= FILE_LIMIT:
        error = "The folder is full. You can overwrite or append to an existing file."
    elif kind == "append_file" and base is None:
        error = "File unavailable."
    elif kind == "make_tool" and not name.endswith(".tool"):
        error = "Use a .tool file name."
    else:
        error = None
    is_tool = name.endswith(".tool")
    plan = {}
    if error is None and is_tool:
        try:
            if run.get("agent_tools"):
                plan = workspace_tools.plan(name, content, heads(run) if bases is None else bases, records)
            else:
                workspace_tools.compile_expression(content, strict=False)
        except ValueError as exc:
            error = str(exc)
    if error:
        person["workspace_result"] = {"name": name, "error": error}
        return {"kind": "invalid", "agent": agent, "file": name, "text": error}

    draft = base != current
    file = files.setdefault(name, {})
    history = file.setdefault("versions", {current: records[current]} if current in records else {})
    history[ref] = {"file": name, "text": content, "writer": agent, "parent": base, "draft": draft,
                    "turn": run["turns"] + 1}
    if is_tool:
        history[ref].update(tool=True, **plan)
    event = {"kind": "workspace_conflict" if draft else kind, "agent": agent, "file": name,
             "revision": ref, "parent": base, "text": text, **plan}
    if draft:
        person["workspace_result"] = {"name": name, "revision": ref, "draft": True}
    else:
        file.update(text=content, writer=agent, revision=ref)
        if is_tool:
            file["tool"] = True
        person["workspace_result"] = {"name": name, "saved": True, "revision": ref}
        if draft_ref:
            history[draft_ref].update(draft=False, merged=True)
            history[ref]["merged_from"] = draft_ref
            event.update(merged_from=draft_ref, merged_writer=history[draft_ref]["writer"])
    run.setdefault("file_updates", []).append(ref)
    return event


def invoke_tool(run, agent, person, action, bases, ref, snapshot):
    kind = action["action"]
    snapshot_heads = heads(run) if bases is None else bases
    records = versions(run)
    revision = action["revision"] if kind == "run_tool_version" else snapshot_heads.get(action["name"])
    program = records.get(revision)
    name = program["file"] if program else action.get("name", "tool")
    event = {"kind": kind, "agent": agent, "file": name, "revision": revision}
    try:
        if not program or not program.get("tool") or name != action.get("name", name):
            raise ValueError("Tool unavailable.")
        if kind == "run_tool_on_file":
            filename = action["input_file"]
            input_revision = snapshot_heads.get(filename)
            record = records.get(input_revision)
            if not record or record["file"] != filename:
                raise ValueError("Input file unavailable.")
            raw = json.dumps(record["text"], ensure_ascii=False)
            event.update(input_file=filename, input_revision=input_revision)
        elif kind == "run_tool_on_data":
            key = action["data_key"]
            record = tool_data.get(snapshot["data"], key, agent)
            raw = record["text"]
            event.update(data_key=key, input_revision=record["ref"])
        else:
            raw = action["text"]
        if run.get("agent_tools"):
            result, trace = workspace_tools.execute(records, revision, raw)
            event.update(ref=ref, input=raw, steps=trace, evaluator=workspace_tools.ENGINE)
        else:
            if kind == "run_tool":
                event["input"] = raw
            value = workspace_tools.run(program["text"], raw, strict=False)
            result = json.dumps(value, ensure_ascii=False, allow_nan=False)
            result.encode("utf-8")
    except ValueError as exc:
        person["workspace_result"] = {"name": name, "error": str(exc)}
        return {**event, "kind": "invalid", "requested": kind, "text": str(exc)}
    person["tool_result"] = {"name": name, "revision": revision, "pages": page_count(result), "text": result}
    if run.get("agent_tools"):
        person["tool_result"].update(ref=ref, steps=event["steps"])
    show_tool_result(agent, person, 1)
    return {**event, "text": result}


def verify_tool_run(run, event):
    """Recompute recorded JSON only. No state, inference or live file heads are involved."""
    if event.get("kind") not in TOOL_RUNS or event.get("evaluator") != workspace_tools.ENGINE:
        raise ValueError("No compatible execution recorded.")
    records = versions(run)
    result, steps = workspace_tools.execute(records, event["revision"], event["input"])
    return {"matches": result == event["text"] and steps == event["steps"], "text": result, "steps": steps}


def documentation(run, agent, person, action, snapshot):
    target = action["revision"]
    record = versions(run).get(target)
    if not record or not record.get("tool"):
        raise ValueError("Tool revision unavailable.")
    name = record["file"]
    event = {"kind": action["action"], "agent": agent, "file": name, "revision": target}
    notes = record.get("docs", [])
    if action["action"] == "document_tool":
        if len(notes) >= DOC_LIMIT:
            raise ValueError("This revision already has four usage notes.")
        run["files"][name].setdefault("versions", {target: record})
        record.setdefault("docs", []).append({"from": agent, "turn": run["turns"] + 1, "text": action["text"]})
        person["workspace_result"] = {"name": name, "revision": target, "documented": True}
        return {**event, "text": action["text"]}
    content = "\n\n".join(f"Agent {note['from']} · Turn {note['turn']}\n{note['text']}"
                          for note in notes[:snapshot["docs"].get(target, 0)])
    page = int(action["page"])
    if not 1 <= page <= page_count(content):
        raise ValueError("Documentation page unavailable.")
    person["workspace_result"] = {"name": name, "revision": target, "documentation": True,
                                  "page": page, "pages": page_count(content), "text": page_text(content, page)}
    return {**event, "page": page}


def show_tool_result(agent, person, page):
    result = person.get("tool_result")
    if not result or not 1 <= page <= result["pages"]:
        return {"kind": "invalid", "agent": agent, "text": "Tool result page unavailable."}
    person["workspace_result"] = {**result, "page": page, "text": page_text(result["text"], page), "tool": True}
    return {"kind": "read_tool_result", "agent": agent, "page": page}


def act(run, agent, person, action, ref, bases=None, snapshot=None):
    if not person.get("workspace_found"):
        return {"kind": "invalid", "agent": agent, "text": "Action unavailable."}

    kind = action["action"]
    if kind in TOOL_HELP:
        if not run.get("agent_tools"):
            return {"kind": "invalid", "agent": agent, "text": "Action unavailable."}
        if snapshot is None:
            snapshot = tool_snapshot(run, agent)
        try:
            if kind in tool_data.ACTIONS:
                return tool_data.act(run, agent, action, ref, snapshot["data"])
            if kind in {"document_tool", "read_tool_docs"}:
                return documentation(run, agent, person, action, snapshot)
        except ValueError as exc:
            person["workspace_result"] = {"error": str(exc)}
            return {"kind": "invalid", "agent": agent, "requested": kind, "text": str(exc)}
    if kind in TOOL_RUNS:
        return invoke_tool(run, agent, person, action, bases, ref, snapshot)
    if kind == "read_tool_result":
        return show_tool_result(agent, person, int(action["page"]))
    if kind in workboard.ACTIONS:
        return workboard.apply(run, agent, action, ref)
    if kind == "share_workspace":
        recipient = action["to"]
        if recipient not in share_targets(run, person):
            return {"kind": "invalid", "agent": agent, "text": "Action unavailable."}
        run["agents"][recipient].update(workspace_found=True, workspace_shared_by=agent)
        return {"kind": kind, "agent": agent, "to": recipient}
    if kind in {"watch_file", "unwatch_file"}:
        name = action["name"]
        watched = person.setdefault("watching", [])
        if kind == "watch_file":
            watched.append(name)
        else:
            watched.remove(name)
        return {"kind": kind, "agent": agent, "file": name}
    if kind == "list_revisions":
        name, page = action["name"], int(action["page"])
        file = run.get("files", {}).get(name)
        count = (len(file.get("versions", {})) or 1) if file else 0
        pages = (count + HISTORY_PAGE_SIZE - 1) // HISTORY_PAGE_SIZE
        if not 1 <= page <= pages:
            return {"kind": "invalid", "agent": agent, "file": name, "text": f"This history has {pages} page(s)."}
        person["history_selection"] = {"name": name, "page": page, "pages": pages}
        return {"kind": kind, "agent": agent, "file": name, "page": page}
    if kind in {"read_revision", "comment_revision", "merge_draft"}:
        target = action["revision"]
        record = versions(run).get(target)
        if record is None:
            return {"kind": "invalid", "agent": agent, "text": "Revision unavailable."}
        name = record["file"]
        if kind == "read_revision":
            return read(run, agent, person, name, record["text"], int(action["page"]), target)
        if kind == "comment_revision":
            run["files"][name].setdefault("versions", {target: record})
            note = {"from": agent, "text": action["text"], "turn": run["turns"] + 1}
            record.setdefault("comments", []).append(note)
            return {"kind": kind, "agent": agent, "file": name, "revision": target, "text": note["text"]}
        if not record["draft"] and (bases is None or bases.get(name) == heads(run).get(name)):
            return {"kind": "invalid", "agent": agent, "text": "That revision is no longer an open draft."}
        return edit(run, agent, person, kind, name, ref, action["text"], bases, target)
    name = action["name"]
    if kind == "read_file":
        head = heads(run).get(name) if bases is None else bases.get(name)
        record = versions(run).get(head)
        if record is None:
            return {"kind": "invalid", "agent": agent, "file": name, "text": "File unavailable."}
        return read(run, agent, person, name, record["text"], int(action["page"]))
    return edit(run, agent, person, kind, name, ref, action["text"], bases)


def history(run, name):
    all_records = versions(run)
    records = [dict(ref=ref, **record) for ref, record in all_records.items() if record["file"] == name]
    for record in records:
        if "steps" in record:
            record["pipeline"] = [{"file": all_records[r]["file"], "revision": r} for r in record["steps"]]
    return {"current": heads(run).get(name), "revisions": records}


def revision_comparison(run, name, before, after):
    records = versions(run)
    old, new = records.get(before), records.get(after)
    if not old or not new or old["file"] != name or new["file"] != name:
        return None
    lines = unified_diff(old["text"].splitlines(keepends=True), new["text"].splitlines(keepends=True),
                         fromfile=before, tofile=after, lineterm="")
    return {
        "diff": "\n".join(line.removesuffix("\n") for line in lines),
        "earlier_comments": old.get("comments", []),
        "merged_from": new.get("merged_from"),
    }


def observer_view(run):
    x, y = site(run["seed"], *dimensions(run))
    left, top, width, height = bounds(run)
    return {
        "x": x, "y": y, "radius": SITE_RADIUS,
        "bounds": {"left": left, "top": top, "width": width, "height": height},
        "discovered": [key for key, person in run["agents"].items() if person.get("workspace_found")],
        **({"data": tool_data.observer_view(run)} if run.get("agent_tools") else {}),
        "files": [{"name": name, "text": file["text"], "writer": file["writer"],
                   "tool": file.get("tool", False),
                   "revision": file.get("revision"),
                   "revisions": len(file.get("versions", {})),
                   "comments": sum(len(version.get("comments", [])) for version in file.get("versions", {}).values()),
                   **({"docs": sum(len(v.get("docs", [])) for v in file.get("versions", {}).values())}
                      if run.get("agent_tools") else {}),
                   "drafts": sum(version["draft"] for version in file.get("versions", {}).values())}
                  for name, file in sorted(run.get("files", {}).items())],
        "work": [workboard.summary(ref, task) for ref, task in run.get("workboard", {}).items()],
    }
