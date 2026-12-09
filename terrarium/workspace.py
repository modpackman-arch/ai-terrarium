import random
import re
from difflib import unified_diff

from .habitat import HEIGHT, WIDTH, dimensions
from . import workboard

SITE_RADIUS = 2
FILE_LIMIT = 12
NAME_LIMIT = 24
FILE_SIZE = 2048
PAGE_SIZE = 160
HISTORY_PAGE_SIZE = 5
ACTIONS = {"read_file", "write_file", "append_file", "share_workspace", "read_revision",
           "list_revisions", "comment_revision", "merge_draft", "watch_file", "unwatch_file"} | workboard.ACTIONS
FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,23}")


def site(seed, width=WIDTH, height=HEIGHT):
    rng = random.Random(seed ^ 0x57A9)
    # Keep the discovery area clear of the inner spawn columns on compact maps.
    max_jitter = width // 8 - SITE_RADIUS - 1
    dx = max(-max_jitter, min(max_jitter, rng.randint(-2, 2)))
    return width // 2 + dx, height // 2 + rng.randint(-2, 2)


def discover(run, person):
    if person.get("workspace_found"):
        return False
    x, y = site(run["seed"], *dimensions(run))
    if max(abs(person["x"] - x), abs(person["y"] - y)) > SITE_RADIUS:
        return False
    person["workspace_found"] = True
    return True


def page_count(text):
    return (len(text) + PAGE_SIZE - 1) // PAGE_SIZE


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
                                            "parent": None, "draft": False}}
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


def describe_version(ref, revision):
    view = {"ref": ref, "file": revision["file"], "writer": revision["writer"], "parent": revision["parent"],
            "draft": revision["draft"], **({"merged": True} if revision.get("merged") else {})}
    if comments := revision.get("comments"):
        view["comment"] = {"from": comments[-1]["from"], "text": comments[-1]["text"][:120]}
    return view


def available_actions(run, agent, text_limit):
    person = run["agents"][agent]
    if not person.get("workspace_found"):
        return {}
    files = run.get("files", {})
    actions = {"write_file": {"name": NAME_LIMIT, "text": text_limit}}
    if targets := share_targets(run, person):
        actions["share_workspace"] = {"to": targets}
    if files:
        pages = max(page_count(file["text"]) for file in files.values())
        actions["read_file"] = {"name": sorted(files), "page": [str(page) for page in range(1, pages + 1)]}
        writable = sorted(name for name, file in files.items() if len(file["text"]) < FILE_SIZE)
        if writable:
            actions["append_file"] = {"name": writable, "text": text_limit}
        watching = person.get("watching", [])
        unwatched = [name for name in files if name not in watching]
        if unwatched:
            actions["watch_file"] = {"name": unwatched}
        if watching:
            actions["unwatch_file"] = {"name": watching}
        max_history = max((len(file.get("versions", {})) or 1) for file in files.values())
        actions["list_revisions"] = {"name": list(files), "page": [str(page) for page in
                                    range(1, (max_history - 1) // HISTORY_PAGE_SIZE + 2)]}
        revisions = visible_versions(run, agent)
        if revisions:
            max_pages = max(page_count(revision["text"]) for revision in revisions.values())
            actions["read_revision"] = {"revision": list(revisions), "page": [str(page) for page in range(1, max_pages + 1)]}
            actions["comment_revision"] = {"revision": list(revisions), "text": text_limit}
            if drafts := [ref for ref, version in revisions.items() if version["draft"]]:
                actions["merge_draft"] = {"revision": drafts, "text": FILE_SIZE}
    actions.update(workboard.actions_for(run, agent, text_limit))
    return actions


def view_for(run, agent, person):
    if not person.get("workspace_found"):
        return None
    view = {"files": sorted(run.get("files", {}))}
    if shared_by := person.get("workspace_shared_by"):
        view["shared_by"] = shared_by
    if result := person.get("workspace_result"):
        view["result"] = result.copy()
    recent = visible_versions(run, agent)
    if recent:
        view["revisions"] = [describe_version(ref, revision) for ref, revision in recent.items()]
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
    offset = (page - 1) * PAGE_SIZE
    person["workspace_result"] = {
        "name": name, "page": page, "pages": pages, "text": content[offset:offset + PAGE_SIZE],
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
    elif len(content) > FILE_SIZE:
        error = f"A file can contain up to {FILE_SIZE} characters."
    else:
        error = None
    if error:
        person["workspace_result"] = {"name": name, "error": error}
        return {"kind": "invalid", "agent": agent, "file": name, "text": error}

    draft = base != current
    file = files.setdefault(name, {})
    history = file.setdefault("versions", {current: records[current]} if current in records else {})
    history[ref] = {"file": name, "text": content, "writer": agent, "parent": base, "draft": draft,
                    "turn": run["turns"] + 1}
    event = {"kind": "workspace_conflict" if draft else kind, "agent": agent, "file": name,
             "revision": ref, "parent": base, "text": text}
    if draft:
        person["workspace_result"] = {"name": name, "revision": ref, "draft": True}
    else:
        file.update(text=content, writer=agent, revision=ref)
        person["workspace_result"] = {"name": name, "saved": True, "revision": ref}
        if draft_ref:
            history[draft_ref].update(draft=False, merged=True)
            history[ref]["merged_from"] = draft_ref
            event.update(merged_from=draft_ref, merged_writer=history[draft_ref]["writer"])
    run.setdefault("file_updates", []).append(ref)
    return event


def act(run, agent, person, action, ref, bases=None):
    if not person.get("workspace_found"):
        return {"kind": "invalid", "agent": agent, "text": "Action unavailable."}

    kind = action["action"]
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
            note = {"from": agent, "text": action["text"].strip(), "turn": run["turns"] + 1}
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
    records = [dict(ref=ref, **record) for ref, record in versions(run).items() if record["file"] == name]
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
    return {
        "x": x, "y": y, "radius": SITE_RADIUS,
        "discovered": [key for key, person in run["agents"].items() if person.get("workspace_found")],
        "files": [{"name": name, "text": file["text"], "writer": file["writer"],
                   "revision": file.get("revision"),
                   "revisions": len(file.get("versions", {})),
                   "comments": sum(len(version.get("comments", [])) for version in file.get("versions", {}).values()),
                   "drafts": sum(version["draft"] for version in file.get("versions", {}).values())}
                  for name, file in sorted(run.get("files", {}).items())],
        "work": [workboard.summary(ref, task) for ref, task in run.get("workboard", {}).items()],
    }
