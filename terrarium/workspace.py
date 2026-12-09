import random
import re

from .habitat import HEIGHT, WIDTH, dimensions

SITE_RADIUS = 2
FILE_LIMIT = 12
NAME_LIMIT = 24
FILE_SIZE = 2048
PAGE_SIZE = 160
ACTIONS = {"read_file", "write_file", "append_file", "share_workspace"}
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


def available_actions(run, person, text_limit):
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
    return actions


def view_for(run, person):
    if not person.get("workspace_found"):
        return None
    view = {"files": sorted(run.get("files", {}))}
    if shared_by := person.get("workspace_shared_by"):
        view["shared_by"] = shared_by
    if result := person.get("workspace_result"):
        view["result"] = result.copy()
    return view


def act(run, agent, person, action):
    if not person.get("workspace_found"):
        return {"kind": "invalid", "agent": agent, "text": "Action unavailable."}

    kind = action["action"]
    if kind == "share_workspace":
        recipient = action["to"]
        if recipient not in share_targets(run, person):
            return {"kind": "invalid", "agent": agent, "text": "Action unavailable."}
        run["agents"][recipient].update(workspace_found=True, workspace_shared_by=agent)
        return {"kind": kind, "agent": agent, "to": recipient}

    name = action["name"]
    files = run.setdefault("files", {})
    current = files.get(name)
    error = None
    if kind == "read_file" and current:
        page = int(action["page"])
        text = current["text"]
        pages = page_count(text)
        if 1 <= page <= pages:
            offset = (page - 1) * PAGE_SIZE
            person["workspace_result"] = {
                "name": name, "page": page, "pages": pages, "text": text[offset:offset + PAGE_SIZE],
            }
            return {"kind": kind, "agent": agent, "file": name, "page": page}
        error = f"This file has {pages} page(s)."
    elif kind in ("read_file", "append_file") and not current:
        error = "File unavailable."

    if kind != "read_file" and error is None:
        content = action["text"]
        if kind == "append_file":
            content = current["text"] + content
        if not FILE_NAME.fullmatch(name) or ".." in name:
            error = "Use a plain file name with letters, digits, periods, underscores, or hyphens."
        elif current is None and len(files) >= FILE_LIMIT:
            error = "The folder is full. You can overwrite or append to an existing file."
        elif len(content) > FILE_SIZE:
            error = f"A file can contain up to {FILE_SIZE} characters."
        else:
            files[name] = {"text": content, "writer": agent}
            person["workspace_result"] = {"name": name, "saved": True}
            return {"kind": kind, "agent": agent, "file": name, "text": action["text"]}

    person["workspace_result"] = {"name": name, "error": error}
    return {"kind": "invalid", "agent": agent, "file": name, "text": error}


def observer_view(run):
    x, y = site(run["seed"], *dimensions(run))
    return {
        "x": x, "y": y, "radius": SITE_RADIUS,
        "discovered": [key for key, person in run["agents"].items() if person.get("workspace_found")],
        "files": [{"name": name, **file} for name, file in sorted(run.get("files", {}).items())],
    }
