from itertools import combinations
from . import messages
from .abilities import contact
from .text import PREVIEW_CHARS

GROUP_ACTIONS = {"share_group", "invite_group", "accept_group", "bridge_post", "post_public"}
MAX_LINKS = 24
MAX_INVITES = 48


def introduce(run, agents, via):
    for first, second in combinations(sorted(set(agents)), 2):
        contact(run, first, second, via)


def contacts_for_group(run, group):
    members = run["groups"][group]["members"]
    introduce(run, members, "group")
    for link in run.get("group_links", {}).values():
        if group in link["groups"]:
            other = next(key for key in link["groups"] if key != group)
            introduce(run, members + run["groups"][other]["members"], "link")


def shared_groups(run, agent):
    person = run["agents"][agent]
    return {
        key: run["groups"][key]
        for key, sharer in person.get("shared_groups", {}).items()
        if sharer in run["groups"].get(key, {}).get("members", [])
    }


def linked_groups(run, agent):
    return {
        ref: link for ref, link in run.get("group_links", {}).items()
        if any(agent in run["groups"][group]["members"] for group in link["groups"])
    }


def group_invites(run, agent):
    return {
        ref: invite for ref, invite in run.get("group_invites", {}).items()
        if agent in run["groups"][invite["target"]]["members"]
    }


def actions_for(run, agent, groups, limit):
    options = {}
    known = set(groups) | set(shared_groups(run, agent))
    contacts = run["agents"][agent]["contacts"]
    if groups and contacts:
        options["share_group"] = {"group": groups, "to": contacts}
    if groups and len(known) > 1 and len(run.get("group_invites", {})) < MAX_INVITES:
        if len(run.get("group_links", {})) < MAX_LINKS:
            options["invite_group"] = {"group": groups, "target_group": sorted(known)}
    if invites := group_invites(run, agent):
        if len(run.get("group_links", {})) < MAX_LINKS:
            options["accept_group"] = {"invitation": list(invites)}
    if links := linked_groups(run, agent):
        options["bridge_post"] = {"link": list(links), "text": limit}
    if agent in run.get("board", {}).get("members", []):
        options["post_public"] = {"text": limit}
    return options


def observe(run, agent):
    groups = run["groups"]
    return {
        "shared_groups": [
            {"ref": ref, "name": group["name"][:PREVIEW_CHARS]} for ref, group in shared_groups(run, agent).items()
        ],
        "group_invitations": [
            {"ref": ref, "from_group": groups[invite["source"]]["name"][:PREVIEW_CHARS],
             "to_group": groups[invite["target"]]["name"][:PREVIEW_CHARS]}
            for ref, invite in group_invites(run, agent).items()
        ],
        "group_links": [
            {"ref": ref, "groups": [groups[key]["name"][:PREVIEW_CHARS] for key in link["groups"]], "posts": link["posts"][-3:]}
            for ref, link in linked_groups(run, agent).items()
        ],
        "public_board": (
            run["board"]["posts"][-6:] if agent in run.get("board", {}).get("members", []) else []
        ),
    }


def observer_view(run):
    board = run.get("board", {})
    return {"open": bool(board.get("members")), "members": board.get("members", [])}


def update_board(run):
    # A registered arrival counts toward the next opening or expansion.
    # Existing forum memberships remain in place while those contacts form.
    agents = set(run["agents"])
    if len(agents) < 2 or any(not (agents - {key}).issubset(person["contacts"]) for key, person in run["agents"].items()):
        return None
    board = run.setdefault("board", {"members": [], "posts": []})
    if agents != set(board["members"]):
        event = "expanded" if board["members"] else "opened"
        board["members"] = sorted(agents)
        return event
    return None


def apply(run, agent, action, ref):
    kind = action["action"]
    event = {"kind": kind, "agent": agent}
    if kind == "share_group":
        group, other = action["group"], action["to"]
        run["agents"][other].setdefault("shared_groups", {})[group] = agent
        event.update(group=group, to=other)
    elif kind == "invite_group":
        source, target = action["group"], action["target_group"]
        groups = {source, target}
        invites = run.setdefault("group_invites", {})
        links = run.get("group_links", {})
        if (source == target or any({i["source"], i["target"]} == groups for i in invites.values())
                or any(set(link["groups"]) == groups for link in links.values())):
            return {"kind": "invalid", "agent": agent, "text": "Those groups already have a link or invitation."}
        invites[ref] = {"source": source, "target": target, "by": agent}
        event.update(group=source, target_group=target, invitation=ref)
        messages.receipt(run, agent, "Group-link invitation sent.")
    elif kind == "accept_group":
        invite = run["group_invites"].pop(action["invitation"])
        groups = [invite["source"], invite["target"]]
        run.setdefault("group_links", {})[ref] = {"groups": groups, "posts": []}
        introduce(run, run["groups"][groups[0]]["members"] + run["groups"][groups[1]]["members"], "link")
        if invite.get("by"):
            messages.receipt(run, invite["by"], "Your group-link invitation was accepted.")
        event.update(groups=groups, link=ref)
    else:
        return messages.publish(run, agent, kind, ref, action["text"], link=action.get("link"))
    return event
