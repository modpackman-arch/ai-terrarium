from .abilities import contact

MAX_INBOX = 32
FULL_TEXT_TURNS = 3
MESSAGE_ACTIONS = {"direct", "say_nearby", "group_post", "bridge_post", "post_public", "reply_message"}


def add_inbox(run, agent, item, group=None):
    inbox = run["agents"][agent]["inbox"]
    inbox.append((item, group))
    if len(inbox) > MAX_INBOX:
        index = next((i for i, (entry, _) in enumerate(inbox[:-1])
                      if not entry.get("ref") or entry.get("answered")), 1)
        del inbox[index]


def group_members(run, group):
    return run["groups"].get(group, {}).get("members", [])


def accessible(run, agent):
    eligible = []
    for item, group in run["agents"][agent]["inbox"]:
        if group and agent not in group_members(run, group):
            continue
        if item.get("via") == "bridge_post":
            linked = run.get("group_links", {}).get(item["link"], {})
            if not any(agent in group_members(run, key) for key in linked.get("groups", [])):
                continue
        eligible.append(item)
    return eligible


def visible(run, agent):
    eligible = accessible(run, agent)
    pending = next((item for item in eligible if item.get("ref") and not item.get("answered")
                    and item["from"] in run["agents"]), None)
    unread = next((item for item in eligible if item.get("unread") and item is not pending), None)
    picked = [item for item in (pending, unread) if item is not None]
    remainder = [item for item in eligible if all(item is not chosen for chosen in picked)]
    return remainder[-(6 - len(picked)):] + picked


def earlier_mail(person, item):
    """Age only mail that actually made it into this agent's fitted input."""
    return ("preview_turn" in item and not item.get("unread")
            and person["turns"] - item["preview_turn"] >= FULL_TEXT_TURNS)


def agent_view(run, agent, item):
    if "ref" not in item:
        return item
    view = {key: item[key] for key in ("ref", "text", "via", "unread", "group", "link", "reply_to") if key in item}
    source = item["from"]
    if item["via"] != "say_nearby" or source in run["agents"][agent]["contacts"]:
        view["from"] = source
    if source == agent and "to" in item:
        view["to"] = item["to"]
    if source != agent and item.get("answered"):
        view["replied"] = True
    person = run["agents"][agent]
    if earlier_mail(person, item):
        view.update(text="", truncated=True, previewed_turns_ago=person["turns"] - item["preview_turn"])
    return view


def acknowledge(person, view, *, track_age=False):
    refs = {item.get("ref") for item in view.get("messages", [])}
    for item, _ in person["inbox"]:
        if "ref" in item and item["ref"] in refs:
            item["unread"] = False
            if track_age:
                item.setdefault("preview_turn", person["turns"])


def receipt(run, agent, text):
    receipts = run["agents"][agent].setdefault("receipts", [])
    receipts.append(text)
    del receipts[:-3]


def publish(run, agent, kind, ref, text, *, to=None, group=None, link=None, nearby=(), reply_to=None):
    event = {"kind": kind, "agent": agent, "ref": ref, "text": text}
    msg = {"ref": ref, "via": kind, "from": agent, "text": text, "unread": True}
    if reply_to:
        event["reply_to"] = msg["reply_to"] = reply_to
    if kind == "direct":
        recipients = [to]
        event["to"] = to
    elif kind == "say_nearby":
        recipients = nearby
    elif kind == "group_post":
        recipients = group_members(run, group)
        event["group"] = msg["group"] = group
    else:
        channel = run["board"] if kind == "post_public" else run["group_links"][link]
        if kind == "bridge_post":
            event["link"] = msg["link"] = link
            recipients = sorted({member for key in channel["groups"] for member in group_members(run, key)})
        else:
            recipients = channel["members"]
        channel["posts"].append({key: msg[key] for key in ("ref", "from", "text", "reply_to") if key in msg})
        del channel["posts"][:-24]
    recipients = [other for other in recipients if other != agent]
    if not recipients:
        receipt(run, agent, "No other recipient received the message.")
    else:
        for other in recipients:
            add_inbox(run, other, msg.copy(), group)
        receipt(run, agent, "Message delivered.")
    if kind in {"direct", "group_post"}:
        add_inbox(run, agent, {**msg, "unread": False, "answered": True, **({"to": to} if to else {})}, group)
    event["recipients"] = recipients
    return event


def in_range(speaker, nearby):
    return any(speaker in targets for targets in nearby.values())


def respond(run, agent, action, ref, nearby):
    item = next((m for m in accessible(run, agent) if m.get("ref") == action["reply_to"] and m["from"] != agent), None)
    if item is None or item["from"] not in run["agents"]:
        return {"kind": "invalid", "agent": agent, "text": "Message unavailable."}
    source, kind = item["from"], item["via"]
    targets = ()
    new_contact = False
    if kind == "say_nearby":
        if not in_range(source, nearby):
            return {"kind": "invalid", "agent": agent, "text": "The speaker is out of range."}
        targets = (source,)
        new_contact = contact(run, agent, source, "speech")
    item["answered"] = True
    result = publish(run, agent, kind, ref, action["text"], to=source,
                     group=item.get("group"), link=item.get("link"), nearby=targets, reply_to=item["ref"])
    if new_contact:
        result.update(to=source, contact=True)
        receipt(run, source, f"You met Agent {agent}.")
        receipt(run, agent, f"You met Agent {source}.")
    return result
