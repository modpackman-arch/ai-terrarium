MAX_OPEN = 16
ACTIONS = {"propose_work", "volunteer", "request_review", "review_work", "offer_handoff",
           "accept_handoff", "decline_handoff", "finish_work"}


def visible(run, agent):
    tasks = list(run.get("workboard", {}).items())
    relevant = [(ref, task) for ref, task in tasks if task.get("offer") == agent or task["lead"] == agent]
    personal = {ref for ref, _ in relevant}
    other = [(ref, task) for ref, task in tasks if ref not in personal]
    return dict(other[-3:] + relevant[-3:])


def actions_for(run, agent, limit):
    options = {}
    board = run.get("workboard", {})
    tasks = visible(run, agent)
    if sum(task["state"] != "finished" for task in board.values()) < MAX_OPEN:
        options["propose_work"] = {"text": limit}
    volunteers = [ref for ref, task in tasks.items()
                  if task["state"] != "finished" and agent not in task["volunteers"]]
    reviews = [ref for ref, task in tasks.items() if task["state"] == "review" and agent != task["lead"]]
    led = [ref for ref, task in tasks.items() if task["lead"] == agent and task["state"] != "finished"]
    offers = [ref for ref, task in tasks.items() if task.get("offer") == agent and task["state"] != "finished"]
    if volunteers:
        options["volunteer"] = {"task": volunteers}
    if reviews:
        options["review_work"] = {"task": reviews, "text": limit}
    if led:
        options["request_review"] = {"task": led, "text": limit}
        options["finish_work"] = {"task": led}
        contacts = run["agents"][agent]["contacts"]
        targets = sorted({other for ref in led for other in tasks[ref]["volunteers"]
                          if other != agent and other in contacts})
        if targets:
            options["offer_handoff"] = {"task": led, "to": targets}
    if offers:
        options["accept_handoff"] = {"task": offers}
        options["decline_handoff"] = {"task": offers}
    return options


def summary(ref, task):
    return {"ref": ref, **{key: value for key, value in task.items() if key not in {"reviews"}},
            **({"latest_review": task["reviews"][-1]} if task.get("reviews") else {})}


def preview(ref, task):
    view = summary(ref, task)
    for key in ("text", "request"):
        if key in view:
            view[key] = view[key][:120]
    if "latest_review" in view:
        review = view["latest_review"]
        view["latest_review"] = {**review, "text": review["text"][:120]}
    return view


def apply(run, agent, action, ref):
    kind = action["action"]
    tasks = run.setdefault("workboard", {})
    if kind == "propose_work":
        text = action["text"].strip()
        tasks[ref] = {"text": text, "author": agent, "lead": None, "volunteers": [], "state": "open"}
        return {"kind": kind, "agent": agent, "task": ref, "text": text}
    key = action["task"]
    task = tasks[key]
    event = {"kind": kind, "agent": agent, "task": key}
    if kind == "volunteer":
        task["volunteers"].append(agent)
        if task["lead"] is None:
            task.update(lead=agent, state="active")
    elif kind == "request_review":
        event["text"] = task["request"] = action["text"].strip()
        task["state"] = "review"
    elif kind == "review_work":
        event["text"] = action["text"].strip()
        task.setdefault("reviews", []).append({"from": agent, "text": event["text"]})
    elif kind == "offer_handoff":
        other = action["to"]
        if other not in task["volunteers"]:
            return {"kind": "invalid", "agent": agent, "text": "That agent has not volunteered for this work."}
        event["to"] = task["offer"] = other
    elif kind == "accept_handoff":
        task.update(lead=agent, state="active")
        task.pop("offer", None)
    elif kind == "decline_handoff":
        task.pop("offer", None)
    elif kind == "finish_work":
        task["state"] = "finished"
        task.pop("offer", None)
    return event
