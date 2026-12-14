"""Optional, voluntary exchanges, agreements and local cultural records."""

from . import environment, messages

ACTION_HELP = {
    "offer_trade": "Offer one unit for a different material or nothing. Both agents must be here at acceptance.",
    "propose_agreement": "Suggest private, nonbinding terms to a contact.",
    "accept_proposal": "Accept the listed terms. A trade transfers both sides here immediately.",
    "decline_proposal": "Decline an incoming proposal without transferring anything.",
    "cancel_proposal": "Withdraw a proposal you made.",
    "end_agreement": "End an agreement you joined. No penalty.",
    "deposit": "Give one unit to a store here (24 units max). Any visitor can take public stock. Group stock is for members.",
    "withdraw": "Take one unit from a public or group store here. Use the listed store/material.",
    "post_sign": "Leave or replace your public sign on this tile.",
    "remove_sign": "Remove your sign here.",
    "publish_entry": "Add a title and text to this tile's public library.",
    "read_entry": "Read a local library entry. Its text replaces your last reading.",
    "remove_entry": "Remove your own entry here. Readers keep past observations.",
}
ACTIONS = frozenset(ACTION_HELP)
MAX_PENDING = 3
MAX_AGREEMENTS = 3
MAX_ENTRIES = 8
MAX_STORE = 24


def start():
    return {"proposals": {}, "agreements": {}, "sites": {}}


def site_at(run, person):
    return run["society"]["sites"].get(environment.tile_key(person), {})


def scopes(run, agent):
    return ["public", *(key for key, group in run["groups"].items() if agent in group["members"])]


def between(record, agent):
    return agent in (record["from"], record["to"])


def same_tile(run, first, second):
    a, b = run["agents"][first], run["agents"][second]
    return (a["x"], a["y"]) == (b["x"], b["y"])


def visible_record(record, agent):
    outgoing = record["from"] == agent
    return {**{k: v for k, v in record.items() if k not in ("from", "to")},
            "peer": record["to"] if outgoing else record["from"], "outgoing": outgoing}


def publication(record, person, agent, *, catalogue=False):
    # A signature recognisable to a contact never introduces a stranger.
    result = {k: v for k, v in record.items() if k != "author" and not (catalogue and k == "text")}
    if record["author"] == agent:
        result["own"] = True
    elif record["author"] in person["contacts"]:
        result["from"] = record["author"]
    return result


def view(run, agent):
    data = run["society"]
    person = run["agents"][agent]
    site = site_at(run, person)
    result = {}
    for key in ("proposals", "agreements"):
        records = [visible_record(r, agent) for r in data[key].values() if between(r, agent)]
        if records:
            result[key] = records
    if signs := site.get("signs"):
        result["signs"] = [publication(s, person, agent) for s in signs.values()]
    if library := site.get("library"):
        result["library"] = [publication(s, person, agent, catalogue=True) for s in library.values()]
    if reading := person.get("reading"):
        result["reading"] = reading.copy()
    stores = site.get("stores", {})
    accessible = [{"store": scope, "stock": stores[scope].copy()} for scope in scopes(run, agent) if scope in stores]
    if accessible:
        result["stores"] = accessible
    return result


def agreement_count(data, agent):
    return sum(between(item, agent) for item in data["agreements"].values())


def actions_for(run, agent):
    data = run["society"]
    person = run["agents"][agent]
    site = site_at(run, person)
    contacts = person["contacts"]
    options = {"post_sign": {"text": 120}}
    if agent in site.get("signs", {}):
        options["remove_sign"] = {}
    library = site.get("library", {})
    if len(library) < MAX_ENTRIES:
        options["publish_entry"] = {"title": 40, "text": 320}
    if library:
        options["read_entry"] = {"entry": list(library)}
        if own := [ref for ref, entry in library.items() if entry["author"] == agent]:
            options["remove_entry"] = {"entry": own}

    inventory = person.get("inventory", {})
    capacity = run.get("environment", {}).get("config", {}).get("capacity", 0)
    space = sum(inventory.values()) < capacity
    if capacity:
        stores = site.get("stores", {})
        allowed = scopes(run, agent)
        free = [scope for scope in allowed if sum(stores.get(scope, {}).values()) < MAX_STORE]
        if inventory and free:
            options["deposit"] = {"store": free, "material": list(inventory)}
        units = [f"{scope}/{material}" for scope in allowed for material in stores.get(scope, {})]
        if space and units:
            options["withdraw"] = {"unit": units}

    pending = data["proposals"]
    sent = [ref for ref, item in pending.items() if item["from"] == agent]
    incoming = [ref for ref, item in pending.items() if item["to"] == agent]
    agreements = [ref for ref, item in data["agreements"].items() if between(item, agent)]
    if len(sent) < MAX_PENDING:
        if contacts and len(agreements) < MAX_AGREEMENTS:
            options["propose_agreement"] = {"to": list(contacts), "text": 160}
        here = [other for other in contacts if same_tile(run, agent, other)]
        if inventory and here:
            requests = [name for name in environment.MATERIALS if any(name != give for give in inventory)]
            options["offer_trade"] = {"to": here, "give": list(inventory),
                                      "request": [*requests, "nothing"]}
    if sent:
        options["cancel_proposal"] = {"proposal": sent}
    if incoming:
        options["decline_proposal"] = {"proposal": incoming}
        eligible = []
        for ref in incoming:
            item = pending[ref]
            if item["type"] == "agreement":
                if len(agreements) < MAX_AGREEMENTS:
                    eligible.append(ref)
            elif same_tile(run, agent, item["from"]):
                payment = item["request"]
                if (space and payment == "nothing") or payment in inventory:
                    eligible.append(ref)
        if eligible:
            options["accept_proposal"] = {"proposal": eligible}
    if agreements:
        options["end_agreement"] = {"agreement": agreements}
    return options


def invalid(agent, text):
    return {"kind": "invalid", "agent": agent, "text": text}


def propose(run, agent, action, ref):
    data = run["society"]
    peer = action["to"]
    pending = data["proposals"]
    if ref in pending or ref in data["agreements"]:
        return invalid(agent, "Proposal reference already in use.")
    if sum(item["to"] == peer for item in pending.values()) >= MAX_PENDING:
        return invalid(agent, "Proposal unavailable.")
    item = {"ref": ref, "from": agent, "to": peer, "round": run["round"]}
    if action["action"] == "offer_trade":
        if action["give"] == action["request"]:
            return invalid(agent, "Request a different material or nothing.")
        item.update(type="trade", give=action["give"], request=action["request"])
    else:
        item.update(type="agreement", text=action["text"])
    pending[ref] = item
    messages.receipt(run, agent, f"Proposal sent to Agent {peer}.")
    return {"kind": action["action"], "agent": agent, **item}


def resolve(run, agent, action):
    data = run["society"]
    kind = action["action"]
    ending = kind == "end_agreement"
    records = data["agreements" if ending else "proposals"]
    ref = action["agreement" if ending else "proposal"]
    item = records[ref]
    sender = item["from"]
    peer = item["to"] if sender == agent else sender
    event = {"kind": kind, "agent": agent, "to": peer, "proposal": ref, "type": item["type"]}
    if item["type"] == "trade":
        event.update(give=item["give"], request=item["request"], offered_by=sender)
    else:
        event["text"] = item["text"]
    if kind == "accept_proposal":
        if item["type"] == "trade":
            # The recipient's capacity/payment and location were rechecked in
            # actions_for. Never advertise the sender's current inventory.
            source = run["agents"][sender]["inventory"]
            target = run["agents"][agent]["inventory"]
            give, request = item["give"], item["request"]
            if not source.get(give):
                return invalid(agent, "Trade unavailable. Nothing transferred.")
            environment.adjust(source, give, -1)
            environment.adjust(target, give, 1)
            if request != "nothing":
                environment.adjust(target, request, -1)
                environment.adjust(source, request, 1)
            event["inventory"] = target.copy()
        else:
            if agreement_count(data, sender) >= MAX_AGREEMENTS:
                return invalid(agent, "Agreement unavailable.")
            data["agreements"][ref] = {**item, "accepted": run["round"]}
    del records[ref]
    verb = {"end_agreement": "ended", "cancel_proposal": "cancelled",
            "decline_proposal": "declined", "accept_proposal": "accepted"}[kind]
    summary = f"{item['give']} for {item['request']}" if item["type"] == "trade" else item["text"]
    for who, other in ((agent, peer), (peer, agent)):
        messages.receipt(run, who, f"{item['type'].capitalize()} with Agent {other} {verb}. {summary}")
    return event


def local_action(run, agent, action, ref):
    person = run["agents"][agent]
    sites = run["society"]["sites"]
    key = environment.tile_key(person)
    site = sites.setdefault(key, {})
    kind = action["action"]
    event = {"kind": kind, "agent": agent, "location": [person["x"], person["y"]]}
    if kind in ("deposit", "withdraw"):
        stores = site.setdefault("stores", {})
        if kind == "deposit":
            scope, material, amount = action["store"], action["material"], 1
        else:
            scope, material = action["unit"].split("/", 1)
            amount = -1
        stock = stores.setdefault(scope, {})
        environment.adjust(stock, material, amount)
        environment.adjust(person["inventory"], material, -amount)
        if not stock:
            del stores[scope]
        event.update(store=scope, material=material, inventory=person["inventory"].copy())
    elif kind in ("post_sign", "publish_entry"):
        record = {"ref": ref, "author": agent, "text": action["text"], "round": run["round"]}
        if kind == "post_sign":
            site.setdefault("signs", {})[agent] = record
        else:
            if ref in site.get("library", {}):
                return invalid(agent, "Entry reference already in use.")
            record["title"] = action["title"]
            site.setdefault("library", {})[ref] = record
        event.update(record)
    elif kind == "remove_sign":
        event["ref"] = site["signs"].pop(agent)["ref"]
    elif kind == "remove_entry":
        event["ref"] = site["library"].pop(action["entry"])["ref"]
    elif kind == "read_entry":
        entry = site["library"][action["entry"]]
        person["reading"] = publication(entry, person, agent)
        event.update(ref=entry["ref"], title=entry["title"])
    for name in list(site):
        if not site[name]:
            del site[name]
    if not site:
        del sites[key]
    return event


def release_stores(run, group):
    """The last member may always leave. Keep abandoned stock on its original tile."""
    released = 0
    sites = run["society"]["sites"]
    for key, site in list(sites.items()):
        stock = site.get("stores", {}).pop(group, None)
        if not stock:
            continue
        x, y = map(int, key.split(","))
        tile = environment.tile_at(run, {"x": x, "y": y})
        run["environment"]["tiles"][key] = tile
        for material, count in stock.items():
            environment.adjust(tile["loose"], material, count)
            released += count
        if not site["stores"]:
            del site["stores"]
        if not site:
            del sites[key]
    return released


def act(run, agent, action, ref):
    """Called after checking the acting agent's live options and exact fields."""
    kind = action["action"]
    if kind in ("offer_trade", "propose_agreement"):
        return propose(run, agent, action, ref)
    if kind in ("accept_proposal", "decline_proposal", "cancel_proposal", "end_agreement"):
        return resolve(run, agent, action)
    return local_action(run, agent, action, ref)


def observer_view(run):
    data = run["society"]
    result = {key: list(data[key].values()) for key in ("proposals", "agreements")}
    result.update(stores=[], signs=[], library=[])
    for key, site in data["sites"].items():
        location = list(map(int, key.split(",")))
        for scope, stock in site.get("stores", {}).items():
            result["stores"].append({"location": location, "store": scope, "stock": stock})
        for category in ("signs", "library"):
            result[category].extend({"location": location, **record} for record in site.get(category, {}).values())
    return result


def demo_action(view, turn, agent):
    """Exercise the same choices as model agents without privileged world access."""
    def recipient(contacts):
        # Spread scripted offers among known contacts when many agents meet.
        ordered = sorted(contacts)
        return next((other for other in ordered if other > agent), ordered[0])

    options = view["actions"]
    if turn == 2 and "offer_trade" in options:
        trade = options["offer_trade"]
        return {"action": "offer_trade", "to": recipient(trade["to"]), "give": trade["give"][0], "request": "nothing"}
    if turn in (3, 5) and "accept_proposal" in options:
        return {"action": "accept_proposal", "proposal": options["accept_proposal"]["proposal"][0]}
    if turn == 4 and "propose_agreement" in options:
        return {"action": "propose_agreement", "to": recipient(options["propose_agreement"]["to"]),
                "text": "I will leave a sign for the next visitor."}
    if turn == 6 and "post_sign" in options:
        x, y = view["location"]
        return {"action": "post_sign", "text": f"Meeting place ({x}, {y})"}
    if turn == 7 and "public" in options.get("deposit", {}).get("store", []):
        return {"action": "deposit", "store": "public", "material": options["deposit"]["material"][0]}
    if turn == 8 and "publish_entry" in options:
        return {"action": "publish_entry", "title": "Field notes", "text": "I stopped here to look around."}
    if turn == 9 and "read_entry" in options:
        entries = view["society"]["library"]
        entry = next((item for item in entries if not item.get("own")), entries[0])
        return {"action": "read_entry", "entry": entry["ref"]}
    if turn == 10 and "reading" in view["society"]:
        return {"action": "wait"}
    if turn == 11 and "withdraw" in options:
        return {"action": "withdraw", "unit": options["withdraw"]["unit"][0]}
