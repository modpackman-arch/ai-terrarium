"""Seeded resources and local interactions, with only changed tiles saved in the run."""

import random
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field


class EnvironmentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    wood_percent: int = Field(18, ge=0, le=100)
    stone_percent: int = Field(12, ge=0, le=100)
    stock: int = Field(3, ge=1, le=99)
    capacity: int = Field(6, ge=1, le=99)
    construction: bool = True
    regrow_every: int = Field(0, ge=0, le=2400)
    day_length: int = Field(0, ge=0, le=2400)


MATERIALS = ("wood", "stone")
RECIPES = {"lookout": {"wood": 2}, "cairn": {"stone": 2}}
CAIRN_RANGE = 3
ACTION_HELP = {
    "gather": "Take one unit here, picking up loose material first.",
    "drop": "Leave one carried unit here.",
    "build": "Spend the listed materials here. A lookout extends sight and speech by one tile. A cairn is visible within three tiles.",
    "dismantle": "Take down your structure here. All materials fall on this tile.",
}
ACTIONS = frozenset(ACTION_HELP)


def start(config):
    options = EnvironmentConfig.model_validate(config).model_dump()
    return {"config": options, "tiles": {}, "regrown": 0}


@lru_cache(maxsize=8)
def _layout(seed, width, height, wood, stone):
    # One digit per cell, bit 0 for wood and bit 1 for stone. This independent
    # stream cannot change spawn selection, turn order or inference seeds.
    rng = random.Random(f"habitat-v1:{seed}")
    return "".join(str(int(rng.randrange(100) < wood) + 2 * int(rng.randrange(100) < stone))
                   for _ in range(width * height))


def layout(run):
    cfg = run["environment"]["config"]
    return _layout(run["seed"], run["width"], run["height"], cfg["wood_percent"], cfg["stone_percent"])


def tile_key(person):
    return f"{person['x']},{person['y']}"


def initial(run, x, y):
    flags = int(layout(run)[y * run["width"] + x])
    stock = run["environment"]["config"]["stock"]
    return {name: stock for index, name in enumerate(MATERIALS) if flags & (1 << index)}


def tile_at(run, person):
    tile = run["environment"]["tiles"].get(tile_key(person))
    if tile is None:
        return {"stock": initial(run, person["x"], person["y"]), "loose": {}}
    return tile


def available(tile):
    return {name: count for name in MATERIALS
            if (count := tile["stock"].get(name, 0) + tile["loose"].get(name, 0))}


def light(run):
    duration = run["environment"]["config"]["day_length"]
    if not duration:
        return None
    return "night" if ((run["round"] - 1) // duration) % 2 else "day"


def radius(run, person):
    distance = run["vision_radius"]
    if run.get("environment"):
        distance -= light(run) == "night"
        distance += tile_at(run, person).get("structure") == "lookout"
    return max(0, distance)


def view(run, person):
    env = run["environment"]
    cfg = env["config"]
    tile = tile_at(run, person)
    data = {"resources": available(tile), "inventory": person["inventory"].copy(),
            "capacity": cfg["capacity"], "sight_and_speech_range": radius(run, person)}
    if phase := light(run):
        data["light"] = phase
    if cfg["construction"]:
        data["recipes"] = {name: cost.copy() for name, cost in RECIPES.items()}
        if tile.get("structure"):
            data["structure"] = tile["structure"]
        # Landmarks disclose offsets only. Never expose builders, other
        # inventories, surrounding stock or the global distribution.
        offsets = []
        x, y = person["x"], person["y"]
        for dy in range(-CAIRN_RANGE, CAIRN_RANGE + 1):
            for dx in range(-CAIRN_RANGE, CAIRN_RANGE + 1):
                if (dx or dy) and env["tiles"].get(f"{x+dx},{y+dy}", {}).get("structure") == "cairn":
                    offsets.append([dx, dy])
        data["cairn_range"] = CAIRN_RANGE
        if offsets:
            data["cairn_offsets"] = offsets
    return data


def actions_for(run, agent):
    person = run["agents"][agent]
    cfg = run["environment"]["config"]
    inventory = person["inventory"]
    tile = tile_at(run, person)
    actions = {}
    if sum(inventory.values()) < cfg["capacity"] and (resources := available(tile)):
        actions["gather"] = {"material": list(resources)}
    if inventory:
        actions["drop"] = {"material": list(inventory)}
    if cfg["construction"]:
        if tile.get("owner") == agent:
            actions["dismantle"] = {"structure": [tile["structure"]]}
        elif not tile.get("structure"):
            builds = [name for name, cost in RECIPES.items()
                      if all(inventory.get(material, 0) >= amount for material, amount in cost.items())]
            if builds:
                actions["build"] = {"structure": builds}
    return actions


def adjust(items, material, amount):
    count = items.get(material, 0) + amount
    if count:
        items[material] = count
    else:
        items.pop(material, None)


def act(run, agent, action):
    """Recheck the live tile before making any transfers, including simultaneous rounds."""
    kind = action["action"]
    fields = actions_for(run, agent).get(kind)
    if (not fields or action.keys() != fields.keys() | {"action"}
            or any(action[field] not in values for field, values in fields.items())):
        return {"kind": "invalid", "agent": agent, "text": "Materials, capacity or building site unavailable."}
    person = run["agents"][agent]
    inventory = person["inventory"]
    tile = tile_at(run, person)
    run["environment"]["tiles"][tile_key(person)] = tile
    event = {"kind": kind, "agent": agent, "location": [person["x"], person["y"]]}
    if kind in ("gather", "drop"):
        material = action["material"]
        if kind == "gather":
            source = "loose" if tile["loose"].get(material) else "stock"
            adjust(tile[source], material, -1)
            adjust(inventory, material, 1)
            event["source"] = source
        else:
            adjust(inventory, material, -1)
            adjust(tile["loose"], material, 1)
        event["material"] = material
    else:
        structure = action["structure"]
        cost = RECIPES[structure]
        if kind == "build":
            for material, amount in cost.items():
                adjust(inventory, material, -amount)
            tile.update(structure=structure, owner=agent)
        else:
            for material, amount in cost.items():
                adjust(tile["loose"], material, amount)
            del tile["structure"], tile["owner"]
        event.update(structure=structure, materials=cost.copy())
    event["inventory"] = inventory.copy()
    return event


def finish_round(run):
    """Run once on a committed round boundary, independent of elapsed time."""
    env = run["environment"]
    completed = run["round"] - 1
    cfg = env["config"]
    change = {"round": completed}
    if cfg["day_length"] and completed % cfg["day_length"] == 0:
        change["light"] = light(run)
    if cfg["regrow_every"] and completed % cfg["regrow_every"] == 0:
        restored = 0
        for key, tile in env["tiles"].items():
            x, y = map(int, key.split(","))
            if tile["stock"].get("wood", 0) < initial(run, x, y).get("wood", 0):
                adjust(tile["stock"], "wood", 1)
                restored += 1
        if restored:
            change["regrown"] = restored
            env["regrown"] += restored
    return change if len(change) > 1 else None


def observer_view(run):
    env = run["environment"]
    pattern = layout(run)
    cfg = env["config"]
    totals = {name: {"initial": (pattern.count(flag) + pattern.count("3")) * cfg["stock"],
                     "regrown": env["regrown"] if name == "wood" else 0, "carried": 0, "built": 0}
              for name, flag in zip(MATERIALS, "12")}
    for name, row in totals.items():
        row["available"] = row["initial"]
        row["carried"] = sum(agent["inventory"].get(name, 0) for agent in run["agents"].values())
        if run.get("society"):
            row["stored"] = sum(stock.get(name, 0) for site in run["society"]["sites"].values()
                                for stock in site.get("stores", {}).values())
    for key, tile in env["tiles"].items():
        before = initial(run, *map(int, key.split(",")))
        after = available(tile)
        for name, row in totals.items():
            row["available"] += after.get(name, 0) - before.get(name, 0)
            row["built"] += RECIPES.get(tile.get("structure"), {}).get(name, 0)
    return {**env, "layout": pattern, "light": light(run), "totals": totals}
