from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path

from .generations import people
from .habitat import dimensions
from .world import DEFAULT_THINKING_TOKENS, LOCAL_RUN_MODES, SYSTEM_PROMPT, create_run, show_wait_count


def instantiate(config, seed, now):
    """Create a fresh world from a credential-free, validated template."""
    options = config["options"].copy()
    options["show_wait_count"] = show_wait_count(options)
    options.pop("wait_feedback", None)
    options.setdefault("show_tile_count", False)
    options["spawns"] = [tuple(s) if s else None for s in options["spawns"]]
    run = create_run(seed, config["count"], config["mode"], now, **options)
    run["limits"] = config["limits"]
    run["deadline"] = now + 60 * run["limits"]["minutes"]
    for agent, profile in config["profiles"].items():
        run["agents"][agent].update(profile)
    return run


def started(run, engine, build):
    modes = {"demo": "Demo", "model": "Model", "mixed": "Mixed", "api": "API-only"}
    agents = run["agents"]
    setup = capture(run, engine, build)
    return {
        "kind": "started", "time": run["started"], "text": modes[run["mode"]] + " run started.",
        **{k: run[k] for k in ("seed", "width", "height", "vision_radius", "reasoning", "parallel", "local_slots")},
        "agents": len(agents), "engine": setup["engine"], "setup": setup,
        "local_models": [a["model"] for a in agents.values() if not a["provider"] and a.get("model")],
        "system_prompts": {agent: a["system_prompt"] for agent, a in agents.items() if "system_prompt" in a},
        "hosted": [{k: a[k] for k in ("provider", "model", "budget")} for a in agents.values() if a["provider"]],
        **({"batch": run["batch"]} if run.get("batch") else {}),
    }


def build_info():
    root = Path(__file__).parent
    files = [*root.glob("*.py"), *(file for file in (root / "static").iterdir()
                                  if file.suffix in {".js", ".css", ".html"})]
    digest = sha256()
    for file in sorted(files):
        digest.update(file.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256(file.read_bytes()).digest())
    try:
        release = version("ai-terrarium")
    except PackageNotFoundError:
        release = None
    return {"version": release, "fingerprint": digest.hexdigest()[:16]}


def lineup(rows):
    return [dict(profile, count=sum(1 for _ in peers)) for profile, peers in groupby(rows)]


def capture(run, engine=None, build=None):
    founders = [person for person in people(run).values() if person["joined"] == 1]
    local = []
    hosted = []
    for person in founders:
        profile = {"model": person.get("model"), "system_prompt": person.get("system_prompt", SYSTEM_PROMPT)}
        if person["provider"]:
            hosted.append({**profile, "provider": person["provider"], "budget": person["budget"]})
        elif run["mode"] in LOCAL_RUN_MODES:
            local.append(profile)
    width, height = dimensions(run)
    return {
        "mode": run["mode"], "seed": run["seed"], "width": width, "height": height, "agents": len(founders),
        "reasoning": run["reasoning"], "parallel": run.get("parallel", False),
        "local_slots": run.get("local_slots", 1), "local": lineup(local), "hosted": lineup(hosted),
        "engine": engine if run["mode"] in LOCAL_RUN_MODES else None, "build": build,
        "round_limit": run.get("round_limit"), "thinking_tokens": run.get("thinking_tokens", DEFAULT_THINKING_TOKENS),
        **({"limits": run["limits"]} if run.get("limits") else {}),
        "workspace_width": run.get("workspace_width"), "workspace_height": run.get("workspace_height"),
        "disable_inspect_terrain": run.get("disable_inspect_terrain", False),
        "spatial_memory": run.get("spatial_memory", False),
        "show_wait_count": show_wait_count(run),
        "show_tile_count": run.get("show_tile_count", False),
        "environment_config": run.get("environment", {}).get("config"),
        **({"generation_config": run["generations"]["config"]} if run.get("generations") else {}),
        "societies": bool(run.get("society")),
        "agent_tools": run.get("agent_tools", False),
        "memory_config": run.get("memory_config"),
        **({"spawns": run["spawns"]} if run.get("spawns") else {}),
    }
