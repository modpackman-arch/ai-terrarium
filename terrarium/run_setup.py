from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path

from .habitat import dimensions
from .world import DEFAULT_THINKING_TOKENS, LOCAL_RUN_MODES, SYSTEM_PROMPT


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
    founders = [person for person in run["agents"].values() if person["joined"] == 1]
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
        "workspace_width": run.get("workspace_width"), "workspace_height": run.get("workspace_height"),
        "disable_inspect_terrain": run.get("disable_inspect_terrain", False),
        "memory_config": run.get("memory_config"),
        **({"spawns": run["spawns"]} if run.get("spawns") else {}),
    }
