import asyncio
import time
from contextlib import closing

import pytest

from terrarium import memory, messages, replay, server, world
from terrarium.inference import encode, model_view
from terrarium.storage import Storage


def test_only_consecutive_waits_add_a_number_to_the_observation():
    run = world.create_run(41, 1, "model", 0, show_tile_count=False)
    person = run["agents"]["01"]

    def observe():
        return world.observe(run, "01", world.choices(run, "01"))

    initial = observe()
    assert "consecutive_waits" not in initial
    for count in range(1, 53):
        world.advance(run, "01", "wait")
        assert observe() == {**initial, "consecutive_waits": count}
    for action in ("direct", "say_nearby", "inspect", "move", "invalid", "error", "skipped"):
        world.advance(run, "01", action)
        assert observe() == initial
        world.advance(run, "01", "wait")
        assert observe() == {**initial, "consecutive_waits": 1}
    assert "recent_actions" not in person


def test_full_turns_on_tile_continue_through_messages_and_reset_on_each_move():
    run = world.create_run(41, 2, "model", 0, spawns=[(0, 0), (5, 5)])
    world.contact(run, "01", "02")
    steps = [
        ({"action": "wait"}, 1, 1),
        ({"action": "inspect"}, 2, 0),
        ({"action": "direct", "to": "02", "text": "Hello"}, 3, 0),
        ({"action": "wait"}, 4, 1),
        ({"action": "move", "direction": "east"}, 0, 0),
        ({"action": "inspect"}, 1, 0),
        ({"action": "move", "direction": "west"}, 0, 0),
        ({"action": "wait"}, 1, 1),
    ]
    for i, (action, tile_turns, waits) in enumerate(steps):
        result = world.apply(run, "01", action, str(i))
        world.advance(run, "01", result["kind"])
        world.advance(run, "02", "wait")
        view = world.observe(run, "01", world.choices(run, "01"))
        assert view.get("turns_on_current_tile") == (tile_turns or None)
        assert view.get("consecutive_waits") == (waits or None)
        assert "turn_feedback" not in view
    assert run["agents"]["02"]["turns_on_current_tile"] == len(steps)


def test_tile_count_is_independent_of_wait_count_and_failed_moves_do_not_reset_it():
    run = world.create_run(41, 1, "model", 0, show_wait_count=False)
    for action in ("wait", "invalid", "inspect"):
        world.advance(run, "01", action)
    view = world.observe(run, "01", world.choices(run, "01"))
    assert view["turns_on_current_tile"] == 3
    assert "consecutive_waits" not in view


def test_repeated_messages_and_moves_produce_no_coaching(tmp_path, monkeypatch):
    path = tmp_path / "loops.db"

    async def decide(inference, keys, run, agent, view, reasoning):
        if agent == "01":
            return encode({"action": "direct", "to": "02", "text": "Still here."}), {}
        direction = "east" if run["round"] % 2 else "west"
        return encode({"action": "move", "direction": direction}), {}

    async def play(store):
        for _ in range(10):
            run = store.load()
            await server.take_round(store, None, path, {}, run, world.remaining_agents(run))

    monkeypatch.setattr(server, "select_action", decide)
    with closing(Storage(path)) as store:
        run = world.create_run(41, 2, "model", time.time(), reasoning=False, parallel=True,
                               spawns=[(0, 0), (4, 4)])
        world.contact(run, "01", "02")
        store.create(run, {"kind": "started"})
        asyncio.run(play(store))
        events = store.events(1, limit=500)
        assert sum(e["kind"] == "move" for e in events) == 10
        assert sum(e["kind"] == "direct" for e in events) == 10
        observations = [e for e in events if e["kind"] == "observation"]
        assert len(observations) == 20
        for row in observations:
            assert row["system"] == world.SYSTEM_PROMPT
            assert not {"turn_feedback", "consecutive_waits"} & row["view"].keys()
            expected = row["round"] - 1 if row["agent"] == "01" else 0
            assert row["view"].get("turns_on_current_tile") == (expected or None)
        assert any("spatial_memory" in row["view"] for row in observations)


@pytest.mark.parametrize("parallel", [False, True])
def test_wait_duration_counts_commits_not_attempts_and_survives_restart(tmp_path, monkeypatch, parallel):
    path = tmp_path / "wait.db"

    async def decide(inference, keys, run, agent, view, reasoning):
        if reasoning:
            return "", {}
        if agent == "02":
            return encode({"action": "inspect"}), {}
        return encode({"action": "wait"}), {}

    async def play(store, rounds):
        for _ in range(rounds):
            number = store.load()["round"]
            while (run := store.load())["round"] == number:
                agents = world.remaining_agents(run)
                await server.take_round(store, None, path, {}, run, agents if parallel else agents[:1])

    monkeypatch.setattr(server, "select_action", decide)
    with closing(Storage(path)) as store:
        run = world.create_run(41, 2, "model", time.time(), reasoning=True, parallel=parallel,
                               round_limit=4, thinking_tokens=2048)
        store.create(run, {"kind": "started"})
        asyncio.run(play(store, 3))
        frame = replay.timeline(store.db, 1)[-1]["id"]
    with closing(Storage(path)) as store:
        asyncio.run(play(store, 1))
        checkpoint, _ = replay.restore(store.db, 1, frame)
        assert checkpoint["agents"]["01"]["consecutive_waits"] == 3
        assert checkpoint["agents"]["02"]["turns_on_current_tile"] == 3
        end = store.load()
        assert end["agents"]["01"]["consecutive_waits"] == 4
        assert all(p["turns_on_current_tile"] == 4 for p in end["agents"].values())
        assert (end["turns"], end["attempts"]) == (8, 16)
        seen = [e for e in store.events(1, limit=200) if e["kind"] == "observation"]
        assert len(seen) == 16
        for row in seen:
            view = row["view"]
            assert "wait" in view["actions"] and row["system"] == world.SYSTEM_PROMPT
            assert "turn_feedback" not in view
            assert view.get("turns_on_current_tile", 0) == row["round"] - 1
            if row["agent"] == "02" or row["round"] == 1:
                assert "consecutive_waits" not in view
            else:
                assert view["consecutive_waits"] == row["round"] - 1


@pytest.mark.parametrize("mode,options", [
    ("demo", {}), ("model", {"show_wait_count": False}),
    ("model", {"memory_config": {"mode": "disabled"}}),
    ("model", {"memory_config": {"mode": "original"}}),
    ("model", {"memory_config": {"auto_create": False}}),
])
def test_no_wait_tracking_in_ineligible_runs(mode, options):
    run = world.create_run(41, 1, mode, 0, **options)
    for _ in range(4):
        world.advance(run, "01", "wait")
    assert "consecutive_waits" not in run["agents"]["01"]
    if options.get("show_wait_count") is not False:
        assert "turns_on_current_tile" not in run["agents"]["01"]


def test_custom_prompt_and_legacy_checkpoint_remain_untouched():
    run = world.create_run(41, 1, "model", 0)
    person = run["agents"]["01"]
    person["system_prompt"] = "Wait for my signal."
    for _ in range(4):
        world.advance(run, "01", "wait")
    assert "consecutive_waits" not in person and "turns_on_current_tile" not in person
    del person["system_prompt"], run["show_wait_count"], run["show_tile_count"]
    world.advance(run, "01", "wait")
    assert "consecutive_waits" not in person and "turns_on_current_tile" not in person
    run["wait_feedback"] = True
    person.update(consecutive_waits=6, recent_actions=["wait"] * 6)
    view = world.observe(run, "01", world.choices(run, "01"))
    assert view["consecutive_waits"] == 6 and "turn_feedback" not in view
    assert server.Start(wait_feedback=False).show_wait_count is False


def test_old_messages_stop_priming_recall_but_remain_readable_and_replyable():
    run = world.create_run(41, 2, "model", 0)
    world.contact(run, "01", "02")
    world.apply(run, "02", {"action": "direct", "to": "01", "text": "Stand by."}, "old")
    world.apply(run, "01", {"action": "direct", "to": "02", "text": "Confirmed."}, "own")
    inbox = world.observe(run, "01", world.choices(run, "01"))
    messages.acknowledge(run["agents"]["01"], inbox)
    world.apply(run, "02", {"action": "direct", "to": "01", "text": "See the ridge?"}, "new")
    view = world.observe(run, "01", world.choices(run, "01"))
    query = server._memory_query_text(server._recall_view(view))
    assert "ridge" in query and "Stand by." not in query and "Confirmed." not in query
    assert "Stand by." in server._memory_query_text(view)
    assert set(view["actions"]["reply_message"]["reply_to"]) == {"old", "new"}
    assert len(view["messages"]) == 3


def test_earlier_mail_can_be_reopened_without_replaying_it_on_every_turn():
    run = world.create_run(41, 2, "model", 0)
    world.contact(run, "01", "02")
    person = run["agents"]["01"]
    for ref in ("shown", "unseen"):
        world.apply(run, "02", {"action": "direct", "to": "01", "text": "Stand by " + ref}, ref)
    fitted = {"messages": [{"ref": "shown"}]}
    for _ in range(messages.FULL_TEXT_TURNS):
        messages.acknowledge(person, fitted, track_age=True)
        messages.acknowledge(person, fitted, track_age=True)
        world.advance(run, "01", "wait")
        world.advance(run, "02", "wait")
    options = world.choices(run, "01")
    view = world.observe(run, "01", options)
    mail = {item["ref"]: item for item in view["messages"]}
    assert mail["shown"]["previewed_turns_ago"] == messages.FULL_TEXT_TURNS
    assert mail["shown"]["text"] == "" and mail["shown"]["truncated"]
    assert mail["unseen"]["text"] == "Stand by unseen" and mail["unseen"]["unread"]
    assert "shown" in options["reply_message"]["reply_to"]
    read = {"action": "read_text", "ref": "shown", "page": "1"}
    assert not world.action_error(options, read)
    assert world.apply(run, "01", read, "read")["kind"] == "read_text"
    reopened = world.observe(run, "01", world.choices(run, "01"))
    assert "read_text" not in reopened["actions"]
    assert any(m["text"] == "Stand by shown" and not m["unread"] for m in reopened["messages"])
    assert "preview_turn" not in run["agents"]["02"]["inbox"][0][0]


def test_counts_are_optional_when_context_is_tight():
    view = {"location": [0, 0], "actions": {"wait": {}}, "signals": [{"ref": "s", "text": "new"}]}
    fitted = model_view({**view, "consecutive_waits": 3, "turns_on_current_tile": 8},
                        view_budget=memory.estimate_tokens(encode(view)))
    assert fitted == view
