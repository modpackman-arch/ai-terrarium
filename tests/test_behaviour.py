import asyncio
import json
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from terrarium import analysis, server, world
from terrarium.behaviour import EXAMPLE_LIMIT
from terrarium.inference import encode
from terrarium.storage import Storage


async def dormant(*args):
    await asyncio.Event().wait()


def report(run, events):
    stream = (dict(seq=i, **e) for i, e in enumerate(events, 1))
    return analysis.summarize(stream, run=run)["behaviour"]


def totals(result):
    return {k: m["value"] for k, m in result["metrics"].items()}


def observation(agent, attempt, point=(1, 1), **more):
    return {"kind": "observation", "agent": agent, "round": attempt, "attempt": attempt,
            "view": {"location": list(point), **more}}


def action(kind, agent="01", turn=1, **fields):
    return {"kind": kind, "agent": agent, "turn": turn, **fields}


def experiment(**options):
    return world.create_run(41, 3, "model", time.time(), **options)


def test_exploration_uses_first_locations_and_last_move_once():
    run = experiment()
    events = [
        observation("01", 1), observation("01", 2),
        action("move", attempt=2, direction="east"),
        observation("01", 3, (2, 1)), action("move", turn=2, attempt=3, direction="west"),
        observation("02", 4), action("invalid", "02", 3, requested="move"),
        observation("02", 5), action("move", "02", 4, attempt=5, direction="north"),
    ]
    data = report(run, events)
    counts = totals(data)
    assert (counts["tiles"], counts["moves"], counts["revisits"]) == (3, 3, 1)
    assert data["agents"]["01"]["tiles"] == data["agents"]["02"]["tiles"] == 2
    assert data["agents"]["03"]["tiles"] == 0
    assert data["paths"]["01"] == [[1, 1, 1], [2, 1, 3], [1, 1, 5]]
    assert data["metrics"]["tiles"]["examples"][-1]["events"] == [8, 9]
    assert data["metrics"]["revisits"]["examples"][0]["events"] == [4, 5]


def test_legacy_relative_coordinates_are_aligned_before_comparing_paths():
    run = experiment(spawns=[(4, 2), (3, 2), (1, 2)])
    del run["memory_config"]
    data = report(run, [observation("01", 1, (0, 0)), action("move", direction="west"),
                        observation("02", 2, (0, 0))])
    assert data["relative"]
    assert data["paths"]["01"][-1][:2] == [3, 2]
    assert totals(data)["tiles"] == 2


def test_network_follows_joins_departures_and_link_introductions():
    run = experiment()
    for a, b in [("01", "02"), ("02", "03"), ("01", "03")]:
        world.contact(run, a, b)
    events = [
        action("meet", to="02"), action("create_group", group="a"), action("join_group", "02", group="a"),
        action("leave_group", "01", group="a"), action("create_group", "03", group="b"),
        action("accept_group", "02", groups=["a", "b"], link="link"),
        action("join_group", "01", group="a"), action("meet", "01", to="02"),
    ]
    data = report(run, events)
    assert totals(data)["contacts"] == 3
    assert totals(data)["introductions"] == 2
    assert {tuple((e["a"], e["b"])): (e["via"], e["seq"]) for e in data["edges"]} == {
        ("01", "02"): ("meet", 1), ("02", "03"): ("link", 6), ("01", "03"): ("link", 7)}
    assert [row["contacts"] for row in data["agents"].values()] == [2, 2, 2]


def test_network_uses_recorded_state_when_a_link_has_no_logged_origin():
    run = experiment()
    world.contact(run, "01", "02")
    data = report(run, [action("answer_mark", to="02", contact=False, ref="a")])
    assert totals(data)["contacts"] == 1
    assert not data["metrics"]["contacts"]["examples"]
    assert data["edges"][0]["seq"] is None
    assert data["agents"]["03"]["contacts"] == 0


def test_messages_deduplicate_retries_inbox_and_forum_and_exclude_signals():
    msg = {"from": "01", "ref": "news", "text": "Camp = west"}
    sent = action("post_public", ref="news", text=msg["text"], recipients=["02", "03"])
    data = report(experiment(), [
        sent, observation("01", 1, public_board=[msg]),
        observation("02", 2, messages=[msg], public_board=[msg]),
        observation("02", 3, messages=[msg], public_board=[msg]),
        action("post_public", "02", 2, ref="reply", text="Thanks", reply_to="news", recipients=["01", "03"]),
        action("signal", recipients=["03"], deliveries={"03": "signal"}, ref="outside"),
        observation("03", 4, signals=[{"ref": "signal", "text": "Camp = west"}]),
        action("answer_signal", "03", 3, reply_to="signal", ref="outside"),
    ])
    assert data["channels"]["post_public"] == {"sent": 2, "deliveries": 4, "shown": 1, "replies": 1}
    assert data["metrics"]["replies"]["examples"][0]["events"] == [1, 3, 5]
    assert totals(data)["claims"] == 1 and totals(data)["echoes"] == 0
    assert data["agents"]["03"]["shown"] == 0


def test_knowledge_chain_requires_an_actual_observation_then_a_first_match():
    data = report(experiment(), [
        action("say_nearby", ref="s", recipients=["02", "03"], text="Site = meadow"),
        observation("02", 1, messages=[{"via": "say_nearby", "ref": "s", "text": "Site = meadow"}]),
        action("remember", "02", 2, text="site is MEADOW"),
        action("mark", "02", 3, text="Site = meadow", ref="same"),
        action("mark", "03", 4, text="Site = meadow", ref="before"),
        observation("03", 2, messages=[{"via": "say_nearby", "ref": "s", "text": "Site = meadow"}]),
        action("edit_note", "03", 5, text="Site = meadow"),
    ])
    assert totals(data)["claims"] == 2 and totals(data)["echoes"] == 1
    assert data["metrics"]["echoes"]["examples"][0]["events"] == [1, 2, 3]
    assert data["agents"]["03"]["echoes"] == 0


def test_library_catalogue_truncation_and_self_exposure_do_not_create_evidence():
    entry = {"ref": "e", "text": "Water = north"}
    events = [
        action("publish_entry", **entry), observation("02", 1, society={"library": [{"ref": "e", "title": "Water"}]}),
        action("read_entry", "02", ref="e"), observation("01", 2, society={"reading": entry}),
        action("mark", ref="m", text="Camp = east"),
        observation("03", 3, marks=[{"ref": "m", "text": "Camp = east", "truncated": True}]),
    ]
    data = report(experiment(), events)
    assert totals(data)["claims"] == totals(data)["readings"] == 0
    events.extend([observation("02", 4, society={"reading": entry}), observation("02", 5, society={"reading": entry}),
                   action("post_sign", "02", ref="sign", text="Water is north")])
    data = report(experiment(), events)
    assert totals(data)["claims"] == totals(data)["readings"] == totals(data)["echoes"] == 1
    assert data["metrics"]["echoes"]["examples"][0]["events"] == [1, 7, 9]


def test_tool_use_attributes_execution_to_the_original_revision():
    data = report(experiment(), [
        action("make_tool", file="sum.tool", revision="old"),
        action("write_file", "02", file="sum.tool", revision="new"),
        action("workspace_conflict", file="sum.tool", revision="draft"),
        action("run_tool_version", "02", file="sum.tool", revision="old", steps=[{}, {}]),
        action("run_tool_on_data", "02", file="sum.tool", revision="new"),
        action("invalid", "02", requested="run_tool", file="sum.tool"),
        action("document_tool", "03", file="sum.tool", revision="old"),
    ])
    assert data["tools"]["sum.tool"] == {"versions": 2, "executions": 2, "cross_author": 1}
    assert totals(data)["pipelines"] == totals(data)["documented"] == 1
    assert data["metrics"]["cross_author"]["examples"][0]["events"] == [1, 4]


def test_counts_are_not_limited_by_the_evidence_preview():
    data = report(experiment(), [action("inspect", turn=n) for n in range(1, 1240)])
    metric = data["metrics"]["inspections"]
    assert metric["value"] == metric["records"] == 1239
    assert len(metric["examples"]) == EXAMPLE_LIMIT
    assert data["materials"] is None


def test_read_only_analysis_stays_on_one_snapshot_during_a_live_save(tmp_path):
    path = tmp_path / "live snapshot.db"
    with closing(Storage(path)) as writer:
        run = writer.create(experiment(), {"kind": "started"})
        with closing(Storage(path, read_only=True)) as reader:
            before = reader.load(1)
            run["turns"] += 1
            writer.save(run, action("inspect"))
            assert reader.load(1) == before
            data = analysis.summarize(reader.analysis_events(1), run=before)["behaviour"]
            assert data["turns"] == totals(data)["inspections"] == 0
        with closing(Storage(path, read_only=True)) as reader:
            data = analysis.summarize(reader.analysis_events(1), run=reader.load(1))["behaviour"]
            assert data["turns"] == totals(data)["inspections"] == 1


def test_statements_require_matching_source_and_complete_visible_text():
    signal = {"ref": "report", "text": "West = closed", "truncated": True}
    events = [action("direct", ref="report", to="02", recipients=["02"], text="West = closed"),
              observation("02", 1, messages=[signal], text_page={"ref": "another", "text": "West = closed"}),
              observation("02", 2, messages=[{**signal, "truncated": False, "text": "West = open"}])]
    assert totals(report(experiment(), events))["claims"] == 0
    events.append(observation("02", 3, messages=[signal], text_page={"ref": "report", "page": 1, "pages": 1,
                                                                   "text": "West = closed"}))
    data = report(experiment(), events)
    assert data["metrics"]["claims"]["examples"][0]["events"] == [1, 4]
    assert totals(data)["shown"] == 1


async def play(store, path, rounds):
    for _ in range(rounds):
        number = store.load()["round"]
        while (run := store.load())["round"] == number:
            agents = world.remaining_agents(run)
            await server.take_round(store, None, path, {}, run, agents if run["parallel"] else agents[:1])
            assert store.load()["turns"] > run["turns"]


@pytest.mark.parametrize("parallel", [False, True])
def test_event_links_and_agent_isolation_across_restart_and_fork(tmp_path, monkeypatch, parallel):
    path = tmp_path / "evidence.db"
    async def decide(inference, keys, run, agent, view, reasoning):
        if run["round"] == 1 and agent == "01":
            return encode({"action": "direct", "to": "02", "text": "Beacon = north"}), {}
        if run["round"] == 2 and agent == "02":
            return encode({"action": "remember", "text": "Beacon is north"}), {}
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "simulate", dormant)
    monkeypatch.setattr(server, "select_action", decide)
    with closing(Storage(path)) as store:
        run = experiment(parallel=parallel, round_limit=2, spawns=[(1, 1), (1, 1), (50, 30)])
        store.create(run, {"kind": "started"})
        asyncio.run(play(store, path, 2))
        saved = store.load()
        assert saved["status"] == "finished"

    async def forbidden(*args):
        pytest.fail("Analysis must not run inference.")

    monkeypatch.setattr(server, "select_action", forbidden)
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        url = "/api/runs/1"
        original = client.get(url + "/export").content
        events = {e["seq"]: e for e in map(json.loads, original.splitlines())}
        result = client.get(url + "/analysis").json()
        data = result["behaviour"]
        assert result["contact_pairs"] == {"known": 1, "possible": 3}
        assert totals(data)["echoes"] == totals(data)["contacts"] == 1
        assert data["agents"]["03"]["claims"] == 0
        chain = data["metrics"]["echoes"]["examples"][0]["events"]
        assert [events[n]["kind"] for n in chain] == ["direct", "observation", "remember"]
        for metric in data["metrics"].values():
            for example in metric["examples"]:
                for seq in example["events"]:
                    assert client.get(f"{url}/events/{seq}").json() == events[seq]
        assert "Beacon" not in client.get(url + "/perspective/03").text
        assert original == client.get(url + "/export").content
        frame = client.get(url + "/replay").json()["frames"][-1]
        assert client.post(url + "/replay/" + str(frame["id"]) + "/branch", json={"round_limit": 3}).is_success
        child = client.get("/api/runs/2/analysis").json()["behaviour"]
        assert child["branch"]["run_id"] == 1
        assert totals(data) == totals(child)
        branch_chain = child["metrics"]["echoes"]["examples"][0]["events"]
        assert not set(chain) & set(branch_chain)
        assert client.get("/api/runs/2/events/" + str(chain[0])).status_code == 404
        assert client.get("/api/runs/1/events/0").status_code == 404
        assert client.get("/api/runs/1/events/" + str(2**80)).status_code == 404
        assert client.get("/api/runs/99/analysis").status_code == 404
    with closing(Storage(path)) as store:
        assert store.load(1) == saved


def test_resources_use_saved_balances_and_successful_transactions(tmp_path, monkeypatch):
    path = tmp_path / "resources.db"
    async def demo(inference, keys, run, agent, view, reasoning):
        return encode(server.demo_action(view, run["agents"][agent], 1, 1, agent=agent)), {}

    monkeypatch.setattr(server, "select_action", demo)
    with closing(Storage(path)) as store:
        run = world.create_run(41, 2, "demo", time.time(), parallel=True, round_limit=10, width=1, height=1,
                               societies=True, environment_config={"wood_percent": 100, "stone_percent": 0})
        store.create(run, {"kind": "started"})
        asyncio.run(play(store, path, 10))
        end = store.load()
        data = analysis.summarize(store.analysis_events(1), run=end)["behaviour"]
        result = totals(data)
        assert result["gathered"] == result["trades"] == result["deposits"] == result["stored"] == 2
        assert result["carried"] == result["built"] == 0 and result["available"] == 1
        assert result["readings"] == 2
        assert data["materials"]["wood"]["initial"] == 3
        assert all(person["inventory"] == {} for person in data["agents"].values())
        assert result["tiles"] == result["contacts"] == 1
