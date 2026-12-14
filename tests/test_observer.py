import asyncio
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from terrarium import replay, server, world
from terrarium.storage import Storage


@pytest.fixture
def console(tmp_path, monkeypatch):
    async def dormant(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "simulate", dormant)
    path = tmp_path / "console.db"
    with closing(Storage(path)) as store:
        run = world.create_run(41, 2, "demo", time.time(), width=8, height=8)
        run["status"] = "finished"
        store.create(run, server.event("started"))
        store.append_event(1, server.event("observation", agent="01", round=1, attempt=1,
                                           view={"location": [2, 4], "marks": [{"text": "FrÖnd"}]}))
        store.append_event(1, server.event("observation", agent="01", round=1, attempt=2,
                                           view={"location": [2, 4]}))
        run.update(turns=2, round=2)
        store.save_many(run, [server.event("mark", text="frönd [42] %", turn=1, agent="01"),
                              server.event("wait", turn=2, agent="02")])
        store.append_event(1, server.event("observation", agent="02", round=2, attempt=3,
                                           view={"location": [7, 0]}))
        another = world.create_run(11, 1, "demo", time.time())
        another["status"] = "finished"
        store.create(another, server.event("started", text="Another run only"))
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        yield client, path


def search(client, run=1, **query):
    response = client.post(f"/api/runs/{run}/events/search", json=query)
    assert response.is_success, response.text
    return response.json()


def test_search_literal_filters_and_settled_checkpoint(console):
    client, _ = console
    initial = client.get("/api/runs/1/export").content
    results = search(client, q="FRÖND")["matches"]
    assert [r["seq"] for r in results] == [4, 2]
    assert "FrÖnd" in results[-1]["snippet"]
    match, attempt = results
    assert match["snippet"] == "frönd [42] %"
    assert match["frame"]["settled"] and not attempt["frame"]["settled"]
    assert match["frame"]["id"] == attempt["frame"]["id"]
    frame = client.get("/api/runs/1/replay/" + str(match["frame"]["id"])).json()
    assert [e["seq"] for e in frame["events"]] == [4, 5]
    assert match["frame"]["turns"] == frame["state"]["turns"] == 2
    assert search(client, q="[42] %", agent="01", kind="mark")["matches"][0]["seq"] == 4
    assert not search(client, q="frönd", agent="02")["matches"]
    assert not search(client, q="frönd", kind="wait")["matches"]
    assert search(client, q="#6")["matches"][0]["frame"] is None
    assert not search(client, q="#7")["matches"]
    assert not search(client, q="another run")["matches"]
    assert search(client, run=2, q="#7")["matches"][0]["kind"] == "started"
    assert client.get("/api/runs/1/export").content == initial


def test_search_finds_literal_quotes_and_backslashes_inside_json(console):
    client, path = console
    phrase = r'Site "Blue" at wood\stone'
    with closing(Storage(path)) as store:
        store.append_event(1, server.event("mark", text=phrase, agent="01"))
        store.append_event(1, server.event("observation", agent="02", view={"marks": [{"text": phrase}]}))
    found = search(client, q=phrase.lower())["matches"]
    assert [item["kind"] for item in found] == ["observation", "mark"]
    assert found[1]["snippet"] == phrase


@pytest.mark.parametrize("bad", [{"limit": 0}, {"limit": 51}, {"q": "x" * 161}, {"before": -1},
                                 {"before": 2**63}, {"agent": "1"}, {"kind": "mark%"}])
def test_search_input_limits(console, bad):
    client, _ = console
    assert client.post("/api/runs/1/events/search", json=bad).status_code == 422


def test_search_cursor_stays_scoped_during_writes_and_sparse_scans(console):
    client, path = console
    with closing(Storage(path)) as store:
        run = store.load(1)
        store.save_many(run, [server.event("wait", agent="02", turn=n) for n in range(2000)])
        first = search(client, limit=3)
        store.append_event(1, server.event("wait", agent="02", turn=2001))
        second = search(client, limit=3, before=first["before"])
        rows = first["matches"] + second["matches"]
        assert [r["turn"] for r in rows] == list(range(1999, 1993, -1))
        first = search(client, q="frönd")
        assert first["scanned"] == 1000 and first["before"] and not first["matches"]
        second = search(client, q="frönd", before=first["before"])
        last = search(client, q="frönd", before=second["before"])
        assert [r["seq"] for r in last["matches"]] == [4, 2]
        assert last["before"] is None


def test_branch_history_does_not_link_to_parent_or_later_data(console):
    client, path = console
    with closing(Storage(path)) as store:
        frame = replay.timeline(store.db, 1)[-1]
        run, _ = replay.restore(store.db, 1, frame["id"])
        run["branch"] = {"run_id": 1, "frame": frame["id"], "seq": frame["seq"], "turns": 2}
        store.branch(run, server.event("branched"))
    copied = search(client, run=3, q="frönd")["matches"]
    assert len(copied) == 2 and all(row["frame"] is None for row in copied)
    assert not search(client, run=3, agent="02", kind="observation")["matches"]
    child = search(client, run=3, kind="branched")["matches"][0]
    assert child["frame"]["id"] != frame["id"]
    assert client.get("/api/runs/3/replay/" + str(child["frame"]["id"])).is_success


def test_activity_bounded_and_pinned_to_event(console):
    client, path = console
    url = "/api/runs/1/activity?through="
    assert client.get(url + "5").json() == {"scanned": 5, "attempts": 2, "tiles": [[2, 4, 2]]}
    assert client.get(url + "6").json()["tiles"] == [[7, 0, 1], [2, 4, 2]]
    assert client.get("/api/runs/2/activity?through=7").json()["attempts"] == 0
    with closing(Storage(path)) as store:
        store.save_many(store.load(1), [server.event("wait", turn=n) for n in range(600)])
    assert client.get(url + "607").json() == {"scanned": 600, "attempts": 0, "tiles": []}
    assert client.get(url + "5").json()["attempts"] == 2
    assert client.get(url + "0").status_code == 404
    assert client.get("/api/runs/999/activity?through=5").status_code == 404
    assert client.post("/api/runs/999/events/search", json={}).status_code == 404
