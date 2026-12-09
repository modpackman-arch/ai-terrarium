from collections import defaultdict
from statistics import median

from .messages import MESSAGE_ACTIONS


def summarize(events):
    sent = {}
    replied = set()
    latencies = defaultdict(list)
    seen_signals = {}
    signal_delivery_count = 0
    signal_attempts = {}
    signals_followed_by_action = set()
    writers = defaultdict(set)
    completed = 0
    for event in events:
        kind = event["kind"]
        turn = event.get("turn")
        if kind == "signal":
            signal_delivery_count += len(event["recipients"])
            for ref in event.get("deliveries", {}).values():
                sent[ref] = ("signal", turn)
        elif kind == "observation":
            first_turn = event["agent"], event["round"]
            active = {signal["ref"] for signal in event["view"].get("signals", [])
                      if seen_signals.setdefault(signal["ref"], first_turn) == first_turn}
            if active:
                signal_attempts[event["attempt"]] = active
        elif turn is not None:
            if kind not in {"wait", "invalid", "error", "skipped"}:
                signals_followed_by_action.update(signal_attempts.get(event.get("attempt"), ()))
            ref = event.get("reply_to")
            if ref in sent and ref not in replied:
                channel, sent_turn = sent[ref]
                latencies[channel].append(turn - sent_turn)
                replied.add(ref)
            if kind in MESSAGE_ACTIONS | {"mark", "answer_mark"} and event.get("ref"):
                sent[event["ref"]] = (kind if kind != "answer_mark" else "mark", turn)
            if kind in {"write_file", "append_file", "merge_draft"}:
                writers[event["file"]].add(event["agent"])
                if event.get("merged_writer"):
                    writers[event["file"]].add(event["merged_writer"])
            if kind == "finish_work":
                completed += 1
    known_signals = {ref for ref, (channel, _) in sent.items() if channel == "signal"}
    return {
        "first_replies": {channel: {"count": len(values), "median_turns": median(values)}
                          for channel, values in sorted(latencies.items())},
        "signals": {
            "delivered": signal_delivery_count,
            "observed": len(seen_signals),
            "replied": len(known_signals & replied),
            "followed_by_action": len(signals_followed_by_action),
        },
        "collaborative_files": {name: sorted(agents) for name, agents in sorted(writers.items()) if len(agents) > 1},
        "finished_work": completed,
    }
