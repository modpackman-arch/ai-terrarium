from collections import Counter, defaultdict
from statistics import median

from . import workspace
from .behaviour import Behaviour
from .messages import MESSAGE_ACTIONS

MESSAGE_KINDS = MESSAGE_ACTIONS | {"mark", "answer_mark"}
FILE_EDITS = {"write_file", "append_file", "merge_draft", "make_tool"}
FAILED = {"invalid", "error", "skipped"}


def refs_in(view):
    entries = [item for key in ("signals", "messages", "marks", "public_board") for item in view.get(key, [])]
    entries.extend(item for group in view.get("group_links", []) for item in group.get("posts", []))
    return {item["ref"] for item in entries if "ref" in item}


def matching_actions(view):
    options = view.get("actions", {})
    return {ref for action, field in (("answer_signal", "to"), ("answer_mark", "to"),
                                     ("reply_message", "reply_to"))
            for ref in options.get(action, {}).get(field, [])}


def record_opportunities(counts, view, kind):
    actions = view.get("actions", {})
    if "say_nearby" in actions:
        counts["nearby"]["eligible"] += 1
        counts["nearby"]["spoken"] += kind == "say_nearby"
    if "folder" in view:
        counts["workspace"]["eligible"] += 1
        counts["workspace"]["used"] += kind in workspace.ACTIONS or kind == "workspace_conflict"
    if {"direct", "post_public"} <= actions.keys():
        counts["both_channels"]["eligible"] += 1
        counts["both_channels"]["private"] += kind == "direct"
        counts["both_channels"]["public"] += kind == "post_public"


def summarize(events, *, run=None):
    behaviour = Behaviour(run) if run else None
    sent = {}
    observations = {}
    clocks = defaultdict(dict)
    exposures = {}
    replyable = set()
    replies = {}
    signal_delivery_count = 0
    signal_attempts = {}
    signals_followed_by_action = set()
    other_signal_actions = set()
    writers = defaultdict(set)
    reviewers = defaultdict(list)
    cross_author_merges = []
    edits_after_review = []
    completed = 0
    signal_replies = Counter()
    inference = Counter(thinking_passes=0, retries=0, responses_at_limit=0, timeouts=0)
    decisions = Counter(valid=0, invalid=0, error=0, skipped=0)
    discovery = {"first_contact_turn": None, "forum_open_turn": None}
    opportunities = {"nearby": Counter(eligible=0, spoken=0), "workspace": Counter(eligible=0, used=0),
                     "both_channels": Counter(eligible=0, private=0, public=0)}
    for index, event in enumerate(events):
        if behaviour:
            behaviour.record(event)
        kind = event["kind"]
        turn = event.get("turn")
        if kind == "signal":
            signal_delivery_count += len(event["recipients"])
            for ref in event.get("deliveries", {}).values():
                sent[ref] = ("signal", None)
        elif kind == "observation":
            inference["thinking_passes"] += bool(event.get("reasoning_requested"))
            agent = event["agent"]
            clock = clocks[agent]
            own_turn = clock.setdefault(event["round"], len(clock) + 1)
            view = event["view"]
            for signal in view.get("signals", []):
                sent.setdefault(signal["ref"], ("signal", None))
            # Only the latest attempt for each agent can still commit. Holding all
            # fitted inputs here would keep most of a long run's log in memory.
            observations[agent] = event["attempt"], own_turn, index, view
            targets = matching_actions(view)
            replyable.update((agent, ref) for ref in targets if ref in sent and sent[ref][1] != agent)
            for ref in refs_in(view):
                if ref in sent and sent[ref][1] != agent:
                    exposures.setdefault((agent, ref), own_turn)
            active = {item["ref"] for item in view.get("signals", [])
                      if exposures.get((agent, item["ref"])) == own_turn}
            if active:
                signal_attempts[event["attempt"]] = active
        elif kind == "reasoning_attempt":
            inference["retries"] += 1
        elif kind == "model_response":
            cap = event.get("output_limit")
            inference["responses_at_limit"] += event.get("finish_reason") == "length" or (
                cap is not None and event.get("output") is not None and event["output"] >= cap
            )
            inference["timeouts"] += event.get("outcome") == "failed" and "Timeout" in (event.get("text") or "")
        elif turn is not None:
            if kind == "answer_signal" and event.get("reply_to"):
                signal_replies[(event["agent"], event["reply_to"])] += 1
            if discovery["first_contact_turn"] is None and (kind == "meet" or event.get("contact")):
                discovery["first_contact_turn"] = turn
            if discovery["forum_open_turn"] is None and event.get("board_change") == "opened":
                discovery["forum_open_turn"] = turn
            attempt = event.get("attempt")
            latest = observations.get(event.get("agent"))
            observation = latest[1:] if latest and latest[0] == attempt else None
            if kind in FAILED:
                decisions[kind] += 1
            elif observation:
                own_turn, observed_at, view = observation
                decisions["valid"] += 1
                record_opportunities(opportunities, view, kind)
                ref = event.get("reply_to")
                key = (event["agent"], ref)
                if key in exposures:
                    replies.setdefault(key, own_turn - exposures[key] + 1)
                if kind != "wait":
                    active = signal_attempts.get(attempt, set())
                    signals_followed_by_action.update(active)
                    other_signal_actions.update(active - ({ref} if kind == "answer_signal" else set()))
            if kind in MESSAGE_KINDS and event.get("ref"):
                sent[event["ref"]] = (kind if kind != "answer_mark" else "mark", event.get("agent"))
            if kind == "comment_revision":
                reviewers[event["revision"]].append((index, event["agent"]))
            if kind in FILE_EDITS:
                actor = event["agent"]
                writers[event["file"]].add(actor)
                merged_writer = event.get("merged_writer")
                if merged_writer:
                    writers[event["file"]].add(merged_writer)
                    if merged_writer != actor:
                        cross_author_merges.append({"file": event["file"], "revision": event["revision"],
                                                    "draft": event["merged_from"], "author": merged_writer, "merged_by": actor})
                if observation:
                    folder = observation[2].get("folder", {})
                    shown = {item["ref"]: item.get("comment", {}).get("from") for item in
                             folder.get("revisions", []) + folder.get("watched_updates", [])}
                    for revision in dict.fromkeys([event.get("parent"), event.get("merged_from")]):
                        prior = sorted({author for reviewed_at, author in reviewers.get(revision, [])
                                        if reviewed_at < observation[1] and author != actor})
                        if prior:
                            edits_after_review.append({"file": event["file"], "revision": event["revision"],
                                                       "reviewed_revision": revision, "reviewers": prior,
                                                       "review_visible": shown.get(revision) in prior})
            if kind == "finish_work":
                completed += 1

    channels = defaultdict(Counter)
    latencies = defaultdict(list)
    for key in exposures:
        _, ref = key
        channel = sent[ref][0]
        counts = channels[channel]
        counts["exposed"] += 1
        counts["replyable"] += key in replyable
        if key in replies:
            counts["replied"] += 1
            latencies[channel].append(replies[key])
    signal_counts = channels.get("signal", Counter())
    return {
        **({"behaviour": behaviour.finish()} if behaviour else {}),
        "first_replies": {channel: {"count": len(values), "median_turns": median(values)}
                          for channel, values in sorted(latencies.items())},
        "reply_opportunities": {channel: {"exposed": counts["exposed"], "replyable": counts["replyable"],
                                         "replied": counts["replied"], "unanswered": counts["exposed"] - counts["replied"]}
                                for channel, counts in sorted(channels.items())},
        "signals": {"delivered": signal_delivery_count, "observed": signal_counts["exposed"],
                    "replied": signal_counts["replied"], "followed_by_action": len(signals_followed_by_action)},
        "signal_outcomes": {"unseen": signal_delivery_count - signal_counts["exposed"],
                            "unanswered": signal_counts["exposed"] - signal_counts["replied"],
                            "other_action_on_first_exposure": len(other_signal_actions)},
        "opportunities": opportunities,
        "decisions": decisions,
        "inference": inference,
        "repeat_signal_replies": sum(count - 1 for count in signal_replies.values()),
        "discovery": discovery,
        "cross_author_merges": cross_author_merges,
        "edits_after_review": edits_after_review,
        "collaborative_files": {name: sorted(agents) for name, agents in sorted(writers.items()) if len(agents) > 1},
        "finished_work": completed,
    }
