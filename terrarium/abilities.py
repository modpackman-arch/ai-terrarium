CONTACT_REASONS = {
    "tile": "You met a contact on the same tile.",
    "mark": "A reply to a mark introduced you to a contact.",
    "speech": "A reply to nearby speech introduced you to a contact.",
    "group": "You met a contact through group membership.",
    "link": "A link between groups introduced you to a contact.",
}

REASONS = {
    "offer_trade": "You have material and a contact on this tile.",
    "propose_agreement": "You have a contact.",
    "accept_proposal": "You have a proposal you can respond to.",
    "end_agreement": "You are a party to an agreement.",
    "deposit": "You carry material that can be shared here.",
    "withdraw": "You have space and can access a store here.",
    "read_entry": "There is a library entry on this tile.",
    "gather": "There is material here and you have space to carry it.",
    "drop": "You are carrying material.",
    "build": "You have the materials for a structure and this tile is free.",
    "dismantle": "You are at a structure you built.",
    "answer_mark": "You can see a mark on this tile.",
    "say_nearby": "Someone is within speaking range.",
    "reply_message": "You received a message you can reply to.",
    "read_text": "A visible item has more text than its preview shows.",
    "group_post": "You belong to a group.",
    "leave_group": "You belong to a group.",
    "invite": "You belong to a group and have a known contact.",
    "join_group": "You received an invitation to join a group.",
    "share_group": "You belong to a group and have a contact you can tell about it.",
    "invite_group": "You belong to a group and know another group.",
    "accept_group": "Your group received an invitation to link with another group.",
    "bridge_post": "Your group has a link to another group.",
    "post_public": "The network of introductions gave you access to the public forum.",
    "answer_signal": "You received a signal you can reply to.",
    "share_workspace": "You have workspace access and can share it with a known contact.",
    "run_tool": "There is a saved tool you can use in the workspace.",
    "run_tool_on_file": "There is a saved tool and a file it can read in the workspace.",
    "read_tool_result": "Your latest tool result has more than one page.",
    "save_tool_result": "You have a successful tool result.",
    "read_data": "You have access to saved JSON.",
    "run_tool_on_data": "A tool and a stored input are available.",
    "read_tool_docs": "There are usage notes for a tool revision.",
    "read_file": "There is a file you can read in the workspace.",
    "append_file": "There is a file you can add to in the workspace.",
    "read_revision": "A file revision is available to you.",
    "list_revisions": "You have access to a file's revision history.",
    "comment_revision": "A file revision is available for feedback.",
    "merge_draft": "A draft is available to merge in the workspace.",
    "watch_file": "There is a workspace file you can follow.",
    "unwatch_file": "You are following a workspace file.",
    "volunteer": "You can see a task accepting volunteers.",
    "request_review": "You are leading a task.",
    "review_work": "A task is available for you to review.",
    "offer_handoff": "A known contact volunteered for a task you lead.",
    "accept_handoff": "You received an offer to take over a task.",
    "decline_handoff": "You received an offer to take over a task.",
    "finish_work": "You are leading a task.",
}


def contact(run, first, second, via=None):
    a, b = run["agents"][first], run["agents"][second]
    if second in a["contacts"]:
        return False
    a["contacts"].append(second)
    b["contacts"].append(first)
    if via:
        a.setdefault("first_contact_via", via)
        b.setdefault("first_contact_via", via)
    return True


def unlocked(person, options):
    seen = person.get("seen_actions")
    if seen is None and person["turns"]:
        # A run saved before these notices already exposed its current abilities.
        return {}
    contact_reason = CONTACT_REASONS.get(person.get("first_contact_via"), "You have a known contact.")
    if person.get("workspace_inherited"):
        workspace_reason = "You inherited access to the shared workspace."
    elif person.get("workspace_shared_by"):
        workspace_reason = "A contact shared the workspace with you."
    elif "inspect" in options:
        workspace_reason = "You discovered the workspace by inspecting a tile."
    else:
        workspace_reason = "You discovered the workspace on this tile."
    reasons = {**REASONS, "direct": contact_reason, "create_group": contact_reason,
               "write_file": workspace_reason, "make_tool": workspace_reason, "propose_work": workspace_reason}
    return {action: reasons[action] for action in options if action in reasons and action not in (seen or [])}
