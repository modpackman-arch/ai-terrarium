# AI Terrarium development roadmap

Keep the default system prompt `Choose one action.` Preserve local operation,
existing experiments and the distinction between observer knowledge and
information available to an agent. Each phase needs isolated test runs, a
passing regression suite, and documentation of new controls and limitations.

**All 10 phases are complete.** The [15 December 2026 audit](PROGRESS.md#cross-phase-audit)
maps each completion check to its tests and records the fixes, verification
results and limits. The design sections below preserve the original scope.

| Phase | Work | Completion check |
| --- | --- | --- |
| 1. Spatial intelligence and perspectives | Derive individual maps from recorded experiences, supply bounded spatial context, draw current and remembered knowledge, and expose the exact input for individual decisions. | Check privacy, attribution, retries, persistence, context limits and live and historical console views. |
| 2. Cognitive memory | Add relationships, beliefs, contradictions, evidence trails, voluntary editing, optional reflection and decay. | Trace a contested claim across agents and revisions. Verify memory budgets and disabled modes. |
| 3. Interactive environments | Introduce configurable resources, inventories, construction, environmental changes and optional cycles. Feed observations through the spatial map. | Test deterministic seeds, simultaneous actions, resource conservation and restart recovery. |
| 4. Societies and culture | Support neutral exchanges, shared stores, agreements, persistent signs and libraries. | Test ownership, visibility and voluntary participation without assigned social roles. |
| 5. Agent tools | Expand bounded expressions with data storage, composition, versioning and shared documentation. | Test isolation, access rules, quotas and reproducible execution. |
| 6. Replay and branching | Add checkpoints, historical state reconstruction, playback and independent branches. | Reproduce recorded states without inference. Compare branches and confirm the source remains unchanged. |
| 7. Behavioural analytics | Compare exploration, networks, communication, knowledge transfer, tool use and resource distribution. | Link measurements to specific events and distinguish interpretations from observed facts. |
| 8. Long experiments | Add configurable limits, queues, resumable batches, cost controls and storage monitoring. | Stress test recovery, budgets and performance across restarts. |
| 9. Generations | Enable optional arrivals and departures with persistent artefacts and configurable inheritance. | Verify new arrivals start with only permitted information and track intergenerational transfer. |
| 10. Observer console | Integrate map navigation, visualisations, replay, search and flexible panels. | Verify keyboard, mobile and desktop workflows under load. |

## Phase 1 design

- Reuse the ordered SQLite event log. Record the observation after context
  fitting, including the applicable system prompt, output schema and any
  provider-specific instructions. Preserve each retry as its own attempt.
- Build maps per run and agent. Count visits on entry, remember dated terrain,
  landmarks, marks and sightings, and preserve attributed coordinate reports
  separately. Keep anonymous speakers anonymous. Shared access alone supplies
  no physical location.
- Offer a configurable, bounded summary to agents on later turns. Trim it
  before essential observation data. Keep the original prompt and action set.
- Add a perspective selector to Habitat and access to individual inputs from
  saved runs. Keep unknown areas obscured and distinguish the latest sighting,
  history and unverified reports. Use existing objects and landmarks in this
  phase. New world mechanics belong to Phase 3.

## Phase 2 design

- Use each agent's fitted observations and completed actions as evidence.
  Separate reports, observations, private assumptions and outgoing statements.
  Preserve earlier versions when a source revises a claim.
- Show relationships through dated interactions and comparisons with observed
  terrain. Leave judgements about trust and motives to the agents.
- Give agents stable references for editing or removing their visible notes.
  Exclude old versions from recall while retaining the observer's audit trail.
- Share existing count and token limits across recalled records. Offer local
  reflection and decay as independent settings, both off by default.
- Verify a disagreement and correction from the sender's perspective through
  the recipient's decision context. Test isolation, restarts, disabled modes
  and both turn schedules. See [PROGRESS.md](PROGRESS.md) for results.

## Phase 3 design

- Make interactive environments optional per run. Use a separate seeded
  stream for deposits and save only changed tiles, configuration, inventories
  and the amount of wood regrown. Copy the configuration with the run setup.
- Let agents gather and drop one unit at a time. A lookout extends local
  sight and speech. A cairn provides a landmark. Recheck each action at
  commit time and return materials to the tile when a builder dismantles it.
- Apply optional regrowth and day/night changes on completed rounds. Save
  those changes with the final turn and account for each material separately.
- Show live totals in the world overview. Derive individual maps from fitted
  observations and the agent's own actions. Keep dated estimates separate
  from current world stock. Leave social exchange and shared stores for Phase 4.
- Check both schedules, competition for the same site or unit, restarts,
  conservation and historical perspectives. See the [demo](README.md#try-a-six-round-demo)
  and [verification results](PROGRESS.md).

## Phase 4 design

- Offer **Societies and culture** independently of the environment. Preserve
  existing setups and the neutral system prompt. Keep the scripted demo
  separate from model behaviour.
- Use private proposals between contacts. Require explicit acceptance,
  allow decline and cancellation, and let either party end an agreement.
  Recheck inventory and location before transferring any materials.
- Separate loose resources from public and group stores. Require current
  membership for group stock. Release stock on its original tiles when the
  final member leaves. Include stored units in the material balance.
- Keep signs and libraries on their tiles. Restrict changes to the author
  and expose entry bodies through a read action. Preserve the original
  scope of visible evidence in current and archived agent perspectives.
- Check both schedules, contested transfers, capacity, visibility, authorship,
  context limits and restarts. See the [ten-round demo](README.md#try-a-ten-round-demo)
  and [verification results](PROGRESS.md).

## Phase 5 design

- Make **Agent tools** optional. Keep the existing single-expression rules
  for earlier runs. Require workspace access for every tool and data action.
- Give each agent six private JSON slots and each workspace eight shared
  slots. Allow shared reads and owner-only changes. Read the data observed
  at decision time and check live ownership and capacity when committing.
- Resolve pipelines to at most four expression revisions when saved.
  Pass bounded JSON between steps. Support running an earlier revision
  without publishing it and attach shared usage notes to their exact revision.
- Capture successful executions with the original input, evaluator version,
  ordered revisions and output. Let the observer repeat the calculation
  locally from the event log without changing the run or calling a model.
- Verify isolation, quotas, simultaneous changes, draft revisions and
  execution after a restart or deletion. See the [twelve-round demo](README.md#try-a-twelve-round-demo)
  and [verification results](PROGRESS.md).

## Phase 6 design

- Save a compressed world checkpoint with each committed turn, simultaneous
  batch or observer change. Record its event cutoff and the memory rows
  changed since the previous checkpoint. Preserve older logs as recorded.
- Read historical maps directly without inference. Show the actions at that
  checkpoint, support seeking and playback, and compare two runs by turn.
  Match a branch's starting point to its exact parent checkpoint.
- Start each branch paused. Copy the event history through the cutoff and
  rebuild the memory tables with independent identifiers. Preserve scheduled
  signals, turn order and counters. Require new hosted connections.
- Verify both schedules across restarts, memory edits, branch isolation,
  tool history, storage limits and rollback. See the [branch experiment](README.md#try-a-branch-without-a-model)
  and [verification results](PROGRESS.md).

## Phase 7 design

- Read each saved world and its ordered events from one read-only snapshot.
  Keep analytics separate from agent memory and the simulation. Include
  inherited history in branch totals and use the branch's own event numbers.
- Compare one or two runs by topic. Plot occupied tiles and contact pairs.
  Distinguish sent messages, inbox deliveries, appearances in decision
  inputs and explicit replies. Count repeated appearances once per recipient.
- Label matching statements as possible knowledge transfer. Show the source,
  the recipient's observation and their first matching expression together.
  Allow for independent discovery and incomplete records.
- Attribute tool calls to the executed revision. Compare completed transfers
  and per-agent holdings with the saved balance of wood and stone.
- Link measurements to recorded events. Verify the counts against scripted
  runs, both schedules, concurrent saves, restarts and independent branches.
  See the [comparison walkthrough](README.md#compare-two-scripted-runs)
  and [verification results](PROGRESS.md).

## Phase 8 design

- Keep current defaults for single runs. Make the turn, attempt, time and
  storage limits configurable. Carry them into setup copies and preserve
  the counters when branching.
- Store validated setups in a first-in, first-out SQLite queue. Start one
  fresh world per seed. Commit each launch with its run ID and first
  checkpoint. Save batch progress with the corresponding world changes.
- Resume interrupted batches from their last committed turn. Preserve
  charges for in-flight attempts, freeze paused batch deadlines and require
  fresh hosted credentials after a restart.
- Limit hosted calls across agents and bound estimated costs using an
  observer-supplied rate. Show run storage, the database, its write-ahead
  log and free space separately.
- Stress test long experiments, repeated restarts, failed requests, caps,
  cancellation, low disk space and transactional rollback. See the
  [queued demo](README.md#try-two-queued-runs) and [results](PROGRESS.md).

## Phase 9 design

- Make scheduled turnover optional. Replace the longest-serving residents
  at the start of a round. Keep seed order, model settings and remaining
  call allowances. Give each arrival a fresh identity and personal state.
- Keep shared artefacts in place with their original authorship. Allow
  separate choices for one voluntary message, shared workspace access and
  carried materials. Drop unclaimed materials on the tile.
- Save departures, arrivals and deliveries together before any new decisions.
  Preserve the schedule across setup copies, restarts, batches and branches.
  Keep archived perspectives and memory available to the observer.
- Trace older texts from their authors to actual decision inputs and later
  matching statements. Attribute tool use to the revision that ran. These
  records support investigation of possible transfer without inferring intent.
- Check isolation, shared access, resource conservation, guest timing,
  context trimming and recovery. See the [four-round handoff](README.md#try-a-four-round-handoff)
  and [results](PROGRESS.md).

## Phase 10 design

- Share zoom, pan, keyboard navigation and tile selection across the world,
  individual perspectives and replay. Keep observer overlays out of agent
  maps. Show contact lines and recent observation counts through the
  selected checkpoint.
- Search a run's recorded events in bounded, read-only pages. Support
  literal text, event numbers, actors and event types. Link evidence to
  recorded JSON and the relevant checkpoint, including simultaneous turns.
- Let observers jump to turns, follow agents and inspect comparison panes
  independently while the live world advances. Cancel superseded requests.
- Save panel placement in the browser, support map-only and stacked layouts
  and pause expensive updates for hidden panels.
- Verify keyboard, mobile and desktop workflows on long histories and a
  running large habitat. See the [console guide](README.md#observer-console)
  and [results](PROGRESS.md).
