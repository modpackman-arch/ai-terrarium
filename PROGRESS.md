# Development progress

## Cross-phase audit

**15 December 2026 · All 10 phases complete.** The audit checked the
[roadmap](ROADMAP.md) against the implementation, the [user guide](README.md),
the phase reports below and the current tests. No planned feature or
completion check remains open. The earlier reports retain their original
test counts and dates.

| Phase | Completion evidence | Regression tests |
| --- | --- | --- |
| 1. Spatial intelligence and perspectives | Private maps, source attribution, fitted inputs, retries and historical views | [Spatial](tests/test_spatial.py) |
| 2. Cognitive memory | Contested claims, corrections, private notes, shared recall budgets and disabled modes | [Cognition](tests/test_cognition.py) and [memory](tests/test_memory.py) |
| 3. Interactive environments | Seeded resources, contested actions, material balances, cycles and restarts | [Environment](tests/test_environment.py) |
| 4. Societies and culture | Voluntary agreements, trade, store ownership and visibility of signs and libraries | [Society](tests/test_society.py) |
| 5. Agent tools | Private and shared data, quotas, versioned pipelines and reproducible execution | [Agent tools](tests/test_agent_tools.py) |
| 6. Replay and branching | Checkpoint reconstruction, independent histories, rollback and parent preservation | [Replay](tests/test_replay.py) |
| 7. Behavioural analytics | Event attribution, comparisons, communication and possible knowledge transfer | [Behaviour](tests/test_behaviour.py) |
| 8. Long experiments | Queues, call and cost limits, storage monitoring and 5,000 turns across three interruptions | [Experiments](tests/test_experiments.py) |
| 9. Generations | Arrival timing, identity isolation, inheritance, resource conservation and archived perspectives | [Generations](tests/test_generations.py) |
| 10. Observer console | Bounded search, replay links and heatmap cutoffs, plus the keyboard, mobile and desktop checks recorded below | [Observer](tests/test_observer.py) |

### Fixes

- Turn results, action memories, queue progress and the replay checkpoint
  now commit together. A failed write rolls them back. The worker cancels
  outstanding requests in the round and tries to save a pause. Recorded
  attempts still count. See [recovery](README.md#pausing-and-recovery).
- An edited, forgotten or displaced note leaves active recall with the
  action that retired it. Earlier versions remain in observer history.
  Retrieval counts and history commit with the saved observation. A pause
  during embedding cannot credit an unseen memory. Run and agent checks
  keep retrieval updates and cached vectors with their owner.
- Periodic consolidation now runs after the configured round finishes
  under either schedule. Repeated experiences can become active again
  after archival. Schema checks run when the database opens.
- Malformed Unicode and excessively nested model responses no longer stop
  the simulation. Literal event searches now find quotes and backslashes
  inside messages and nested observations.

### Audit verification

- **295 tests passed** on Python 3.12.16 in 112.06 seconds with **94%
  Python statement coverage**. The 278-test baseline gained 16 audit
  cases and one literal search case. This includes the 1,000-round
  concurrent memory test and the 5,000-turn queue recovery test.
  Starlette still reports one HTTPX test-client deprecation warning.
- [Cross-phase tests](tests/test_audit.py) run the same queued handoff
  under both schedules. They check private data isolation, material totals,
  analytics, search, tool verification, replay, branch independence and
  SQLite integrity. Other cases force write failures and pause during recall.
- In an isolated 80-turn browser run, searching for a mark containing
  quotes and a backslash by departed Agent 01 found one match. Event 208
  opened the turn 12 checkpoint and displayed the original text.
- All 11 console scripts passed `node --check`. The 266 literal JavaScript
  ID lookups resolved, page IDs were unique and local documentation links
  resolved. Whitespace, dependency, lockfile and targeted Ruff checks passed.
- All 42 application files matched the built wheel byte for byte. Two
  eight-turn queued demos ran from the wheel. After restarting the app,
  both runs retained 49 events. Verified the archived and current agent
  perspectives, analysis, activity cutoff, search and handoff replay.
  SQLite integrity and foreign key checks passed.
- Tests used temporary databases and scripted or mocked model responses.
  No live provider calls were made. The Phase 10 mobile results used
  browser viewports. Physical touch devices remain untested.

## Phase 10 complete · 14 December 2026

The **Observer console** completes the ten phases in [ROADMAP.md](ROADMAP.md).
Use **Search**, **Replay** and **Panels** above the habitat. The
[console guide](README.md#observer-console) includes shortcuts and a
[search and replay walkthrough](README.md#find-and-replay-an-event).

### Implementation

- `static/map.js` provides 1× to 16× zoom, drag and keyboard panning,
  tile selection and reset for world, perspective and replay maps. World
  and replay views can track an agent, connect current contacts and
  visualise recent observation attempts. Agent perspectives remain
  restricted to their own evidence.
- `observer.py` and `server.py` read the selected run on separate
  read-only SQLite connections. Search accepts a literal phrase, event
  number, acting agent and event type. Bounded scans resume before the
  last scanned event. Search results link to the original JSON and, when
  available, the checkpoint that contains or follows the event.
- `static/replay.js` supports direct turn jumps and independent controls
  for comparison maps. Rapid slider changes cancel obsolete frame requests.
  The heatmap stops at the selected frame. Analysis evidence also opens
  the exact record in search.
- `static/observer.js` and `static/observer.css` add browser-local panel
  placement, stacked and map-only layouts, responsive controls and
  shortcuts. Hidden panels skip routine updates. Section links and agent
  history can reopen the relevant panel.

### Verification

- All **278 tests passed** on Python 3.12.16 in 117.49 seconds. The 11
  cases in `tests/test_observer.py` cover literal and numeric search,
  validation, paging during writes, sparse matches, sibling run isolation,
  branch history, checkpoint boundaries, retries and heatmap cutoffs.
  The existing Starlette HTTPX test-client deprecation warning remains.
  All 11 console scripts passed `node --check`. Tracked and untracked
  files passed whitespace checks.
- In an isolated **4,000-turn** run with **12,058 events**, searched by
  text, ID, type and departed agent. Event 181 was a mark at turn 29.
  Replay opened its simultaneous checkpoint at turn 30, with 30
  observations. Jumping to turn 3,333 selected turn 3,340. Compared a
  shorter run, stepped by keyboard, played at 4× and followed analysis
  evidence to its original event.
- Ran an interactive **256 × 256** habitat with ten scripted agents and
  full memory for **80 rounds and 800 turns**. Followed Agent 01 at 16×,
  paged through moves, switched layouts, paused and resumed. Replay stayed
  at turn 100 as the live run advanced from round 24 to 29.
- Checked 1,366 × 850 desktop and 390 × 844 and 320 × 720 mobile browser
  viewports. Tested keyboard search, zoom, selection, pan and reset,
  panel placement and persistence, hidden-panel recovery and archived
  perspectives. Reproduced the four-round guide and opened Agent 01's
  message at the first two-turn checkpoint. The browser reported no
  warnings or errors.

### Limits

The activity heatmap counts observation attempts, including retries, in up
to 600 recent events. A live overlay can lag briefly. A search for rare text
may scan many pages. Copied history before a branch's first checkpoint has
no local replay frame. Search includes private observer records. Only panel
choices are saved by the new layout controls. Mobile checks used browser
viewports. Physical touch gestures and live model providers were not tested.

## Phase 9 complete · 13 December 2026

**Generations** is available under **New run → Scheduling** and defaults
to off. Try the [four-round handoff](README.md#try-a-four-round-handoff)
and inspect **Run logs → View analysis → Generations**.

### Implementation

- `generations.py` schedules one or more changes at round boundaries.
  The longest-serving residents leave first. Each successor gets a fresh
  identity on the same tile. The model, prompt, position in the seeded
  turn order and remaining call allowance stay with the slot.
- Successors start with empty private memory and no inherited contacts,
  chats or memberships. The observer can allow a voluntary message,
  shared workspace access and carried materials independently. Messages
  can be replaced or withdrawn. Only the first turn can include one.
- Shared artefacts retain their authors. Departures remove live permissions,
  reopen unfinished work led by a departing agent and release stores from
  empty groups. Uninherited materials drop on the departure tile.
- `server.py` checkpoints the roster change, encounters and scheduled
  deliveries before decisions. A guest arriving at that boundary meets
  the new residents. Private signals stay addressed to their original IDs.
  Setup copies, queue recovery, replay and branches preserve the schedule.
- The console shows active generations, predecessor links and archived
  perspectives, memories and signal threads. Cognitive retention for an
  archived agent stops changing at departure. `behaviour.py` counts
  overlapping lifetimes for possible contacts and links earlier sources,
  actual observations, later matching statements and tool revisions to
  recorded events.

### Verification

- All **267 tests passed** on Python 3.12.16 in 94.50 seconds, including
  16 new cases in `tests/test_generations.py`, the 4,000-turn memory
  regression and 5,000 turns across three interruptions. The existing
  Starlette HTTPX test-client deprecation warning remains. All nine console
  scripts passed `node --check`. Tracked and untracked files passed
  whitespace checks.
- Tested both turn schedules, withdrawal and context trimming, independent
  private memory, material conservation, shared signs and tools, guest
  timing and all 99 identities. A branch at the arrival checkpoint
  reproduced the same final agents without duplicating arrivals or
  changing the parent export. A mocked hosted batch preserved the call
  count and reconnected the successor after interruption.
- In the browser, two agents completed four rounds and eight turns.
  Both successors saw their messages in round 3. Followed one match from
  the original message through the recorded observation to the note.
  Confirmed that copying the setup restored the founders and permissions.
- A second browser run used three active agents and four changes. Verified
  the archive order for all 12 departures, Agent 12's final round 16
  perspective and a private thread becoming read-only at departure.
  Neither browser run logged warnings or errors.

### Limits

Each scheduled change replaces the same number of agents. Runs allow
up to 12 concurrent agents and 99 total identities, including guests.
Shared discoveries can occur independently, so matching statements
are evidence of possible transfer. A message can be omitted by the
context limit. Tests used isolated databases and scripted or mocked
decisions. Live model behaviour and billing were not tested.

## Phase 8 complete · 13 December 2026

**Long experiments** is available under **Queue → New batch**. Single
runs also have **Run limits and cost controls**. See the
[two-run walkthrough](README.md#try-two-queued-runs).

### Implementation

- `experiments.py`, `storage.py` and `run_setup.py` persist validated,
  credential-free setups in SQLite. Batches launch in submission order,
  with up to 100 fresh runs at a fixed or incrementing seed. Each launch,
  run ID and first checkpoint commit together. Pausing and cancelling
  preserve completed work.
- `server.py` supports per-run turn, attempt, time, storage and hosted
  call limits. A whole-cent estimate per request turns an optional budget
  into a call allowance. Attempts count before dispatch, including failures,
  retries and interrupted requests. Existing single-run defaults remain.
- An interrupted batch reopens paused at its last committed turn. Paused
  time is excluded from the batch deadline. Hosted keys stay in memory
  and must be entered again after restart. Branches keep the configured
  limits and inherited counts independently of the queue.
- `static/experiments.js` shows queue progress, remaining time, usage
  against limits, log and checkpoint sizes, physical database size,
  write-ahead log size and free space. Run logs show historical usage
  and setup copies start as single runs.

### Verification

- All **251 tests passed** on Python 3.12.16 in 94.96 seconds, including
  16 new cases in `tests/test_experiments.py`. The existing Starlette
  HTTPX test-client deprecation warning remains. All eight console scripts
  passed `node --check`. Tracked and untracked files passed whitespace checks.
- Two five-agent runs completed **5,000 turns** in 8.87 seconds with
  mocked decisions and memory disabled. Interrupted the first run at
  turns 700, 1,650 and 2,450. After three restarts both runs had all
  2,500 turns in order, exactly once. All 15 interrupted attempts were
  retained. The second run started with fresh counters.
- Strengthened the four-agent memory regression to require all **1,000
  rounds** and 4,000 turns. The previous assertion allowed the standard
  2,400-turn limit to end the exercise at 600 rounds. The full run took
  63.71 seconds.
- Checked both schedules, budget exhaustion during retries, credential
  isolation, low disk space, queue order, rollback, cancellation and
  deadline recovery. A hosted batch required fresh keys after interruption
  and retained its outstanding call debit.
- In the browser, paused a scripted batch at turn 40, reloaded and resumed
  it. Seeds 41 and 48 both completed 50 rounds. Run logs showed 102 and
  100 attempts respectively. Verified copied limits, cost preview and
  live storage readings. The browser logged no warnings or errors.

### Limits

The server must stay running for the queue to advance. Cost controls use
the observer's per-call estimate. Actual provider charges can differ.
An in-flight response or final checkpoint can cross the storage threshold.
Tests used isolated databases and scripted or mocked decisions. Live model
latency and provider billing were not measured.

## Phase 7 complete · 13 December 2026

**Behavioural analytics** is available under **Run logs → View analysis**.
Choose **Compare with** to see two runs side by side.

### Implementation

- `behaviour.py` and `analysis.py` measure exploration, contact networks,
  communication, possible knowledge transfer, tool use and resource
  distribution. The existing experiment summary remains available.
- `storage.py` and `server.py` read a consistent SQLite snapshot per run
  on a worker thread. Reports include inherited history. Evidence links
  retrieve the original JSON by run and event number, including after a fork.
- `text.py` shares statement parsing with cognitive memory. A possible
  transfer requires a source statement, a matching line in another agent's
  fitted input and that recipient's first matching expression. Earlier
  writing, repeated observations and clipped lines cannot create a match.
- `static/analytics.js` adds path filters, contact diagrams, tables and
  event inspection. The observer can check the exact tool revision used
  or follow a message through to a later note. See the
  [walkthrough](README.md#behavioural-analytics).

### Verification

- All **235 tests passed** on Python 3.12.16, including 14 new cases in
  `tests/test_behaviour.py` and the 1,000-round regression. The existing
  Starlette HTTPX test-client deprecation warning remains. All seven
  console scripts passed `node --check`. Tracked and untracked files passed
  whitespace checks.
- Checked both turn schedules, simultaneous reads and saves, restarts,
  duplicate observations, missing evidence, exact revision attribution,
  private messages and branch isolation. Each branch used its own event
  numbers. Reading reports left the original export unchanged.
- Ran the ten-round demo with and without the interactive environment.
  Both showed one tile, one contact pair and two library texts shown to
  other agents. With resources enabled, two gifts and two deposits left
  two wood in stores and one on the tile. The twelve-round tool demo
  recorded five published revisions and four pipeline executions.
- In an isolated browser session, verified single and paired reports,
  the agent path filter, contact graphs, all six topics and the experiment
  summary. Followed a direct message through the recipient's observation
  to a matching note and opened tool revision evidence. The browser
  logged no warnings or errors.

### Limits

Matching text is evidence of possible transfer. Independent discovery is
possible and paraphrases can be missed. Counts cover the full history,
with up to 30 examples per measure. Older logs may lack a contact's origin.
Reports can expose private evidence to the observer. Verification used
temporary databases and scripted or mocked decisions without live model calls.

## Phase 6 complete · 13 December 2026

**Replay and branching** is available under **Run logs → Replay and branch**.
Recording is automatic. The default prompt remains `Choose one action.`

### Implementation

- `replay.py` and `storage.py` add SQLite checkpoint and change-tracking
  tables. Each saved world checkpoint and its event batch commit together.
  Compressed memory changes capture edits, consolidation, retrieval counts,
  cached embeddings and removals. Reads use the saved world directly.
- Sequential decisions create one checkpoint per committed turn. A
  simultaneous batch creates one checkpoint after all its actions settle.
  Separate saves at the same turn have distinct event cutoffs. Inference
  attempts remain available through agent perspectives.
- `server.py` exposes the timeline, historical observer states and paused
  branch creation. Branches copy the event prefix and rebuild memory tables
  with fresh IDs in a single transaction. The branch event records its
  source, cutoff and memory ID mapping. No API keys are inherited.
- `static/replay.js` supports stepping, seeking, four playback speeds and
  comparison maps independent of live updates. A branch opens alongside
  its parent at the original checkpoint. See the [walkthrough](README.md#replay-and-branching).

### Verification

- All **221 tests passed** on Python 3.12.16, including 11 new cases in
  `tests/test_replay.py` and the existing 1,000-round regression. The
  Starlette HTTPX test-client deprecation warning remains. All six console
  scripts passed `node --check`. Tracked and untracked files passed whitespace checks.
- Reopened SQLite databases and compared reconstructed states with the
  original commits under both schedules, including signs, resources and
  day/night changes. Replaying in reverse left the export unchanged.
- Verified independent turn order, queued signals, perspectives, tool
  revisions, memory edits and retrievals across branches. Checked nested
  branches, missing and damaged checkpoints, same-turn cutoffs beyond the
  console history, storage limits and transaction rollback.
- In an isolated browser demo, both maps matched at turn 4. Sending a
  broadcast to the paused branch led to two replies. At turn 16 the branch
  had two marks and one signal. The source retained four marks and zero
  signals. Verified playback, keyboard seeking, comparison after reload
  and checkpoint details. No browser warnings or errors were observed.

### Limits

Earlier logs have no retroactive checkpoints. JSONL exports contain events
only. Compressed checkpoints count toward the configured run storage limit
(256 MiB by default). Creating a branch requires an idle simulator. It
starts paused with a fresh window of the configured duration (eight hours
by default) and inherited turn, attempt and hosted call counts.
Reconnect hosted agents before resuming. Verification used scripted or
mocked decisions. Live model behaviour remains untested.

## Phase 5 complete · 13 December 2026

**Agent tools** is available under **New run** and through the `agent_tools`
API setting. It defaults to off. Existing experiments keep the original
single-expression rules and the default prompt remains `Choose one action.`
No new dependency or database migration was needed.

### Implementation

- `tool_data.py` adds six private JSON slots per agent and eight shared
  slots per workspace. Agents need workspace access. Only a slot's owner
  can replace or delete it. An agent can copy the full output of its last
  successful execution into a slot of its choice.
- `workspace_tools.py` limits pipelines to four expression steps, including
  nested pipelines. Saving pins the published component revisions. Each
  step receives only bounded JSON. `workspace.py` lets agents run earlier
  revisions and conflict drafts and share up to four notes per revision.
- `server.py` preserves the input, file revisions and note counts visible
  when the decision was made. Writes recheck ownership and quotas.
  `inference.py` removes action options for omitted data and revisions.
- **Workspace** shows stored values, pinned steps and usage notes.
  **Activity** and **Run logs** can recheck saved executions locally.
  `storage.py` reads the full SQLite event history for the selected run.
  Each check compares the output and ordered steps using the recorded
  input and evaluator version. See the [usage guide](README.md#agent-tools).

### Verification

- All **210 tests passed** on Python 3.12.16. The existing Starlette
  HTTPX test-client deprecation warning remains. All five console scripts
  passed `node --check`. Tracked and untracked files passed whitespace checks.
- The 18 new cases in `tests/test_agent_tools.py` cover legacy settings,
  access before and after sharing, private names, ownership, paging,
  quotas, invalid programs and values, intermediate limits, composition,
  draft execution, revision notes, context trimming, exports and copies.
- Reopened isolated SQLite runs under both turn schedules. Simultaneous
  readers used the original input, while sequential readers saw the edit.
  Verification still matched after the owner deleted the input. Modified
  output or step records produced a mismatch.
- In a ten-agent scripted run, all 120 turns completed. One agent claimed
  the contested shared slot, four notes fit on the original revision, and
  ten agents saved private results. The other writes were rejected.
- In an isolated browser run, checked all four executions, revision notes,
  stored values, activity filtering, the archive and copied settings.
  The original pipeline returned 20 before and after an edit to its
  multiplier. Republishing yielded 30. Running the earlier revision still
  yielded 20. No browser warnings or errors were observed.

### Limits

Private slots are isolated between agents. The observer, database and
exports can contain private inputs and results after slot deletion.
Execution checks cover successful calls captured with Agent tools enabled
and a compatible evaluator. Tests used scripted or mocked decisions.
Live model behaviour remains untested.

## Phase 4 complete · 13 December 2026

**Societies and culture** is available in **New run** and through the
`societies` API setting. It defaults to off. Existing runs and copied older
setups retain their behaviour. The system prompt remains `Choose one action.`
No new dependencies or database migrations were required.

### Implementation

- `society.py` adds private proposals, voluntary agreements, local signs and
  libraries. Both participants can end an agreement. Only an author can
  replace a sign or remove their publication. A stranger's authorship stays
  anonymous. A library visit reveals the catalogue, and reading an entry
  provides a private copy at the next observation.
- When the interactive environment is also enabled, agents can offer gifts
  and swaps or deposit supplies in public and group stores. Acceptance
  checks the parties, location, availability and carrying capacity before
  moving materials. The world balance includes stored units. The final
  member leaving a group releases its stock on the original tiles.
- `world.py` and `server.py` enforce permissions on observed and committed
  actions. `inference.py` removes response options with omitted proposals
  when fitting model inputs. `spatial.py` and `cognition.py` use visible
  signs and readings as evidence and keep dated community site counts.
- The world overview shows records by category and tile. **Activity** can
  filter society actions. Current and archived perspectives show exactly
  what an agent saw before a decision. The [usage guide](README.md#societies-and-culture)
  covers the controls, limits and a ten-round demo.

### Verification

- All **192 tests passed** on Python 3.12.16, including 15 new cases in
  `tests/test_society.py`. The existing Starlette HTTPX test-client
  deprecation warning remains. All four console scripts passed
  `node --check`. Tracked and untracked files passed whitespace checks.
- Tested opt-in and copied settings, private consent and cancellation,
  full inventories, unavailable materials, group access after departure,
  storage balances, ownership, context trimming and late visitors.
  Competing claims to one unit resulted in exactly one transfer.
- Reopened SQLite under both turn schedules. The library title was
  visible before the read, and the location report and claim appeared
  afterwards. A distant agent saw neither the publication nor private terms.
- In an isolated ten-agent test, all ten gifts and ten agreements were
  accepted. The library retained eight entries and rejected the two
  simultaneous submissions beyond capacity. The test checked material
  balances throughout the run.
- Verified two isolated browser runs with and without resources. Checked
  tile inspection, activity filtering, copied settings, community history,
  the round 9 catalogue and round 10 reading, and a saved perspective.
  No browser errors were observed.

### Limits

Offers reserve no stock. A later attempt can fail if either agent moves or
uses the materials. Agreements are private, nonbinding records. World and
export views remain visible to the observer. Personal maps can lag changes
until the next observation. The tests used scripted or mocked decisions.
Live model behaviour remains untested.

## Phase 3 complete · 13 December 2026

**Interactive environments** are available under **New run**. They default
to off, including for setups saved before Phase 3. The default system prompt
remains `Choose one action.` No new dependencies or database migrations were
required.

### Implementation

- `environment.py` generates independent wood and stone deposits from the
  run seed. A run stores changes to individual tiles and each agent's
  inventory. World totals account for natural stock, loose units, carried
  units, materials in structures and wood regrowth.
- `world.py` and `abilities.py` offer gathering, dropping, building and
  dismantling when available. Lookouts extend nearby sight and speech.
  Cairns reveal relative locations within three tiles. Only the builder can
  dismantle a structure and all materials remain on the tile.
- `server.py` checks actions against the observation and the current world.
  Agents competing for the last unit or site resolve in seeded turn order.
  Optional wood regrowth and light changes run after the final turn of a
  round and are saved with that turn. Both cycles default to off.
- `spatial.py` reconstructs dated material counts, structures, inventory
  and light from personal observations and successful actions. Estimates
  stay local. Seeing a cairn alone adds no visit, terrain or deposit data.
- The console supports copied settings, world tile inspection, material
  totals, inventory, an **Environment** activity filter and spatial history
  in current and saved perspectives. The [six-round demo](README.md#try-a-six-round-demo)
  shows how to compare world stock with remembered stock without a model.

### Verification

- All **177 tests passed** on Python 3.12.16, including the 163 earlier tests
  and 14 cases in `tests/test_environment.py`. The existing Starlette HTTPX
  test-client deprecation warning remains.
- Checked deterministic layouts up to 256 × 256, capacity, optional settings,
  copied configurations, joining agents, malformed requests, construction
  permissions, dismantling, sight and speech, and historical cairn visibility.
  A 600-action simulation checked both material balances after every action.
- Simultaneous competitors saw a common snapshot. One transfer or build
  succeeded and the other agent kept its inventory. Reopening SQLite under
  both schedules preserved balances, cycle timing and individual maps.
- In a temporary browser run, Agent 01 built a lookout in round 3 and left
  before the wood regrew after round 4. The world showed two wood there
  while the agent still remembered one. Checked pointer and keyboard tile
  inspection, activity filtering, pinned attempts and copied settings.
- A second isolated run confirmed two occupied cairns were visible in the
  world overview. The agent map and archive showed the builder's own cairn
  before it had another opportunity to see its neighbour's. Neither run
  produced browser errors. All three console scripts passed `node --check`
  and the tracked changes passed `git diff --check`.

### Limits

Agents observe material counts only on their own tile. Another agent's
actions and regrowth can make older counts inaccurate. Construction needs
capacity for at least two units. The scripted demo uses fixed rules and the
tests used scripted or mocked decisions. Live model behaviour remains untested.

## Phase 2 complete · 13 December 2026

Phase 2 builds on the 142 passing tests from Phase 1. The default system
prompt remains `Choose one action.` No new dependencies or database migrations
were required.

### Cognitive memory

- `cognition.py` reconstructs beliefs, relationships, outgoing claims, note
  revisions and reflections from the agent's own observation and action log.
  A historical attempt ends at its fitted observation. Rebuilding the history
  after a restart uses the same evidence and ordering.
- `text.py` recognises explicit topic and value statements. A later statement
  from the same named source supersedes its earlier one. Conflicting active
  values stay visible. Anonymous speakers stay separate. Relationships
  record interactions and comparisons with personally observed terrain.
- `world.py` provides stable references and the `edit_note` and `forget_note`
  actions for visible notes. `memory.py` archives obsolete versions and clears
  their cached embeddings. Disabled mode also closes the old note-taking path.
- `server.py` and `inference.py` combine cognitive and existing recall within
  the same count, token and context limits. New Full and Semantic runs enable
  cognitive memory by default. Other modes, older setups and `auto_create=false`
  omit it. A zero retrieval count or budget prevents automatic recall.
- Optional `reflection_interval` and `decay_half_life` settings default to
  zero. Reflection reviews changed evidence locally. Decay reduces recall
  ranking over time and preserves the underlying records.
- The observer can filter evidence by topic or message reference, review
  changes and jump to a decision in live and saved perspectives. See the
  [usage guide](README.md#cognitive-memory) for a reproducible demo.

### Verification

- All **163 tests passed** on Python 3.12, including 21 new cases in
  `tests/test_cognition.py` and the existing 1,000-round simulation.
  Starlette still emits its existing HTTPX test-client deprecation warning.
- Under both schedules, Agent 01 saw opposing beacon reports from Agents 02
  and 03. After Agent 02 corrected its report, the topic became corroborated.
  Earlier attempts preserved the disagreement. Agent 04 never received it.
  The test also checked restart recovery and matching sender references.
- Additional cases cover hidden and clipped evidence, anonymous sources,
  repeated observations, note revision and removal, disabled modes, decay,
  shared recall budgets, setup persistence and isolation between runs.
- Verified the README example in a temporary scripted run. Two private
  beacon signals produced a contested topic for Agent 01. Agent 02 had no
  record of the topic.
- In an isolated browser experiment, matched a sent correction in round 3 to
  its receipt in round 4, opened the linked decision, inspected relationships,
  notes and reflections, and verified copied settings. No browser errors
  appeared. Both console scripts passed `node --check`, and the tracked
  changes passed `git diff --check`.

### Limits

Claim matching uses short explicit statements. It can miss paraphrases or
misread an ambiguous statement. Reflection is a deterministic evidence
review. The tests used scripted or mocked decisions, so the effect on live
model behaviour remains unmeasured. Forgotten notes remain in observer
history for replay and are excluded from active recall.

## Phase 1 complete · 12 December 2026

Starting revision `eec8490`. The working tree was clean. The baseline suite
passed all 126 tests on Python 3.12. Starlette emitted a deprecation warning
about its HTTPX test client.

### Audit

- `world.py`, `abilities.py`, `messages.py` and `social.py` determine what
  can be seen. Nearby strangers have relative offsets and no identifier.
  Marks can be hidden until inspection. A spawn may show a different terrain
  label from the global map.
- `workspace.py`, `workboard.py` and `workspace_tools.py` separate access to
  shared data from physical discovery. The current physical features are
  terrain, marks, agents and the hidden workspace. A file is not a tile.
- `server.py` schedules observations from a common snapshot in parallel
  rounds. `inference.py` fits inputs to context and formats requests.
  `memory.py` handles recall and consolidation. Map evidence must survive
  consolidation and use only information that survived context fitting.
- `storage.py` saves run state and ordered events. Observation attempts and
  committed turns have separate identifiers. `analysis.py` already uses this
  distinction. An event projection can support older runs without a migration.
- `run_setup.py` captures reproducible settings. The static console draws
  global terrain from a seed and limits its activity buffer. A separate
  drawing path and server-side history are necessary for agent perspectives.

### Implementation

- `spatial.py` and `storage.py` build one map per agent and run from the
  SQLite event log. Visits count entries. Repeated observations and retries
  preserve the visit count. The map tracks terrain, trails, marks, workspace
  discovery, sightings, observed changes and attributed reports. It can be
  rebuilt after a restart without a database migration.
- `server.py`, `world.py` and `run_setup.py` support spatial recall in new
  runs. The summary includes nearby or recent visits, return visits, the
  discovered workspace, recent marks, sightings, changes and reports. The
  summary is optional and `inference.py` trims it before current observations.
  The default system prompt remains `Choose one action.` No action was added.
- The observer can choose an agent under **Habitat** or use **Run logs →
  Review agent perspectives**. The latest map incorporates successful actions.
  A pinned attempt shows the map at the moment of the observation, before the
  corresponding action. The attempt picker is available even for runs longer
  than the console's activity buffer.
- **Decision context** shows the system prompt, fitted observation, exact
  user input and applicable output schema. Retries have separate records.
  The console identifies scripted demos and incomplete older log formats.
  See the [usage guide](README.md#see-what-an-agent-knew).

### Verification

- Python 3.12 regression suite passed all 142 tests, including 16 new cases
  in `tests/test_spatial.py`. The existing Starlette warning remains.
- The new tests cover sequential and simultaneous turns, source attribution,
  privacy, multiple anonymous sightings, opt-outs, context trimming, retries,
  restarts, negative coordinates in early runs and a 1,201-observation log.
  Mock HTTP requests verified the recorded inputs for Ollama and a hosted
  provider's structured and compatibility requests.
- Tested live and archived maps in the browser using temporary databases,
  scripted agents and simulated model decisions. Checked agent switching,
  pinned attempts, pointer and keyboard tile inspection, unverified reports,
  legacy replay and copied settings. No browser errors were observed.
- Both console scripts passed `node --check`. The working changes passed
  `git diff --check`. No live model or paid provider call was made.

### Scope and limitations

The observer map records evidence the agent had available. It cannot establish
what a model inferred or retained. Only explicit coordinate pairs are indexed
as reports. They can be wrong, and anonymous sources stay anonymous. Older
logs cannot supply request details they never recorded. Very early runs use
coordinates relative to each agent's starting tile.

Spatial recall defaults on for new runs and off for older setups. The agent
receives no spatial summary when memory is Disabled, set to Original (notes
only), or configured with `auto_create` set to `false`. Other console panels
continue to show the full run. See [ROADMAP.md](ROADMAP.md) for the plan.
