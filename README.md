![AVERIIC SYSTEMS](assets/banner.png)

# ENTROFIELD

**AVERIIC SYSTEMS — Systems engineering and research, Brisbane, Australia.**
**Author:** Jonathan M. M. Kayomba
**Version:** 1.2.2

ENTROFIELD is a search-theory training simulator for land/wilderness search and rescue (SAR). It trains search tasking: where to put search effort, and how the probability-of-area (POA) field narrows as areas are swept and cordoned.

It models search under controlled uncertainty on a 320-node dual-layer graph. A simulated missing person (the SUBJECT) behaves according to the scenario profile — stationary by default, or sheltering, wandering, or evasive (training stressor) — while search teams and a search manager use sweeps and cordons to narrow the area where the subject may be.

On 28 November 2026 the public language, role and action names, and demo labels were shifted to SAR search-theory training language. The pre-SAR names (SEEKER, HIDER, COMMANDER, OBSERVER; MOVE, SEE, HIDE, CLOCK, COMMIT, LOCK) are still accepted as aliases and normalised to the SAR names on input.

## What this is / is not

**What it is:** a training simulator for search tasking, for volunteer SAR teams and search-management courses. A fast, dependency-free sandbox for practising POA-based tasking decisions and debriefing them.

**What it is not:**
- Not for live incidents or operational search planning.
- Not validated against real search outcomes.
- Not a model of typical lost-person behaviour — the SUBJECT follows a scenario profile (stationary by default; see "Subject behaviour" below), none of which models a real lost person.
- Not a validated measure of detection: POD is a scenario parameter (default 0.50, a training default, not a validated detection figure). The Cooper update is implemented (see "POA, POD, POS" below).
- Not distributed and not internet-hosted: the play server runs on one computer and is reachable on the same Wi-Fi only. The core is a single-process, tick-driven prototype.

## Quickstart

Requires Python 3.10 or later. Standard library only, no third-party dependencies.

```bash
python3 entrofield.py
python3 -m unittest discover -s tests -v
```

Play dashboard (local only, no install beyond Python 3.10+):

```bash
python3 entrofield.py --serve
# open http://localhost:8765/ — or http://<this-computer>:8765/ on a phone on the same Wi-Fi
# Rebuild the dashboard from the React source: cd web/play && ./build.sh  (needs Node + npm once)
```

Run as an MCP server over stdio:

```bash
python3 entrofield.py --mcp-stdio
```

## Architecture

Three components in one module, `entrofield.py`. Single-process, tick-driven, standard library only. There is no network transport, no "five layers", and no distributed layer.

| Component | Role |
| --- | --- |
| `EntrofieldCoreEngine` | Authoritative simulation. 320-node dual-layer graph, probability-of-area (POA) field diffusion, Shannon entropy as a secondary search-uncertainty readout. |
| `AIPGateway` | In-process incident interface. Packets carry the label `ENTROFIELD-AIP/1.0` for compatibility; that label is an in-process interface marker, not a published protocol. Packet validation, action dispatch, `STATE_DELTA` generation (changed nodes only, plain JSON — not compressed). No role-scoped filtering: any caller can read the full topology and POA field. |
| `MCPServer` | Model Context Protocol (JSON-RPC 2.0) server over stdio. Search-state resources and search-tasking tools for AI agents. Server name: `entrofield-mcp-server`. No role scoping. |
| `PlayServer` (`server.py`) | Local dashboard server (stdlib `http.server`). One shared engine for every player on the same Wi-Fi. Serves the React dashboard and a JSON API. The subject's node is never sent to the dashboard. |
| Dashboard (`web/play/EntrofieldDashboard.jsx`) | React component: live 320-node map with POA heatmap, tap/click Sweep / Relocate / Cordon, role join, plain-English feedback, Start/Pause/End, tabs and toggles. Bundled locally with esbuild into `dashboard.bundle.js`; no CDN, no external assets. |

## The 320-node graph

Surface layer (260 nodes) and subterranean layer (60 nodes), across seven zones. Counts below are the canonical v1.0.0 counts, as built by the code. An earlier specification table summed differently; the code counts govern this release.

| Zone | Name | Nodes | α (visibility) | ν (noise) | Max degree |
| --- | --- | --- | --- | --- | --- |
| Z1 | Urban Centre | 70 | 0.40 | 0.80 | 6 |
| Z2 | Commercial District | 50 | 0.80 | 0.30 | 4 |
| Z3 | Residential Sector | 60 | 0.30 | 0.60 | 5 |
| Z4 | Industrial / Chokepoint Sector | 30 | 0.50 | 0.50 | 2 |
| Z5 | Transit Spine | 30 | 0.70 | 0.20 | 4 |
| Z6 | Peripheral Sector | 30 | 0.90 | 0.10 | 3 |
| UG | Subterranean Network | 50 | 0.20 | 0.70 | 3 |
| **Total** | | **320** | | | |

Z5's 30 nodes are 20 surface nodes plus 10 underground transit nodes. The graph is wired by intra-layer spatial proximity, zone degree scaling, a Z5 surface chain, Z4 chokepoint enforcement, and 12 vertical access points (2 per surface zone) into the subterranean network. The POA field is seeded in Z3.

Measured for seed 42: **650 undirected edges**, graph connected, no node exceeds its zone cap. The "Max degree" column is the enforced cap: Z4 is capped at 2 as a chokepoint sector, all other zones at their `ZONE_PROFILES` `max_deg`. Note the one exception: `ZONE_PROFILES` lists Z4 `max_deg` as 3, which is the cap used during initial wiring; the final cap pass enforces 2 for every Z4 node via `_zone_degree_cap()`, and the measured Z4 maximum is 2. Changing the profile value to 2 would change the built graph to 648 edges, so the profile value is left at 3 and the enforced cap governs. A final degree-cap pass runs after all wiring (including the access points) and never drops a bridge edge, so connectivity is preserved.

The subterranean layer is an optional subsurface module (cave rescue, drains, basements, mine workings), not half the core map.

## POA, POD, POS

SAR tasking uses three quantities:

- **POA** (probability of area): the probability the subject is in a given area. ENTROFIELD's probability field *is* a POA field.
- **POD** (probability of detection): the probability of detecting the subject if present, given the search resource and technique.
- **POS** (probability of success): POS = POA × POD, the basis for prioritising where to search next.

After an unsuccessful search, SAR doctrine updates POA by the Cooper rule: POAₙ = POAₙ₋₁ × (1 − POD).

**Implemented since 1.1.0:** a sweep (SWEEP) applies the Cooper update — POA inside the radius is multiplied by (1 − POD) and the field renormalises. POD is a scenario parameter (default 0.50, a training default, not a validated detection figure). If a sweep covers the subject's node, a detection roll at probability POD decides whether the subject is found. POS = POA × POD is computed and ranked by the engine (`top_pos`) and shown in the dashboard. A sweep reduces probability; it never proves the subject is not there.

## Search uncertainty (entropy)

Uncertainty is measured as Shannon entropy, H(P_t) = −Σ p · log₂(p). Each tick diffuses POA across open (uncordoned) edges, decays it slightly, and updates node noise. A pacing aid adjusts the diffusion rate:

- `entropy_min` 4.0, `entropy_max` 7.0
- `diffusion_rate` 0.20 (prototype default), raised when entropy is too low, lowered when it is too high
- `decay_floor` 0.05, `scan_radius` 180.0, `lock_amplification` 1.5

Entropy is a **secondary readout only**. Search managers task by POA, POD, and POS, not by entropy, and entropy pacing is not a validated SAR method. The 4.0–7.0 bit band is a training pacing aid. These are documented prototype defaults, not measured or validated production values.

## Roles and actions

Roles (code constants; pre-SAR aliases in brackets, accepted on input):

| Code | SAR meaning |
| --- | --- |
| `SEARCHER` [`SEEKER`] | Search team / searcher |
| `SUBJECT` [`HIDER`] | Subject — simulated missing person |
| `SEARCH_MANAGER` [`COMMANDER`] | Search manager / incident controller |
| `ASSESSOR` [`OBSERVER`] | Assessor / debrief — observes, does not task |

Actions (code names; pre-SAR aliases in brackets, accepted on input):

- `RELOCATE` [`MOVE`] — move to an adjacent, uncordoned node.
- `SWEEP` [`SEE`] — sweep an area: apply the Cooper update to POA within the scan radius on the same layer, and roll detection at POD if the sweep covers the subject's node. SEARCHER and SEARCH_MANAGER only. Cooldown 4 ticks.
- `SHELTER` [`HIDE`] — mark the subject as sheltering at its current node (prototype semantics, v1.0.0: a state flag only — it does not change the POA field or sweep results). Cooldown 2 ticks.
- `TIME_MARK` [`CLOCK`] — record an incident-clock time marker at the current tick (prototype semantics, v1.0.0). Cooldown 1 tick.
- `COMMIT_LOCATION` [`COMMIT`] — end shelter and commit to the current node (prototype semantics, v1.0.0). Cooldown 1 tick.
- `CORDON` [`LOCK`] — cordon a node: acquire or refresh an exclusive lock lease on it, blocking movement and POA diffusion through it. SEARCHER and SEARCH_MANAGER only. Cooldown 8 ticks.

All actions are validated server-side before queueing: registered participant, valid action, role check first (so a rejection reports the real reason, not a rate-limit), then cooldown, rate limit, adjacency and cordon checks for `RELOCATE`. Role is explicit and required when joining — there is no default role. ASSESSOR observes only and cannot RELOCATE, SWEEP, CORDON, SHELTER or COMMIT_LOCATION. Re-joining with an existing player_id is rejected; remove the participant first. Cooldowns decrement by 1 each tick. TTLs are measured in ticks (`ttl_ticks`; `ttl_seconds` is kept as a legacy alias with the same meaning).

AIP operations: `JOIN`, `ACTION`, `SYNC_TOPOLOGY`, `CHECK_IN`.

MCP resources: `entrofield://incident/state/summary` (the old URI `entrofield://match/state/summary` is kept as an alias), `entrofield://map/topology/public`, `entrofield://belief/field/top`. The summary now also reports POD, subject profile, found state, and the top 5 POS nodes.

MCP tools: `entrofield_join`, `entrofield_register` (alias of `entrofield_join`), `entrofield_execute_action`, `entrofield_simulate_step`, `entrofield_query_subgraph`, `entrofield_node_checkin`, `entrofield_lifecycle` (start/pause/resume/end), `entrofield_scenario` (reset with seed, subject profile, POD). Register a participant first with `entrofield_join` (or `entrofield_register`); role is required. `target_node_id` in `entrofield_execute_action` defaults to the player's own node when omitted; it is only meaningful for `RELOCATE`, `SWEEP`, and `CORDON`.

MCP protocol: the server negotiates versions up to `2025-06-18`. Support for the current MCP specification (`2026-07-28`) via the official Python SDK is outstanding — the server is not yet on the current spec, and the README does not claim otherwise. Notifications (`notifications/*`) receive no response, and `ping` returns `{}`.

## Subject behaviour

The SUBJECT's behaviour is set by the scenario profile (default: stationary). Verified for stationary: a SUBJECT joined at Z3_S_49 stayed at Z3_S_49 after 20 ticks with no actions. Profiles, grounded in lost-person behaviour categories:

1. **Stationary** — stays where found; the baseline.
2. **Sheltering** — moves once to the lowest-visibility adjacent node, then stays hidden.
3. **Wandering** — moves to a random adjacent uncordoned node on about half the ticks.
4. **Evasive (training stressor)** — moves away from the nearest searcher. A stressor profile for worst-case training, not typical behaviour.

No profile is a model of a real lost person. Do not describe the subject as behaving like one.

## Exercise lifecycle

`SETUP -> RUNNING -> PAUSED -> ENDED`. Start, pause, resume and end from the dashboard, the CLI, or the MCP `entrofield_lifecycle` tool. The exercise ends when the subject is found (a sweep covering their area with a successful POD detection roll, or a searcher walking onto their node) or when the instructor ends it. The clock does not advance while paused. Reset rebuilds the exercise from a scenario (seed, subject profile, POD). Every event is kept in a retained history for the debrief; the debrief reveals the subject's node, the dashboard never does.

## Status

Research prototype, v1.2.2. Not deployed, not validated, no production guarantees. Do not use as a basis for safety-critical, security-critical, or operational decisions without independent verification.

The former web demo is archived at `web/archive/` for reference only — retired 2026-11-28, it builds its own 370-node map, is not connected to the server, and is not part of the prototype push. The live dashboard is `web/play/`.


## Privacy, security, and publisher identity

- **Privacy:** [PRIVACY.md](PRIVACY.md) — ENTROFIELD collects no personal data, has no telemetry, stores nothing to disk, and makes no outbound network calls.
- **Security and authentication:** [SECURITY.md](SECURITY.md) — authorization model (C2B: connectivity is not authorization), `session_token` issued at join, SEARCH_MANAGER-only lifecycle/scenario tools, and the optional `ENTROFIELD_AUTH_TOKEN` operator token taken from the environment (the MCP-specified credential route for stdio servers).
- **Publisher identity:** root `pyproject.toml` and `package.json` carry the publisher identity (averiicsystemshub / AVERIIC SYSTEMS, author Jonathan M. M. Kayomba) and the repository URL for cross-checking; `server.json` is the MCP Registry manifest (`io.github.averiicsystemshub/ENTROFIELD`). The `web/play/package.json` manifest is an internal dashboard build tool and is correctly marked private.
- **Network endpoints:** the core imports no networking modules (enforced by a regression test). The hosts `reactjs.org` and `www.w3.org` appear only as static strings inside the bundled React dashboard (library error text and the SVG namespace identifier); they are never called.
- **Tool handlers:** each of the 8 MCP tools is implemented by its own named handler method in `entrofield.py`, resolved through the `MCPServer.TOOL_HANDLER_METHODS` dispatch table.

## Licence

MIT — see `LICENSE`.
