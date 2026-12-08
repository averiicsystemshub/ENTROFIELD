"""
ENTROFIELD — Unified Core Simulation Engine, AIP Gateway & MCP Server
Author: Jonathan M. M. Kayomba
Version: 1.2.2 (machine-readable tool-to-handler map in handlers.json and package.json; explicit zero-dependency declaration)

Changes in 1.1.0 (local prototype only, 28 November 2026):
- Cooper POA update implemented: a sweep multiplies POA inside its
  radius by (1 - POD) and renormalises, instead of clearing it to zero.
  POD is a scenario parameter (default 0.50, a training default, not a
  validated detection figure). POS = POA x POD is now computed and
  ranked by the engine.
- Subject behaviour profiles implemented: stationary (default),
  sheltering, wandering, and evasive (training stressor).
- Exercise lifecycle implemented: SETUP -> RUNNING -> PAUSED -> ENDED,
  with a found condition, debrief export, scenario reset, and a
  retained event history (events are no longer lost after one tick).
- Role is now explicit: JOIN with no role is rejected, instead of
  silently defaulting to ASSESSOR. ASSESSOR observes only and cannot
  RELOCATE, SWEEP, CORDON, SHELTER or COMMIT_LOCATION.
- Role errors are now checked before cooldown and rate-limit checks,
  so the real reason for a rejection is no longer masked.
- TTLs are ticks, not seconds: the canonical name is ttl_ticks
  (ttl_seconds is kept as a legacy alias with the same meaning).
- CLI now has --help, --seed, --subject-profile, --pod, and --serve
  (local dashboard server, stdlib only, see server.py).
- The dashboard is a React component (web/play/EntrofieldDashboard.jsx),
  bundled locally with esbuild into web/play/dashboard.bundle.js and
  served by server.py. No CDN, no external assets, no Node at run time.


ENTROFIELD is a search-theory training simulator for land/wilderness
search and rescue (SAR), built on dual-layer graph spatial logic. It
models search under controlled uncertainty: a simulated missing person
(the SUBJECT) is stationary in v1.0.0 and does not move on its own,
while search teams and a search manager use probability-of-area
(POA) updates, sweeps, and cordons to narrow the search area.

Architecture:
1. EntrofieldCoreEngine : Deterministic/stochastic 320-node dual-layer
                          graph search-theory training simulation,
                          probability-of-area (POA) field diffusion,
                          and Shannon entropy (search uncertainty,
                          secondary readout only).
2. AIPGateway           : In-process incident interface
                          (packets labelled ENTROFIELD-AIP/1.0; an
                          in-process interface, not a published protocol)
                          packet validator, action
                          dispatcher, and STATE_DELTA generator
                          (changed nodes only, plain JSON).
3. MCPServer            : Model Context Protocol (JSON-RPC 2.0) server
                          over stdio, exposing search-state resources
                          and search-tasking action tools for AI agents.
                          No role scoping: any client can read the full
                          topology and POA field.

Position: a search-theory training simulator for land/wilderness
search and rescue (SAR) — for volunteer SAR teams and search-management
courses. It trains search tasking: where to put search effort, and how
the probability-of-area (POA) field narrows as areas are swept and
cordoned.

What it is: a training simulator for search tasking on a synthetic
320-node map. What it is NOT: not for live incidents, not validated,
not operational, and not a model of typical lost-person behaviour. The
SUBJECT is a simulated missing person; in v1.0.0 it is stationary
and does not move on its own — a typical lost person wanders, shelters,
or stays put, and the SUBJECT does not model that movement yet.
The subterranean layer is an optional subsurface module (cave rescue,
drains, basements, mine workings), not half the core map.

Search doctrine: SAR tasking uses POA (probability of area), POD
(probability of detection), and POS = POA x POD. After an unsuccessful
search, doctrine updates POA by the Cooper rule
POA_n = POA_{n-1} x (1 - POD). Since 1.1.0 the code implements the
Cooper update: a sweep multiplies POA inside its radius by (1 - POD)
and renormalises, and a sweep that covers the subject's node makes a
detection roll at probability POD. POD is a scenario parameter
(default 0.50); it is a training default, not a validated detection
figure, and the dashboard shows it as such.

Entropy H(P_t) is a secondary readout of search uncertainty, not the
tasking method and not a validated SAR method. The 4.0-7.0 bit band is
a training pacing aid only.

Subject behaviour profiles are implemented since 1.1.0: stationary
(default), sheltering, wandering, and evasive (training stressor).
See the README "Subject behaviour" section.

Status: research prototype. Not deployed, not validated, no
production guarantees. Python 3 standard library only; no
third-party dependencies.

Zone counts: the code counts in ZONE_PROFILES below are canonical
for v1.0.0. An earlier specification table summed differently
(370 distinct nodes); the built graph is 320 nodes, as listed here.
"""
import asyncio
import hmac
import json
import math
import os
import random
import secrets
import sys
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Set, Tuple, Any


# ==============================================================================
# 1. DATA MODELS & CONSTANTS
# ==============================================================================

# Canonical v1.0.0 zone counts. Z5 total is 30: 20 surface nodes plus
# 10 underground transit nodes. Surface total 260 + underground 60 = 320.
ZONE_PROFILES: Dict[str, Dict[str, Any]] = {
    "Z1": {"name": "Urban Centre", "alpha": 0.40, "noise": 0.80, "count": 70, "max_deg": 6},
    "Z2": {"name": "Commercial District", "alpha": 0.80, "noise": 0.30, "count": 50, "max_deg": 4},
    "Z3": {"name": "Residential Sector", "alpha": 0.30, "noise": 0.60, "count": 60, "max_deg": 5},
    "Z4": {"name": "Industrial / Chokepoint Sector", "alpha": 0.50, "noise": 0.50, "count": 30, "max_deg": 3},  # wiring cap 3; final enforced cap is 2, see _zone_degree_cap()
    "Z5": {"name": "Transit Spine", "alpha": 0.70, "noise": 0.20, "count": 30, "max_deg": 4},
    "Z6": {"name": "Peripheral Sector", "alpha": 0.90, "noise": 0.10, "count": 30, "max_deg": 3},
    "UG": {"name": "Subterranean Network", "alpha": 0.20, "noise": 0.70, "count": 50, "max_deg": 3},
}

# Canonical SAR role/action names (renamed 28 November 2026). The pre-SAR
# names are accepted as aliases and normalised to the canonical name on
# input, so old clients keep working.
VALID_ACTIONS = {"RELOCATE", "SWEEP", "SHELTER", "TIME_MARK", "COMMIT_LOCATION", "CORDON"}
ACTION_ALIASES = {"MOVE": "RELOCATE", "SEE": "SWEEP", "HIDE": "SHELTER",
                  "CLOCK": "TIME_MARK", "COMMIT": "COMMIT_LOCATION", "LOCK": "CORDON"}
VALID_ROLES = {"SEARCHER", "SUBJECT", "SEARCH_MANAGER", "ASSESSOR"}
ROLE_ALIASES = {"SEEKER": "SEARCHER", "HIDER": "SUBJECT",
                "COMMANDER": "SEARCH_MANAGER", "OBSERVER": "ASSESSOR"}


def _canonical_role(role: str) -> str:
    """Normalise a role name: pre-SAR aliases map to the canonical SAR role."""
    return ROLE_ALIASES.get(role, role)


def _canonical_action(action: str) -> str:
    """Normalise an action name: pre-SAR aliases map to the canonical SAR action."""
    return ACTION_ALIASES.get(action, action)
MCP_PROTOCOL_VERSIONS = {"2025-06-18", "2025-03-26", "2024-11-05"}
MCP_PROTOCOL_VERSION = "2025-06-18"
# TTLs are ticks, not seconds. The canonical name is ttl_ticks;
# ttl_seconds is kept only as a legacy alias with the same meaning.
MIN_TTL_TICKS = 1
MAX_TTL_TICKS = 3600
MIN_TTL_SECONDS = MIN_TTL_TICKS
MAX_TTL_SECONDS = MAX_TTL_TICKS


def _is_int(value: Any) -> bool:
    """True for a real JSON integer (bool is not an int here)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_ttl(value: Any, default: int = 30) -> int:
    """Validate a lock TTL, measured in ticks. Accepts int, or a finite
    float that truncates to an int in range. Raises ValueError otherwise.
    Never returns <=0 or >3600, so a lock can never be a zombie lock."""
    if value is None:
        raise ValueError("ttl_ticks must be an integer number of ticks")
    if isinstance(value, bool):
        raise ValueError("ttl_ticks must be an integer number of ticks")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("ttl_ticks must be finite")
        value = int(value)
    if not _is_int(value):
        raise ValueError("ttl_ticks must be an integer number of ticks")
    if value < MIN_TTL_TICKS or value > MAX_TTL_TICKS:
        raise ValueError(f"ttl_ticks must be {MIN_TTL_TICKS}-{MAX_TTL_TICKS} ticks")
    return value


def _ttl_from_payload(payload: Dict[str, Any], default: int) -> int:
    """Read a TTL from a payload. ttl_ticks is canonical; ttl_seconds is
    a legacy alias meaning the same number of ticks."""
    if "ttl_ticks" in payload:
        return _validate_ttl(payload["ttl_ticks"], default=default)
    if "ttl_seconds" in payload:
        return _validate_ttl(payload["ttl_seconds"], default=default)
    return default


SUBJECT_PROFILES = {"stationary", "sheltering", "wandering", "evasive"}


def _validate_ticks(value: Any) -> int:
    if not _is_int(value):
        raise ValueError("ticks must be an integer")
    if value < 1 or value > 100:
        raise ValueError("ticks must be 1-100")
    return value


def _require_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


@dataclass
class SimulationConstants:
    """Prototype tuning constants for the ENTROFIELD core (v1.0.0).

    These are documented prototype defaults, not measured or validated
    production values.
    """

    diffusion_rate: float = 0.20
    decay_floor: float = 0.05
    entropy_min: float = 4.0
    entropy_max: float = 7.0
    scan_radius: float = 180.0
    lock_amplification: float = 1.5


@dataclass
class Node:
    id: str
    layer: str  # "SURFACE" | "UNDERGROUND"
    zone: str   # "Z1".."Z6" | "UG"
    x: float
    y: float
    visibility: float  # alpha
    noise: float       # nu (dynamic acoustic footprint)
    probability: float = 0.0
    locked: bool = False
    lock_ttl: int = 0
    active_device_id: Optional[str] = None
    alerts: List[str] = field(default_factory=list)
    adjacency: List[str] = field(default_factory=list)

    def check_in(self, device_id: str, ttl_ticks: int = 30, ttl_seconds: Any = None) -> Dict[str, Any]:
        """Cordons a node: acquires or refreshes an exclusive lock lease on this
        vertex, logging conflicts.

        TTL is measured in ticks and validated to 1-3600 ticks (floats
        truncate). ttl_seconds is a legacy alias meaning the same number
        of ticks. A lock whose TTL has expired (lock_ttl <= 0) is treated
        as free.
        """
        _require_str(device_id, "device_id")
        if ttl_seconds is not None:
            ttl_ticks = _validate_ttl(ttl_seconds)
        else:
            ttl_ticks = _validate_ttl(ttl_ticks)
        if self.locked and self.lock_ttl <= 0:
            self.locked = False
            self.active_device_id = None
        if not self.locked:
            self.locked = True
            self.active_device_id = device_id
            self.lock_ttl = ttl_ticks
            return {"status": "LOCKED", "device_id": device_id, "ttl": self.lock_ttl, "ttl_ticks": self.lock_ttl}

        if self.active_device_id == device_id:
            self.lock_ttl = ttl_ticks
            return {"status": "REFRESHED", "device_id": device_id, "ttl": self.lock_ttl, "ttl_ticks": self.lock_ttl}

        warning = f"CONFLICT on {self.id}: '{device_id}' blocked by '{self.active_device_id}'."
        self.alerts.append(warning)
        return {"status": "CONFLICT", "message": warning}

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "layer": self.layer,
            "zone": self.zone,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "alpha": self.visibility,
            "nu": round(self.noise, 4),
            "locked": self.locked,
            "has_alerts": bool(self.alerts),
            "adjacency": self.adjacency,
        }


@dataclass
class Player:
    """A registered participant in the training simulation (search team
    member, subject, search manager, or assessor). The class keeps the
    name Player for wire compatibility."""

    player_id: str
    role: str
    node_id: str
    hidden: bool = False
    last_action_ts: float = 0.0
    cooldowns: Dict[str, int] = field(default_factory=dict)


class Grid:
    """Manages graph vertices cleanly by unique ID with async TTL & alert monitoring."""

    def __init__(self, nodes: List[Node]):
        self.nodes: Dict[str, Node] = {n.id: n for n in nodes}

    def __getitem__(self, node_id: str) -> Node:
        return self.nodes[node_id]

    async def watch_ttl(self, user_id: str, tick_rate: float = 1.0) -> None:
        while True:
            for node in self.nodes.values():
                while node.alerts:
                    print(f"[NOTIFY -> {user_id}] {node.alerts.pop(0)}")

                if node.locked and node.lock_ttl > 0:
                    node.lock_ttl -= 1
                    if node.lock_ttl == 0:
                        node.locked = False
                        node.active_device_id = None

            await asyncio.sleep(tick_rate)


# ==============================================================================
# 2. CORE SIMULATION ENGINE
# ==============================================================================

class EntrofieldCoreEngine:
    """Authoritative 320-node dual-layer search-theory training simulation engine."""

    def __init__(self, seed: int = 42, subject_profile: str = "stationary",
                 pod: float = 0.50):
        if not _is_int(seed):
            raise TypeError("seed must be an integer")
        if subject_profile not in SUBJECT_PROFILES:
            raise ValueError(f"subject_profile must be one of {sorted(SUBJECT_PROFILES)}")
        if not isinstance(pod, (int, float)) or isinstance(pod, bool) \
                or not math.isfinite(pod) or not 0.0 < pod <= 1.0:
            raise ValueError("pod must be a number in (0, 1]")
        self.seed = seed
        self.rng = random.Random(seed)
        self.tick = 0
        self.phase = "SETUP"
        self.subject_profile = subject_profile
        # POD: probability of detection given the subject is in the swept
        # area. Scenario parameter, training default 0.50 — not a
        # validated detection figure.
        self.pod = float(pod)
        self.found = False
        self.end_reason: Optional[str] = None
        self.constants = SimulationConstants()
        self.grid = Grid([])
        self.nodes: Dict[str, Node] = self.grid.nodes
        self.players: Dict[str, Player] = {}
        self.pending_actions: List[Dict[str, Any]] = []
        self.tick_events: List[Dict[str, Any]] = []
        # Retained event history: every event, with its tick, kept for
        # the whole exercise (capped at 2000 entries). step() still
        # reports only the current tick's events in STATE_DELTA.
        self.event_history: List[Dict[str, Any]] = []
        self._previous_snapshot: Dict[str, Tuple[float, float, bool]] = {}

        self.build_320_node_assembly()
        self._capture_snapshot()

    # -- exercise lifecycle -------------------------------------------------
    def start(self) -> Dict[str, Any]:
        """SETUP -> RUNNING. Returns an error dict if already started."""
        if self.phase == "RUNNING":
            return {"ok": False, "error": "already running"}
        if self.phase == "ENDED":
            return {"ok": False, "error": "exercise ended; reset to start again"}
        if self.phase == "PAUSED":
            return self.resume()
        self.phase = "RUNNING"
        self._record_event({"type": "EXERCISE_STARTED", "tick": self.tick,
                            "subject_profile": self.subject_profile, "pod": self.pod})
        return {"ok": True, "phase": self.phase}

    def pause(self) -> Dict[str, Any]:
        if self.phase != "RUNNING":
            return {"ok": False, "error": f"cannot pause while {self.phase}"}
        self.phase = "PAUSED"
        self._record_event({"type": "EXERCISE_PAUSED", "tick": self.tick})
        return {"ok": True, "phase": self.phase}

    def resume(self) -> Dict[str, Any]:
        if self.phase != "PAUSED":
            return {"ok": False, "error": f"cannot resume while {self.phase}"}
        self.phase = "RUNNING"
        self._record_event({"type": "EXERCISE_RESUMED", "tick": self.tick})
        return {"ok": True, "phase": self.phase}

    def end(self, reason: str = "ended by instructor") -> Dict[str, Any]:
        if self.phase == "ENDED":
            return {"ok": False, "error": "already ended"}
        self.phase = "ENDED"
        self.end_reason = reason
        self._record_event({"type": "EXERCISE_ENDED", "tick": self.tick, "reason": reason})
        return {"ok": True, "phase": self.phase}

    def reset(self, seed: Optional[int] = None, subject_profile: Optional[str] = None,
              pod: Optional[float] = None) -> Dict[str, Any]:
        """Rebuild the exercise from scratch: new graph, new POA field,
        no players, no pending actions, empty event history."""
        if seed is None:
            seed = self.seed
        if subject_profile is None:
            subject_profile = self.subject_profile
        if pod is None:
            pod = self.pod
        fresh = EntrofieldCoreEngine(seed=seed, subject_profile=subject_profile, pod=pod)
        self.__dict__.update(fresh.__dict__)
        return {"ok": True, "phase": self.phase, "seed": seed,
                "subject_profile": subject_profile, "pod": pod}

    def _record_event(self, event: Dict[str, Any]) -> None:
        event = dict(event)
        event.setdefault("tick", self.tick)
        self.tick_events.append(event)
        self.event_history.append(event)
        if len(self.event_history) > 2000:
            del self.event_history[: len(self.event_history) - 2000]

    def _mark_found(self, player_id: str, how: str) -> None:
        if self.found:
            return
        self.found = True
        self.phase = "ENDED"
        self.end_reason = "found"
        self._record_event({"type": "SUBJECT_FOUND", "player_id": player_id,
                            "how": how, "tick": self.tick})

    def top_pos(self, n: int = 15) -> List[Dict[str, Any]]:
        """Top nodes by POS = POA x POD, using the scenario POD."""
        ranked = sorted(self.nodes.values(), key=lambda nd: nd.probability * self.pod,
                        reverse=True)[:n]
        return [{"id": nd.id, "zone": nd.zone, "layer": nd.layer,
                 "poa": round(nd.probability, 5),
                 "pod": self.pod,
                 "pos": round(nd.probability * self.pod, 5)}
                for nd in ranked]

    def top_poa(self, n: int = 15) -> List[Dict[str, Any]]:
        ranked = sorted(self.nodes.values(), key=lambda nd: nd.probability,
                        reverse=True)[:n]
        return [{"id": nd.id, "zone": nd.zone, "layer": nd.layer,
                 "p": round(nd.probability, 5)} for nd in ranked]

    def debrief(self) -> Dict[str, Any]:
        """Full exercise record for the debrief: no live state is hidden
        here — the subject's node is revealed only in the debrief, after
        the exercise has ended. Before the end, the event list is
        sanitised the same way: SUBJECT_SHELTERED / PARTICIPANT_RELOCATED
        / CLOCK_MARKER / COMMITTED events record the subject's node,
        and handing the raw history out early would give the game away
        even though subject_node itself is None."""
        subject = next((p for p in self.players.values() if p.role == "SUBJECT"), None)
        ended = self.phase == "ENDED"
        if ended:
            events = list(self.event_history)
        else:
            subject_ids = {pid for pid, p in self.players.items()
                           if p.role == "SUBJECT"}
            events = []
            for event in self.event_history:
                ev = dict(event)
                if (ev.get("player_id") in subject_ids
                        or ev.get("type") in {"SUBJECT_SHELTERED", "SUBJECT_MOVED"}):
                    ev.pop("node_id", None)
                events.append(ev)
        return {
            "seed": self.seed, "subject_profile": self.subject_profile, "pod": self.pod,
            "tick": self.tick, "phase": self.phase, "found": self.found,
            "end_reason": self.end_reason,
            "entropy_bits": round(self.calculate_entropy(), 4),
            "players": [{"player_id": p.player_id, "role": p.role,
                         "node_id": p.node_id if (ended or p.role != "SUBJECT") else None}
                        for p in self.players.values()],
            "subject_node": subject.node_id if (subject and ended) else None,
            "sweeps": sum(1 for e in self.event_history if e.get("type") == "SWEEP_EXECUTED"),
            "relocations": sum(1 for e in self.event_history if e.get("type") == "PARTICIPANT_RELOCATED"),
            "cordons": sum(1 for e in self.event_history if e.get("type") == "CORDON_ENGAGED"),
            "events": events,
        }

    def build_320_node_assembly(self) -> None:
        """Procedurally constructs the 320-node, 6-zone + Underground topology."""
        self.nodes.clear()

        zone_centers = {
            "Z1": (520.0, 600.0, 240.0),
            "Z2": (300.0, 290.0, 190.0),
            "Z3": (380.0, 900.0, 210.0),
            "Z4": (820.0, 330.0, 190.0),
            "Z5": (740.0, 630.0, 380.0),
            "Z6": (890.0, 940.0, 220.0),
        }

        # 1. Surface Layer (260 nodes across Z1-Z6)
        surface_counts = {"Z1": 70, "Z2": 50, "Z3": 60, "Z4": 30, "Z5": 20, "Z6": 30}
        for zone, count in surface_counts.items():
            cx, cy, radius = zone_centers[zone]
            alpha = ZONE_PROFILES[zone]["alpha"]
            for i in range(count):
                angle = self.rng.uniform(0, 2 * math.pi)
                r = self.rng.uniform(0, radius)
                nx = max(60.0, min(1090.0, cx + math.cos(angle) * r))
                ny = max(80.0, min(1140.0, cy + math.sin(angle) * r))
                nid = f"{zone}_S_{i + 1:02d}"
                self.nodes[nid] = Node(
                    id=nid,
                    layer="SURFACE",
                    zone=zone,
                    x=nx,
                    y=ny,
                    visibility=alpha,
                    noise=0.0,
                )

        # 2. Underground Layer (50 UG Vaults + 10 Z5 Underground Transit = 60 nodes)
        for i in range(50):
            angle = self.rng.uniform(0, 2 * math.pi)
            r = self.rng.uniform(0, 360.0)
            nx = max(1210.0, min(1940.0, 1575.0 + math.cos(angle) * r))
            ny = max(80.0, min(1140.0, 610.0 + math.sin(angle) * r))
            nid = f"UG_V_{i + 1:02d}"
            self.nodes[nid] = Node(
                id=nid,
                layer="UNDERGROUND",
                zone="UG",
                x=nx,
                y=ny,
                visibility=ZONE_PROFILES["UG"]["alpha"],
                noise=0.0,
            )

        for i in range(10):
            nx = 1210.0 + (730.0 * (i / 9.0))
            ny = 610.0 + self.rng.uniform(-40.0, 40.0)
            nid = f"Z5_U_{i + 1:02d}"
            self.nodes[nid] = Node(
                id=nid,
                layer="UNDERGROUND",
                zone="Z5",
                x=nx,
                y=ny,
                visibility=ZONE_PROFILES["Z5"]["alpha"],
                noise=0.0,
            )

        # 3. Intra-layer spatial proximity wiring
        all_nodes = list(self.nodes.values())
        for node in all_nodes:
            same_layer = [
                other for other in all_nodes
                if other.id != node.id and other.layer == node.layer
            ]
            same_layer.sort(key=lambda o: math.hypot(o.x - node.x, o.y - node.y))
            for neighbor in same_layer[:2]:
                self._link_nodes(node.id, neighbor.id)

        # 4. Zone-specific degree scaling (Z1 high loop density, Z3 false loops)
        for node in all_nodes:
            max_deg = ZONE_PROFILES.get(node.zone, {"max_deg": 3})["max_deg"]
            if len(node.adjacency) < max_deg:
                peers = [
                    other for other in all_nodes
                    if other.zone == node.zone and other.layer == node.layer and other.id != node.id
                ]
                peers.sort(key=lambda o: math.hypot(o.x - node.x, o.y - node.y))
                for peer in peers:
                    if len(node.adjacency) >= max_deg:
                        break
                    if len(peer.adjacency) < max_deg:
                        self._link_nodes(node.id, peer.id)

        # 5. Transit Spine (Z5) high-speed chain
        z5_surf = sorted(
            [n for n in all_nodes if n.zone == "Z5" and n.layer == "SURFACE"],
            key=lambda n: n.x,
        )
        for i in range(len(z5_surf) - 1):
            self._link_nodes(z5_surf[i].id, z5_surf[i + 1].id)

        # 6. Chokepoint enforcement on Z4 (degree <= 2) is applied to
        # ALL Z4 nodes in the final cap pass below, after the shafts
        # are added, so later wiring cannot re-violate it.

        # 7. 12 vertical access points (2 per surface zone to the subterranean layer)
        ug_vaults = [n for n in all_nodes if n.layer == "UNDERGROUND" and n.zone == "UG"]
        shaft_idx = 0
        for zone in ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6"]:
            z_nodes = [n for n in all_nodes if n.zone == zone and n.layer == "SURFACE"]
            for offset in range(2):
                if offset < len(z_nodes) and shaft_idx < len(ug_vaults):
                    self._link_nodes(z_nodes[offset].id, ug_vaults[shaft_idx].id)
                    shaft_idx += 1

        # 8. Final degree-cap pass (see _enforce_degree_caps).
        self._enforce_degree_caps()

        # Seed the probability-of-area (POA) field in Z3 (Residential Sector)
        self.seed_zone_probability("Z3")

    def _zone_degree_cap(self, node: Node) -> int:
        # Z4 is a chokepoint sector: degree <= 2 for every Z4 node.
        if node.zone == "Z4":
            return 2
        return ZONE_PROFILES.get(node.zone, {"max_deg": 3})["max_deg"]

    def _remove_edge(self, id_a: str, id_b: str) -> None:
        if id_b in self.nodes[id_a].adjacency:
            self.nodes[id_a].adjacency.remove(id_b)
        if id_a in self.nodes[id_b].adjacency:
            self.nodes[id_b].adjacency.remove(id_a)

    def _is_bridge(self, id_a: str, id_b: str) -> bool:
        """True if removing edge (id_a, id_b) would disconnect the graph."""
        seen = {id_a}
        stack = [id_a]
        while stack:
            cur = stack.pop()
            for nb in self.nodes[cur].adjacency:
                if (cur == id_a and nb == id_b) or (cur == id_b and nb == id_a):
                    continue
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return id_b not in seen

    def _enforce_degree_caps(self) -> None:
        """Final degree-cap pass, run after all wiring (including shafts).

        Drops edges until every node is at or under its zone cap
        (Z4: 2, otherwise ZONE_PROFILES max_deg). Cross-layer (shaft)
        edges are dropped last, so the 12 shafts survive where possible.
        """
        for node in list(self.nodes.values()):
            cap = self._zone_degree_cap(node)
            while len(node.adjacency) > cap:
                def _sort_key(other_id: str):
                    other = self.nodes[other_id]
                    cross = 1 if other.layer != node.layer else 0
                    return (cross, -len(other.adjacency), other_id)
                victim = None
                for candidate in sorted(node.adjacency, key=_sort_key):
                    if not self._is_bridge(node.id, candidate):
                        victim = candidate
                        break
                if victim is None:
                    break  # every remaining edge is a bridge; keep connectivity
                self._remove_edge(node.id, victim)

    def _link_nodes(self, id_a: str, id_b: str) -> None:
        if id_a == id_b:
            return
        node_a = self.nodes[id_a]
        node_b = self.nodes[id_b]
        if id_b not in node_a.adjacency:
            node_a.adjacency.append(id_b)
        if id_a not in node_b.adjacency:
            node_b.adjacency.append(id_a)

    def seed_zone_probability(self, zone: str) -> None:
        targets = [n for n in self.nodes.values() if n.zone == zone]
        if not targets:
            return
        for n in self.nodes.values():
            n.probability = 0.0
        share = 1.0 / len(targets)
        for t in targets:
            t.probability = share

    def normalize_probabilities(self) -> None:
        for n in self.nodes.values():
            if not math.isfinite(n.probability) or n.probability < 0:
                n.probability = 0.0
        total = sum(n.probability for n in self.nodes.values())
        if total <= 1e-9:
            share = 1.0 / max(1, len(self.nodes))
            for n in self.nodes.values():
                n.probability = share
        else:
            for n in self.nodes.values():
                n.probability /= total

    def calculate_entropy(self) -> float:
        """Computes search uncertainty as Shannon entropy H(P_t) = -sum(p * log2(p)).

        Secondary readout only: search managers task by POA, POD, and POS
        (probability of area, detection, and success), not by entropy."""
        entropy = 0.0
        for n in self.nodes.values():
            if math.isfinite(n.probability) and n.probability > 1e-9:
                entropy -= n.probability * math.log2(n.probability)
        return entropy

    def register_player(self, player_id: str, role: str, spawn_zone: Optional[str] = None) -> Player:
        """Register a participant. Pre-SAR role names (SEEKER/HIDER/COMMANDER/
        OBSERVER) are accepted as aliases and normalised to the SAR role.
        Role is explicit and required: there is no default role. Re-joining
        with an existing player_id is rejected — a participant must leave
        (remove_player) before re-joining under a new role."""
        _require_str(player_id, "player_id")
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role is required: choose SEARCHER, SUBJECT, SEARCH_MANAGER or ASSESSOR")
        role = _canonical_role(role.upper())
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role: {role}")
        if player_id in self.players:
            raise ValueError(f"player_id already registered: {player_id}. Remove the participant before re-joining.")
        if spawn_zone is not None:
            if not isinstance(spawn_zone, str) or spawn_zone not in ZONE_PROFILES:
                raise ValueError(f"Invalid spawn_zone: {spawn_zone}")

        default_zone = "Z3" if role == "SUBJECT" else ("Z2" if role == "SEARCHER" else "Z1")
        target_zone = spawn_zone or default_zone
        candidates = [n for n in self.nodes.values() if n.zone == target_zone]
        if not candidates:
            raise ValueError(f"No nodes in spawn_zone: {target_zone}")
        spawn_node = self.rng.choice(candidates)

        player = Player(player_id=player_id, role=role, node_id=spawn_node.id)
        self.players[player_id] = player
        return player

    def remove_player(self, player_id: str) -> bool:
        """Remove a participant (frees the player_id for re-joining).
        Returns False when no such participant exists."""
        if player_id not in self.players:
            return False
        self.pending_actions = [a for a in self.pending_actions
                                if a.get("player_id") != player_id]
        del self.players[player_id]
        return True

    def queue_action(self, action_packet: Dict[str, Any]) -> Tuple[bool, str]:
        """Server-side action validation before queueing. Pre-SAR action names
        are accepted as aliases and normalised to the canonical SAR action."""
        if not isinstance(action_packet, dict):
            return False, "INVALID_PACKET"
        pid = action_packet.get("player_id")
        if not isinstance(pid, str) or not pid:
            return False, "INVALID_PLAYER_ID"
        raw_action = action_packet.get("action")
        if not isinstance(raw_action, str):
            return False, "INVALID_ACTION"
        action = _canonical_action(raw_action.upper())
        if "payload" in action_packet and action_packet["payload"] is None:
            return False, "INVALID_PAYLOAD"
        payload = action_packet.get("payload", {})
        if not isinstance(payload, dict):
            return False, "INVALID_PAYLOAD"

        if pid not in self.players:
            return False, "UNREGISTERED_PLAYER"
        if action not in VALID_ACTIONS:
            return False, f"INVALID_ACTION:{action}"
        if self.phase == "PAUSED":
            return False, "EXERCISE_PAUSED"
        if self.phase == "ENDED":
            return False, "EXERCISE_ENDED"
        if "ttl_ticks" in payload or "ttl_seconds" in payload:
            try:
                _ttl_from_payload(payload, default=30)
            except ValueError:
                return False, "INVALID_TTL"
        if "label" in payload and not isinstance(payload["label"], str):
            return False, "INVALID_LABEL"
        target_id = payload.get("target_node_id")
        if target_id is not None and not isinstance(target_id, str):
            return False, "INVALID_TARGET_NODE"

        player = self.players[pid]
        # Role is checked BEFORE cooldown and rate-limit, so a rejection
        # reports the real reason instead of masking it behind a
        # rate-limit or cooldown message.
        if action in {"SWEEP", "CORDON"}:
            if player.role not in {"SEARCHER", "SEARCH_MANAGER"}:
                return False, "UNAUTHORIZED_ROLE_FOR_ABILITY"
        elif action == "RELOCATE":
            if player.role not in {"SEARCHER", "SEARCH_MANAGER", "SUBJECT"}:
                return False, "UNAUTHORIZED_ROLE_FOR_ABILITY"
        elif action in {"SHELTER", "COMMIT_LOCATION"}:
            if player.role != "SUBJECT":
                return False, "UNAUTHORIZED_ROLE_FOR_ABILITY"

        if action == "RELOCATE":
            if target_id not in self.nodes:
                return False, "INVALID_TARGET_NODE"
            current_node = self.nodes[player.node_id]
            target_node = self.nodes[target_id]
            if target_id not in current_node.adjacency:
                return False, "NON_ADJACENT_RELOCATE"
            if current_node.locked or target_node.locked:
                return False, "PATH_CORDONED"

        elif action in {"SWEEP", "CORDON"}:
            if target_id and target_id not in self.nodes:
                return False, "INVALID_TARGET_NODE"

        if player.cooldowns.get(action, 0) > 0:
            return False, f"ACTION_ON_COOLDOWN:{player.cooldowns[action]}"

        now = time.time()
        if now - player.last_action_ts < 0.05:
            return False, "RATE_LIMIT_EXCEEDED"

        player.last_action_ts = now
        self.pending_actions.append({
            "player_id": pid,
            "action": action,
            "payload": payload,
        })
        return True, "QUEUED"

    def step(self) -> Dict[str, Any]:
        """Advances the training simulation by 1 tick. While PAUSED or
        ENDED the clock does not advance and the current state is
        returned unchanged."""
        if self.phase in {"PAUSED", "ENDED"}:
            return self.compute_state_delta(self.calculate_entropy())
        self.tick += 1
        if self.phase == "SETUP":
            self.phase = "RUNNING"
        self.tick_events.clear()

        # 0. Decrement all player cooldowns by 1 per tick (floor at 0).
        for player in self.players.values():
            for action in list(player.cooldowns.keys()):
                if player.cooldowns[action] > 0:
                    player.cooldowns[action] -= 1

        # 1. Resolve validated search-tasking actions. step() must never raise:
        # a stale or corrupt queued action is reported as an event.
        while self.pending_actions:
            act = self.pending_actions.pop(0)
            try:
                self._resolve_action(act)
            except Exception as exc:  # noqa: BLE001 - boundary defence
                self._record_event({
                    "type": "ACTION_FAILED",
                    "player_id": act.get("player_id") if isinstance(act, dict) else None,
                    "action": act.get("action") if isinstance(act, dict) else None,
                    "error": str(exc),
                })

        # 1b. Subject behaviour profile: the subject moves on its own
        # according to the scenario profile (stationary = never moves).
        # This runs after queued actions resolve and before diffusion.
        if not self.found:
            self._move_subject()

        # 2. Probability-of-area (POA) field diffusion across open edges
        old_probs = {nid: n.probability for nid, n in self.nodes.items()}
        next_probs = {nid: 0.0 for nid in self.nodes}

        for nid, node in self.nodes.items():
            p = old_probs[nid]
            if p <= 1e-9:
                continue

            open_neighbors = [
                self.nodes[adj_id] for adj_id in node.adjacency
                if adj_id in self.nodes and not node.locked and not self.nodes[adj_id].locked
            ]

            if open_neighbors:
                loss = p * self.constants.diffusion_rate
                share = loss / len(open_neighbors)
                next_probs[nid] += (p - loss)
                for neigh in open_neighbors:
                    next_probs[neigh.id] += share
            else:
                next_probs[nid] += p

        # 3. Update node attributes, noise, and cordon TTLs
        for nid, node in self.nodes.items():
            p_val = max(0.0, next_probs[nid] - (self.constants.decay_floor * 0.01))
            node.probability = p_val

            if p_val > 0.015:
                lock_mult = self.constants.lock_amplification if node.locked else 1.0
                node.noise = min(1.0, node.noise + (p_val * node.visibility * lock_mult * 0.5))
            else:
                node.noise = max(0.0, node.noise - 0.05)

            while node.alerts:
                self._record_event({
                    "type": "NODE_CONFLICT_ALERT",
                    "node_id": nid,
                    "message": node.alerts.pop(0),
                })

            if node.locked and node.lock_ttl <= 0:
                released_device = node.active_device_id
                node.locked = False
                node.active_device_id = None
                self._record_event({
                    "type": "CORDON_EXPIRED",
                    "node_id": nid,
                    "device_id": released_device,
                })
            elif node.lock_ttl > 0:
                node.lock_ttl -= 1
                if node.lock_ttl <= 0:
                    released_device = node.active_device_id
                    node.locked = False
                    node.active_device_id = None
                    self._record_event({
                        "type": "CORDON_EXPIRED",
                        "node_id": nid,
                        "device_id": released_device,
                    })

        self.normalize_probabilities()
        entropy = self.calculate_entropy()

        # 4. Search-uncertainty (entropy) pacing aid — a secondary readout,
        #    not a SAR method (H_min < H(P_t) < H_max)
        if entropy < self.constants.entropy_min:
            self.constants.diffusion_rate = min(0.45, self.constants.diffusion_rate + 0.02)
        elif entropy > self.constants.entropy_max:
            self.constants.diffusion_rate = max(0.05, self.constants.diffusion_rate - 0.01)

        return self.compute_state_delta(entropy)

    def _move_subject(self) -> None:
        """Move the SUBJECT one step per tick according to the scenario
        profile. Stationary never moves. Sheltering moves once to the
        lowest-visibility adjacent node, then stays hidden. Wandering
        moves to a random adjacent uncordoned node on about half the
        ticks. Evasive moves away from the nearest searcher or search
        manager. The subject's node is never written into a sweep or
        feedback event — only the debrief reveals it."""
        subject = next((p for p in self.players.values() if p.role == "SUBJECT"), None)
        if subject is None or self.subject_profile == "stationary":
            return
        current = self.nodes.get(subject.node_id)
        if current is None:
            return
        open_adj = [self.nodes[a] for a in current.adjacency
                    if a in self.nodes and not current.locked
                    and not self.nodes[a].locked]
        if not open_adj:
            return
        dest = None
        if self.subject_profile == "sheltering":
            if subject.hidden:
                return
            dest = min(open_adj, key=lambda n: (n.visibility, n.id))
            subject.hidden = True
        elif self.subject_profile == "wandering":
            if self.rng.random() >= 0.5:
                return
            dest = self.rng.choice(open_adj)
        elif self.subject_profile == "evasive":
            seekers = [p for p in self.players.values()
                       if p.role in {"SEARCHER", "SEARCH_MANAGER"}]
            if not seekers:
                return
            def _worst_distance(node):
                return min(math.hypot(node.x - self.nodes[p.node_id].x,
                                      node.y - self.nodes[p.node_id].y)
                           for p in seekers if p.node_id in self.nodes)
            dest = max(open_adj, key=lambda n: (_worst_distance(n), n.id))
            if _worst_distance(dest) <= _worst_distance(current):
                return
        if dest is None or dest.id == subject.node_id:
            return
        subject.node_id = dest.id
        self._record_event({"type": "SUBJECT_MOVED", "player_id": subject.player_id,
                            "profile": self.subject_profile})

    def _resolve_action(self, act: Dict[str, Any]) -> None:
        if not isinstance(act, dict):
            return
        player = self.players.get(act.get("player_id"))
        if player is None:
            self._record_event({
                "type": "ACTION_FAILED",
                "player_id": act.get("player_id"),
                "action": act.get("action"),
                "error": "UNREGISTERED_PLAYER",
            })
            return
        action = act.get("action")
        if isinstance(action, str):
            action = _canonical_action(action.upper())
        payload = act.get("payload") or {}
        if not isinstance(payload, dict):
            payload = {}
        target_id = payload.get("target_node_id") or player.node_id

        if action == "RELOCATE":
            # Re-validate at resolve time (TOCTOU): adjacency and cordons
            # may have changed since the action was queued.
            current_node = self.nodes.get(player.node_id)
            dest = self.nodes.get(target_id) if isinstance(target_id, str) else None
            if dest is None or current_node is None or target_id not in current_node.adjacency \
                    or current_node.locked or dest.locked:
                self._record_event({
                    "type": "RELOCATE_REJECTED",
                    "player_id": player.player_id,
                    "node_id": target_id if isinstance(target_id, str) else None,
                    "reason": "INVALID_TARGET_NODE" if dest is None else "NON_ADJACENT_RELOCATE" if target_id not in (current_node.adjacency if current_node else []) else "PATH_CORDONED",
                })
                return
            player.node_id = target_id
            player.hidden = False
            dest.noise = min(1.0, dest.noise + 0.15)
            self._record_event({
                "type": "PARTICIPANT_RELOCATED",
                "player_id": player.player_id,
                "node_id": target_id,
            })
            # Walking onto the subject's node finds them.
            if player.role in {"SEARCHER", "SEARCH_MANAGER"} and not self.found:
                subject = next((p for p in self.players.values()
                                if p.role == "SUBJECT" and p.node_id == target_id), None)
                if subject is not None:
                    self._mark_found(player.player_id, "relocated onto the subject's node")

        elif action == "SWEEP":
            origin = self.nodes.get(target_id) if isinstance(target_id, str) else None
            if origin is None:
                self._record_event({
                    "type": "ACTION_FAILED", "player_id": player.player_id,
                    "action": "SWEEP", "error": "INVALID_TARGET_NODE",
                })
                return
            # Cooper update: POA_n = POA_{n-1} x (1 - POD) inside the
            # sweep radius, then renormalise. A sweep reduces the
            # probability in the area searched; it does not clear it
            # to zero, and it does not prove the subject is not there.
            pod = self.pod
            if isinstance(payload.get("pod"), (int, float)) and not isinstance(payload.get("pod"), bool):
                pod = max(0.0, min(1.0, float(payload["pod"])))
            cleared = 0
            poa_before = 0.0
            for node in self.nodes.values():
                if node.layer == origin.layer:
                    if math.hypot(node.x - origin.x, node.y - origin.y) <= self.constants.scan_radius:
                        poa_before += node.probability
                        node.probability *= (1.0 - pod)
                        cleared += 1
            player.cooldowns["SWEEP"] = 4
            self.normalize_probabilities()
            # Detection roll: if the sweep covers the subject's node,
            # the subject is found with probability POD. The event
            # records only whether the subject was in the swept area,
            # never the subject's node.
            subject = next((p for p in self.players.values() if p.role == "SUBJECT"), None)
            subject_in_radius = False
            if subject is not None and subject.node_id in self.nodes:
                snode = self.nodes[subject.node_id]
                subject_in_radius = (
                    snode.layer == origin.layer
                    and math.hypot(snode.x - origin.x, snode.y - origin.y) <= self.constants.scan_radius
                )
            found_now = False
            if subject_in_radius and not self.found:
                found_now = self.rng.random() < pod
            self._record_event({
                "type": "SWEEP_EXECUTED",
                "origin": target_id,
                "radius": self.constants.scan_radius,
                "nodes_cleared": cleared,
                "pod": pod,
                "poa_in_radius_before": round(poa_before, 5),
                "subject_in_radius": subject_in_radius,
                "found": found_now,
            })
            if found_now:
                self._mark_found(player.player_id, "sweep covered the subject's area and the detection roll succeeded")

        elif action == "SHELTER":
            """Prototype semantics (v1.0.0): mark the subject as sheltering
            at its current node. Shelter is a state flag only: it does not
            change the POA field or sweep results. The SUBJECT does not move
            on its own in v1.0.0, and this is not typical lost-person behaviour."""
            player.hidden = True
            player.cooldowns["SHELTER"] = 2
            self._record_event({
                "type": "SUBJECT_SHELTERED",
                "player_id": player.player_id,
                "node_id": player.node_id,
            })

        elif action == "TIME_MARK":
            """Prototype semantics (v1.0.0): record an incident-clock time
            marker at the current tick. It does not change position, POA,
            or shelter; it exists so search teams can synchronise on a
            shared incident clock."""
            player.cooldowns["TIME_MARK"] = 1
            self._record_event({
                "type": "CLOCK_MARKER",
                "player_id": player.player_id,
                "node_id": player.node_id,
                "label": payload.get("label", ""),
                "tick": self.tick,
            })

        elif action == "COMMIT_LOCATION":
            """Prototype semantics (v1.0.0): end shelter and commit to the
            participant's current node. The participant is no longer
            sheltering."""
            player.hidden = False
            player.cooldowns["COMMIT_LOCATION"] = 1
            self._record_event({
                "type": "COMMITTED",
                "player_id": player.player_id,
                "node_id": player.node_id,
            })

        elif action == "CORDON":
            target_node = self.nodes.get(target_id) if isinstance(target_id, str) else None
            if target_node is None:
                self._record_event({
                    "type": "ACTION_FAILED", "player_id": player.player_id,
                    "action": "CORDON", "error": "INVALID_TARGET_NODE",
                })
                return
            try:
                ttl = _ttl_from_payload(payload, default=10)
            except ValueError:
                self._record_event({
                    "type": "ACTION_FAILED", "player_id": player.player_id,
                    "action": "CORDON", "error": "INVALID_TTL",
                })
                return
            res = target_node.check_in(player.player_id, ttl_ticks=ttl)
            if res["status"] in {"LOCKED", "REFRESHED"}:
                player.cooldowns["CORDON"] = 8
                self._record_event({
                    "type": "CORDON_ENGAGED",
                    "node_id": target_id,
                    "device_id": player.player_id,
                    "status": res["status"],
                    "ttl": res["ttl"],
                })
            else:
                self._record_event({
                    "type": "CORDON_CONFLICT",
                    "node_id": target_id,
                    "message": res["message"],
                })

    def _capture_snapshot(self) -> None:
        """Records the current (probability, noise, locked) state per node."""
        self._previous_snapshot = {
            nid: (n.probability, n.noise, n.locked)
            for nid, n in self.nodes.items()
        }

    def compute_state_delta(self, entropy: float) -> Dict[str, Any]:
        """Builds a STATE_DELTA listing changed nodes against the previous
        snapshot (plain JSON, not compressed)."""
        modified_nodes = []
        for nid, node in self.nodes.items():
            prev = self._previous_snapshot.get(nid)
            current = (node.probability, node.noise, node.locked)
            if prev != current:
                modified_nodes.append({
                    "id": nid,
                    "p": round(node.probability, 5),
                    "nu": round(node.noise, 4),
                    "locked": node.locked,
                })
        self._capture_snapshot()

        return {
            "protocol": "ENTROFIELD-AIP/1.0",
            "op": "STATE_DELTA",
            "tick_server": self.tick,
            "entropy": round(entropy, 4),
            "delta": {
                "nodes_modified": modified_nodes,
                "events": list(self.tick_events),
            },
        }


# ==============================================================================
# 3. APPLICATION INTERFACE PROTOCOL (AIP) GATEWAY
# ==============================================================================

class AIPGateway:
    """
    In-process incident interface for external engines (Unity, Web, Native).
    Validates packet schema and dispatches actions to the engine.

    Packets carry the label "ENTROFIELD-AIP/1.0". That label is an
    in-process interface marker, not a published protocol. There is no
    role-scoped filtering: any caller can
    read the full topology and POA field and queue actions for any agent.
    """

    def __init__(self, engine: EntrofieldCoreEngine):
        self.engine = engine

    def handle_packet(self, raw_json: str) -> str:
        """Handle one AIP packet. Never raises: malformed or invalid
        input returns an ERROR packet."""
        try:
            return self._handle_packet_inner(raw_json)
        except Exception as exc:  # noqa: BLE001 - boundary defence
            return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": f"INTERNAL_ERROR:{exc}"})

    def _handle_packet_inner(self, raw_json: str) -> str:
        try:
            packet = json.loads(raw_json)
        except (json.JSONDecodeError, TypeError, ValueError):
            return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "MALFORMED_JSON"})
        if not isinstance(packet, dict):
            return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_PACKET"})

        op = packet.get("op")
        if not isinstance(op, str):
            return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_OP"})
        if op == "JOIN":
            pid = packet.get("player_id")
            if pid is None:
                pid = str(uuid.uuid4())
            elif not isinstance(pid, str) or not pid:
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_PLAYER_ID"})
            role = packet.get("role")
            if not isinstance(role, str) or not role.strip():
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "ROLE_REQUIRED"})
            spawn_zone = packet.get("spawn_zone")
            if spawn_zone is not None and not isinstance(spawn_zone, str):
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_SPAWN_ZONE"})
            try:
                player = self.engine.register_player(pid, role, spawn_zone=spawn_zone)
                return json.dumps({
                    "protocol": "ENTROFIELD-AIP/1.0",
                    "op": "WELCOME",
                    "player": asdict(player),
                    "tick": self.engine.tick,
                    "node_count": len(self.engine.nodes),
                })
            except (ValueError, TypeError) as exc:
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": str(exc)})

        elif op == "ACTION":
            if not isinstance(packet.get("payload", {}), dict) and packet.get("payload") is not None:
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_PAYLOAD"})
            accepted, status = self.engine.queue_action(packet)
            seq = packet.get("seq", 0)
            if not _is_int(seq):
                seq = 0
            return json.dumps({
                "protocol": "ENTROFIELD-AIP/1.0",
                "op": "ACK",
                "seq": seq,
                "accepted": accepted,
                "status": status,
            })

        elif op == "SYNC_TOPOLOGY":
            return json.dumps({
                "protocol": "ENTROFIELD-AIP/1.0",
                "op": "TOPOLOGY_SNAPSHOT",
                "tick": self.engine.tick,
                "nodes": [n.to_public_dict() for n in self.engine.nodes.values()],
            })

        elif op == "CHECK_IN":
            nid = packet.get("node_id")
            if not isinstance(nid, str):
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_TARGET_NODE"})
            dev_id = packet.get("device_id") or packet.get("player_id")
            if dev_id is not None and not isinstance(dev_id, str):
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_DEVICE_ID"})
            if dev_id is None:
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_DEVICE_ID"})
            try:
                ttl = _ttl_from_payload(packet, default=30)
            except ValueError:
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_TTL"})
            if nid not in self.engine.nodes:
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": "INVALID_TARGET_NODE"})
            try:
                result = self.engine.grid[nid].check_in(dev_id, ttl_ticks=ttl)
            except (ValueError, TypeError) as exc:
                return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": str(exc)})
            return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "CHECK_IN_RESULT", "node_id": nid, **result})

        return json.dumps({"protocol": "ENTROFIELD-AIP/1.0", "op": "ERROR", "code": f"UNKNOWN_OP:{op}"})


# ==============================================================================
# 4. MODEL CONTEXT PROTOCOL (MCP) SERVER
# ==============================================================================

class MCPServer:
    """
    JSON-RPC 2.0 Model Context Protocol server over stdio for AI-agent clients.
    Exposes search-state telemetry as MCP resources and search-tasking actions
    as MCP tools. Authorization (C2B): entrofield_join issues a per-player
    session_token (LV identity validation); privileged tools
    (entrofield_lifecycle, entrofield_scenario) require a SEARCH_MANAGER
    session_token or the operator auth_token (ENTROFIELD_AUTH_TOKEN
    environment variable, verified with hmac.compare_digest). Resource
    reads are public to any stdio client in the local trust boundary.

    Protocol versions negotiated: up to 2025-06-18. Support for the current
    MCP specification (2026-07-28) via the official Python SDK is outstanding;
    see the README.
    """

    # Handler isolation: every tool name maps to exactly one named handler
    # method below. Handler-content scanners and tests resolve tools
    # through this table.
    TOOL_HANDLER_METHODS = {
        "entrofield_join": "handle_tool_entrofield_join",
        "entrofield_register": "handle_tool_entrofield_register",
        "entrofield_execute_action": "handle_tool_entrofield_execute_action",
        "entrofield_simulate_step": "handle_tool_entrofield_simulate_step",
        "entrofield_query_subgraph": "handle_tool_entrofield_query_subgraph",
        "entrofield_node_checkin": "handle_tool_entrofield_node_checkin",
        "entrofield_lifecycle": "handle_tool_entrofield_lifecycle",
        "entrofield_scenario": "handle_tool_entrofield_scenario",
    }

    def __init__(self, engine: EntrofieldCoreEngine):
        self.engine = engine
        # C2B LV sessions: player_id -> {"role": str, "token": str}
        self._sessions: Dict[str, Dict[str, str]] = {}
        # Optional operator authentication for the stdio trust boundary.
        # Set ENTROFIELD_AUTH_TOKEN in the environment to require it for
        # privileged tools; stdio servers take credentials from the
        # environment per the MCP authorization specification.
        self._auth_token: Optional[str] = os.environ.get("ENTROFIELD_AUTH_TOKEN") or None

    def handle_rpc(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Handle one JSON-RPC request. Returns None for notifications
        (no response is sent). Never raises."""
        try:
            return self._handle_rpc_inner(request)
        except Exception as exc:  # noqa: BLE001 - boundary defence
            rpc_id = request.get("id") if isinstance(request, dict) else None
            return self._err(rpc_id, -32603, f"Internal error: {exc}")

    def _handle_rpc_inner(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(request, dict):
            return self._err(None, -32602, "Invalid Request: expected an object")
        method = request.get("method")
        if not isinstance(method, str) or not method:
            return self._err(request.get("id"), -32602, "Invalid Request: method must be a string")
        # Notifications: no id, or any notifications/* method -> no response.
        if method.startswith("notifications/") or "id" not in request:
            return None
        rpc_id = request.get("id")
        params = request.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return self._err(rpc_id, -32602, "Invalid params: expected an object")

        if method == "initialize":
            client_version = params.get("protocolVersion")
            version = client_version if isinstance(client_version, str) and client_version in MCP_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSION
            return self._ok(rpc_id, {
                "protocolVersion": version,
                "serverInfo": {"name": "entrofield-mcp-server", "version": "1.2.2"},
                "capabilities": {"resources": {}, "tools": {}},
            })

        elif method == "ping":
            return self._ok(rpc_id, {})

        elif method == "resources/list":
            return self._ok(rpc_id, {
                "resources": [
                    {
                        "uri": "entrofield://incident/state/summary",
                        "name": "Incident State & Search Uncertainty",
                        "mimeType": "application/json",
                    },
                    {
                        "uri": "entrofield://map/topology/public",
                        "name": "320-Node Dual-Layer Graph Topology",
                        "mimeType": "application/json",
                    },
                    {
                        "uri": "entrofield://belief/field/top",
                        "name": "Highest Probability-of-Area Nodes",
                        "mimeType": "application/json",
                    },
                ]
            })

        elif method == "resources/read":
            uri = params.get("uri", "")
            if not isinstance(uri, str):
                return self._err(rpc_id, -32602, "Invalid params: uri must be a string")
            return self._read_resource(rpc_id, uri)

        elif method == "tools/list":
            return self._ok(rpc_id, {
                "tools": [
                    {
                        "name": "entrofield_join",
                        "title": "Join ENTROFIELD Exercise",
                        "description": "Register a participant (search team member, subject, search manager, or assessor) in the training simulation. Returns a session_token for the joined player; privileged tools require that token. Call this before entrofield_execute_action. Pre-SAR role names (SEEKER/HIDER/COMMANDER/OBSERVER) are accepted as aliases.",
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "player_id": {"type": "string"},
                                "role": {"type": "string", "enum": list(VALID_ROLES)},
                                "spawn_zone": {"type": "string"},
                            },
                            "required": ["role"],
                        },
                    },
                    {
                        "name": "entrofield_register",
                        "title": "Register ENTROFIELD Participant (alias)",
                        "description": "Deprecated alias of entrofield_join: register a participant in the training simulation. Prefer entrofield_join.",
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "player_id": {"type": "string"},
                                "role": {"type": "string", "enum": list(VALID_ROLES)},
                                "spawn_zone": {"type": "string"},
                            },
                            "required": ["role"],
                        },
                    },
                    {
                        "name": "entrofield_execute_action",
                        "title": "Execute Search Action",
                        "description": "Queue a search-tasking action (RELOCATE, SWEEP, SHELTER, TIME_MARK, COMMIT_LOCATION, CORDON). Pre-SAR names (MOVE, SEE, HIDE, CLOCK, COMMIT, LOCK) are accepted as aliases. target_node_id is required only for RELOCATE, SWEEP and CORDON.",
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "player_id": {"type": "string"},
                                "action": {"type": "string", "enum": list(VALID_ACTIONS)},
                                "target_node_id": {"type": "string"},
                                "ttl_ticks": {"type": "integer", "minimum": 1, "maximum": 3600},
                                "ttl_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                                "label": {"type": "string"},
                                "session_token": {"type": "string", "description": "Session token issued by entrofield_join for this player_id. Required when the player joined through this MCP server."},
                            },
                            "required": ["player_id", "action"],
                        },
                    },
                    {
                        "name": "entrofield_simulate_step",
                        "title": "Advance Simulation",
                        "description": "Advance the training simulation by N ticks (1-100; default 1).",
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                        "inputSchema": {
                            "type": "object",
                            "properties": {"ticks": {"type": "integer", "minimum": 1, "maximum": 100}},
                        },
                    },
                    {
                        "name": "entrofield_query_subgraph",
                        "title": "Inspect Node Subgraph",
                        "description": "Inspect a node's adjacency, visibility, noise, and cordon status.",
                        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
                        "inputSchema": {
                            "type": "object",
                            "properties": {"node_id": {"type": "string"}},
                            "required": ["node_id"],
                        },
                    },
                    {
                        "name": "entrofield_node_checkin",
                        "title": "Device Check-In at Node",
                        "description": "Check in a device at a node: acquire or refresh that device's exclusive lock lease on the node. This is a device check-in, not the CORDON search action. TTL is measured in ticks (ttl_ticks is canonical, default 30; ttl_seconds is a legacy alias with the same meaning).",
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "node_id": {"type": "string"},
                                "device_id": {"type": "string"},
                                "ttl_ticks": {"type": "integer", "minimum": 1, "maximum": 3600, "default": 30},
                                "ttl_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                            },
                            "required": ["node_id", "device_id"],
                        },
                    },
                    {
                        "name": "entrofield_lifecycle",
                        "title": "Control Exercise Lifecycle",
                        "description": "Control the exercise lifecycle: start, pause, resume, or end the exercise. SEARCH_MANAGER only: requires that manager's session_token from entrofield_join, or the operator auth_token.",
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string", "enum": ["start", "pause", "resume", "end"]},
                                "reason": {"type": "string"},
                                "session_token": {"type": "string", "description": "Session token of a joined SEARCH_MANAGER. Required."},
                                "auth_token": {"type": "string", "description": "Operator token matching ENTROFIELD_AUTH_TOKEN, if set. Alternative to session_token."},
                            },
                            "required": ["action", "session_token"],
                        },
                    },
                    {
                        "name": "entrofield_scenario",
                        "title": "Reset Exercise Scenario",
                        "description": "Reset the exercise with a scenario: seed, subject behaviour profile (stationary, sheltering, wandering, evasive) and POD (0-1, training default 0.50). SEARCH_MANAGER only: requires that manager's session_token from entrofield_join, or the operator auth_token. Resets all sessions.",
                        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "seed": {"type": "integer"},
                                "subject_profile": {"type": "string", "enum": ["stationary", "sheltering", "wandering", "evasive"]},
                                "pod": {"type": "number", "minimum": 0.01, "maximum": 1.0},
                                "session_token": {"type": "string", "description": "Session token of a joined SEARCH_MANAGER. Required."},
                                "auth_token": {"type": "string", "description": "Operator token matching ENTROFIELD_AUTH_TOKEN, if set. Alternative to session_token."},
                            },
                            "required": ["session_token"],
                        },
                    },
                ]
            })

        elif method == "tools/call":
            name = params.get("name", "")
            if not isinstance(name, str):
                return self._err(rpc_id, -32602, "Invalid params: name must be a string")
            arguments = params.get("arguments", {})
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return self._err(rpc_id, -32602, "Invalid params: arguments must be an object")
            return self._call_tool(rpc_id, name, arguments)

        return self._err(rpc_id, -32601, f"Method not found: {method}")

    def _read_resource(self, rpc_id: Any, uri: str) -> Dict[str, Any]:
        # "entrofield://match/state/summary" is the pre-SAR URI, kept as an
        # alias. The canonical URI is "entrofield://incident/state/summary".
        if uri in {"entrofield://incident/state/summary", "entrofield://match/state/summary"}:
            payload = {
                "tick": self.engine.tick,
                "phase": self.engine.phase,
                "entropy_bits": round(self.engine.calculate_entropy(), 4),
                "total_nodes": len(self.engine.nodes),
                "active_players": len(self.engine.players),
                "locked_nodes": [n.id for n in self.engine.nodes.values() if n.locked],
                "pod": self.engine.pod,
                "subject_profile": self.engine.subject_profile,
                "found": self.engine.found,
                "end_reason": self.engine.end_reason,
                "top_pos": self.engine.top_pos(5),
            }
        elif uri == "entrofield://map/topology/public":
            payload = {
                "nodes": [n.to_public_dict() for n in self.engine.nodes.values()]
            }
        elif uri == "entrofield://belief/field/top":
            ranked = sorted(self.engine.nodes.values(), key=lambda n: n.probability, reverse=True)[:15]
            payload = {
                "top_vertices": [
                    {"id": n.id, "zone": n.zone, "layer": n.layer, "p": round(n.probability, 5), "nu": round(n.noise, 4)}
                    for n in ranked
                ]
            }
        else:
            return self._err(rpc_id, -32602, f"Unknown resource URI: {uri}")

        return self._ok(rpc_id, {
            "contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(payload)}]
        })

    # --- Authentication / authorization (C2B) -------------------------
    def authenticate_operator_token(self, token: Any) -> bool:
        """Authenticate an operator auth_token against the configured
        ENTROFIELD_AUTH_TOKEN credential (constant-time comparison).
        Authentication fails closed: when no operator token is configured
        in the environment, no auth_token authenticates."""
        if self._auth_token is None:
            return False
        return isinstance(token, str) and hmac.compare_digest(token, self._auth_token)

    def _operator_token_valid(self, args: Dict[str, Any]) -> bool:
        """True when the operator auth token check passes. When
        ENTROFIELD_AUTH_TOKEN is not set, no operator token is configured
        and this returns False (session authorization still applies)."""
        return self.authenticate_operator_token(args.get("auth_token"))

    def _authorize_privileged(self, rpc_id: Any, args: Dict[str, Any]):
        """C2B gate for privileged tools: F = LV AND LC AND QUELL.

        LV: caller holds a session issued by entrofield_join, or a valid
        operator auth_token. LC: that session's role is SEARCH_MANAGER.
        Fail-closed: any failure returns an error dict; None means allow.
        """
        if self._operator_token_valid(args):
            return None
        tok = args.get("session_token")
        if isinstance(tok, str):
            for sess in self._sessions.values():
                if hmac.compare_digest(tok, sess["token"]):
                    if sess["role"] == "SEARCH_MANAGER":
                        return None
                    return self._err(rpc_id, -32602, "Unauthorized: privileged tools require the SEARCH_MANAGER role")
        return self._err(rpc_id, -32602, "Unauthorized: this tool requires a SEARCH_MANAGER session_token from entrofield_join, or a valid auth_token")

    def _authorize_player_action(self, rpc_id: Any, args: Dict[str, Any]):
        """If the player joined through this MCP server, the call must
        carry that player's session_token (LV). Players registered
        directly on the engine (local in-process use) have no MCP session
        and are inside the local trust boundary. None means allow."""
        pid = args.get("player_id")
        if not isinstance(pid, str) or pid not in self._sessions:
            return None
        if self._operator_token_valid(args):
            return None
        tok = args.get("session_token")
        if isinstance(tok, str) and hmac.compare_digest(tok, self._sessions[pid]["token"]):
            return None
        return self._err(rpc_id, -32602, "Unauthorized: session_token does not match player_id")

    def _tool_result(self, rpc_id: Any, result: Any) -> Dict[str, Any]:
        return self._ok(rpc_id, {
            "content": [{"type": "text", "text": json.dumps(result)}]
        })

    def _call_tool(self, rpc_id: Any, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch one tools/call to its isolated handler method.

        The mapping is written out literally, one branch per tool, so the
        tool-to-handler resolution is readable directly from this method;
        TOOL_HANDLER_METHODS above records the same mapping as data.
        """
        if name == "entrofield_join":
            return self.handle_tool_entrofield_join(rpc_id, args)
        if name == "entrofield_register":
            return self.handle_tool_entrofield_register(rpc_id, args)
        if name == "entrofield_execute_action":
            return self.handle_tool_entrofield_execute_action(rpc_id, args)
        if name == "entrofield_simulate_step":
            return self.handle_tool_entrofield_simulate_step(rpc_id, args)
        if name == "entrofield_query_subgraph":
            return self.handle_tool_entrofield_query_subgraph(rpc_id, args)
        if name == "entrofield_node_checkin":
            return self.handle_tool_entrofield_node_checkin(rpc_id, args)
        if name == "entrofield_lifecycle":
            return self.handle_tool_entrofield_lifecycle(rpc_id, args)
        if name == "entrofield_scenario":
            return self.handle_tool_entrofield_scenario(rpc_id, args)
        return self._err(rpc_id, -32601, f"Unknown tool: {name}")

    # --- Isolated tool handlers (one per tool) ------------------------
    def handle_tool_entrofield_join(self, rpc_id: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handler for entrofield_join: register a participant and issue
        its C2B LV session_token."""
        pid = args.get("player_id")
        if pid is None:
            pid = str(uuid.uuid4())
        elif not isinstance(pid, str) or not pid:
            return self._err(rpc_id, -32602, "Invalid params: player_id must be a non-empty string")
        role = args.get("role")
        if not isinstance(role, str) or not role.strip():
            return self._err(rpc_id, -32602, "Invalid params: role is required (SEARCHER, SUBJECT, SEARCH_MANAGER or ASSESSOR)")
        spawn_zone = args.get("spawn_zone")
        if spawn_zone is not None and not isinstance(spawn_zone, str):
            return self._err(rpc_id, -32602, "Invalid params: spawn_zone must be a string")
        try:
            player = self.engine.register_player(pid, role, spawn_zone=spawn_zone)
        except (ValueError, TypeError) as exc:
            return self._err(rpc_id, -32602, str(exc))
        token = secrets.token_urlsafe(32)
        self._sessions[pid] = {"role": player.role, "token": token}
        result = {"player": asdict(player), "tick": self.engine.tick,
                  "node_count": len(self.engine.nodes), "session_token": token}
        return self._tool_result(rpc_id, result)

    def handle_tool_entrofield_register(self, rpc_id: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handler for entrofield_register: deprecated alias of
        entrofield_join; delegates to the join handler."""
        return self.handle_tool_entrofield_join(rpc_id, args)

    def handle_tool_entrofield_execute_action(self, rpc_id: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handler for entrofield_execute_action: queue one search-tasking
        action for a joined player."""
        denied = self._authorize_player_action(rpc_id, args)
        if denied is not None:
            return denied
        payload: Dict[str, Any] = {}
        if args.get("target_node_id") is not None:
            payload["target_node_id"] = args.get("target_node_id")
        if args.get("ttl_ticks") is not None:
            payload["ttl_ticks"] = args.get("ttl_ticks")
        if args.get("ttl_seconds") is not None:
            payload["ttl_seconds"] = args.get("ttl_seconds")
        if args.get("label") is not None:
            payload["label"] = args.get("label")
        ok, msg = self.engine.queue_action({
            "player_id": args.get("player_id"),
            "action": args.get("action"),
            "payload": payload,
        })
        return self._tool_result(rpc_id, {"accepted": ok, "status": msg})

    def handle_tool_entrofield_simulate_step(self, rpc_id: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handler for entrofield_simulate_step: advance the simulation
        by 1-100 ticks."""
        if "ticks" in args:
            try:
                steps = _validate_ticks(args.get("ticks"))
            except ValueError as exc:
                return self._err(rpc_id, -32602, str(exc))
        else:
            steps = 1
        last_delta = {}
        for _ in range(steps):
            last_delta = self.engine.step()
        result = {
            "ticks_advanced": steps,
            "current_tick": self.engine.tick,
            "entropy": last_delta.get("entropy"),
            "events": last_delta.get("delta", {}).get("events", []),
        }
        return self._tool_result(rpc_id, result)

    def handle_tool_entrofield_query_subgraph(self, rpc_id: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handler for entrofield_query_subgraph: read one node's public
        state and adjacency. Read-only."""
        nid = args.get("node_id")
        if not isinstance(nid, str) or nid not in self.engine.nodes:
            return self._err(rpc_id, -32602, f"Node not found: {nid}")
        node = self.engine.nodes[nid]
        result = {
            "vertex": node.to_public_dict(),
            "active_device_id": node.active_device_id,
            "lock_ttl": node.lock_ttl,
            "probability": round(node.probability, 5),
            "neighbors": [
                {
                    "id": adj,
                    "zone": self.engine.nodes[adj].zone,
                    "layer": self.engine.nodes[adj].layer,
                    "locked": self.engine.nodes[adj].locked,
                }
                for adj in node.adjacency if adj in self.engine.nodes
            ],
        }
        return self._tool_result(rpc_id, result)

    def handle_tool_entrofield_node_checkin(self, rpc_id: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handler for entrofield_node_checkin: device check-in acquiring
        or refreshing that device's lock lease (TTL) on one node."""
        nid = args.get("node_id")
        if not isinstance(nid, str) or nid not in self.engine.nodes:
            return self._err(rpc_id, -32602, f"Node not found: {nid}")
        dev = args.get("device_id")
        if not isinstance(dev, str) or not dev:
            return self._err(rpc_id, -32602, "Invalid params: device_id must be a non-empty string")
        try:
            ttl = _ttl_from_payload(args, default=30)
        except ValueError as exc:
            return self._err(rpc_id, -32602, str(exc))
        try:
            result = self.engine.grid[nid].check_in(dev, ttl_ticks=ttl)
        except (ValueError, TypeError) as exc:
            return self._err(rpc_id, -32602, str(exc))
        return self._tool_result(rpc_id, result)

    def handle_tool_entrofield_lifecycle(self, rpc_id: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handler for entrofield_lifecycle: start, pause, resume or end
        the exercise. SEARCH_MANAGER authorization required."""
        denied = self._authorize_privileged(rpc_id, args)
        if denied is not None:
            return denied
        action = args.get("action")
        if action == "start":
            result = self.engine.start()
        elif action == "pause":
            result = self.engine.pause()
        elif action == "resume":
            result = self.engine.resume()
        elif action == "end":
            result = self.engine.end(args.get("reason") or "ended by instructor")
            self._sessions.clear()  # QUELL: ending revokes every session
        else:
            return self._err(rpc_id, -32602, "Invalid params: action must be start, pause, resume or end")
        result = dict(result)
        result["tick"] = self.engine.tick
        result["found"] = self.engine.found
        return self._tool_result(rpc_id, result)

    def handle_tool_entrofield_scenario(self, rpc_id: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        """Handler for entrofield_scenario: reset the exercise with a new
        scenario. SEARCH_MANAGER authorization required; a reset revokes
        all existing sessions (QUELL)."""
        denied = self._authorize_privileged(rpc_id, args)
        if denied is not None:
            return denied
        try:
            result = self.engine.reset(seed=args.get("seed"),
                                       subject_profile=args.get("subject_profile"),
                                       pod=args.get("pod"))
        except (ValueError, TypeError) as exc:
            return self._err(rpc_id, -32602, str(exc))
        self._sessions.clear()
        return self._tool_result(rpc_id, result)

    def serve_stdio(self) -> None:
        """Runs the MCP server over standard input/output streams."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_rpc(req)
                if resp is None:
                    continue
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
            except Exception as exc:
                err_resp = self._err(None, -32700, f"Parse error: {exc}")
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()

    @staticmethod
    def _ok(rpc_id: Any, result: Any) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": rpc_id, "result": result}

    @staticmethod
    def _err(rpc_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}}


# ==============================================================================
# 5. ENTRYPOINT (STDIO MCP MODE OR SELF-TEST HARNESS)
# ==============================================================================

def _run_demo(core: EntrofieldCoreEngine) -> None:
    """Diagnostic verification of Core + AIP + MCP integration."""
    aip = AIPGateway(core)
    mcp = MCPServer(core)

    print(f"[ENTROFIELD-CORE] Initialized {len(core.nodes)} nodes | Entropy H(P_0) = {core.calculate_entropy():.4f} bits")

    # Test AIP Join & Action
    join_resp = json.loads(aip.handle_packet(json.dumps({"op": "JOIN", "player_id": "searcher_01", "role": "SEARCHER"})))
    spawn_node = join_resp["player"]["node_id"]
    print(f"[ENTROFIELD-AIP]  Joined SEARCHER (search team) at {spawn_node}")

    ack_resp = json.loads(aip.handle_packet(json.dumps({
        "op": "ACTION",
        "seq": 1,
        "player_id": "searcher_01",
        "action": "SWEEP",
        "payload": {"target_node_id": spawn_node},
    })))
    print(f"[ENTROFIELD-AIP]  Action ACK: {ack_resp}")

    # Test MCP Step & POA Resource Read
    step_resp = mcp.handle_rpc({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "entrofield_simulate_step", "arguments": {"ticks": 5}},
    })
    print(f"[ENTROFIELD-MCP]  Step Result: {step_resp['result']['content'][0]['text']}")
    print(f"[ENTROFIELD-CORE] Final tick={core.tick} phase={core.phase} entropy={core.calculate_entropy():.4f} bits")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        prog="entrofield",
        description="ENTROFIELD — search-theory training simulator for land/wilderness SAR. "
                    "Training only: not for live incidents, not validated, not operational.")
    parser.add_argument("--mcp-stdio", action="store_true",
                        help="run the MCP server over stdio (JSON-RPC 2.0)")
    parser.add_argument("--serve", action="store_true",
                        help="run the local play dashboard server (see server.py)")
    parser.add_argument("--port", type=int, default=8765,
                        help="dashboard server port (default 8765)")
    parser.add_argument("--host", default="0.0.0.0",
                        help="dashboard server host (default 0.0.0.0, so phones on the same Wi-Fi can join)")
    parser.add_argument("--seed", type=int, default=42,
                        help="scenario seed (default 42)")
    parser.add_argument("--subject-profile", default="stationary",
                        choices=sorted(SUBJECT_PROFILES),
                        help="subject behaviour profile (default stationary)")
    parser.add_argument("--pod", type=float, default=0.50,
                        help="probability of detection for a sweep, 0-1 (default 0.50; training default, not a validated figure)")
    parser.add_argument("--demo", action="store_true",
                        help="run the diagnostic self-test (the old default behaviour)")
    args = parser.parse_args()

    core = EntrofieldCoreEngine(seed=args.seed, subject_profile=args.subject_profile, pod=args.pod)
    if args.mcp_stdio:
        MCPServer(core).serve_stdio()
    elif args.serve:
        from server import run_server
        run_server(core, host=args.host, port=args.port)
    else:
        # No mode given, or --demo: run the diagnostic self-test.
        _run_demo(core)
