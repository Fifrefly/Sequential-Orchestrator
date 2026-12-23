"""Public episode protocol, independent task sampling, and hidden-state enumeration."""

from dataclasses import dataclass, fields
from itertools import product
import hashlib
import json
from math import isfinite
from pathlib import Path

import numpy as np


DL, DH, A, B, V, STOP0, STOP1 = range(7)
NAMES = ("DL", "DH", "A", "B", "V", "STOP0", "STOP1")
CALL_ORDER = (DL, DH, A, B, V)
NODE = (0, 0, 1, 2, 3)
BASE_K = (1, 1, 2, 2, 1)
COMM = (1, 2, 1, 1, 2)
TICKS = 20
STATES = np.array(list(product(range(2), repeat=4)), dtype=np.int8)
PHYSICAL = (
    "prior", "mean", "specialization", "shared_error", "diagnostic_accuracy",
    "low_flip", "high_flip", "verify_correct", "verify_wrong",
)


@dataclass(frozen=True)
class Config:
    prior: float
    mean: float
    specialization: float
    shared_error: float
    diagnostic_accuracy: float
    low_flip: float
    high_flip: float
    verify_correct: float
    verify_wrong: float
    horizon: int
    compute: float
    communication: int
    node_compute: tuple[int, int, int, int]
    scheduling_compute: float
    enabled: tuple[str, ...]
    lambda_compute: float
    lambda_comm: float
    large_compute: float
    large_accuracy: float
    seed: int
    offset: float = 0.0

    def __post_init__(self):
        for name in (*PHYSICAL, "large_accuracy"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"Invalid probability or ability: {name}")
        radius = self.specialization + abs(self.offset)
        if not isfinite(radius) or self.mean - radius < .5 or self.mean + radius > 1:
            raise ValueError("Expert abilities must lie in [0.5, 1]")
        if len(self.node_compute) != 4:
            raise ValueError("Node balances must be ordered D, A, B, V")
        for name in ("horizon", "communication", "seed", "node_compute"):
            value = getattr(self, name)
            values = value if name == "node_compute" else (value,)
            if any(type(x) is not int or x < 0 for x in values):
                raise ValueError(f"{name} must contain nonnegative integers")
        for name in ("compute", "large_compute", "scheduling_compute"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0 or abs(value*TICKS-round(value*TICKS)) > 1e-10:
                raise ValueError(f"{name} must be nonnegative and in units of 1/{TICKS}")
        for name in ("lambda_compute", "lambda_comm"):
            if not isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if len(set(self.enabled)) != len(self.enabled) or not set(self.enabled) <= set(NAMES[:5]):
            raise ValueError("Invalid or duplicate enabled actions")

    @classmethod
    def read(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(**{
            f.name: tuple(data[f.name]) if f.name in ("enabled", "node_compute") else data.get(f.name, 0.) if f.name == "offset" else data[f.name]
            for f in fields(cls)
        })

    @property
    def compute_ticks(self):
        return round(self.compute*TICKS)

    @property
    def large_ticks(self):
        return round(self.large_compute*TICKS)

    @property
    def large_feasible(self):
        return self.large_ticks <= self.compute_ticks and self.communication >= 1

    def physical_key(self):
        # Keep the original random streams for the symmetric model.
        params = {name: getattr(self, name) for name in (*PHYSICAL, "seed")}
        if self.offset:
            params["offset"] = self.offset
        return digest(params)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:20]


def random_stream(seed, *keys):
    hashed = bytes.fromhex(digest(keys))
    return np.random.default_rng(np.random.SeedSequence([seed, *hashed]))


@dataclass(frozen=True)
class PublicState:
    history: tuple
    spent_k: int
    spent_m: int
    node_left: tuple
    latest: int | None
    legal: tuple


class Protocol:
    """Enumerates the public tree and assigns each ordered history a stable index."""

    def __init__(self, config):
        self.config = config
        self.k = tuple(TICKS*k + round(TICKS*config.scheduling_compute) for k in BASE_K)
        self.d = COMM
        self.states = []
        self.children = []
        initial = config.node_compute
        enabled = frozenset(NAMES.index(name) for name in config.enabled)

        def visit(history, k, d, left, latest):
            index = len(self.states)
            legal = tuple(
                a for a in CALL_ORDER
                if a in enabled and len(history) < config.horizon
                and k + self.k[a] <= config.compute_ticks and d + COMM[a] <= config.communication
                and left[NODE[a]] >= BASE_K[a] and left[NODE[a]] == initial[NODE[a]]
                and (a != V or latest is not None)
            )
            self.states.append(PublicState(history, k, d, left, latest, legal + (STOP0, STOP1)))
            self.children.append(None)
            branches = {}
            for a in legal:
                next_left = list(left)
                next_left[NODE[a]] -= BASE_K[a]
                branches[a] = tuple(
                    visit(history + ((a, o),), k + self.k[a], d + COMM[a],
                          tuple(next_left), o if a in (A, B) else latest)
                    for o in range(2)
                )
            self.children[index] = branches
            return index

        visit((), 0, 0, initial, None)
        self.by_history = {state.history: i for i, state in enumerate(self.states)}

    def pen(self, action):
        return self.k[action]/TICKS*self.config.lambda_compute + self.d[action]*self.config.lambda_comm

    def take(self, index, action, observation):
        if action not in self.children[index] or observation not in (0, 1):
            raise ValueError("Illegal call or observation")
        return self.children[index][action][observation]


AUDIT_TYPE = np.dtype([
    ("y", "u1"), ("z", "u1"), ("xa", "u1"), ("xb", "u1"), ("shared", "u1"),
    ("diagnosis_correct", "u1"), ("low_u", "f8"), ("high_u", "f8"),
    ("verify_u", "f8"), ("large_u", "f8"),
])


def draw_tasks(config, size, split, *keys):
    """Sample latent tasks without using the exact enumerator."""
    rng = random_stream(config.seed, config.physical_key(), split, *keys)
    tasks = np.empty(size, dtype=AUDIT_TYPE)
    y = rng.integers(0, 2, size, dtype=np.uint8)
    z = (rng.random(size) >= config.prior).astype(np.uint8)
    shared = rng.random(size) < config.shared_error
    ua, ub = rng.random((2, size))
    a_strength = config.mean + np.where(z == 0, 1, -1)*config.specialization + config.offset
    b_strength = 2*config.mean - a_strength
    tasks["y"], tasks["z"], tasks["shared"] = y, z, shared
    tasks["xa"] = y ^ (ua >= a_strength)
    tasks["xb"] = y ^ (np.where(shared, ua, ub) >= b_strength)
    tasks["diagnosis_correct"] = rng.random(size) < config.diagnostic_accuracy
    for field in ("low_u", "high_u", "verify_u", "large_u"):
        tasks[field] = rng.random(size)
    return tasks


class TaskBank:
    def __init__(self, config, tasks):
        self.y = tasks["y"].copy()
        wrong = tasks["z"] ^ (1-tasks["diagnosis_correct"])
        def verify(candidate):
            return tasks["verify_u"] < np.where(self.y == candidate, config.verify_correct, config.verify_wrong)
        self.observations = np.array([
            wrong ^ (tasks["low_u"] < config.low_flip),
            wrong ^ (tasks["high_u"] < config.high_flip),
            tasks["xa"], tasks["xb"], verify(0), verify(1),
        ], dtype=np.uint8)

    def obs(self, action, latest, task_ids):
        return self.observations[V + latest if action == V else action, task_ids]


class Episode:
    """Interactive interface returning a public index and the sampled reward."""

    def __init__(self, protocol, bank):
        self.protocol, self._bank = protocol, bank

    def reset(self, task_id):
        self._task_id, self._state, self._done = task_id, 0, False
        return 0

    def step(self, action):
        state = self.protocol.states[self._state]
        if self._done or action not in state.legal:
            raise ValueError("Action unavailable")
        if action >= STOP0:
            self._done = True
            return self._state, None, int(action - STOP0 == self._bank.y[self._task_id]), True
        observation = int(self._bank.obs(action, state.latest, self._task_id))
        self._state = self.protocol.take(self._state, action, observation)
        return self._state, observation, -self.protocol.pen(action), False


def prior_mass(config):
    y, z, xa, xb = STATES.T
    pa = config.mean + np.where(z == 0, 1, -1)*config.specialization + config.offset
    pb = 2*config.mean - pa
    both = (1-config.shared_error)*pa*pb + config.shared_error*np.minimum(pa, pb)
    a, b = y == xa, y == xb
    joint = np.where(a, np.where(b, both, pa-both), np.where(b, pb-both, 1-pa-pb+both))
    return .5*np.where(z == 0, config.prior, 1-config.prior)*np.maximum(joint, 0)


def likelihood_one(config, action, latest):
    y, z, xa, xb = STATES.T
    if action in (DL, DH):
        eta = config.low_flip if action == DL else config.high_flip
        r = config.diagnostic_accuracy
        q = r*(1-eta) + (1-r)*eta
        return np.where(z == 1, q, 1-q)
    if action in (A, B):
        return xa if action == A else xb
    if action == V and latest is not None:
        return np.where(y == latest, config.verify_correct, config.verify_wrong)
    raise ValueError("Invalid call for observation kernel")


def upper_bound(config):
    mass = prior_mass(config).reshape(2, 2, 2, 2)
    total = 0.
    for z, xa, xb in product(range(2), repeat=3):
        weights = mass[:, z, xa, xb]
        scores = []
        for x in (xa, xb):
            yes = weights*np.where(np.arange(2) == x, config.verify_correct, config.verify_wrong)
            scores.append(max(yes) + max(weights-yes))
        total += max(scores)
    return float(total)
