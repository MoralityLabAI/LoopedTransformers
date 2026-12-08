"""TRM-RESUME-01: deterministic, CPU-only bit-vector repair gym.

Run `python gym.py --self-test`. No weights, external packages or network.
The reference policy is an oracle ceiling, not a learned TRM result.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass, field

MASK = 15
OPS = ("AND", "OR", "XOR", "NOT", "ROL")
SCHEMA = "trm-resume-01/v1"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def nibble(x):
    if type(x) is not int or not 0 <= x <= MASK:
        raise ValueError("expected four-bit integer")
    return x


def apply(op, x, arg):
    nibble(x)
    nibble(arg)
    if op == "AND":
        return x & arg
    if op == "OR":
        return x | arg
    if op == "XOR":
        return x ^ arg
    if op == "NOT":
        return x ^ MASK
    if op == "ROL":
        k = arg % 4
        return ((x << k) | (x >> (4 - k))) & MASK
    raise ValueError("unknown operation")


def make_task(root, depth):
    if type(root) is not int or root < 0 or type(depth) is not int or not 1 <= depth <= 64:
        raise ValueError("invalid root or depth")
    initial = hashlib.sha256(f"{SCHEMA}:{root}:initial".encode()).digest()[0] & MASK
    program = []
    for i in range(depth):
        b = hashlib.sha256(f"{SCHEMA}:{root}:op:{i}".encode()).digest()
        program.append([OPS[b[0] % len(OPS)], b[1] & MASK])
    return initial, program


@dataclass
class Gym:
    root: int
    depth: int
    budget: int
    policy_version: str = "untrained"
    history: list = field(default_factory=list, init=False)

    def __post_init__(self):
        if type(self.budget) is not int or not 1 <= self.budget <= 256:
            raise ValueError("invalid budget")
        if not isinstance(self.policy_version, str) or not self.policy_version:
            raise ValueError("invalid policy version")
        self.initial, self.program = make_task(self.root, self.depth)
        self.trace = [self.initial]
        for op, arg in self.program:
            self.trace.append(apply(op, self.trace[-1], arg))
        self.pc = 0
        self.value = self.initial
        self.done = False
        self.success = False

    def observe(self):
        # The task specification is public; the reference trace is not returned.
        return {"initial": self.initial, "program": [p[:] for p in self.program],
                "pc": self.pc, "value": self.value,
                "remaining": self.budget - len(self.history)}

    def step(self, action, value=None):
        if self.done:
            raise ValueError("episode ended")
        if action == "stop":
            if value is not None:
                raise ValueError("stop takes no value")
            self.success = self.pc == self.depth and self.value == self.trace[-1]
            self.done = True
        elif action in ("advance", "repair"):
            nibble(value)
            if action == "advance":
                if self.pc >= self.depth:
                    raise ValueError("program exhausted")
                self.pc += 1
            self.value = value
        else:
            raise ValueError("unknown action")
        self.history.append([action, value])
        if len(self.history) == self.budget:
            self.done = True
        # Terminal correctness and integer compute cost; no oracle reward shaping.
        reward = (100 if self.success else 0) - 1 if self.done else -1
        return self.observe(), reward, self.done

    def snapshot(self):
        body = {"schema": SCHEMA, "root": self.root, "depth": self.depth,
                "budget": self.budget, "policy_version": self.policy_version,
                "history": [a[:] for a in self.history], "pc": self.pc,
                "value": self.value, "done": self.done, "success": self.success}
        return canonical({"body": body, "sha256": digest(body)})

    @classmethod
    def restore(cls, payload):
        packet = json.loads(payload)
        body = packet["body"]
        if body["schema"] != SCHEMA or digest(body) != packet["sha256"]:
            raise ValueError("snapshot schema or checksum mismatch")
        gym = cls(body["root"], body["depth"], body["budget"], body["policy_version"])
        for action, value in body["history"]:
            gym.step(action, value)
        if gym.snapshot() != canonical(packet):
            raise ValueError("snapshot differs from deterministic replay")
        return gym


def oracle_actions(gym):
    """Reference policy includes an explicit stop; it can repair corrupted prefixes."""
    if gym.value != gym.trace[gym.pc]:
        yield "repair", gym.trace[gym.pc]
    for i in range(gym.pc + 1, gym.depth + 1):
        yield "advance", gym.trace[i]
    yield "stop", None


def require_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def self_test():
    # Exhaustively compare each primitive with an independent bit-list evaluator.
    primitive_checks = 0
    for op in OPS:
        for x in range(16):
            for a in range(16):
                xb, ab = [(x >> k) & 1 for k in range(4)], [(a >> k) & 1 for k in range(4)]
                if op == "ROL":
                    expected = [xb[(k - a) % 4] for k in range(4)]
                elif op == "NOT":
                    expected = [1 - b for b in xb]
                else:
                    expected = [{"AND": min(b, c), "OR": max(b, c), "XOR": (b + c) % 2}[op]
                                for b, c in zip(xb, ab)]
                assert apply(op, x, a) == sum(b << k for k, b in enumerate(expected))
                primitive_checks += 1
    resumes = repairs = 0
    for root in range(64):
        for depth in (1, 4, 8, 16):
            full = Gym(root, depth, depth + 3, "oracle/v1")
            actions = list(oracle_actions(full))
            rewards = [full.step(*action)[1] for action in actions]
            assert full.success and sum(rewards) == 100 - len(actions)
            for cut in range(len(actions) + 1):
                gym = Gym(root, depth, depth + 3, "oracle/v1")
                before = [gym.step(*a)[1] for a in actions[:cut]]
                restored = Gym.restore(gym.snapshot())
                after = [restored.step(*a)[1] for a in actions[cut:]]
                assert restored.snapshot() == full.snapshot() and before + after == rewards
                resumes += 1
            gym = Gym(root, depth, depth + 3, "oracle/v1")
            gym.step("advance", gym.trace[1] ^ 1)
            restored = Gym.restore(gym.snapshot())
            for action in list(oracle_actions(restored)):
                restored.step(*action)
            assert restored.success
            repairs += 1
    gym = Gym(0, 4, 8)
    gym.step("stop")
    assert gym.done and not gym.success
    require_error(lambda: gym.step("stop"))
    gym = Gym(0, 4, 1)
    gym.step("repair", 0)
    assert gym.done and not gym.success
    packet = json.loads(gym.snapshot())
    packet["body"]["value"] ^= 1
    require_error(lambda: Gym.restore(canonical(packet)))
    packet["sha256"] = digest(packet["body"])
    require_error(lambda: Gym.restore(canonical(packet)))
    return {"schema": SCHEMA, "primitive_checks": primitive_checks,
            "roots": 64, "root_depth_cases": 256, "resume_cuts": resumes,
            "repair_cases": repairs, "negative_checks": 5,
            "evidence": "exact engineering replay and finite primitive checks",
            "trained_models": 0, "confirmation_authorized": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    print(canonical(self_test()))
