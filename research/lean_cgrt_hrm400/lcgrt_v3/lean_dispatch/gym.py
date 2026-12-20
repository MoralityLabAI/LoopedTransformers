"""Offline development gym. Run with Python 3.11+ from the unzipped archive."""

import json
from pathlib import Path

LANES = ("clean", "ext", "split", "logic", "auto", "guide", "point", "derive", "bridge", "loop")


class Gym:
    def __init__(self, root="programs"):
        self.root = Path(root)
        self.done = True
        self.targets = json.loads((self.root / "train.json").read_text(encoding="utf8"))["targets"]

    def reset(self, i):
        if not 0 <= i < len(self.targets):
            raise IndexError(i)
        row = json.loads((self.root / "train" / f"{i:03d}.json").read_text(encoding="utf8"))
        if row["name"] != self.targets[i]:
            raise ValueError("Case order mismatch")
        path, init = row["checked"][0]
        if path or init["status"] not in ("solved", "open"):
            raise ValueError("Bad root")
        self._table = row["programs"]
        self.history = []
        self.cost = init["beats"]
        self.done = self.solved = init["status"] == "solved"
        self.goal = init.get("goals", [])
        return self.view()

    def view(self):
        return {
            "goal": self.goal,
            "history": self.history.copy(),
            "beats": self.cost,
            "done": self.done,
            "solved": self.solved,
        }

    def step(self, lane):
        if self.done or lane not in LANES or any(lane == h[0] for h in self.history):
            raise ValueError("Illegal choice")
        a = self._table[lane]
        self.history.append((lane, a["open"], a["checks"], a["beats"]))
        self.cost += a["beats"]
        self.solved = a["winner"] is not None
        self.done = self.solved or len(self.history) == 3
        return self.view()


def run(gym, choose):
    wins = cost = 0
    for i in range(len(gym.targets)):
        obs = gym.reset(i)
        while not obs["done"]:
            obs = gym.step(choose(obs))
        wins += obs["solved"]
        cost += obs["beats"]
    return {"solved": wins, "cases": len(gym.targets), "raw_heartbeats": cost}


if __name__ == "__main__":
    env = Gym()
    order = ("auto", "loop", "split")
    print("Three choices", run(env, lambda obs: order[len(obs["history"])]))
    coverage = 0
    for i in range(len(env.targets)):
        obs = env.reset(i)
        coverage += obs["solved"] or any(r["winner"] is not None for r in env._table.values())
    print("All ten programs combined", coverage)
