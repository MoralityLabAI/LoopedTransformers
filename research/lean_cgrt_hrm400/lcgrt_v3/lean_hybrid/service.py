"""Local stdio MCP server. All imported source and model paths are host-selected."""

import argparse
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_guidance import step
from lcgrt_v3.lean_guidance.split import problems
from lcgrt_v3.lean_mesh.models import load_model
from lcgrt_v3.lean_mesh.policy import advise
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha

from .fit import POLICIES, Retriever
from .pack import pack
from .recover import prepare


def registry(folder, custom=None):
    if custom:
        p = custom_problem(custom)
        return {p.key: p}
    panel = folder / "branch24"
    tasks = problems(panel / "search.json")
    expected = prepare(panel)
    if list(tasks) != list(expected) or any(tasks[k] != v[0] for k, v in expected.items()):
        raise ValueError("Different theorem prefixes")
    return tasks


def artifacts(folder):
    return {
        p: sha(folder / p)
        for p in (
            "fit17/mesh.pt",
            "decision/worker.pt",
            "typed/workers.pt",
            "typed/workers.json",
            "branch24/training.json",
            "branch24/split.json",
            "printable.jsonl",
        )
    }


def validate(title, target, variables, mode):
    if (
        mode not in POLICIES
        or len(title) > 1024
        or len(target) > 32768
        or len(variables) > 256
        or any(len(v) != 2 or sum(map(len, v)) > 8192 for v in variables)
    ):
        raise ValueError("Invalid query")


def entries(lib, ids):
    return [{"name": lib.names[i], "source": lib.sources[i], "signature": lib.types[i]} for i in ids]


class Experts:
    def __init__(self, folder, custom=None):
        self.tasks = registry(folder, custom)
        self.hashes = artifacts(folder)
        old = json.loads((folder / "fit17/training.json").read_bytes())
        if old["weights_sha256"] != self.hashes["fit17/mesh.pt"]:
            raise ValueError("Mismatched local model")
        if not custom and set(old["worker_modules"] + old["controller_modules"]) & {
            p.module for p in self.tasks.values()
        }:
            raise ValueError("Local model overlap")
        self.local = load_model(folder / "fit17/mesh.pt")
        self.actions, _ = step.load(folder / "decision/worker.pt")
        self.expert = Retriever(folder / "branch24", folder / "printable.jsonl", folder / "typed")

    def library(self, title, target, variables, mode, limit, byte_limit):
        validate(title, target, variables, mode)
        ids = self.expert.rankings(title, target, variables)[mode]
        return {
            **pack(entries(self.expert.lib, ids), byte_limit, limit),
            "policy": mode,
            "types_sha256": self.hashes["printable.jsonl"],
        }

    def context(self, task_id, target, variables, history, n_goals, mode, byte_limit):
        if (
            task_id not in self.tasks
            or not 1 <= n_goals <= 256
            or len(history) > 64
            or any(len(h) > 4096 for h in history)
        ):
            raise ValueError("Invalid proof state")
        p = self.tasks[task_id]
        target = target or p.header
        validate(p.name, target, variables, mode)
        local = advise(self.local, p, target, variables, history, "mesh_compact", 1600)
        ids = self.expert.rankings(p.name, target, variables)[mode]
        ranking = local["packet"][:2] + entries(self.expert.lib, ids)
        scores = step.predict(self.actions, target, variables, history, n_goals)
        return {
            **pack(ranking, byte_limit, 10),
            "policy": mode,
            "scores": scores,
            "n_goals": n_goals,
            "router": local["router_dense_trm"],
            "shortlist": len(ids),
        }


def make_server(folder, custom=None):
    from mcp.server.fastmcp import FastMCP

    experts = Experts(folder, custom)
    app = FastMCP("Typed Lean context", log_level="WARNING")

    @app.tool()
    def lean_goals() -> dict[str, Any]:
        """List statement identifiers and the corresponding proof boundaries."""
        return {
            "goals": [
                {"task_id": p.key, "name": p.name, "statement": p.header} for p in experts.tasks.values()
            ]
        }

    @app.tool()
    def lean_instance_steps(task_id: str) -> dict[str, Any]:
        """Suggest unverified uses of instance hypotheses with ranked Mathlib declarations."""
        from .alignment import propose

        if task_id not in experts.tasks:
            raise ValueError("Invalid task")
        p = experts.tasks[task_id]
        ranking = experts.expert.rankings(p.name, p.header)["loop"][:32]
        items = entries(experts.expert.lib, ranking)
        return {
            "proposals": propose(p.header, items),
            "ranking": [e["name"] for e in items],
            "types_sha256": experts.hashes["printable.jsonl"],
        }

    @app.tool()
    def lean_analogies(task_id: str) -> dict[str, Any]:
        """Return bounded rewrites of earlier proof scripts without executing them."""
        from lcgrt_v3.lean_guidance.analogy import propose

        if task_id not in experts.tasks:
            raise ValueError("Invalid task")
        return {"sketches": propose(experts.tasks[task_id])}

    @app.tool()
    def typed_premises(
        target: str,
        variables: list[list[str]],
        title: str = "",
        mode: str = "loop",
        limit: int = 10,
        byte_limit: int = 1500,
    ) -> dict[str, Any]:
        """Rank Mathlib declarations by goal and local types. A missing signature indicates a name-only entry."""
        return experts.library(title, target, variables, mode, limit, byte_limit)

    @app.tool()
    def lean_context(
        task_id: str,
        target: str,
        variables: list[list[str]],
        history: list[str],
        n_goals: int = 1,
        mode: str = "loop",
        byte_limit: int = 1500,
    ) -> dict[str, Any]:
        """Combine local context, typed Mathlib retrieval and predicted Lean actions."""
        return experts.context(task_id, target, variables, history, n_goals, mode, byte_limit)

    return app


@asynccontextmanager
async def client(folder, custom=None):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-B", "-m", __name__, str(folder.resolve())]
    if custom:
        args += ["--custom", str(custom.resolve())]
    env = {
        k: os.environ[k]
        for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        if k in os.environ
    }
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--custom", type=Path)
    make_server(**vars(parser.parse_args())).run(transport="stdio")
