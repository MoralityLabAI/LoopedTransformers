"""Read-only stdio MCP tools for the current proof state and local Mathlib library."""

import argparse
import json
import os
import sys
from contextlib import asynccontextmanager
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_mesh.models import load_model
from lcgrt_v3.lean_mesh.policy import advise, size
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha

from . import analogy, library, step
from .split import problems


def manifest(folder):
    data = json.loads((folder / "fresh/split.json").read_bytes())
    fit = json.loads((folder / "fit17/training.json").read_bytes())
    decisions = json.loads((folder / "decision/worker.json").read_bytes())
    rank = json.loads((folder / "premises/ranking.json").read_bytes())
    tasks = problems(folder / "fresh/queries.json")
    if data["query_sha256"] != sha(folder / "fresh/queries.json") or not tasks:
        raise ValueError("Different development queries")
    if rank["training_sha256"] != data["train_sha256"] or decisions["source_sha256"] != data["train_sha256"]:
        raise ValueError("Different training splits")
    if fit["weights_sha256"] != sha(folder / "fit17/mesh.pt"):
        raise ValueError("Incorrect workers")
    if set(fit["worker_modules"] + fit["controller_modules"] + rank["modules"]) & {
        p.module for p in tasks.values()
    }:
        raise ValueError("Module overlap")
    if len({p.module for p in tasks.values()}) != len(tasks) or len(tasks) != data["query_modules"]:
        raise ValueError("Expected one task per module")
    return tasks, {
        "query": data["query_sha256"],
        "training": data["train_sha256"],
        "mesh": fit["weights_sha256"],
        "worker": decisions["worker_sha256"],
        "ranking": rank["ranker_sha256"],
        "index": rank["index_sha256"],
    }


def packet(locals_, external, limit):
    # Each channel gets an initial slot. A name may occur only once.
    result = []
    seen = set()
    for entry in [*locals_[:1], *external[:3], *locals_[1:3], *external[3:12], *locals_[3:]]:
        if entry["name"] not in seen and size([*result, entry]) <= limit:
            result.append(entry)
            seen.add(entry["name"])
    return result


class Experts:
    def __init__(self, folder, lazy=False):
        self.tasks, self.hashes = manifest(folder)
        self.folder = folder
        if not lazy:
            self.warmup()

    @cached_property
    def workers(self):
        return load_model(self.folder / "fit17/mesh.pt"), *step.load(self.folder / "decision/worker.pt")

    @cached_property
    def ranking(self):
        return library.load(self.folder / "geometry.jsonl", self.folder / "premises/ranking.pt")

    @property
    def lib(self):
        return self.ranking[0]

    @property
    def net(self):
        return self.ranking[1]

    def warmup(self):
        # Move cold-start costs outside the paired search timers.
        _ = self.workers, self.ranking

    def context(self, task_id, target, variables, history, n_goals, mode, byte_limit):
        if task_id not in self.tasks or mode not in ("lexical", "hybrid"):
            raise ValueError("Unknown task or policy")
        if not 2 <= byte_limit <= 8192 or not 1 <= n_goals <= 256 or len(target) > 32768:
            raise ValueError("Invalid request")
        if (
            len(variables) > 256
            or len(history) > 64
            or any(len(v) != 2 or sum(map(len, v)) > 8192 for v in variables)
            or any(len(h) > 4096 for h in history)
        ):
            raise ValueError("Invalid state")
        p = self.tasks[task_id]
        target = target or p.header
        learned = mode == "hybrid"
        model, worker, prior = self.workers
        local = advise(
            model, p, target, variables, history, "mesh_compact" if learned else "lexical_compact", 1600
        )
        external = library.rank(self.lib, self.net, p.name, target, variables, learned)
        evidence = packet(local["packet"], external, byte_limit)
        scores = step.predict(worker, target, variables, history, n_goals) if learned else prior
        # A changed state is only a search hint. Favoring a tactic cannot authorize it.
        return {
            "policy": mode,
            "packet": evidence,
            "evidence_bytes": size(evidence),
            "scores": scores,
            "router": local["router_dense_trm"],
            "shortlist": len(external),
        }


def make_server(folder, custom=None, gym=None, lazy=False):
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("Lean expert guidance", log_level="WARNING")
    experts = Experts(folder, lazy=lazy)
    if custom is not None:
        p = custom_problem(custom)
        experts.tasks = {p.key: p}

    if gym is not None:

        @lru_cache(maxsize=1)
        def ready():
            # Mathlib startup can outlast env_inspect's 30-second RPC deadline.
            # Wait on the startup RPC only when an indexed type is first requested.
            if not gym.ping().get("ok"):
                raise RuntimeError("Lean worker unavailable")

        @lru_cache(maxsize=128)
        def signature(name):
            ready()
            try:
                info = gym.env_inspect(name)
            except (TimeoutError, RuntimeError):
                ready.cache_clear()
                raise
            value = info["type"]
            if isinstance(value, dict):
                value = value.get("pp") or value.get("pretty") or value.get("text")
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Lean did not report a printable type")
            return value

        @app.tool()
        def mathlib_types(names: list[str], byte_limit: int = 4000) -> dict[str, Any]:
            """Read types for up to eight indexed names from Lean. Oversized types are omitted."""
            if (
                not 1 <= len(names) <= 8
                or not 2 <= byte_limit <= 16384
                or any(n not in experts.lib.index for n in names)
            ):
                raise ValueError("Request indexed Mathlib theorem names only")
            packet = []
            for name in dict.fromkeys(names):
                item = {
                    "name": name,
                    "type": signature(name),
                    "source": experts.lib.modules[experts.lib.index[name]],
                }
                if size([*packet, item]) <= byte_limit:
                    packet.append(item)
            return {"packet": packet, "evidence_bytes": size(packet)}

    @app.tool()
    def lean_analogies(task_id: str, limit: int = 3, byte_limit: int = 3000) -> dict[str, Any]:
        """Suggest unverified scripts by adapting strictly earlier proofs within the same file."""
        if task_id not in experts.tasks or not 1 <= limit <= 6 or not 2 <= byte_limit <= 8192:
            raise ValueError("Invalid analogy query")
        sketches = analogy.propose(experts.tasks[task_id], limit, byte_limit)
        return {"sketches": sketches, "evidence_bytes": size(sketches)}

    @app.tool()
    def lean_goals() -> dict[str, Any]:
        """Return only the permitted development theorem statements and IDs."""
        return {
            "goals": [
                {"task_id": p.key, "name": p.name, "statement": p.header} for p in experts.tasks.values()
            ]
        }

    @app.tool()
    def lean_context(
        task_id: str,
        target: str,
        variables: list[list[str]],
        history: list[str],
        n_goals: int = 1,
        mode: str = "hybrid",
        byte_limit: int = 1500,
    ) -> dict[str, Any]:
        """Rank local and library declarations, and predict progress for common tactics."""
        return experts.context(task_id, target, variables, history, n_goals, mode, byte_limit)

    @app.tool()
    def mathlib_premises(
        target: str, variables: list[list[str]], title: str = "", limit: int = 8, mode: str = "hybrid"
    ) -> dict[str, Any]:
        """Find relevant Mathlib theorem names from a goal or expression. No file or code input."""
        if (
            len(target) > 32768
            or len(title) > 512
            or len(variables) > 256
            or any(len(v) != 2 or sum(map(len, v)) > 8192 for v in variables)
        ):
            raise ValueError("Invalid query")
        if not 1 <= limit <= 32 or mode not in ("lexical", "hybrid"):
            raise ValueError("Invalid limit or policy")
        items = library.rank(experts.lib, experts.net, title, target, variables, mode == "hybrid")[:limit]
        return {"premises": items, "index_sha256": experts.hashes["index"]}

    return app


@asynccontextmanager
async def client(folder, custom=None, types=False, lazy=False):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-B", "-m", __name__, str(folder.resolve())]
    if custom is not None:
        args += ["--custom", str(Path(custom).resolve())]
    if types:
        args.append("--types")
    if lazy:
        args.append("--lazy")
    env = {
        k: os.environ[k]
        for k in (
            "PYTHONPATH",
            "PYTHONUTF8",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "LCGRT_WSL_DISTRO",
            "LCGRT_LEANDOJO_PY",
        )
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
    parser.add_argument("--types", action="store_true")
    parser.add_argument("--lazy", action="store_true")
    args = parser.parse_args()
    if args.types:
        from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

        from .mine import config

        with LeanDojoPantographGym(config()) as gym:
            make_server(args.folder, args.custom, gym, args.lazy).run(transport="stdio")
    else:
        make_server(args.folder, args.custom, lazy=args.lazy).run(transport="stdio")
