"""Local, read-only stdio MCP retrieval. No Lean execution or arbitrary file tools."""

import argparse
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .context import Problem, SealGuard, problems
from .models import load_model
from .policy import advise


def custom_problem(path):
    """A trusted local Mathlib prefix. Never accept source text from the MCP caller."""
    path = Path(path).resolve(strict=True)
    SealGuard().assert_allowed_path(path)
    prefix = path.read_text(encoding="utf8").rstrip()
    if not prefix.startswith("import Mathlib\n") or not prefix.endswith(":= by"):
        raise ValueError("Provide an import Mathlib file ending at the target's := by")
    if re.search(r"\b(?:sorry|admit|axiom|native_decide)\b|#print|#eval|run_cmd", prefix):
        raise ValueError("Unsupported prefix")
    if re.findall(r"^\s*import\s+([^\n]+)", prefix, re.MULTILINE) != ["Mathlib"]:
        raise ValueError("Only the Mathlib import is supported")
    hits = list(re.finditer(r"^(?:theorem|lemma)\s+([A-Za-z_][A-Za-z_0-9']*)\s", prefix, re.MULTILINE))
    if not hits or prefix[hits[-1].start() :].count(":= by") != 1:
        raise ValueError("Expected a final top-level theorem or lemma")
    last = hits[-1]
    return Problem(
        "custom",
        "Custom",
        last[1],
        1 + prefix.count("\n", 0, last.start()),
        "Custom.lean",
        "",
        prefix + "\n",
        ("Mathlib",),
    )


def registry(custom=None):
    targets = [custom_problem(custom)] if custom else problems()
    return {p.key: p for p in targets}


def make_server(weights, custom=None):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Lean premise mesh", log_level="WARNING")
    model = load_model(weights)
    tasks = registry(custom)

    @server.tool()
    def lean_goals() -> dict[str, Any]:
        """List permitted theorem IDs and statements. Does not return proofs."""
        return {
            "goals": [
                {"id": p.key, "name": p.name, "module": p.module, "statement": p.header}
                for p in tasks.values()
            ]
        }

    @server.tool()
    def lean_context(
        task_id: str,
        target: str,
        variables: list[list[str]],
        history: list[str],
        mode: str = "mesh_ldt",
        byte_limit: int = 1200,
        beam: int = 12,
    ) -> dict[str, Any]:
        """Curate earlier declarations and hypotheses, then propose unverified tactics for a Lean goal."""
        if task_id not in tasks:
            raise ValueError("Unknown theorem ID")
        if len(target) > 32768 or len(variables) > 256 or len(history) > 64:
            raise ValueError("Oversized proof state")
        if any(len(v) != 2 or sum(map(len, v)) > 8192 for v in variables) or any(
            len(t) > 4096 for t in history
        ):
            raise ValueError("Invalid local variable or tactic")
        return advise(
            model, tasks[task_id], target or tasks[task_id].header, variables, history, mode, byte_limit, beam
        )

    return server


@asynccontextmanager
async def client(weights, custom=None):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-B", "-m", __name__, "--weights", str(Path(weights).resolve())]
    if custom:
        args += ["--custom", str(Path(custom).resolve())]
    env = {
        k: os.environ[k]
        for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        if k in os.environ
    }
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def query(session, **args):
    response = await session.call_tool("lean_context", arguments=args)
    if response.isError or not isinstance(response.structuredContent, dict):
        raise RuntimeError(f"lean_context failed: {str(response.content)[:200]}")
    return response.structuredContent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--custom", type=Path)
    make_server(**vars(ap.parse_args())).run(transport="stdio")
