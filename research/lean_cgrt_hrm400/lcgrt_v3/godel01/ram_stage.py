"""Optional Linux-only import acceleration after lake exe cache get-.

Only use your isolated, revision-specific package cache from the mathlib checkout.
Stage the canonical objects with Lean's leantar without modifying any object.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stage(files, ram):
    for i in range(0, len(files), 80):
        if shutil.disk_usage(ram).free < 1024**3:
            raise OSError("Insufficient temporary space to continue")
        with tempfile.TemporaryDirectory(dir=ram) as scratch:
            subprocess.run(["leantar", "--jobs", "2", "-x", *files[i:i+80]],
                           check=True, cwd=scratch)
            for p in Path(scratch).rglob("*"):
                if p.name.endswith((".olean",".olean.server",".olean.private",".ir",".ir.sig")):
                    if not p.is_file() or p.is_symlink():
                        raise ValueError(p)
                    out = ram/p.relative_to(scratch)
                    out.parent.mkdir(parents=True,exist_ok=True)
                    if out.exists():
                        raise ValueError("duplicate cache object")
                    p.rename(out)
        if i % 800 == 0:
            print("staged through", i+len(files[i:i+80]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus", choices=["resolutions", "twingold"])
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--tmp", default="/dev/shm")
    args=p.parse_args()
    ml=Path.cwd()
    assert (ml/"Mathlib.lean").is_file()
    files=sorted(args.cache.resolve().glob("*.ltar"),key=lambda p:p.stat().st_ino)
    assert files
    with tempfile.TemporaryDirectory(dir=args.tmp,prefix="lcgrt-") as folder:
        ram=Path(folder)
        stage(files,ram)
        obj=ram/".lake/build/lib/lean"
        bins=[*sorted((ram/".lake/packages").glob("*/.lake/build/lib/lean")),obj]
        expected={s.strip().split()[-1] for s in (ml/"Mathlib.lean").read_text().splitlines()
                  if s.startswith(("public import Mathlib.", "import Mathlib."))}
        actual={".".join(f.relative_to(obj).with_suffix("").parts)
                for f in (obj/"Mathlib").rglob("*.olean")}
        if not expected or expected-actual:
            raise ValueError(("incomplete cache",len(expected-actual)))
        env=dict(os.environ,LEAN_NUM_THREADS="2",RAYON_NUM_THREADS="2",
                 LEAN_PATH=os.pathsep.join(map(str,bins)), GODEL_MATHLIB=str(ml))
        work=ml.parent/("replay-"+args.corpus)
        work.mkdir(exist_ok=True)

        def run(*cmd):
            subprocess.run(cmd,check=True,env=env,cwd=work)

        (work/"Warm.lean").write_text("import Mathlib\n#check True.intro\n")
        run("lake","env","lean","Warm.lean")
        run(sys.executable,"-B",HERE/"replay.py",args.corpus)
        run(sys.executable,"-B",HERE/"receipts.py",args.corpus,"--folder",work/".lake/godel01")
        run(sys.executable,"-B",HERE/"audit.py","--oracle",args.corpus)
        if args.corpus=="twingold":
            run(sys.executable,"-B",HERE/"bind_probe.py")
            run(sys.executable,"-B",HERE/"reduce.py")


if __name__=="__main__":
    main()
