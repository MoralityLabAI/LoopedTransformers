"""Run the preregistered Buggy Tables solver tranche."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_22 import evaluate_registered_split_v022

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--registration",type=Path,default=Path("configs/intellect3_logic_solver_tranche_v0_22.json")); p.add_argument("--curriculum",type=Path,default=Path("configs/intellect3_logic_curriculum_v0_1.json")); p.add_argument("--parquet",type=Path,default=Path(".venv/intellect3-cache/logic-train.parquet")); p.add_argument("--router-checkpoint",type=Path,default=Path("experiments/intellect3_logic_router_v0_1/checkpoints/seed-193.pt")); p.add_argument("--environment-root",type=Path,default=Path(".venv/intellect3-cache/logic-env-36de2d0")); p.add_argument("--split",choices=("training","evaluation"),required=True); p.add_argument("--output",type=Path); a=p.parse_args()
    result=evaluate_registered_split_v022(registration_path=a.registration,curriculum_config_path=a.curriculum,parquet_path=a.parquet,router_checkpoint_path=a.router_checkpoint,environment_root=a.environment_root,split_name=a.split); payload=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if a.output: a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(payload,encoding="utf-8")
    print(payload,end="")
if __name__=="__main__": main()
