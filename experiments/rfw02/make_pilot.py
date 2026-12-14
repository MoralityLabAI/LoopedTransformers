"""Build EvalMath planning input from the committed ridge root counts."""
import csv
import json
from pathlib import Path

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--counts',type=Path,default=Path('receipts/ridge_root_counts.csv'))
    p.add_argument('--out',type=Path,default=Path('pilot.json'))
    args=p.parse_args()
    with args.counts.open() as f:
        rows=list(csv.DictReader(f))
    pilot=[]
    for x in rows:
        v=[int(x[j]) for j in ['wrong','random1','random2']]
        pilot.append(dict(unit_id=x['root_id'],paired_effect=str((int(x['target'])-max(v))/16),
                          sham_effects=[str((v[0]-v[1])/16),str((v[0]-v[2])/16),str((v[1]-v[2])/16)]))
    spec=dict(schema_version=1,experiment_id='RFW-02-ridge-dev',
              independent_unit='random-key dictionary, 16 episodes per root, conditional on fit seed 19',
              alpha='0.05',scientific_min_effect='0.10',target_effect='0.30',
              measurement_resolution='0.0625',sham_quantile='0.95',sham_confidence='0.95',
              planned_comparisons=3,confirm_units_planned=128,pilot_from_development_only=True,
              heldout_sealed=False,units_independent=True,pilot=pilot)
    args.out.write_text(json.dumps(spec,indent=2,sort_keys=True)+'\n')

if __name__=='__main__': main()
