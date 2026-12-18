"""Run independent arbitrary-exponent and exact dyadic controls."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

from .fixtures import numerical_fixture


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(20,20))
    start=time.monotonic()
    receipt=numerical_fixture()
    receipt.update(schema="isp13.arithmetic.v1",scope="public numerical reference fixtures",
                   elapsed_seconds=time.monotonic()-start,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                   pretrained_checkpoints=0,training_updates=0,
                   source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in Path(__file__).parent.glob("*.py")})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps(receipt,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
