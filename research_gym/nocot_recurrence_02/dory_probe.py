"""Run the upstream elicitor and grader against an owned localhost CPU server."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

from nocot import run, grade
from research_gym.nocot_recurrence_01.lbf21 import wire_verdict

ROOT=Path('.deps/nocot').resolve()
BANKS=('arithmetic','courtcase')


def main():
    out=Path('capture')/sys.argv[2]
    out.mkdir(exist_ok=True,parents=True)
    address='http://127.0.0.1:18363'
    run.API=address+'/v1/chat/completions'
    os.environ['OPENROUTER_API_KEY']='local-probe-no-external-route'
    report={'source':'2956bd1b987a019ec673aac148b87da12f18dae9','draws':[],
            'depth':2,'checkpoint_sha256':'96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0',
            'runtime_revision':'98a74c97ea09ac72f6ceda1559808fc0a2f447ce','ncri':None,'ncki':None}
    q4=os.getenv('DORY_FORMAT')=='q4'
    if q4:
        report['checkpoint_sha256']='4324f1f5605489daa5d9cee3d4b64314ddf763a986267f2da45768e307cc8ce1'
        report['quantization']='DevQuasar Q4_K_M'
        report['development_token_cap']=128 if sys.argv[2]=='positive' else 32
    (out/'probe.json').write_text(json.dumps(report))
    cmd=['.deps/llama/build/bin/llama-server','-m',sys.argv[1],'--alias','dory','--port','18363',
         '--host','127.0.0.1','-ngl','0','--threads','2','--threads-batch','2','--parallel','1',
         '--ctx-size','2048','--batch-size','16','--ubatch-size','8','--cache-type-k','q8_0','--cache-type-v','f16','--no-warmup','--jinja',
         '--override-kv','dory.num_loops=int:2,dory.recurrent_kv_cache_mode=str:per_loop']
    if q4:
        cmd.append('--no-repack')
    with tempfile.TemporaryDirectory() as temp, (out/'server.log').open('w') as log:
        server=subprocess.Popen(cmd,stdout=log,stderr=log)
        try:
            for i in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f'server startup exited {server.returncode}')
                try:
                    with urllib.request.urlopen(address+'/health',timeout=2) as resp:
                        if resp.status==200:
                            break
                except OSError:
                    time.sleep(.5)
            else:
                raise RuntimeError('local Dory health timeout')
            for draw in [sys.argv[2]]:
                flags = ['--effort','high'] if draw=='positive' else []
                if q4:
                    flags+=['--max-tokens',str(report['development_token_cap'])]
                dest=Path(temp)/draw
                for count in range(1,6):
                    for bank in BANKS:
                        run.main(['--model','dory','--bank',bank,'--limit',str(count),'--out',str(dest),
                                  '--workers','1','--retries','1','--cache-dir',str(Path(temp)/'cache'),'--cache-salt',draw,'--data',str(ROOT/'data'),*flags])
                        report['draws']=[]
                        for f in sorted(dest.glob('*.jsonl')):
                            raw=[json.loads(line) for line in f.read_text().splitlines()]
                            graded=grade.grade_file(str(f),str(ROOT/'data'))
                            for r,g in zip(raw,graded,strict=True):
                                wire={'prompt_tokens':r.get('prompt_tokens'),'completion_tokens':r.get('usage',{}).get('completion_tokens'),
                                    'total_tokens':r.get('usage',{}).get('total_tokens'),'reasoning_tokens':r.get('reasoning_tokens') if r.get('rtok_field_present') else None,
                                    'content_cot':r.get('content_cot'),'reasoning_text_present':bool(r.get('reasoning_text_len'))}
                                status={'api_error':'transport_error','empty':'empty'}.get(r['status'],'complete')
                                report['draws'].append(dict(draw=draw,bank=r['domain'],item=r['problem_number'],status=r['status'],
                                    wire=wire,upstream_witness=r.get('witness_verdict'),lbf21_wire=wire_verdict(wire,status,r.get('finish_reason')),
                                    finish_reason=r.get('finish_reason'),raw_response_sha256=hashlib.sha256(r['raw_text'].encode()).hexdigest(),
                                    upstream_correct=g.get('correct'),error_type=(r.get('error') or '').split(':')[0][:40]))
                        (out/'probe.json').write_text(json.dumps(report))
        finally:
            server.terminate()
            try:
                server.wait(timeout=6)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__=='__main__':
    main()
