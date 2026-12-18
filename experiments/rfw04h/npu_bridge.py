"""Frozen editor shadow-inference interchange. No vendor API or device dispatch here."""
import argparse
import json
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from hybrid import gym,digest,atomic_json


def export(ck,out):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    state=torch.load(ck,map_location='cpu',weights_only=True)
    m=gym.Writer('ridge',2);m.load_state_dict(state['writer']);m.eval()
    eds={k:gym.Editor() for k in ('editor','jepa')}
    for k,ed in eds.items():ed.load_state_dict(state[k]);ed.eval()
    features={};references={};models={};times=[]
    with torch.no_grad():
        z=gym.episode(9000000,64,'cpu',True);w=gym.prefix(m,z);t=gym.target_key(z)
        for h in gym.HORIZONS:
            for label,classes in [('desired',z['desired']),('wrong',z['wrong'])]:
                key=f'h{h}_{label}'
                features[key]=torch.cat((gym.target_read(w,t),F.one_hot(classes,8).float(),w.new_full((len(w),1),h/6)),dim=-1).tolist()
                for k,ed in eds.items():
                    start=time.perf_counter();response,pred=ed(w,t,classes,h);times.append(time.perf_counter()-start)
                    references[k+'/'+key]={'response':response.tolist(),'future_read':pred.tolist()}
        for k,ed in eds.items():models[k]={n:v.tolist() for n,v in ed.state_dict().items()}
    # Weight layout exactly torch Linear: [out,in]; bias [out]. GELU exact erf.
    packet=dict(schema='rfw04h-frozen-editor-v1',checkpoint_sha256=digest(ck),feature_seed=9000000,
        dtype='float32',models=models,features=features,
        ops=['a=gelu(linear(features,enc.0))','e=gelu(linear(a,enc.2))','v=linear(e,response)','u=v/max(l2(v),1e-8)','future_read=linear(concat(e,u),predict)'],
        gelu='x*0.5*(1+erf(x/sqrt(2)))',norm_eps=1e-8)
    atomic_json(out/'inputs.json',packet)
    atomic_json(out/'reference_cpu.json',dict(inputs_sha256=digest(out/'inputs.json'),outputs=references,editor_calls=len(times),editor_call_seconds=times))
    print('Exported 2 frozen editors, 6 x 64 feature rows per editor. Keep reference_cpu.json away from native runner.')


def fixture(inp,out):
    """Pure CPU arithmetic fixture: explicitly never a physical NPU result."""
    packet=json.loads(inp.read_text());outputs={}
    with torch.no_grad():
        for name,m in packet['models'].items():
            p={k:torch.tensor(v,dtype=torch.float32) for k,v in m.items()}
            def linear(x,key):return F.linear(x,p[key+'.weight'],p[key+'.bias'])
            for key,v in packet['features'].items():
                x=torch.tensor(v);e=F.gelu(linear(F.gelu(linear(x,'enc.0')),'enc.2'))
                response=linear(e,'response');pred=linear(torch.cat((e,F.normalize(response,dim=-1,eps=1e-8)),-1),'predict')
                outputs[name+'/'+key]=dict(response=response.tolist(),future_read=pred.tolist())
    atomic_json(out,dict(inputs_sha256=digest(inp),backend='cpu_fixture',execution_device='cpu',outputs=outputs))


def compare(folder,result):
    inp=folder/'inputs.json';ref=json.loads((folder/'reference_cpu.json').read_text());got=json.loads(result.read_text())
    if not ref['inputs_sha256']==got['inputs_sha256']==digest(inp):raise ValueError('input digest mismatch')
    if set(got['outputs'])!=set(ref['outputs']):raise ValueError('missing/extra output keys')
    errors={};passed=True
    for key,val in ref['outputs'].items():
        a={n:torch.tensor(x) for n,x in val.items()};b={n:torch.tensor(got['outputs'][key][n]) for n in a}
        if any(a[n].shape!=b[n].shape or not torch.isfinite(b[n]).all() for n in a):raise ValueError('invalid output shape/nonfinite')
        cos=float(F.cosine_similarity(a['response'],b['response']).min())
        ok=all(torch.allclose(a[n],b[n],atol=1e-3,rtol=1e-2) for n in a) and cos>=.999
        passed=passed and ok
        errors[key]=dict(response_max_abs=float((a['response']-b['response']).abs().max()),future_read_max_abs=float((a['future_read']-b['future_read']).abs().max()),min_response_cosine=cos,pass_numeric=ok)
    # A valid numeric result does not prove hardware placement. Require native receipt review.
    report=dict(numeric_pass=passed,backend_reported=got.get('backend'),execution_device_reported=got.get('execution_device'),physical_npu_verified=False,native_receipt_review_required=got.get('backend')!='cpu_fixture',input_sha256=digest(inp),result_sha256=digest(result),errors=errors)
    atomic_json(folder/'parity.json',report);print(json.dumps({k:v for k,v in report.items() if k!='errors'},indent=2))
    return 0 if passed else 2


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    e=s.add_parser('export');e.add_argument('--checkpoint',type=Path,required=True);e.add_argument('--out',type=Path,required=True)
    f=s.add_parser('fixture');f.add_argument('--inputs',type=Path,required=True);f.add_argument('--out',type=Path,required=True)
    c=s.add_parser('compare');c.add_argument('--folder',type=Path,required=True);c.add_argument('--result',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='export':export(a.checkpoint,a.out)
    elif a.cmd=='fixture':fixture(a.inputs,a.out)
    else:raise SystemExit(compare(a.folder,a.result))

if __name__=='__main__':main()
