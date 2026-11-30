"""No-network resource and provenance preflight; does not load model weights."""
import argparse, importlib.metadata, json, os, platform, shutil, subprocess, sys
from pathlib import Path

WEIGHTS='model-00001-of-00001.safetensors'
REQUIRED=(WEIGHTS,'config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','model.safetensors.index.json')
UPSTREAM='765453d13878804c49876a656f39b57a4384dca4'
TRANSFORMERS='5.24.0'
CAP=128*1024**2
FP32_BYTES_PER_TOKEN=12*4*2304*4

def check_history_context(prompt_tokens, generated_tokens=0):
    total=prompt_tokens+generated_tokens
    if prompt_tokens<1 or generated_tokens<0:raise ValueError('invalid context length')
    if total*FP32_BYTES_PER_TOKEN>CAP:raise RuntimeError(f'FP32 history cap exceeded: {total} tokens > {CAP//FP32_BYTES_PER_TOKEN}')
    return total*FP32_BYTES_PER_TOKEN


def report(snapshot,upstream,max_prompt_tokens,max_new_tokens):
    import psutil
    issues=[];versions={}
    for pkg in ('torch','transformers','safetensors','accelerate','psutil','numpy'):
        try:versions[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:versions[pkg]=None;issues.append('missing '+pkg)
    if versions['transformers'] is not None and versions['transformers']!=TRANSFORMERS:issues.append('requires transformers=='+TRANSFORMERS)
    files={k:(snapshot/k).stat().st_size if (snapshot/k).is_file() else None for k in REQUIRED}
    issues.extend('missing snapshot file '+k for k,v in files.items() if v is None)
    if files[WEIGHTS] is not None and files[WEIGHTS]<1_000_000_000:issues.append('weight shard is unexpectedly small')
    head=dirty=None
    try:
        head=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(['git','-C',str(upstream),'status','--porcelain'],text=True,stderr=subprocess.DEVNULL).strip())
        if head!=UPSTREAM:issues.append('upstream commit mismatch')
        if dirty:issues.append('upstream checkout dirty')
    except (OSError,subprocess.CalledProcessError):issues.append('pinned upstream checkout unavailable')
    mem=psutil.virtual_memory().available
    if mem<4*1024**3:issues.append('less than 4 GiB available RAM')
    if platform.system()!='Linux':issues.append('journal requires Linux/WSL')
    per_token_bf16=12*4*2304*2;per_token_fp32=per_token_bf16*2
    context=max_prompt_tokens+max_new_tokens if max_prompt_tokens is not None else None
    if context is not None and context*per_token_fp32>CAP:issues.append('planned context exceeds FP32 history cap (pinned reader expectation)')
    warnings=[]
    if context is None:warnings.append('actual tokenized prompt lengths must be checked before generation')
    warnings.append('pinned reader normalizes banks and computes queries in FP32; budget retained messages conservatively')
    warnings.append('preflight does not authenticate full weight bytes or validate native reader outputs; runner still must pass SHA and parity gates')
    return dict(status='blocked' if issues else 'metadata-ready',issues=issues,warnings=warnings,versions=versions,files_bytes=files,upstream_head=head,upstream_dirty=dirty,available_ram_bytes=mem,platform=platform.system(),history=dict(cap_bytes=CAP,bf16_bytes_per_token=per_token_bf16,fp32_bytes_per_token=per_token_fp32,bf16_max_tokens=CAP//per_token_bf16,fp32_max_tokens=CAP//per_token_fp32,planned_tokens=context))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--max-prompt-tokens',type=int);p.add_argument('--max-new-tokens',type=int,default=128);p.add_argument('--out',type=Path);a=p.parse_args()
    if (a.max_prompt_tokens is not None and a.max_prompt_tokens<1) or not 1<=a.max_new_tokens<=512:p.error('invalid token limits')
    z=report(a.snapshot,a.upstream,a.max_prompt_tokens,a.max_new_tokens);text=json.dumps(z,indent=2,allow_nan=False)+'\n';print(text,end='')
    if a.out:
        with a.out.open('x') as f:f.write(text)
    sys.exit(2 if z['status']=='blocked' else 0)
