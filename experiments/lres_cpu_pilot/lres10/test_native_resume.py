"""Exercise native_runner orchestration using an explicit fake backend only."""
import argparse, contextlib, hashlib, importlib.metadata, json, sys, tempfile, types
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from test_native_hooks import Decoder
from matched_hooks import MatchedReader
from native_runner import run
from selection import CAL_ARMS, CAL_SEED, SCHEMA, select


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);snapshot=root/'snapshot';snapshot.mkdir();upstream=root/'upstream';upstream.mkdir()
        for name in ('weights','tokenizer.json'):(snapshot/name).write_text(name)
        modules={}
        def mod(name, **attrs):
            m=types.ModuleType(name);m.__dict__.update(attrs);m.__file__=str(Path(__file__));modules[name]=m
            if '.' in name:
                parent,child=name.rsplit('.',1)
                if parent not in modules:mod(parent)
                setattr(modules[parent],child,m)
            return m
        counter={'calls':0,'fail':4}
        class FakeLM(nn.Module):
            def __init__(self):
                super().__init__();self.model=Decoder(3);self.config=types.SimpleNamespace(loop_num_passes=3);self.model.config=types.SimpleNamespace(loop_num_passes=3)
            def forward(self,input_ids,use_cache=False,logits_to_keep=1,**kwargs):
                self.model.depth=self.model.config.loop_num_passes
                x=torch.sin(input_ids.float()[...,None]+torch.arange(32)/8)
                z=self.model(x,use_cache=use_cache);return types.SimpleNamespace(logits=z[:,-1:,:])
            def generate(self,input_ids,use_cache=False,**kwargs):
                counter['calls']+=1
                if counter['calls']==counter['fail']:raise RuntimeError('simulated interruption')
                self(input_ids,use_cache=use_cache);self(torch.cat([input_ids,input_ids[:,:1]],1),use_cache=use_cache)
                return torch.cat([input_ids,torch.ones_like(input_ids[:,:1])],1)
        class Tokenizer:
            @staticmethod
            def from_pretrained(*a,**kw):return Tokenizer()
            def apply_chat_template(self,msg,**kw):return msg[0]['content']
            def __call__(self,text,**kw):return {'input_ids':torch.tensor([[int(text),2,3]])}
            def decode(self,*a,**kw):return 'ANSWER: 1'
        def roots(seed,n):return [{'root_id':f'pointer-{seed+i}','prompt':str(i+1),'answer':1} for i in range(n)]
        def grade(raw,answer):return dict(correct=raw=='ANSWER: 1',completed=True,repetition=False)
        mod('research_gym.ink_fp_audit_01.core',UPSTREAM='pinned',digest=digest,roots=roots,grade=grade)
        mod('research_gym.inkling_routing_01.checkpoint',FILE_HASHES={'weights':digest(snapshot/'weights'),'tokenizer.json':digest(snapshot/'tokenizer.json')},TRANSFORMERS_VERSION='fixture',WEIGHTS='weights',load_model=lambda *a:(FakeLM(),0),verify_metadata=lambda *a:None)
        mod('transformers',AutoTokenizer=Tokenizer)
        mod('safetensors',safe_open=lambda *a,**kw:contextlib.nullcontext(None))
        def install(m,cfg):m.model.config.loop_num_passes=cfg.num_passes;m.config.loop_num_passes=cfg.num_passes
        mod('rse_looper.looping',LoopConfig=lambda **kw:types.SimpleNamespace(**kw),install_midstack_loop_forward=install)
        a=argparse.Namespace(snapshot=snapshot,upstream=upstream,out=root/'campaign',checkpoint='base',sha256=None,device='cpu',threads=1,cuda_budget_gib=5.,roots=2,seed=CAL_SEED,depths=[4],max_new_tokens=4,mode='behavior',resume=False)
        protocol=dict(schema=SCHEMA,stage='calibration')
        def git(args,**kw):return 'pinned\n' if 'rev-parse' in args else ''
        with patch.dict(sys.modules,modules),patch('subprocess.check_output',side_effect=git),patch.object(importlib.metadata,'version',return_value='fixture'),patch('psutil.virtual_memory',return_value=types.SimpleNamespace(available=8*1024**3)):
            try:run(a,CAL_ARMS,MatchedReader,protocol)
            except RuntimeError as exc:assert str(exc)=='simulated interruption'
            else:raise AssertionError('expected interruption')
            assert len(list((a.out/'cells').glob('*.json')))==3
            assert not (a.out/'complete.json').exists()
            a.resume=True;counter['fail']=-1
            run(a,CAL_ARMS,MatchedReader,protocol)
            assert counter['calls']==23 # 22 successful + one interrupted cell
            assert json.loads((a.out/'complete.json').read_text())['n']==22
            decision=select(a.out);assert decision['decision']=='stop-noop'
            run(a,CAL_ARMS,MatchedReader,protocol);assert counter['calls']==23
    print('PASS: native-runner mock backend, interrupted generation, exact resume, 22 complete cells, selector, completed-run no-op')

if __name__=='__main__':check()
