"""Local CPU and mocked resource-control checks. No CUDA calls."""
import argparse
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid
import torch
from hybrid import Manager, atomic_json, atomic_torch, initial, shadow_compare, train_group, valid_grant


class LeaseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.tmp=tempfile.TemporaryDirectory();p=Path(self.tmp.name)
        self.out=p/'out';self.out.mkdir();self.permits=p/'permits';self.permits.mkdir()
        self.args=argparse.Namespace(out=self.out,run_id='test',permit_dir=self.permits,gpu_uuid='GPU-test',lease_lock=p/'gpu.lock',lease_seconds=20,cap_mib=512,min_free_mib=3072,hours=1.,ram_gib=4.,min_ram_gib=4.)
        self.g=dict(run_id='test',gpu_uuid='GPU-test',lease_id=str(uuid.uuid4()),owner_approved=True,previous_lease_id=None,prior_release_verified=True,primary_ok=True,not_before_unix=time.time()-1,expires_unix=time.time()+120,max_seconds=20,max_reserved_mib=512)
        self.states=[initial(19,m,'writer') for m in ['control','retention']]
    def tearDown(self):self.tmp.cleanup()
    def write(self,g=None):atomic_json(self.permits/'grant.json',g or self.g)
    def test_grant_validation(self):
        self.assertTrue(valid_grant(self.g,'test','GPU-test',time.time(),20,512))
        for k,v in [('owner_approved',False),('primary_ok',False),('prior_release_verified',False),('gpu_uuid','GPU-other'),('expires_unix',time.time()+5),('max_reserved_mib',128),('previous_lease_id','old'),('lease_id','bad')]:
            self.assertFalse(valid_grant(dict(self.g,**{k:v}),'test','GPU-test',time.time(),20,512),k)
    def test_no_permit_cpu(self):
        with patch('hybrid.gpu_snapshot',side_effect=AssertionError('must not probe GPU')):
            mgr=Manager(self.args);got=mgr.chunk(self.states,1,4)
        self.assertTrue(all(x['history'][0]['backend']=='cpu' for x in got));self.assertFalse(mgr.events.exists())
    def test_lock_denial_cpu(self):
        self.write();self.args.lease_lock.write_text('owned by another job')
        with patch('hybrid.gpu_snapshot',side_effect=AssertionError('must not probe GPU')):got=Manager(self.args).chunk(self.states,1,4)
        self.assertTrue(all(x['history'][0]['backend']=='cpu' for x in got));self.assertEqual(self.args.lease_lock.read_text(),'owned by another job')
    def test_failed_worker_falls_back_and_quarantines(self):
        self.write();snap=dict(uuid='GPU-test',name='RTX 5080',free_mib=4096,total_mib=16384)
        class Fail:
            returncode=1
            def poll(self):return 1
        with patch('hybrid.gpu_snapshot',return_value=snap),patch('hybrid.subprocess.Popen',return_value=Fail()):
            mgr=Manager(self.args);got=mgr.chunk(self.states,1,4)
        self.assertTrue(mgr.disabled);self.assertEqual(mgr.used,20);self.assertTrue(self.args.lease_lock.exists())
        self.assertTrue(all(x['history'][0]['backend']=='cpu' for x in got));self.assertTrue(Manager(self.args).disabled)
        reference=train_group(self.states,1,4,'cpu')
        for a,b in zip(reference,got):self.assertTrue(shadow_compare(a['model'],b['model'])[0]);self.assertTrue(shadow_compare(a['optimizer'],b['optimizer'])[0])
    def test_mock_accept_budget_cooldown(self):
        self.write();snap=dict(uuid='GPU-test',name='RTX 5080',free_mib=4096,total_mib=16384)
        class Ok:
            returncode=0
            def poll(self):return 0
        def fake(cmd,**kwargs):
            result=train_group(self.states,1,4,'cpu');atomic_torch(self.out/'gpu_result.pt',dict(states=result,peak_reserved=1024,torch=str(torch.__version__)))
            return Ok()
        with patch('hybrid.gpu_snapshot',return_value=snap),patch('hybrid.subprocess.Popen',side_effect=fake):
            mgr=Manager(self.args);got=mgr.chunk(self.states,1,4)
        self.assertEqual(mgr.used,20);self.assertFalse(self.args.lease_lock.exists());self.assertTrue(all(x['history'][0]['backend']=='cuda' for x in got))
        self.assertIsNone(mgr.grant());mgr.next=0;self.assertIsNone(mgr.grant()) # consumed grant
        self.write(dict(self.g,lease_id=str(uuid.uuid4()),previous_lease_id=self.g['lease_id']));self.assertIsNotNone(mgr.grant())
        mgr.used=1200;self.assertIsNone(mgr.grant())
    def test_torch_version_weights_only_roundtrip(self):
        p=self.out/'ver.pt';atomic_torch(p,dict(states=self.states,peak_reserved=0,device='mock',torch=str(torch.__version__)))
        got=torch.load(p,map_location='cpu',weights_only=True)
        self.assertEqual(type(got['torch']),str)
    def test_optimizer_copy_and_shadow(self):
        first=train_group(self.states,1,4,'cpu');second=train_group(first,2,4,'cpu');repeat=train_group(first,2,4,'cpu')
        self.assertTrue(shadow_compare(second,repeat)[0])
        repeat[0]['model']['decode.bias']+=.01
        self.assertFalse(shadow_compare(second,repeat)[0])

if __name__=='__main__':unittest.main()
