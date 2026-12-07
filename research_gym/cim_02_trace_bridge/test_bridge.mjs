import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {loadCore,runTrace} from './bridge.mjs';
const core=process.argv[2];
const simulate=await loadCore(core);
const doc=JSON.parse(readFileSync(new URL('./fixture.json',import.meta.url)));
const r=runTrace(doc,[0,6,12,32],simulate);
assert.deepEqual(r.logical_bytes_by_kind,{weight:24,activation:8,kv:4,adapter_read:1,adapter_write:1});
assert.deepEqual(r.results.map(x=>x.actual.external),[24,8,8,8]);
assert.equal(r.results[1].loop_cloned.external,24);
assert.equal(r.results[3].loop_cloned.external,16);
const mutations=[
  d=>d.stage='confirmation',d=>d.mode='speculative',d=>d.checkpoint_sha256='bad',
  d=>d.events[0].order=1,d=>d.events[3].bytes=5,d=>d.events[5].loop=0,
  d=>d.events[0].storage_id='raw@addr',d=>d.accepted_tokens=3,
  d=>d.events[0].bytes=0,d=>d.events[0].kind='unknown'
];
for(const mutate of mutations){const d=structuredClone(doc);mutate(d);assert.throws(()=>runTrace(d,[6],simulate));}
assert.throws(()=>runTrace(doc,[6,6],simulate));
await assert.rejects(()=>loadCore(new URL('./fixture.json',import.meta.url)));
console.log(JSON.stringify({positive_checks:4,negative_checks:12,status:'PASS'}));
