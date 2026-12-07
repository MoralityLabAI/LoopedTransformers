// CIM-02 source adapter for ordered, development-only greedy decode traces.
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
const CORE_SHA='a555a4f2e3aba0fc9314ec1d4d71269a101b3fd00f1215f6a9212e74b81080bf';
const hash=b=>createHash('sha256').update(b).digest('hex');
const require=(ok,msg)=>{if(!ok)throw Error(msg)};
const integer=n=>Number.isSafeInteger(n)&&n>=0;
const digest=s=>typeof s==='string'&&/^[a-f0-9]{64}$/.test(s);
const kinds=['weight','activation','kv','adapter_read','adapter_write'];
export async function loadCore(path){
  require(hash(readFileSync(path))===CORE_SHA,'unrecognized CIM-01 source hash');
  return (await import(pathToFileURL(resolve(path)).href)).model().simulate;
}
export function runTrace(doc,caps,simulate){
  require(doc.schema==='CIM-TRACE-v1'&&doc.stage==='development'&&doc.mode==='single_stream_greedy_decode','unsupported trace scope');
  require(digest(doc.checkpoint_sha256)&&digest(doc.output_tokens_sha256),'missing digest');
  require(integer(doc.accepted_tokens)&&doc.accepted_tokens>0&&Array.isArray(doc.events),'bad token/event count');
  require(Array.isArray(caps)&&caps.length>0&&caps.every(integer)&&new Set(caps).size===caps.length,'bad capacities');
  const actual=[],cloned=[],sizes=new Map(),tokens=new Set();
  const logical=Object.fromEntries(kinds.map(k=>[k,0]));
  let prevToken=-1,prevLoop=-1;
  for(const [i,e] of doc.events.entries()){
    require(e.order===i&&integer(e.token)&&e.token<doc.accepted_tokens&&integer(e.loop),'bad event index');
    require(e.token>prevToken||(e.token===prevToken&&e.loop>=prevLoop),'noncausal event order');
    require(kinds.includes(e.kind)&&integer(e.bytes)&&e.bytes>0,'bad event kind/size');
    prevToken=e.token;prevLoop=e.loop;
    logical[e.kind]+=e.bytes;
    require(Number.isSafeInteger(logical[e.kind]),'byte sum overflow');
    if(e.kind!=='weight')continue;
    require(typeof e.storage_id==='string'&&/^[A-Za-z0-9_.:-]{1,128}$/.test(e.storage_id),'bad opaque storage identity');
    require(!sizes.has(e.storage_id)||sizes.get(e.storage_id)===e.bytes,'inconsistent storage size');
    sizes.set(e.storage_id,e.bytes);tokens.add(e.token);
    actual.push([e.storage_id,e.bytes]);cloned.push([e.storage_id+'@'+e.loop,e.bytes]);
  }
  require(tokens.size===doc.accepted_tokens,'missing weight events for accepted token');
  const results=caps.map(cap=>{
    const a=simulate(actual,cap),b=simulate(cloned,cap);
    require(a.demand===b.demand&&a.demand===logical.weight,'unmatched logical weight demand');
    if(cap===0)require(a.external===a.demand&&b.external===b.demand,'bad stream control');
    return {capacity_bytes:cap,actual:a,loop_cloned:b};
  });
  return {schema:'CIM-TRACE-REPLAY-v1',evidence:'counterfactual logical weight-cache accounting only',core_sha256:CORE_SHA,checkpoint_sha256:doc.checkpoint_sha256,output_tokens_sha256:doc.output_tokens_sha256,accepted_tokens:doc.accepted_tokens,event_count:doc.events.length,logical_bytes_by_kind:logical,results};
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [core,trace,...caps]=process.argv.slice(2);
  require(core&&trace&&caps.length&&caps.every(x=>/^(0|[1-9][0-9]*)$/.test(x)),'usage: node bridge.mjs CORE TRACE CAPACITY_BYTES...');
  const input=readFileSync(trace);
  const receipt=runTrace(JSON.parse(input.toString('utf8')),caps.map(Number),await loadCore(core));
  receipt.trace_sha256=hash(input);receipt.bridge_sha256=hash(readFileSync(fileURLToPath(import.meta.url)));
  console.log(JSON.stringify(receipt));
}
