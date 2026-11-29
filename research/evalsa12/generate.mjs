// Generate kernel-reduced concrete certificates from pinned EVALSA-11.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {compile,verify} from '../evalsa11/run.mjs';
const read=p=>JSON.parse(readFileSync(new URL(p,import.meta.url),'utf8'));
const tasks=read('../evalsa10/gym/tasks.json'),keys=read('../evalsa10/gym/answer_key.json');
const reference=readFileSync(new URL('./Replay.lean',import.meta.url),'utf8');
const dir=new URL('./generated/',import.meta.url);mkdirSync(dir,{recursive:true});
const arr=xs=>'['+xs.join(', ')+']';
const nat=x=>{if(!Number.isSafeInteger(x)||x<0)throw Error('invalid natural');return String(x)};
const rec=xs=>'{ '+Object.entries(xs).map(([k,v])=>k+' := '+v).join(', ')+' }';
const program=(t,p)=>rec({vertices:nat(t.input.vertices),inputs:nat(p.inputCount),root:nat(p.root),
depth:nat(p.resources.depth),bits:nat(p.resources.bits),links:nat(p.resources.links),shortcuts:nat(p.resources.shortcuts),peak:nat(p.resources.peakWidth),cost:nat(p.cost),
weights:arr(['depth','bits','links','shortcuts','peakWidth'].map(k=>nat(t.input.weights[k]))),
owners:arr(p.owners.map(x=>nat(x<0?t.input.vertices:x))),
nodes:arr(p.nodes.map(n=>rec({id:nat(n.id),width:nat(n.width),basis:arr(n.basis.map(nat)),inject:arr(n.inject.map(i=>rec({input:nat(i.input),code:nat(i.code)})))}))),
sends:arr(p.sends.map(s=>rec({round:nat(s.round),src:nat(s.from),dst:nat(s.to),edge:nat(s.edge),width:nat(s.width),coords:arr(s.map.map(nat))}))),
targets:arr(t.input.targetRows.map(r=>arr(r.map(nat))))});
let compiled=0,assignments=0,basisChecks=0;
const receipts=[],chunks=[];
for(const t of tasks){const k=keys.find(x=>x.id===t.id);if(!k)throw Error('missing key');if(!k.feasible)continue;
 const p=compile(t.input,k.design);basisChecks+=verify(t.input,p);
 if(p.cost!==k.design.cost||['depth','bits','links','shortcuts','peakWidth'].some(x=>p.resources[x]!==k.design[x]))throw Error('resource mismatch');
 const id='cert_'+String(compiled).padStart(3,'0'),name='prog_'+String(compiled).padStart(3,'0');
 const definition='def '+name+' : Program := '+program(t,p)+'\n';
 const cert='theorem '+id+' : checkProgram '+name+' = true := by decide\n#print axioms '+id+'\n';
 if(compiled%12===0)chunks.push([]);
 chunks[chunks.length-1].push(definition+cert);compiled++;assignments+=2**p.inputCount;
 receipts.push({id:t.id,theorem:id,inputCount:p.inputCount,assignments:2**p.inputCount,sourceProgramSha256:createHash('sha256').update(JSON.stringify(p)).digest('hex')});
}
if(compiled!==156||assignments!==17440||basisChecks!==1150)throw Error('unexpected upstream fixture counts');
const files=[];
for(let i=0;i<chunks.length;i++){const name='Concrete'+String(i).padStart(2,'0')+'.lean',body=reference+'\nset_option maxRecDepth 100000\nset_option maxHeartbeats 0\nnamespace EVALSAReplay\n'+chunks[i].join('\n')+'\nend EVALSAReplay\n';writeFileSync(new URL(name,dir),body);files.push({name,sha256:createHash('sha256').update(body).digest('hex'),certificates:chunks[i].length});}
writeFileSync(new URL('manifest.json',dir),JSON.stringify({compiled,assignments,basisChecks,files,receipts},null,2)+'\n');
console.log(JSON.stringify({compiled,assignments,basisChecks,files:files.length}));
