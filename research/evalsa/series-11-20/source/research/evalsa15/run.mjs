// EVALSA-15 intervention-augmented reachable compilation, Node >=20.
import {readFileSync,writeFileSync} from 'node:fs';
function seq(n){return Array.from({length:n},(_,i)=>i)}

function check(p,m){if(!p)throw Error(m)}

function sum(xs){return xs.reduce((a,b)=>a+b,0)}

function xor(xs){return xs.reduce((a,b)=>a^b,0)}

function pop(x){let n=0;for(;x;x&=x-1)n++;return n}

function parity(x){return pop(x)&1}

function lin(rows,x){return rows.reduce((s,r,j)=>s|(parity(r&x)<<j),0)}

function comb(rows,c){return xor(rows.filter((_,j)=>c&(1<<j)))}

function comp(A,B){return A.map(r=>comb(B,r))}

function coord(rows,x){for(let j=0;j<2**rows.length;j++)if(comb(rows,j)===x)return j;return -1}

function basis(rows,key){const raw=[],sig=[];for(const r of rows){const s=key(r);if(coord(sig,s)<0){raw.push(r);sig.push(s)}}return {raw,sig}}

function rank(rows,n){const piv=Array(n).fill(0);let r=0;for(let x of rows)for(let j=n-1;j>=0;j--)if(x&(1<<j)){if(piv[j])x^=piv[j];else{piv[j]=x;r++;break}}return r}

function eq(a,b){return JSON.stringify(a)===JSON.stringify(b)}

function integer(x,min,max){return Number.isInteger(x)&&x>=min&&x<=max}

function validate(g,shocks){check(integer(g.inputs,1,6)&&Array.isArray(g.nodes)&&integer(g.nodes.length,1,8),"size");check(Array.isArray(g.edges)&&g.edges.length<=12&&Array.isArray(g.outputs)&&g.outputs.length>0&&g.outputs.length<=8,"graph");const n=g.nodes.length;for(const v of g.nodes){check(integer(v.width,1,6)&&integer(v.period,1,8)&&integer(v.phase,0,v.period-1)&&Array.isArray(v.local)&&v.local.length===v.width&&v.local.every(r=>integer(r,0,2**g.inputs-1)),"node")}const seen=new Set();for(const e of g.edges){check(integer(e.from,0,n-1)&&integer(e.to,e.from+1,n-1)&&Array.isArray(e.rows)&&e.rows.length===g.nodes[e.to].width&&e.rows.every(r=>integer(r,0,2**g.nodes[e.from].width-1)),"edge");const id=e.from+":"+e.to;check(!seen.has(id),"duplicate edge");seen.add(id)}for(const o of g.outputs)check(integer(o.node,0,n-1)&&Array.isArray(o.rows)&&integer(o.rows.length,1,8)&&o.rows.every(r=>integer(r,0,2**g.nodes[o.node].width-1)),"output");check(Array.isArray(shocks)&&g.inputs+shocks.length<=9,"shock count");for(const s of shocks)check(integer(s.node,0,n-1)&&integer(s.vector,1,2**g.nodes[s.node].width-1),"shock")}

function augment(g,shocks){validate(g,shocks);return {...g,inputs:g.inputs+shocks.length,nodes:g.nodes.map((v,j)=>({...v,local:v.local.map((r,i)=>r|shocks.reduce((m,s,k)=>s.node===j&&(s.vector&(1<<i))?m|(1<<(g.inputs+k)):m,0))}))}}

function raw(g,shocks,x,u,mask=(1<<g.edges.length)-1){const z=[];for(let j=0;j<g.nodes.length;j++){let q=lin(g.nodes[j].local,x);for(let k=0;k<g.edges.length;k++){const e=g.edges[k];if((mask&(1<<k))&&e.to===j)q^=lin(e.rows,z[e.from])}for(let k=0;k<shocks.length;k++)if((u&(1<<k))&&shocks[k].node===j)q^=shocks[k].vector;z.push(q)}return {z,out:g.outputs.map(o=>lin(o.rows,z[o.node]))}}

function maps(g){const F=[];for(let j=0;j<g.nodes.length;j++){const parts=[g.nodes[j].local,...g.edges.filter(e=>e.to===j).map(e=>comp(e.rows,F[e.from]))];F.push(seq(g.nodes[j].width).map(i=>xor(parts.map(p=>p[i]))))}return F}

function sig(g,F=maps(g)){return g.outputs.flatMap(o=>comp(o.rows,F[o.node]))}

function tick(s,p,q){return s+(q-s%p+p)%p}

function compile(g,reach=true){const F=maps(g),D=seq(g.nodes.length).map(()=>({raw:[],sig:[]})),edges=[];const key=(j,r)=>reach?comb(F[j],r):r;let rankChecks=0;for(let j=g.nodes.length-1;j>=0;j--){const demands=g.outputs.filter(o=>o.node===j).flatMap(o=>o.rows);for(const e of g.edges.filter(e=>e.from===j)){const need=comp(D[e.to].raw,e.rows),b=basis(need,r=>key(j,r));check(rank(need.map(r=>key(j,r)),reach?g.inputs:g.nodes[j].width)===b.raw.length,"edge rank");rankChecks++;if(b.raw.length)edges.push({from:j,to:e.to,rows:b.raw,sig:b.sig,decode:need.map(r=>coord(b.sig,key(j,r))),width:b.raw.length});demands.push(...b.raw)}D[j]=basis(demands,r=>key(j,r));check(rank(demands.map(r=>key(j,r)),reach?g.inputs:g.nodes[j].width)===D[j].raw.length,"node rank");rankChecks++}
for(const e of edges){e.encode=e.sig.map(r=>coord(D[e.from].sig,r));check(e.encode.every(x=>x>=0)&&e.decode.every(x=>x>=0),"factor coordinates");check(eq(comp(e.encode,D[e.from].sig),e.sig),"factor encode")}
edges.sort((a,b)=>a.to-b.to||a.from-b.from);const nodes=[];for(let j=0;j<g.nodes.length;j++){const v=g.nodes[j],d=D[j],t=d.raw.length?tick(1+Math.max(0,...edges.filter(e=>e.to===j).map(e=>nodes[e.from].tick)),v.period,v.phase):0;nodes.push({id:j,width:d.raw.length,rows:d.raw,local:comp(d.raw,v.local),tick:t})}const outputs=g.outputs.map(o=>({node:o.node,rows:o.rows.map(r=>coord(D[o.node].sig,key(o.node,r)))}));check(outputs.every(o=>o.rows.every(x=>x>=0)),"readout");return {nodes,edges,outputs,resources:{wire:sum(edges.map(e=>e.width)),state:sum(nodes.map(v=>v.width)),ticks:Math.max(0,...nodes.map(v=>v.tick)),nodes:nodes.filter(v=>v.width>0).length,edges:edges.length},rankChecks}}

function execute(p,x,shocks=[],u=0){const q=Array(p.nodes.length).fill(0);let wire=0;for(let t=1;t<=p.resources.ticks;t++){const old=q.slice();for(const v of p.nodes.filter(v=>v.tick===t)){let a=lin(v.local,x);for(const e of p.edges.filter(e=>e.to===v.id)){check(p.nodes[e.from].tick>0&&p.nodes[e.from].tick<t,"clock");const c=lin(e.encode,old[e.from]);check(integer(c,0,2**e.width-1),"message");a^=lin(e.decode,c);wire+=e.width}for(let j=0;j<shocks.length;j++)if(shocks[j].node===v.id&&(u&(1<<j)))a^=lin(v.rows,shocks[j].vector);check(integer(a,0,2**v.width-1),"register");q[v.id]=a}}check(wire===p.resources.wire,"ledger");return {q,out:p.outputs.map(o=>lin(o.rows,q[o.node]))}}

function rng(seed){let x=seed>>>0;return n=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x>>>8)%n}}

function generate(n,seed){const r=rng(seed),inputs=2+r(3),nodes=seq(n).map(()=>{const width=1+r(3),period=1+r(3);return {width,period,phase:r(period),local:seq(width).map(()=>r(2**inputs))}}),edges=[];for(let j=1;j<n;j++)for(let i=0;i<j;i++)if(i===j-1||r(4)===0)edges.push({from:i,to:j,rows:seq(nodes[j].width).map(()=>r(2**nodes[i].width))});const outputs=[{node:n-1,rows:seq(1+r(3)).map(()=>r(2**nodes[n-1].width))}];if(n>=4)outputs.push({node:n-2,rows:[r(2**nodes[n-2].width)]});const shocks=seq(3).map(()=>{const node=r(n);return {node,vector:1+r(2**nodes[node].width-1)}});return {name:"generated-"+n+"-"+seed,g:{inputs,nodes,edges,outputs},shocks}}

function fixtures(){const v=local=>({width:local.length,local,period:1,phase:0});const edges=[{from:0,to:1,rows:[1]},{from:0,to:2,rows:[1]},{from:1,to:3,rows:[1]},{from:2,to:3,rows:[1]}];return [{name:"diamond",g:{inputs:2,nodes:[v([1]),v([0]),v([0]),v([2])],edges,outputs:[{node:3,rows:[1]}]},shocks:[{node:1,vector:1},{node:2,vector:1},{node:0,vector:1}]},{name:"correlated",g:{inputs:1,nodes:[v([1,1]),v([0,0])],edges:[{from:0,to:1,rows:[1,2]}],outputs:[{node:1,rows:[1,2]}]},shocks:[{node:0,vector:1},{node:0,vector:2}]},{name:"dead intervention",g:{inputs:2,nodes:[v([1,2]),v([0])],edges:[{from:0,to:1,rows:[1]}],outputs:[{node:1,rows:[1]}]},shocks:[{node:0,vector:2}]}]}

function deletion(g,shocks){const augmented=augment(g,shocks),full=(1<<g.edges.length)-1,ref=sig(augmented),prefix=(1<<g.inputs)-1;let base=null,causal=null,baseCount=0,causalCount=0,failMasks=0,probabilityChecks=0,maskAssignments=0;const histogram=Array(shocks.length+1).fill(0);for(let m=0;m<=full;m++){const h={...augmented,edges:augmented.edges.filter((_,j)=>m&(1<<j))},s=sig(h);if(!s.every((r,j)=>(r&prefix)===(ref[j]&prefix)))continue;baseCount++;const diff=s.map((r,j)=>(r^ref[j])>>g.inputs),d=rank(diff,shocks.length);histogram[d]++;let mismatch=0;for(let u=0;u<2**shocks.length;u++){const z=raw(g,shocks,0,u,m).out,refz=raw(g,shocks,0,u).out;if(!eq(z,refz))mismatch++;maskAssignments++}check(mismatch===2**shocks.length-2**(shocks.length-d),"rank mismatch probability");probabilityChecks++;const candidate={mask:m,edges:pop(m),lostRank:d,uniformShockMismatch:mismatch/2**shocks.length};if(!base||candidate.edges<base.edges)base=candidate;if(!d){causalCount++;if(!causal||candidate.edges<causal.edges)causal=candidate}else failMasks++}check(base&&causal&&causal.edges>=base.edges,"nested deletion feasible sets");const h={...augmented,edges:augmented.edges.filter((_,j)=>causal.mask&(1<<j))},p=compile(h);let replay=0;for(let x=0;x<2**g.inputs;x++)for(let u=0;u<2**shocks.length;u++){check(eq(execute(p,x|(u<<g.inputs)).out,raw(g,shocks,x,u).out),"causal deletion compiled replay");replay++}return {base,causal,baseCount,causalCount,failMasks,histogram,probabilityChecks,maskAssignments,replay,examined:full+1}}

function campaign(){const f=fixtures(),cases=[...f];for(let n=3;n<=6;n++)for(let j=0;j<45;j++)cases.push(generate(n,15000*n+j));const total={graphs:cases.length,assignments:0,projectionChecks:0,rankChecks:0,fixedDemandRankChecks:0,rankImageChecks:0,rankIncreaseNodes:0,rankIncreaseSum:0,maxRankIncrease:0,ordinary:{wire:0,state:0,ticks:0},intervention:{wire:0,state:0,ticks:0},arbitrary:{wire:0,state:0,ticks:0},ordinaryMismatch:0,ordinaryInterventionFailureGraphs:0,nonzeroShockTrials:0,deleteCases:0,edgeMasks:0,ordinaryEquivalentMasks:0,interventionEquivalentMasks:0,failedOrdinaryMasks:0,probabilityChecks:0,maskAssignments:0,deletionReplay:0,ordinaryMinEdges:0,interventionMinEdges:0,strictEdgeOverhead:0,ordinaryOptimumFails:0};const examples=[];for(let j=0;j<cases.length;j++){const {name,g,shocks}=cases[j],a=augment(g,[]),b=augment(g,shocks),p=compile(a),q=compile(b),full=compile(b,false),F=maps(b),F0=maps(a);for(const [k,v] of [["ordinary",p],["intervention",q],["arbitrary",full]])for(const k2 of ["wire","state","ticks"])total[k][k2]+=v.resources[k2];total.rankChecks+=p.rankChecks+q.rankChecks+full.rankChecks;let bad=0;const rankRows=[];for(const v of full.nodes){const old=comp(v.rows,F0[v.id]),neu=comp(v.rows,F[v.id]),r0=rank(old,g.inputs),r1=rank(neu,b.inputs),image=new Set(seq(2**b.inputs).map(x=>lin(neu,x)));check(image.size===2**r1,"distinct demand image");total.rankImageChecks++;check(r1>=r0&&r1<=r0+shocks.length&&r1<=v.rows.length,"fixed demand rank expansion");total.fixedDemandRankChecks++;if(r1>r0){total.rankIncreaseNodes++;total.rankIncreaseSum+=r1-r0}total.maxRankIncrease=Math.max(total.maxRankIncrease,r1-r0);rankRows.push({node:v.id,ordinary:r0,intervention:r1,arbitrary:v.rows.length})}for(let x=0;x<2**g.inputs;x++)for(let u=0;u<2**shocks.length;u++){const z=raw(g,shocks,x,u),c=execute(q,x|(u<<g.inputs)),r=execute(full,x|(u<<g.inputs));check(eq(c.out,z.out)&&eq(r.out,z.out),"augmented replay");for(const v of q.nodes){check(c.q[v.id]===lin(v.rows,z.z[v.id]),"reachable projection");total.projectionChecks++}for(const v of full.nodes){check(r.q[v.id]===lin(v.rows,z.z[v.id]),"arbitrary projection");total.projectionChecks++}const old=execute(p,x,shocks,u);if(u===0)check(eq(old.out,z.out),"ordinary replay");else{total.nonzeroShockTrials++;if(!eq(old.out,z.out)){bad++;total.ordinaryMismatch++}}total.assignments++}if(bad)total.ordinaryInterventionFailureGraphs++;
let d=null;if(j<f.length||(g.nodes.length<=5&&(j-f.length)%45<20)){d=deletion(g,shocks);total.deleteCases++;total.edgeMasks+=d.examined;total.ordinaryEquivalentMasks+=d.baseCount;total.interventionEquivalentMasks+=d.causalCount;total.failedOrdinaryMasks+=d.failMasks;total.probabilityChecks+=d.probabilityChecks;total.maskAssignments+=d.maskAssignments;total.deletionReplay+=d.replay;total.ordinaryMinEdges+=d.base.edges;total.interventionMinEdges+=d.causal.edges;if(d.causal.edges>d.base.edges)total.strictEdgeOverhead++;if(d.base.lostRank)total.ordinaryOptimumFails++}if(j<f.length)examples.push({name,g,shocks,ordinary:p.resources,intervention:q.resources,arbitrary:full.resources,rankRows,bad,deletion:d,outputBase:sig(a),outputAugmented:sig(b)})}const a=examples[0],b=examples[1],c=examples[2];check(a.deletion.base.edges===0&&a.deletion.causal.edges===2&&a.deletion.base.uniformShockMismatch===.5,"diamond counterfactual");check(b.rankRows[0].ordinary===1&&b.rankRows[0].intervention===2&&b.bad>0,"correlated restoration");check(c.bad===0&&c.rankRows.every(v=>v.ordinary===v.intervention),"invisible disturbance");return {totals:total,examples}}
export {augment,raw,maps,sig,compile,execute,deletion,campaign};
const [cmd,...args]=process.argv.slice(2);
const read=p=>JSON.parse(readFileSync(p,'utf8'));
if(cmd==='--check'){const r=campaign(),old=JSON.parse(readFileSync(new URL('./report.json',import.meta.url),'utf8'));check(eq(r,old),'receipt mismatch');console.log(JSON.stringify(r.totals,null,2));}
else if(cmd==='--compile'){const a=read(args[0]);writeFileSync(args[1],JSON.stringify(compile(augment(a.graph,a.shocks)),null,2)+'\n');}
else if(cmd==='--delete'){const a=read(args[0]);validate(a.graph,a.shocks);console.log(JSON.stringify(deletion(a.graph,a.shocks),null,2));}
else if(cmd)throw Error('unknown command');
