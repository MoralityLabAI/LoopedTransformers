// EVALSA-14 exact reachable-subspace compiler and finite weighted pebbling oracle. Node >=20.
import {readFileSync,writeFileSync} from 'node:fs';
function seq(n){return Array.from({length:n},(_,i)=>i)}

function check(x,m){if(!x)throw Error(m)}

function sum(a){return a.reduce((s,x)=>s+x,0)}

function pop(x){let n=0;for(;x;x&=x-1)n++;return n}

function parity(x){return pop(x)&1}

function xor(a){return a.reduce((s,x)=>s^x,0)}

function lin(rows,x){return rows.reduce((s,r,i)=>s|(parity(r&x)<<i),0)}

function combine(rows,x){return xor(rows.filter((_,i)=>x&(1<<i)))}

function compose(A,B){return A.map(r=>combine(B,r))}

function coord(b,r){for(let j=0;j<2**b.length;j++)if(combine(b,j)===r)return j;return -1}

function basisPair(rows,F){const reps=[],sig=[];for(const r of rows){const s=F(r);if(coord(sig,s)<0){reps.push(r);sig.push(s)}}return {reps,sig}}

function rank(rows,w){const piv=Array(w).fill(0);let k=0;for(let r of rows)for(let j=w-1;j>=0;j--)if(r&(1<<j)){if(piv[j])r^=piv[j];else{piv[j]=r;k++;break}}return k}

function equal(a,b){return JSON.stringify(a)===JSON.stringify(b)}

function valid(v,n){return Number.isInteger(v)&&v>=0&&v<n}

function graphOK(g){check(valid(g.inputs,9)&&g.inputs>0&&g.nodes.length>0&&g.nodes.length<=8,"graph bounds");const m=g.inputs,n=g.nodes.length;for(const v of g.nodes)check(valid(v.width,9)&&v.width>0&&v.local.length===v.width&&v.local.every(r=>valid(r,2**m))&&valid(v.period,9)&&v.period>0&&valid(v.phase,v.period),"node");const seen=new Set();for(const e of g.edges){check(valid(e.from,n)&&valid(e.to,n)&&e.from<e.to&&e.rows.length===g.nodes[e.to].width&&e.rows.every(r=>valid(r,2**g.nodes[e.from].width)),"edge");const key=e.from+":"+e.to;check(!seen.has(key),"duplicate edge");seen.add(key)}check(g.outputs.length>0&&g.outputs.every(o=>valid(o.node,n)&&o.rows.length>0&&o.rows.length<=8&&o.rows.every(r=>valid(r,2**g.nodes[o.node].width))),"output")}

function globalMaps(g){const F=[];for(let j=0;j<g.nodes.length;j++){const pieces=[g.nodes[j].local,...g.edges.filter(e=>e.to===j).map(e=>compose(e.rows,F[e.from]))];F.push(seq(g.nodes[j].width).map(i=>xor(pieces.map(a=>a[i]))))}return F}

function signature(g,F=globalMaps(g)){return g.outputs.map(o=>compose(o.rows,F[o.node]))}

function raw(g,x){const z=[];for(let i=0;i<g.nodes.length;i++)z.push(lin(g.nodes[i].local,x)^xor(g.edges.filter(e=>e.to===i).map(e=>lin(e.rows,z[e.from]))));return {z,outputs:g.outputs.map(o=>lin(o.rows,z[o.node]))}}

function nextTick(s,p,q){return s+((q-s%p+p)%p)}

function compile(g,reachable=true){graphOK(g);const n=g.nodes.length,F=globalMaps(g),D=seq(n).map(()=>({reps:[],sig:[]})),es=[];let rankChecks=0;const key=(u,r)=>reachable?combine(F[u],r):r;
for(let u=n-1;u>=0;u--){let req=g.outputs.filter(o=>o.node===u).flatMap(o=>o.rows);for(const e of g.edges.filter(e=>e.from===u)){const need=compose(D[e.to].reps,e.rows),p=basisPair(need,r=>key(u,r));check(p.sig.length===rank(need.map(r=>key(u,r)),reachable?g.inputs:g.nodes[u].width),"edge rank");rankChecks++;if(p.sig.length)es.push({from:u,to:e.to,need,rows:p.reps,sig:p.sig,decode:need.map(r=>coord(p.sig,key(u,r))),width:p.sig.length});req.push(...p.reps)}
D[u]=basisPair(req,r=>key(u,r));check(D[u].sig.length===rank(req.map(r=>key(u,r)),reachable?g.inputs:g.nodes[u].width),"node rank");rankChecks++}
es.sort((a,b)=>a.from-b.from||a.to-b.to);for(const e of es){e.encode=e.sig.map(r=>coord(D[e.from].sig,r));check(e.encode.every(r=>r>=0)&&e.decode.every(r=>r>=0),"edge coordinates");check(equal(compose(e.encode,D[e.from].sig),e.sig)&&equal(compose(e.decode,e.sig),e.need.map(r=>key(e.from,r))),"reachable factorization")}
const nodes=[];for(let i=0;i<n;i++){const d=D[i],v=g.nodes[i],t=d.reps.length?nextTick(1+Math.max(0,...es.filter(e=>e.to===i).map(e=>nodes[e.from].tick)),v.period,v.phase):0;nodes.push({id:i,width:d.reps.length,rows:d.reps,global:compose(d.reps,F[i]),local:compose(d.reps,v.local),tick:t})}
const outputs=g.outputs.map(o=>({node:o.node,rows:o.rows.map(r=>coord(D[o.node].sig,key(o.node,r)))}));check(outputs.every(o=>o.rows.every(r=>r>=0)),"output coordinates");const resources={wire:sum(es.map(e=>e.width)),state:sum(nodes.map(v=>v.width)),ticks:Math.max(...nodes.map(v=>v.tick)),nodes:nodes.filter(v=>v.width).length,edges:es.length};return {reachable,nodes,edges:es,outputs,resources,rankChecks}}

function execute(p,x){const q=Array(p.nodes.length).fill(0);let wire=0;for(let t=1;t<=p.resources.ticks;t++){const old=q.slice();for(const v of p.nodes.filter(v=>v.tick===t)){const e=p.edges.filter(e=>e.to===v.id);check(e.every(e=>p.nodes[e.from].tick>0&&p.nodes[e.from].tick<t),"dependency");q[v.id]=lin(v.local,x)^xor(e.map(e=>{const z=lin(e.encode,old[e.from]);wire+=e.width;check(valid(z,2**e.width),"message width");return lin(e.decode,z)}));check(valid(q[v.id],2**v.width),"state width")}}check(wire===p.resources.wire,"wire accounting");return {q,outputs:p.outputs.map(o=>lin(o.rows,q[o.node]))}}

function audit(g,p,reference=g){let assignments=0,invariants=0;for(let x=0;x<2**g.inputs;x++){const a=raw(g,x),b=execute(p,x);check(equal(a.outputs,raw(reference,x).outputs)&&equal(b.outputs,a.outputs),"output replay");for(const v of p.nodes){check(b.q[v.id]===lin(v.rows,a.z[v.id]),"projection");invariants++}assignments++}return {assignments,invariants}}

function score(p){const r=p.resources;return r.wire+r.state+2*r.ticks}

function subgraph(g,mask){return {...g,edges:g.edges.filter((_,i)=>mask&(1<<i))}}

function exactDelete(g){check(g.edges.length<=12,"search cap");const full=(1<<g.edges.length)-1,ref=signature(g);let best=null,bestMask=0,equiv=0;for(let m=0;m<=full;m++){const h=subgraph(g,m);if(!equal(signature(h),ref))continue;equiv++;const p=compile(h);if(!best||score(p)<score(best)||(score(p)===score(best)&&pop(m)<pop(bestMask))){best=p;bestMask=m}}check(best,"full graph feasible");let mask=full,p=compile(g);for(;;){let found=false;for(let i=0;i<g.edges.length;i++)if(mask&(1<<i)){const m=mask^(1<<i),h=subgraph(g,m);if(!equal(signature(h),ref))continue;const q=compile(h);if(score(q)<=score(p)){mask=m;p=q;found=true;break}}if(!found)break}check(score(best)<=score(p)&&score(p)<=score(compile(g)),"optimization dominance");return {best,bestMask,greedy:p,greedyMask:mask,equiv,examined:full+1}}

function rng(seed){let x=seed>>>0;return n=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x>>>8)%n}}

function graph(n,seed){const r=rng(seed),inputs=2+r(4);const nodes=seq(n).map(()=>{const width=1+r(4),period=1+r(3);return {width,period,phase:r(period),local:seq(width).map(()=>r(2**inputs))}}),edges=[];for(let j=1;j<n;j++)for(let i=0;i<j;i++)if(i===j-1||r(4)===0)edges.push({from:i,to:j,rows:seq(nodes[j].width).map(()=>r(2**nodes[i].width))});const outputs=[{node:n-1,rows:seq(1+r(3)).map(()=>r(2**nodes[n-1].width))}];if(n>=4)outputs.push({node:n-2,rows:[r(2**nodes[n-2].width)]});return {inputs,nodes,edges,outputs}}

function fixtures(){const s=(local)=>({width:1,local:[local],period:1,phase:0});const es=[{from:0,to:1,rows:[1]},{from:0,to:2,rows:[1]},{from:1,to:3,rows:[1]},{from:2,to:3,rows:[1]}];return [{name:"zero diamond",g:{inputs:1,nodes:[s(1),s(0),s(0),s(0)],edges:es,outputs:[{node:3,rows:[1]}]}},{name:"nonzero diamond",g:{inputs:2,nodes:[s(1),s(0),s(0),s(2)],edges:es,outputs:[{node:3,rows:[1]}]}},{name:"correlated coordinates",g:{inputs:2,nodes:[{width:3,local:[1,1,2],period:1,phase:0},{width:2,local:[0,0],period:1,phase:0}],edges:[{from:0,to:1,rows:[1,2]}],outputs:[{node:1,rows:[1,2]}]}}]}

function pebbleSpec(widths,preds,costs,goal){const n=widths.length;check(n>0&&n<=10&&preds.length===n&&costs.length===n&&valid(goal,2**n)&&widths.every(x=>Number.isInteger(x)&&x>0)&&costs.every(x=>Number.isInteger(x)&&x>0)&&preds.every((m,i)=>valid(m,2**i)),"pebble spec");return {widths,preds,costs,goal}}

function memory(s){return seq(2**s.widths.length).map(m=>sum(s.widths.filter((_,i)=>m&(1<<i))))}

function transitions(s,mem,B,m){const out=[];for(let i=0;i<s.widths.length;i++){const bit=1<<i;if(m&bit)out.push({next:m^bit,cost:0,action:{drop:i}});else if((m&s.preds[i])===s.preds[i]&&mem[m|bit]<=B)out.push({next:m|bit,cost:s.costs[i],action:{compute:i}})}return out}

function solvePebble(s,B){const mem=memory(s),N=mem.length,dist=Array(N).fill(Infinity),done=Array(N).fill(false),prev=Array(N).fill(null);dist[0]=0;let goal=-1,expanded=0;for(;;){let v=-1;for(let m=0;m<N;m++)if(!done[m]&&Number.isFinite(dist[m])&&(v<0||dist[m]<dist[v]))v=m;if(v<0)break;done[v]=true;expanded++;if((v&s.goal)===s.goal){goal=v;break}for(const e of transitions(s,mem,B,v))if(dist[v]+e.cost<dist[e.next]){dist[e.next]=dist[v]+e.cost;prev[e.next]={from:v,action:e.action}}}if(goal<0)return {cost:null,plan:null,expanded};const plan=[];for(let m=goal;m;m=prev[m].from)plan.push(prev[m].action);return {cost:dist[goal],plan:plan.reverse(),expanded}}

function bellman(s,B){const mem=memory(s),N=mem.length;let d=Array(N).fill(Infinity);d[0]=0;let rounds=0;for(let k=0;k<N-1;k++){const nd=d.slice();for(let m=0;m<N;m++)if(Number.isFinite(d[m]))for(const e of transitions(s,mem,B,m))nd[e.next]=Math.min(nd[e.next],d[m]+e.cost);rounds++;if(equal(nd,d))break;d=nd}let v=Infinity;for(let m=0;m<N;m++)if((m&s.goal)===s.goal)v=Math.min(v,d[m]);return {cost:Number.isFinite(v)?v:null,rounds}}

function oneShot(s,B){const mem=memory(s),cache=new Map();function f(m,ever){if((m&s.goal)===s.goal)return 0;const k=m+":"+ever;if(cache.has(k))return cache.get(k);let best=Infinity;for(const e of transitions(s,mem,B,m)){const v=e.action.compute;if(v!==undefined&&(ever&(1<<v)))continue;const n=v===undefined?ever:ever|(1<<v);best=Math.min(best,e.cost+f(e.next,n))}cache.set(k,best);return best}const v=f(0,0);return Number.isFinite(v)?v:null}

function replay(s,B,plan){let m=0,cost=0,peak=0,compute=0,ever=0,recompute=0;const mem=memory(s);for(const a of plan){const e=transitions(s,mem,B,m).find(e=>equal(e.action,a));check(e,"invalid schedule");m=e.next;cost+=e.cost;peak=Math.max(peak,mem[m]);if(a.compute!==undefined){compute++;const b=1<<a.compute;if(ever&b)recompute++;ever|=b}}check((m&s.goal)===s.goal,"missing goal");return {cost,peak,compute,recompute}}

function dependencyClosure(s){let need=s.goal;for(let i=s.widths.length-1;i>=0;i--)if(need&(1<<i))need|=s.preds[i];return need}

function pebbleCampaign(){const witness=pebbleSpec([2,1,3,1,1],[0,1,2,4,9],[1,1,1,1,1],16),specs=[{name:"recompute bottleneck",s:witness}];for(let n=4;n<=7;n++)for(let j=0;j<12;j++){const r=rng(1000*n+j),widths=seq(n).map(()=>1+r(3)),costs=seq(n).map(()=>1+r(5)),preds=seq(n).map(i=>i?((1<<(i-1))|r(2**i)):0);specs.push({name:n+"-"+j,s:pebbleSpec(widths,preds,costs,1<<(n-1))})}
let cases=0,feasible=0,oneShotFeasible=0,onlyRecompute=0,expanded=0,relaxRounds=0,recomputePlans=0,monotoneChecks=0,fullCostChecks=0;const examples=[],curves=[];for(const {name,s} of specs){let last=null;const row=[];for(let B=1;B<=sum(s.widths);B++){const a=solvePebble(s,B),b=bellman(s,B),o=oneShot(s,B);check(a.cost===b.cost,"independent shortest path");if(last!==null)check(a.cost!==null&&a.cost<=last,"memory monotonicity");if(B>1)monotoneChecks++;last=a.cost;expanded+=a.expanded;relaxRounds+=b.rounds;cases++;if(o!==null){oneShotFeasible++;check(a.cost!==null&&a.cost<=o,"one shot dominance")}if(a.cost!==null){feasible++;const r=replay(s,B,a.plan);check(r.cost===a.cost&&r.peak<=B,"plan receipt");if(r.recompute)recomputePlans++;if(o===null){onlyRecompute++;if(examples.length<5)examples.push({name,s,B,cost:a.cost,oneShot:o,plan:a.plan,...r})}}if(B===sum(s.widths)){const need=dependencyClosure(s),lower=sum(s.costs.filter((_,i)=>need&(1<<i)));check(a.cost===lower&&o===lower,"unlimited compute optimum");fullCostChecks++}if(name==="recompute bottleneck")row.push({B,optimal:a.cost,oneShot:o,plan:B===4?a.plan:undefined})}if(name==="recompute bottleneck")curves.push({name,s,row})}
const v=curves[0].row.find(x=>x.B===4);check(v.optimal===6&&v.oneShot===null,"recompute witness");return {graphs:specs.length,cases,feasible,oneShotFeasible,onlyRecompute,expanded,relaxRounds,recomputePlans,monotoneChecks,fullCostChecks,examples,curves}}

function campaign(){const fs=fixtures(),all=[...fs];for(let n=3;n<=6;n++)for(let i=0;i<60;i++)all.push({name:"random-"+n+"-"+i,g:graph(n,10000*n+i+1)});const t={graphs:all.length,assignments:0,invariants:0,rankChecks:0,localWire:0,reachableWire:0,localState:0,reachableState:0,localTicks:0,reachableTicks:0,strictWire:0,strictState:0,strictObjective:0,reachableZero:0,deleteCases:0,subsets:0,equivalentSubsets:0,deleteBetter:0,greedyMiss:0,deleteBaseCost:0,deleteOptimalCost:0,deleteGreedyCost:0,deleteAssignments:0};const examples=[];for(let i=0;i<all.length;i++){const {name,g}=all[i],a=compile(g,false),b=compile(g,true),u=audit(g,a),v=audit(g,b);t.assignments+=v.assignments;t.invariants+=u.invariants+v.invariants;t.rankChecks+=a.rankChecks+b.rankChecks;for(const [k,l] of [["Wire","wire"],["State","state"],["Ticks","ticks"]]){t["local"+k]+=a.resources[l];t["reachable"+k]+=b.resources[l]}if(b.resources.wire<a.resources.wire)t.strictWire++;if(b.resources.state<a.resources.state)t.strictState++;if(score(b)<score(a))t.strictObjective++;if(!b.resources.nodes)t.reachableZero++;
let d=null;if(i<fs.length||(g.nodes.length<=5&&(i-fs.length)%60<20)){d=exactDelete(g);t.deleteCases++;t.subsets+=d.examined;t.equivalentSubsets+=d.equiv;t.deleteBaseCost+=score(b);t.deleteOptimalCost+=score(d.best);t.deleteGreedyCost+=score(d.greedy);if(score(d.best)<score(b))t.deleteBetter++;if(score(d.best)<score(d.greedy))t.greedyMiss++;t.deleteAssignments+=audit(subgraph(g,d.bestMask),d.best,g).assignments}
if(i<fs.length)examples.push({name,g,local:a.resources,reachable:b.resources,output:signature(g),deletion:{mask:d.bestMask,resources:d.best.resources,greedyMask:d.greedyMask,greedy:d.greedy.resources,equivalent:d.equiv},program:b})}
check(examples[0].reachable.wire===0&&examples[0].local.wire===4,"zero diamond");check(examples[1].reachable.wire===4&&examples[1].deletion.resources.wire===0,"joint cancellation");return {semantic:t,examples,pebble:pebbleCampaign()}}

export {compile,execute,globalMaps,signature,exactDelete,pebbleSpec,solvePebble,oneShot,replay,campaign};
const [cmd,...args]=process.argv.slice(2);const read=p=>JSON.parse(readFileSync(p,'utf8'));if(cmd==='--check'){const actual=campaign(),expected=JSON.parse(readFileSync(new URL('./report.json',import.meta.url),'utf8'));check(equal(actual,expected),'receipt mismatch');console.log(JSON.stringify({semantic:actual.semantic,pebble:Object.fromEntries(Object.entries(actual.pebble).filter(([k])=>!['examples','curves'].includes(k)))},null,2))}else if(cmd==='--compile'){writeFileSync(args[1],JSON.stringify(compile(read(args[0])),null,2)+'\n')}else if(cmd==='--delete'){const g=read(args[0]);graphOK(g);const d=exactDelete(g);audit(subgraph(g,d.bestMask),d.best,g);writeFileSync(args[1],JSON.stringify(d,null,2)+'\n')}else if(cmd==='--pebble'){const a=read(args[0]),s=pebbleSpec(a.widths,a.preds,a.costs,a.goal),B=Number(args[1]);check(Number.isSafeInteger(B)&&B>=0,'budget');const p=solvePebble(s,B);if(p.plan)replay(s,B,p.plan);console.log(JSON.stringify({...p,oneShot:oneShot(s,B)},null,2))}else if(cmd)throw Error('unknown command');
