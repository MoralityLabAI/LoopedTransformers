// EVALSA-13 scheduled linear DAG reference. Node >=20.
import {readFileSync,writeFileSync} from 'node:fs';
function seq(n){return Array.from({length:n},(_,i)=>i)}

function check(p,m){if(!p)throw Error(m)}

function sum(xs){return xs.reduce((a,b)=>a+b,0)}

function pop(x){let n=0;while(x){x&=x-1;n++}return n}

function parity(x){return pop(x)&1}

function xor(xs){return xs.reduce((a,b)=>a^b,0)}

function lin(rows,x){return rows.reduce((s,r,j)=>s|(parity(r&x)<<j),0)}

function comb(rows,c){return xor(rows.filter((_,j)=>c&(1<<j)))}

function coord(rows,x){for(let j=0;j<2**rows.length;j++)if(comb(rows,j)===x)return j;return -1}

function basis(rows){const b=[];for(const r of rows)if(coord(b,r)<0)b.push(r);return b}

function gaussian(rows,w){const piv=Array(w).fill(0);let rank=0;for(let r of rows)for(let j=w-1;j>=0;j--)if(r&(1<<j)){if(piv[j])r^=piv[j];else{piv[j]=r;rank++;break}}return rank}

function compose(D,A){return D.map(r=>comb(A,r))}

function eq(a,b){return JSON.stringify(a)===JSON.stringify(b)}

function valid(x,n){return Number.isInteger(x)&&x>=0&&x<n}

function matrixOK(rows,h,w){return Array.isArray(rows)&&rows.length===h&&rows.every(x=>valid(x,2**w))}

function validate(g){check(valid(g.inputs,9)&&g.inputs>0&&Array.isArray(g.nodes)&&g.nodes.length>0&&g.nodes.length<=16,"input/node count");const n=g.nodes.length;for(const v of g.nodes){check(valid(v.width,9)&&v.width>0&&matrixOK(v.local,v.width,g.inputs),"node local matrix");check(valid(v.period,9)&&v.period>0&&valid(v.phase,v.period),"clock")}const used=new Set();for(const e of g.edges){check(valid(e.from,n)&&valid(e.to,n)&&e.from<e.to,"non-topological edge");check(!used.has(e.from+":"+e.to),"parallel edge");used.add(e.from+":"+e.to);check(matrixOK(e.rows,g.nodes[e.to].width,g.nodes[e.from].width),"edge matrix")}check(Array.isArray(g.outputs)&&g.outputs.length>0&&g.outputs.length<=16,"outputs");for(const o of g.outputs){check(valid(o.node,n)&&Array.isArray(o.rows)&&o.rows.length>0&&o.rows.length<=8&&matrixOK(o.rows,o.rows.length,g.nodes[o.node].width),"output map")}}

function nextTick(start,period,phase){return start+((phase-start%period+period)%period)}

function clockSchedule(g,active,edges){const ts=Array(g.nodes.length).fill(0);for(let j=0;j<g.nodes.length;j++)if(active[j]){const deps=edges.filter(e=>e.to===j);const earliest=1+Math.max(0,...deps.map(e=>ts[e.from]));const v=g.nodes[j];ts[j]=nextTick(earliest,v.period,v.phase)}return ts}

function compile(g){validate(g);const n=g.nodes.length;const D=seq(n).map(()=>[]),edges=[];let rankChecks=0;for(let j=n-1;j>=0;j--){const req=g.outputs.filter(o=>o.node===j).flatMap(o=>o.rows);for(const e of g.edges.filter(e=>e.from===j)){const need=compose(D[e.to],e.rows),M=basis(need);check(M.length===gaussian(need,g.nodes[j].width),"edge rank");rankChecks++;if(M.length)edges.push({from:j,to:e.to,rows:M,decode:need.map(r=>coord(M,r)),need}) ;req.push(...M)}D[j]=basis(req);check(D[j].length===gaussian(req,g.nodes[j].width),"node rank");rankChecks++}
edges.sort((a,b)=>a.from-b.from||a.to-b.to);for(const e of edges){e.encode=e.rows.map(r=>coord(D[e.from],r));check(e.encode.every(r=>r>=0)&&e.decode.every(r=>r>=0),"coordinate representation");check(eq(compose(e.encode,D[e.from]),e.rows)&&eq(compose(e.decode,e.rows),e.need),"edge factorization")}
const active=D.map(b=>b.length>0),times=clockSchedule(g,active,edges),finish=Math.max(0,...times);const outs=g.outputs.map(o=>({node:o.node,rows:o.rows.map(r=>coord(D[o.node],r))}));check(outs.every(o=>o.rows.every(r=>r>=0)),"output factorization");
const nodes=D.map((rows,id)=>({id,rows,width:rows.length,local:compose(rows,g.nodes[id].local),tick:times[id]}));for(const e of edges){e.tick=times[e.to];e.width=e.rows.length}
const last=times.slice();for(const e of edges)last[e.from]=Math.max(last[e.from],e.tick);for(const o of outs)if(active[o.node])last[o.node]=Math.max(last[o.node],finish);
const live=seq(finish+1).map(t=>sum(nodes.filter(v=>v.tick>0&&v.tick<=t&&last[v.id]>t).map(v=>v.width)));
const allTimes=clockSchedule(g,g.nodes.map(()=>true),g.edges);const fullBits=sum(g.edges.map(e=>g.nodes[e.from].width));const activeRawBits=sum(edges.map(e=>g.nodes[e.from].width));const activeFullRank=sum(edges.map(e=>gaussian(g.edges.find(a=>a.from===e.from&&a.to===e.to).rows,g.nodes[e.from].width)));
const resources={ticks:finish,nodes:active.filter(Boolean).length,edges:edges.length,staticBits:sum(nodes.map(v=>v.width)),wireBits:sum(edges.map(e=>e.width)),peakRetainedBits:Math.max(0,...live),retainedBitTicks:sum(live),fullBits,activeRawBits,activeFullRank,rawStaticBits:sum(g.nodes.map(v=>v.width)),rawTicks:Math.max(...allTimes),rankChecks};
return {nodes,edges,outputs:outs,last,resources}}

function raw(g,x){const z=[];for(let j=0;j<g.nodes.length;j++)z.push(lin(g.nodes[j].local,x)^xor(g.edges.filter(e=>e.to===j).map(e=>lin(e.rows,z[e.from]))));return {z,outputs:g.outputs.map(o=>lin(o.rows,z[o.node]))}}

function run(p,x){const q=Array(p.nodes.length).fill(0),ready=new Set();let bits=0,visits=0;for(let t=1;t<=p.resources.ticks;t++){const batch=p.nodes.filter(v=>v.tick===t);const before=q.slice();for(const v of batch){const inc=p.edges.filter(e=>e.to===v.id);check(inc.every(e=>ready.has(e.from)&&p.nodes[e.from].tick<t&&e.tick===t),"clock dependency");let a=lin(v.local,x);for(const e of inc){const code=lin(e.encode,before[e.from]);check(valid(code,2**e.width),"message overflow");a^=lin(e.decode,code);bits+=e.width}check(valid(a,2**v.width),"node overflow");q[v.id]=a;visits++}for(const v of batch)ready.add(v.id)}check(bits===p.resources.wireBits&&visits===p.resources.nodes,"ledger");return {q,outputs:p.outputs.map(o=>lin(o.rows,q[o.node])),bits,visits}}

function verify(g,p){check(eq(p,compile(g)),"noncanonical or changed receipt");return true}

function expandCounts(g,p){const counts=Array(g.nodes.length).fill(0);for(const o of p.outputs)if(p.nodes[o.node].width)counts[o.node]++;for(let i=g.nodes.length-1;i>=0;i--)for(const e of p.edges.filter(e=>e.to===i))counts[e.from]+=counts[i];return {unrolled:sum(counts),shared:p.resources.nodes}}

function rng(seed){let x=seed>>>0;return n=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x>>>8)%n}}

function randomGraph(n,seed){const r=rng(seed),inputs=3+r(4);const nodes=seq(n).map(i=>{const width=1+r(4),period=1+r(3);return {width,period,phase:r(period),local:seq(width).map(()=>r(2**inputs))}});const edges=[];for(let j=1;j<n;j++)for(let i=0;i<j;i++)if(i===j-1||r(4)===0)edges.push({from:i,to:j,rows:seq(nodes[j].width).map(()=>r(2**nodes[i].width))});const outputs=[{node:n-1,rows:seq(1+r(3)).map(()=>r(2**nodes[n-1].width))}];if(n>=4)outputs.push({node:n-2,rows:[r(2**nodes[n-2].width)]});return {inputs,nodes,edges,outputs}}

function controls(){const scalar=(local,period=1,phase=0)=>({width:1,local:[local],period,phase});const diamond={inputs:1,nodes:[scalar(1),scalar(0),scalar(0),scalar(0)],edges:[{from:0,to:1,rows:[1]},{from:0,to:2,rows:[1]},{from:1,to:3,rows:[1]},{from:2,to:3,rows:[1]}],outputs:[{node:3,rows:[1]}]};
const fanout={inputs:3,nodes:[{width:3,local:[1,2,4],period:1,phase:0},{width:2,local:[0,0],period:2,phase:0},{width:2,local:[0,0],period:3,phase:0},{width:2,local:[0,0],period:1,phase:0}],edges:[{from:0,to:1,rows:[1,2]},{from:0,to:2,rows:[1,4]},{from:1,to:3,rows:[1,0]},{from:2,to:3,rows:[0,2]}],outputs:[{node:3,rows:[1,2]},{node:1,rows:[1]}]};
const p=compile(diamond),f=compile(fanout);check(p.resources.wireBits===4&&run(p,0).outputs[0]===0&&run(p,1).outputs[0]===0,"diamond cancel");check(f.nodes[0].width===2&&f.resources.ticks===4,"fanout clock");return [{name:"diamond-cancellation",g:diamond,p},{name:"multiclock-fanout",g:fanout,p:f}]}

function campaign(){const cs=controls(),gs=[...cs.map(c=>c.g)];for(let n=3;n<=7;n++)for(let i=0;i<80;i++)gs.push(randomGraph(n,10000*n+i+1));const totals={graphs:gs.length,assignments:0,nodeInvariants:0,edgeLocalChecks:0,rankChecks:0,tamperRejected:0,wireBits:0,rawBits:0,activeRawBits:0,activeFullRank:0,staticBits:0,rawStaticBits:0,unrolled:0,shared:0,strictCompression:0,strictPrune:0,strictReuse:0,clockDelays:0,zeroOutputs:0};const examples=[];
for(let gi=0;gi<gs.length;gi++){const g=gs[gi],p=compile(g);verify(g,p);const R=p.resources;for(const k of ["wireBits","activeRawBits","activeFullRank","staticBits","rawStaticBits","rankChecks"])totals[k]+=R[k];totals.rawBits+=R.fullBits;check(R.wireBits<=R.activeFullRank&&R.activeFullRank<=R.activeRawBits&&R.staticBits<=R.rawStaticBits,"cost monotonic");if(R.wireBits<R.activeRawBits)totals.strictCompression++;if(R.nodes<g.nodes.length)totals.strictPrune++;if(!R.nodes)totals.zeroOutputs++;
const exp=expandCounts(g,p);totals.unrolled+=exp.unrolled;totals.shared+=exp.shared;if(exp.unrolled>exp.shared)totals.strictReuse++;
const unit=compile({...g,nodes:g.nodes.map(n=>({...n,period:1,phase:0}))});check(unit.resources.ticks<=R.ticks,"clock lower");if(unit.resources.ticks<R.ticks)totals.clockDelays++;
for(const e of p.edges){for(let z=0;z<2**g.nodes[e.from].width;z++){check(lin(e.decode,lin(e.encode,lin(p.nodes[e.from].rows,z)))===lin(e.need,z),"local edge semantic receipt");totals.edgeLocalChecks++}}
for(let x=0;x<2**g.inputs;x++){const a=raw(g,x),b=run(p,x);check(eq(a.outputs,b.outputs),"compiled output");for(const v of p.nodes){check(b.q[v.id]===lin(v.rows,a.z[v.id]),"node projection");totals.nodeInvariants++}totals.assignments++}
for(const mutation of [a=>a.resources.wireBits++,a=>a.nodes[0].tick++,a=>a.outputs[0].rows[0]^=1,...(p.edges.length?[a=>a.edges[0].encode[0]^=1]:[])]){const bad=JSON.parse(JSON.stringify(p));mutation(bad);let fail=false;try{verify(g,bad)}catch(e){fail=true}check(fail,"tamper accepted");totals.tamperRejected++}
if(gi<cs.length)examples.push({name:cs[gi].name,graph:g,program:p,expanded:exp,rawOutput:seq(2**g.inputs).map(x=>raw(g,x).outputs)})}return {totals,examples}}
export {compile,run,raw,verify,campaign};
const [cmd,...args]=process.argv.slice(2);const read=p=>JSON.parse(readFileSync(p,'utf8'));if(cmd==='--check'){const r=campaign(),saved=JSON.parse(readFileSync(new URL('./report.json',import.meta.url),'utf8'));check(eq(r,saved),'receipt mismatch');console.log(JSON.stringify(r.totals,null,2))}else if(cmd==='--compile'){const p=compile(read(args[0]));writeFileSync(args[1],JSON.stringify(p,null,2)+'\n')}else if(cmd==='--run'){const g=read(args[0]),p=read(args[1]);verify(g,p);const x=Number(args[2]);check(valid(x,2**g.inputs),'input out of range');console.log(JSON.stringify(run(p,x),null,2))}else if(cmd)throw Error('unknown command');
