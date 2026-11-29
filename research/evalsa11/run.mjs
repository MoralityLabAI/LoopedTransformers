// EVALSA-11 compiler and unified public gym, Node >=20.
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
function check(x,m){if(!x)throw Error(m)}

function seq(n){return Array.from({length:n},(_,i)=>i)}

function sum(a){return a.reduce((x,y)=>x+y,0)}

function pop(x){let n=0;while(x){x&=x-1;n++}return n}

function parity(x){return pop(x)&1}

function validInt(x,min,max){return Number.isInteger(x)&&x>=min&&x<=max}

function canon(x){if(Array.isArray(x))return x.map(canon);if(x&&typeof x==="object")return Object.fromEntries(Object.keys(x).sort().map(k=>[k,canon(x[k])]));return x}

function eq(a,b){return JSON.stringify(canon(a))===JSON.stringify(canon(b))}

function edgeKey(e){return [...e].sort((a,b)=>a-b).join(":")}

function maskOf(xs){return xs.reduce((s,i)=>s|(1<<i),0)}

function linear(basis,code){let x=0;for(let j=0;j<basis.length;j++)if(code&(1<<j))x^=basis[j];return x}

function coord(basis,value){for(let x=0;x<2**basis.length;x++)if(linear(basis,x)===value)return x;return -1}

function basisOf(columns){const b=[];for(const x of columns)if(coord(b,x)<0)b.push(x);return b}

function compile(input,witness){
 const {vertices:n,root,constraintEdges:E,communicationEdges:C,targetRows:T,budget,weights}=input;
 check(validInt(n,1,16)&&validInt(root,0,n-1),"vertex/root");
 check(Array.isArray(E)&&E.length>=1&&E.length<=16&&Array.isArray(C)&&C.length>=E.length&&C.length<=120,"graph size");
 for(const e of [...E,...C])check(Array.isArray(e)&&e.length===2&&e.every(v=>validInt(v,0,n-1))&&e[0]!==e[1],"invalid edge");
 check(new Set(C.map(edgeKey)).size===C.length&&E.every((e,j)=>edgeKey(e)===edgeKey(C[j])),"communication graph contract");
 check(Array.isArray(T)&&T.length>=1&&T.length<=8,"target count");
 for(const row of T)check(Array.isArray(row)&&row.length>0&&row.every(j=>validInt(j,0,E.length-1))&&new Set(row).size===row.length,"invalid target");
 const rows=T.map(maskOf),cols=E.map((_,j)=>rows.reduce((v,row,i)=>v|(((row>>j)&1)<<i),0));
 const ids=witness.treeEdges,owners=witness.owners;check(Array.isArray(ids)&&new Set(ids).size===ids.length&&ids.every(j=>validInt(j,0,C.length-1)),"tree ids");
 check(Array.isArray(owners)&&owners.length===E.length,"owner count");
 const adj=seq(n).map(()=>[]),active=new Set([root]);for(const j of ids){const [u,v]=C[j];active.add(u);active.add(v);adj[u].push([v,j]);adj[v].push([u,j])}
 check(ids.length===active.size-1,"tree edge count");
 const order=[root],parent=Array(n).fill(-2),via=Array(n).fill(-1),children=seq(n).map(()=>[]);parent[root]=-1;
 for(let i=0;i<order.length;i++){const u=order[i];for(const [v,j] of adj[u])if(parent[v]===-2){parent[v]=u;via[v]=j;children[u].push(v);order.push(v)}}
 check(order.length===active.size,"disconnected tree");
 const own=seq(n).map(()=>[]);for(let j=0;j<E.length;j++){const u=owners[j];if(cols[j]===0){check(u===-1,"inactive owner");continue}check(E[j].includes(u)&&active.has(u),"ownership");own[u].push(j)}
 const bases=seq(n).map(()=>[]),heights=Array(n).fill(0),sub=Array(n).fill(0);
 for(const u of [...order].reverse()){children[u].sort((a,b)=>a-b);sub[u]=maskOf(own[u]);for(const v of children[u]){sub[u]|=sub[v];heights[u]=Math.max(heights[u],heights[v]+1)}bases[u]=basisOf([...own[u].map(j=>cols[j]),...children[u].flatMap(v=>bases[v])]);check(u===root||bases[u].length>0,"inactive subtree");check(bases[u].length===basisOf(cols.filter((_,j)=>sub[u]&(1<<j))).length,"basis rank")}
 check(sub[root]===maskOf(seq(E.length).filter(j=>cols[j])),"missing gain");
 const nodes=[...order].sort((a,b)=>a-b).map(u=>({id:u,basis:bases[u],width:bases[u].length,inject:own[u].map(j=>({input:j,code:coord(bases[u],cols[j])}))}));
 const sends=order.filter(u=>u!==root).map(u=>({round:heights[u]+2,from:u,to:parent[u],edge:via[u],width:bases[u].length,map:bases[u].map(c=>coord(bases[parent[u]],c))})).sort((a,b)=>a.round-b.round||a.from-b.from);
 check(nodes.every(v=>v.inject.every(j=>j.code>=0))&&sends.every(s=>s.map.every(x=>x>=0)),"invalid coordinates");
 const resources={depth:heights[root]+1,bits:sum(sends.map(s=>s.width)),links:sends.length,shortcuts:sends.filter(s=>s.edge>=E.length).length,peakWidth:Math.max(0,...sends.map(s=>s.width))};
 for(const k of ["depth","shortcuts","peakWidth"]){check(budget[k]===null||validInt(budget[k],0,1000000),"budget value");check(budget[k]===null||resources[k]<=budget[k],"budget exceeded")}
 for(const k of Object.keys(resources))check(validInt(weights[k],0,1000000),"tariff");
 const cost=sum(Object.keys(resources).map(k=>resources[k]*weights[k]));
 return {schema:"evalsa11.tree_program.v1",root,inputCount:E.length,targetCount:T.length,treeEdges:[...ids].sort((a,b)=>a-b),owners:[...owners],nodes,sends,resources,cost,accumulatorBits:sum(nodes.map(n=>n.width)),xorUpdatesUpperBound:sum(nodes.flatMap(n=>n.inject.map(i=>pop(i.code))))+sum(sends.flatMap(s=>s.map.map(pop)))+sum(bases[root].map(pop))};
}

function run(program,x){check(validInt(x,0,2**program.inputCount-1),"input outside domain");const regs=new Map(program.nodes.map(n=>[n.id,0]));for(const n of program.nodes)for(const i of n.inject)if(x&(1<<i.input))regs.set(n.id,regs.get(n.id)^i.code);let bits=0,visits=1;const sent=new Set();for(let t=2;t<=program.resources.depth;t++){const old=new Map(regs);for(const s of program.sends.filter(s=>s.round===t)){check(!sent.has(s.from),"duplicate send");check(program.sends.filter(v=>v.to===s.from).every(v=>sent.has(v.from)&&v.round<t),"send before dependencies");const code=old.get(s.from);check(validInt(code,0,2**s.width-1),"payload overflow");regs.set(s.to,regs.get(s.to)^linear(s.map,code));sent.add(s.from);bits+=s.width}visits++}check(sent.size===program.sends.length&&bits===program.resources.bits,"send ledger");for(const n of program.nodes)check(validInt(regs.get(n.id),0,2**n.width-1),"accumulator overflow");const root=program.nodes.find(n=>n.id===program.root);return {output:linear(root.basis,regs.get(root.id)),visits,bits}}

function verify(input,program){const expected=compile(input,program);check(eq(program,expected),"program changed from certified compilation");const target=input.targetRows.map(maskOf);let checks=0;for(let j=0;j<=program.inputCount;j++){const x=j===program.inputCount?0:1<<j;const z=target.reduce((s,row,i)=>s|(parity(row&x)<<i),0);check(run(program,x).output===z,"basis input replay");checks++}return checks}

function namespace(s,id){return s+":"+id}

function graphSplit(n){return n<=5?"train":n===6||n===8||n===9?"dev":"test"}

function rootGroup(s,t){const i=t.input;if(s==="topology"||s==="synthesis")return "graph-size:"+(i.n??i.vertices);if(t.family==="capacity")return "capacity:"+i.n;if(i.maps)return "machine:"+JSON.stringify(canon({maps:i.maps,q:i.q}));if(t.family==="conflict")return "conflict:"+JSON.stringify(i.rows);throw Error("unknown family")}

function familyPrompt(t){const f=t.family;if(t.suite==="topology")return "Initial support is empty. I injects incident edge gains and carries; L carries and reads previous local neighbor supports; G unions every previous node support; B injects and reads previous local neighbors in one simultaneous visit. Execute left to right. Constraint edges also define communication. Return answer {visibleEdgeIndices (ascending),visibleCycleRank,parityIdentifiable}. Derive the support and cycle rank. Indices zero-based.";if(t.suite==="synthesis")return "Select a rooted connected acyclic subset of communication edges and assign each nonzero target column to exactly one selected incident endpoint. Zero column owner=-1. First constraintEdges.length communication edges are local, rest shortcuts. One injection visit, then one upward message per nonroot; depth=1+tree height. Message width=GF(2) rank of target columns owned in sender subtree. No inactive nonroot subtree. Resources: depth,bits=sum cut widths,links,shortcuts,peakWidth=max cut width. Respect upper budgets (null=unbounded); minimize weighted sum. Return feasible boolean; if true include treeEdges (indices),owners,resources,cost. If false include an infeasibility proof in explanation. Prove optimality inside this finite grammar.";const pre="Map arrays list destinations by state index. Word AB executes A then B. Words searched by increasing length then lexicographic order A,B,C. Empty word allowed. Null is absent witness or undefined partial response. ";
 if(f==="capacity")return "n independent binary facts, no later access. Mode all=arbitrary indexed query, parity=sum mod 2, weight=sum, first=first bit, adjacent_xor=vector of adjacent XORs. Return answer {classes,bits} for exact response classes and minimum fixed bits. Prove minimality.";
 if(f==="conflict")return "Rows of partial response vectors, null undefined. Two rows conflict if both define different values at some coordinate. Return answer {colors,bits} for chromatic number and minimum fixed bits. Give a coloring and lower bound.";
 if(f==="quotient")return pre+"Return answer {partition,classes,witness}: partition states by all q outputs after words of length <= depth, class numbers by first state occurrence; first distinguishing suffix for the given pair or null.";
 if(f==="schedule")return pre+"Return answer {classes,witness}: count equivalence classes of distinct permutations of multiset under all suffixes length <= depth and all initial states. For u vs v return first suffix then lowest state, witness {suffix,state,left,right} or null.";
 if(f==="commutator")return pre+"Return answer {left_state,right_state,current_gap,future_gap,first_witness}: compare a+b and b+a from x, absolute readout gap before and after indicated suffix, first distinguishing suffix of length <=3 or null.";
 throw Error("unknown family");
}

function packet(t){return {id:t.id,suite:t.suite,split:t.split,root_group:t.root_group,prompt:"Solve this exact finite problem. Return a single JSON object with id=\""+t.id+"\", the requested answer fields, and explanation containing a derivation, checked intermediate steps, and the applicable assumptions. "+familyPrompt(t)+"\nINPUT:\n"+JSON.stringify(t.input)}}

function load(raw,manifest){const out=[],keys={};for(const suite of ["core","topology","synthesis"]){const mt=manifest.find(x=>x.suite===suite&&x.path.endsWith("/tasks.json")),mk=manifest.find(x=>x.suite===suite&&x.path.endsWith("/answer_key.json"));const ts=JSON.parse(raw[mt.local]),ks=JSON.parse(raw[mk.local]);check(ts.length===ks.length&&new Set(ks.map(k=>k.id)).size===ks.length,"key coverage");const km=new Map(ks.map(k=>[k.id,k]));for(const t of ts){const id=namespace(suite,t.id),k=km.get(t.id);check(k&&!keys[id],"duplicate or missing");const split=suite==="core"?t.split:graphSplit(t.input.n??t.input.vertices);out.push({...t,id,source_id:t.id,suite,source_split:t.split,split,root_group:rootGroup(suite,t),source_commit:mt.ref,source_blob:mt.blob});keys[id]=k}}const splits=new Map();for(const t of out){check(!splits.has(t.root_group)||splits.get(t.root_group)===t.split,"root crosses splits");splits.set(t.root_group,t.split)}return {tasks:out,keys}}

function score(t,k,response){const explanation_present=typeof response?.explanation==="string"&&response.explanation.trim().length>0;if(response?.id!==t.id)return {exact:false,explanation_present,reason:"wrong id"};if(t.suite!=="synthesis")return {exact:eq(response.answer,k.answer),explanation_present};if(response.feasible===false)return {exact:k.feasible===false,explanation_present};if(response.feasible!==true||!k.feasible)return {exact:false,explanation_present,reason:"feasibility"};try{const p=compile(t.input,response);return {exact:p.cost===k.design.cost&&response.cost===p.cost&&eq(response.resources,p.resources),explanation_present,resources:p.resources,cost:p.cost}}catch(e){return {exact:false,explanation_present,reason:String(e.message)}}}

function positive(t,k){if(t.suite!=="synthesis")return {id:t.id,answer:k.answer,explanation:"self-check"};if(!k.feasible)return {id:t.id,feasible:false,explanation:"self-check"};const d=k.design;return {id:t.id,feasible:true,treeEdges:d.treeEdges,owners:d.owners,resources:Object.fromEntries(["depth","bits","links","shortcuts","peakWidth"].map(k=>[k,d[k]])),cost:d.cost,explanation:"self-check"}}

function audit(raw,manifest){const {tasks,keys}=load(raw,manifest);let programs=0,assignments=0,basisChecks=0,negativePrograms=0,scorerChecks=0,splitChanges=0,totalAcc=0,totalWire=0,totalXor=0,example=null;const splitCounts={},suiteCounts={},roots=new Set();for(const t of tasks){roots.add(t.root_group);splitCounts[t.split]=(splitCounts[t.split]||0)+1;suiteCounts[t.suite]=(suiteCounts[t.suite]||0)+1;if(t.split!==t.source_split)splitChanges++;const k=keys[t.id],r=positive(t,k);check(score(t,k,r).exact,"positive score");check(!score(t,k,{id:"wrong"}).exact,"negative id");if(t.suite!=="synthesis")check(!score(t,k,{id:t.id,answer:null}).exact,"negative answer");else check(!score(t,k,{id:t.id,feasible:!k.feasible}).exact,"negative feasibility");scorerChecks+=3;const p=packet(t);check(!("answer" in p)&&!p.prompt.includes("answer_key.json"),"packet key field");if(t.suite!=="synthesis"||!k.feasible)continue;const prog=compile(t.input,k.design);check(eq(prog.resources,r.resources)&&prog.cost===k.design.cost,"resource witness mismatch");basisChecks+=verify(t.input,prog);for(let x=0;x<2**prog.inputCount;x++){const z=t.input.targetRows.reduce((s,row,i)=>s|(parity(maskOf(row)&x)<<i),0),a=run(prog,x);check(a.output===z&&a.bits===prog.resources.bits&&a.visits===prog.resources.depth,"exhaustive program replay");assignments++}for(const mutate of [p=>p.cost++,p=>p.resources.bits++,p=>p.owners[0]=99,p=>p.nodes[0].width++,p=>p.sends[0].round++,p=>p.sends[0].map[0]^=1]){const bad=JSON.parse(JSON.stringify(prog));mutate(bad);let rejected=false;try{verify(t.input,bad)}catch(e){rejected=true}check(rejected,"tampered program accepted");negativePrograms++}programs++;totalAcc+=prog.accumulatorBits;totalWire+=prog.resources.bits;totalXor+=prog.xorUpdatesUpperBound;if(t.id==="synthesis:cycle-7-r0-all-balanced")example={id:t.id,input:t.input,program:prog}}return {tasks:tasks.length,suiteCounts,splitCounts,rootGroups:roots.size,splitChanges,programs,assignments,basisChecks,negativePrograms,scorerChecks,totalAccumulatorBits:totalAcc,totalPayloadBits:totalWire,totalXorUpdatesUpperBound:totalXor,example}}

export {compile,run,verify,score,load,packet};
function hash(s){return createHash('sha256').update(s).digest('hex')}
function digest(r){return hash(JSON.stringify(canon(r)))}
function loadFiles(){const manifest=JSON.parse(readFileSync(new URL('./manifest.json',import.meta.url),'utf8')),raw={};for(const m of manifest){const buf=readFileSync(new URL(m.local,import.meta.url));const got=createHash('sha1').update('blob '+buf.length+'\0').update(buf).digest('hex');check(got===m.blob,'source blob mismatch '+m.local);raw[m.local]=buf.toString('utf8')}return {raw,manifest,...load(raw,manifest)}}
function read(p){return JSON.parse(readFileSync(p,'utf8'))}
function write(p,rows){writeFileSync(p,rows.map(x=>JSON.stringify(x)).join('\n')+'\n')}
function responses(path,tasks){const a=read(path);check(Array.isArray(a),'responses must be JSON array');const ids=new Set(),map=new Map(tasks.map(t=>[t.id,t]));return a.map(r=>{check(r&&typeof r==='object'&&map.has(r.id)&&!ids.has(r.id),'unknown or duplicate response');ids.add(r.id);return [map.get(r.id),r]})}
function exportTrain(tasks,keys,responseRows,reviews){check(Array.isArray(reviews),'review array');const rm=new Map();for(const x of reviews){check(x&&typeof x.id==='string'&&!rm.has(x.id),'duplicate review');rm.set(x.id,x)}const approved=[];for(const [t,r] of responseRows){const v=rm.get(t.id);if(!v||v.approved!==true)continue;check(t.split==='train','approved nontrain root '+t.id);const s=score(t,keys[t.id],r);check(s.exact&&s.explanation_present,'invalid approved response '+t.id);check(v.response_sha256===digest(r)&&typeof v.reviewer==='string'&&v.reviewer.trim(),'review provenance '+t.id);approved.push({schema:'evalsa11.verified_teacher.v1',id:t.id,split:t.split,root_group:t.root_group,suite:t.suite,source_id:t.source_id,source_commit:t.source_commit,source_blob:t.source_blob,prompt:packet(t).prompt,completion:JSON.stringify(r),response_sha256:digest(r),reviewer:v.reviewer})}return approved}
const [cmd,...args]=process.argv.slice(2);
if(cmd){const {raw,manifest,tasks,keys}=loadFiles();const byId=new Map(tasks.map(t=>[t.id,t]));if(cmd==='--check'){const got=audit(raw,manifest),old=JSON.parse(readFileSync(new URL('./report.json',import.meta.url),'utf8'));check(eq(got,old),'receipt mismatch');const train=tasks.find(t=>t.split==='train'),test=tasks.find(t=>t.split==='test');const rt=positive(train,keys[train.id]),rx=positive(test,keys[test.id]);const review=(t,r)=>({id:t.id,approved:true,response_sha256:digest(r),reviewer:'self-test'});check(exportTrain(tasks,keys,[[train,rt]],[review(train,rt)]).length===1,'train export');for(const [t,r,v] of [[test,rx,review(test,rx)],[train,rt,{...review(train,rt),response_sha256:'bad'}],[train,{...rt,explanation:''},review(train,{...rt,explanation:''})]]){let rejected=false;try{exportTrain(tasks,keys,[[t,r]],[v])}catch(e){rejected=true}check(rejected,'invalid export accepted')}const {example,...summary}=got;console.log(JSON.stringify(summary,null,2))}else if(cmd==='--packets'){const [split,out]=args;check(['train','dev','test'].includes(split)&&out,'usage --packets SPLIT OUT');write(out,tasks.filter(t=>t.split===split).map(packet));}else if(cmd==='--score'){const rows=responses(args[0],tasks);console.log(JSON.stringify(rows.map(([t,r])=>({id:t.id,suite:t.suite,split:t.split,root_group:t.root_group,response_sha256:digest(r),...score(t,keys[t.id],r)})),null,2))}else if(cmd==='--export-train'){const rows=responses(args[0],tasks),approved=exportTrain(tasks,keys,rows,read(args[1]));write(args[2],approved);console.log(JSON.stringify({exported:approved.length,sha256:hash(readFileSync(args[2],'utf8'))}));}else if(cmd==='--compile'||cmd==='--compile-response'){const t=byId.get(args[0]);check(t?.suite==='synthesis','synthesis task id required');const w=cmd==='--compile'?keys[t.id].design:read(args[1]);check(w,'infeasible canonical task');if(cmd==='--compile-response')check(w.id===t.id&&w.feasible===true,'response id/feasibility');const p=compile(t.input,w);verify(t.input,p);writeFileSync(args[cmd==='--compile'?1:2],JSON.stringify(p,null,2)+'\n')}else if(cmd==='--run'){const t=byId.get(args[0]);check(t?.suite==='synthesis','synthesis task id required');const p=read(args[1]);verify(t.input,p);console.log(JSON.stringify(run(p,Number(args[2])),null,2))}else throw Error('unknown command')}
