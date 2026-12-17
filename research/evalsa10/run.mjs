// EVALSA-10 fixed-tree linear syndrome architecture synthesis. Node >=20; no dependencies.
import {readFileSync} from 'node:fs';
function seq(n){return Array.from({length:n},(_,i)=>i)}

function check(x,m){if(!x)throw Error(m)}

function pop(x){let n=0;for(;x;x&=x-1)n++;return n}

function sum(a){return a.reduce((s,x)=>s+x,0)}

function parity(x){return pop(x)&1}

function rank(cols,r){const piv=Array(r).fill(0);let k=0;for(let x of cols)for(let j=r-1;j>=0;j--)if(x&(1<<j)){if(piv[j])x^=piv[j];else{piv[j]=x;k++;break}}return k}

function edgeKey(a,b){return [Math.min(a,b),Math.max(a,b)].join(":")}

function graph(kind,n,root){let E=seq(n).map(i=>[i,(i+1)%n]),T=[(1<<n)-1];if(kind==="theta"){E.push([0,2]);T=[3|(1<<n),((1<<n)-1)^3^(1<<n)]}if(kind==="bowtie"){E=[[0,1],[1,2],[2,0],[0,3],...seq(n-4).map(i=>[i+3,i+4]),[n-1,0]];T=[7,((1<<E.length)-1)^7]}const keys=new Set(E.map(([a,b])=>edgeKey(a,b)));const C=[...E,...seq(n).filter(v=>v!==root&&!keys.has(edgeKey(root,v))).map(v=>[root,v])];return {kind,n,root,E,T,C}}

function adjacency(g,edgeIds){const adj=seq(g.n).map(()=>[]);for(const j of edgeIds){const [u,v]=g.C[j];adj[u].push([v,j]);adj[v].push([u,j])}return adj}

function tree(g,ids){const seen=new Set([g.root]);for(const j of ids){if(!Number.isInteger(j)||j<0||j>=g.C.length)return null;const [u,v]=g.C[j];seen.add(u);seen.add(v)}if(new Set(ids).size!==ids.length||ids.length!==seen.size-1)return null;const A=adjacency(g,ids),parent=Array(g.n).fill(-2),via=Array(g.n).fill(-1),dist=Array(g.n).fill(-1),order=[g.root];parent[g.root]=-1;dist[g.root]=0;for(let i=0;i<order.length;i++){const u=order[i];for(const [v,j] of A[u])if(parent[v]===-2){parent[v]=u;via[v]=j;dist[v]=dist[u]+1;order.push(v)}}if(order.length!==seen.size)return null;return {ids:ids.slice().sort((a,b)=>a-b),parent,via,dist,order}}

function trees(g){const out=[];for(let m=0;m<(1<<g.C.length);m++){const t=tree(g,seq(g.C.length).filter(j=>m&(1<<j)));if(t)out.push(t)}return out}

function independentTrees(g){const A=adjacency(g,seq(g.C.length)),vs=seq(g.n).filter(v=>v!==g.root),p=Array(g.n).fill(-2),e=Array(g.n).fill(-1),out=new Set();p[g.root]=-1;function rec(i){if(i===vs.length){for(const u of vs)if(p[u]>=0){let v=u,k=0;while(v!==g.root&&v>=0&&k<=g.n){v=p[v];k++}if(v!==g.root)return}const mask=e.reduce((m,j)=>j<0?m:m|(1<<j),0);out.add(mask);return}const u=vs[i];p[u]=-2;e[u]=-1;rec(i+1);for(const [v,j] of A[u]){p[u]=v;e[u]=j;rec(i+1)}p[u]=-2;e[u]=-1}rec(0);return out}

function columns(g,T){return seq(g.E.length).map(j=>T.reduce((v,t,i)=>v|(((t>>j)&1)<<i),0))}

function spanTables(cols,r){const N=1<<cols.length,rs=Array(N),vals=Array(N);for(let m=0;m<N;m++){const cs=cols.filter((_,j)=>m&(1<<j));rs[m]=rank(cs,r);let s=new Set([0]);for(const c of cs)s=new Set([...s,...[...s].map(x=>x^c)]);vals[m]=[...s].sort((a,b)=>a-b);check(vals[m].length===2**rs[m],"rank vs direct image")}return {rs,vals}}

function vector(d){return [d.depth,d.bits,d.links,d.shortcuts,d.peakWidth]}

function evaluate(g,T,t,owners,tab){const cols=columns(g,T),own=Array(g.n).fill(0),sub=Array(g.n).fill(0);if(owners.length!==g.E.length)return null;for(let j=0;j<g.E.length;j++){const u=owners[j];if(!cols[j]){if(u!==-1)return null;continue}if(!g.E[j].includes(u)||t.dist[u]<0)return null;own[u]|=1<<j;sub[u]|=1<<j}let bits=0,rawBits=0,shortcuts=0,peakWidth=0;for(const u of [...t.order].reverse()){if(u===g.root)continue;const r=tab.rs[sub[u]];if(!r)return null;bits+=r;rawBits+=pop(sub[u]);peakWidth=Math.max(peakWidth,r);if(t.via[u]>=g.E.length)shortcuts++;sub[t.parent[u]]|=sub[u]}const expected=cols.reduce((m,c,j)=>c?m|(1<<j):m,0);check(sub[g.root]===expected,"root support");return {depth:1+Math.max(...t.order.map(u=>t.dist[u])),bits,links:t.ids.length,shortcuts,peakWidth,rawBits,treeEdges:t.ids,owners:owners.slice(),sub,own}}

function dominates(a,b){const x=vector(a),y=vector(b);return x.every((v,i)=>v<=y[i])&&x.some((v,i)=>v<y[i])}

function pareto(ds){return ds.filter(d=>!ds.some(e=>dominates(e,d)))}

function price(d,w){return d.depth*w.depth+d.bits*w.bits+d.links*w.links+d.shortcuts*w.shortcuts+d.peakWidth*w.peakWidth}

function feasible(d,b){return (b.depth===null||d.depth<=b.depth)&&(b.shortcuts===null||d.shortcuts<=b.shortcuts)&&(b.peakWidth===null||d.peakWidth<=b.peakWidth)}

function best(ds,b,w){let out=null;for(const d of ds)if(feasible(d,b)&&(!out||price(d,w)<price(out,w)||(price(d,w)===price(out,w)&&vector(d).join(",")<vector(out).join(","))))out=d;return out}

function enumerate(g,T,ts,tab){const cols=columns(g,T),active=seq(g.E.length).filter(j=>cols[j]),profiles=new Map();let designs=0;for(const t of ts){if(active.some(j=>g.E[j].every(v=>t.dist[v]<0)))continue;const own=Array(g.E.length).fill(-1);function assign(i){if(i===active.length){const d=evaluate(g,T,t,own,tab);if(!d)return;designs++;const key=vector(d).join(",");if(!profiles.has(key))profiles.set(key,d);return}const j=active[i];for(const v of g.E[j])if(t.dist[v]>=0){own[j]=v;assign(i+1)}own[j]=-1}assign(0)}return {designs,profiles:[...profiles.values()]}}

function shortestBaseline(g,T,tab,hub){const ids=seq(hub?g.C.length:g.E.length),A=adjacency(g,ids),p=Array(g.n).fill(-2),via=Array(g.n).fill(-1),dist=Array(g.n).fill(-1),order=[g.root];p[g.root]=-1;dist[g.root]=0;for(let i=0;i<order.length;i++){const u=order[i];for(const [v,j] of A[u])if(p[v]===-2){p[v]=u;dist[v]=dist[u]+1;via[v]=j;order.push(v)}}const own=columns(g,T).map((c,j)=>{if(!c)return -1;const [u,v]=g.E[j];return dist[u]<dist[v]||dist[u]===dist[v]&&u<v?u:v});const used=new Set();for(let u of own)if(u>=0)while(u!==g.root){used.add(via[u]);u=p[u]}const t=tree(g,[...used]);check(t,"baseline tree");const d=evaluate(g,T,t,own,tab);check(d,"baseline admissible");return d}

function simulate(g,T,d,tab){const t=tree(g,d.treeEdges),cols=columns(g,T);let checks=0;for(let x=0;x<(1<<g.E.length);x++){const states=Array(g.n).fill(0);for(let j=0;j<g.E.length;j++)if(d.owners[j]>=0&&(x&(1<<j)))states[d.owners[j]]^=cols[j];for(const u of [...t.order].reverse()){if(u===g.root)continue;const alphabet=tab.vals[d.sub[u]],code=alphabet.indexOf(states[u]);check(code>=0&&code<2**tab.rs[d.sub[u]],"message encode");states[t.parent[u]]^=alphabet[code]}const z=T.reduce((s,m,i)=>s|(parity(m&x)<<i),0);check(states[g.root]===z,"root decode");checks++}return checks}

function brief(d,w){if(!d)return null;const {sub,own,...o}=d;return {...o,cost:price(d,w)}}

function tariff(depth,bits,links,shortcuts,peakWidth=0){return {depth,bits,links,shortcuts,peakWidth}}

function budgets(depth=null,shortcuts=null,peakWidth=null){return {depth,shortcuts,peakWidth}}

function campaign(){const baseW=tariff(4,1,1,3),specs=[{tag:"balanced",w:baseW,b:budgets()},{tag:"fast",w:tariff(8,1,1,2),b:budgets(2)},{tag:"narrow",w:baseW,b:budgets(null,null,1)},{tag:"local-fast",w:baseW,b:budgets(2,0)},{tag:"expensive-shortcuts",w:tariff(2,1,1,8),b:budgets()}];let designCount=0,treeChecks=0,rankChecks=0,simulationChecks=0,caseCount=0,profiles=0,paretoCount=0,improvedLocal=0,improvedBfs=0,depthImproved=0,rawSaved=0,rawTotal=0,commTotal=0,meanCost=0,meanLocal=0,infeasible=0,localFastInfeasible=0,narrowInfeasible=0;const cases=[],tasks=[],keys=[];for(const n of [4,5,6,7])for(const kind of ["cycle","theta","bowtie"]){if(kind==="bowtie"&&n<5)continue;for(const root of [0,n-1]){const g=graph(kind,n,root),ts=trees(g),ind=independentTrees(g);check(ts.length===ind.size&&ts.every(t=>ind.has(t.ids.reduce((m,j)=>m|(1<<j),0))),"independent tree enumeration");treeChecks+=ts.length;const targetOptions=g.T.length===1?[{name:"all",T:g.T}]:[{name:"all",T:g.T},{name:"xor",T:[g.T[0]^g.T[1]]}];for(const {name,T} of targetOptions){const id=kind+"-"+n+"-r"+root+"-"+name,tab=spanTables(columns(g,T),T.length);rankChecks+=tab.rs.length;const en=enumerate(g,T,ts,tab),ds=en.profiles,P=pareto(ds),a=best(ds,budgets(),baseW),local=best(ds,budgets(null,0),baseW),bfs=shortestBaseline(g,T,tab,true),lbfs=shortestBaseline(g,T,tab,false);check(a&&local&&P.length,"feasible baseline");check(price(a,baseW)<=price(local,baseW)&&price(a,baseW)<=price(bfs,baseW)&&price(local,baseW)<=price(lbfs,baseW),"optimal dominates baselines");if(price(a,baseW)<price(local,baseW))improvedLocal++;if(price(a,baseW)<price(bfs,baseW))improvedBfs++;if(a.depth<local.depth)depthImproved++;rawTotal+=a.rawBits;commTotal+=a.bits;if(a.rawBits>a.bits)rawSaved++;meanCost+=price(a,baseW);meanLocal+=price(local,baseW);const sim=new Map();for(const d of P)sim.set(d.treeEdges.join(",")+"|"+d.owners.join(","),d);for(const {tag,w,b} of specs){const opt=best(ds,b,w),op=best(P,b,w);check((opt===null)===(op===null)&&(!opt||price(opt,w)===price(op,w)),"pareto suffices");const taskId=id+"-"+tag,split=n<=5?"train":n===6?"dev":"test";tasks.push({id:taskId,split,input:{vertices:g.n,root:g.root,constraintEdges:g.E,communicationEdges:g.C,targetRows:T.map(m=>seq(g.E.length).filter(j=>m&(1<<j))),budget:b,weights:w}});if(!opt){infeasible++;if(tag==="local-fast")localFastInfeasible++;if(tag==="narrow")narrowInfeasible++;keys.push({id:taskId,feasible:false,cost:null});continue}sim.set(opt.treeEdges.join(",")+"|"+opt.owners.join(","),opt);keys.push({id:taskId,feasible:true,design:brief(opt,w)})}for(const d of sim.values())simulationChecks+=simulate(g,T,d,tab);designCount+=en.designs;profiles+=ds.length;paretoCount+=P.length;caseCount++;cases.push({id,n,root,kind,target:name,targetRank:T.length,treeCandidates:ts.length,designs:en.designs,profiles:ds.length,pareto:P.map(d=>brief(d,baseW)),best:brief(a,baseW),local:brief(local,baseW),hubBfs:brief(bfs,baseW),localBfs:brief(lbfs,baseW)})}}}return {report:{scope:"fixed upward tree, single owner per active input, exact binary linear outputs; no trainable weights",caseCount,treeChecks,designCount,profiles,paretoCount,rankChecks,simulationChecks,improvedLocal,improvedBfs,depthImproved,rawSaved,rawTotal,commTotal,meanCost:Number((meanCost/caseCount).toFixed(6)),meanLocal:Number((meanLocal/caseCount).toFixed(6)),gym:{tasks:tasks.length,infeasible,localFastInfeasible,narrowInfeasible,splits:Object.fromEntries(["train","dev","test"].map(s=>[s,tasks.filter(t=>t.split===s).length]))},cases},tasks,keys}}

function canonical(o){if(Array.isArray(o))return o.map(canonical);if(o&&typeof o==="object")return Object.fromEntries(Object.keys(o).sort().map(k=>[k,canonical(o[k])]));return o}

function score(task,key,response){if(!response||response.id!==task.id)return {exact:false,reason:"id"};if(response.feasible===false)return {exact:key.feasible===false,reason:key.feasible?"feasible witness exists":"infeasible"};if(response.feasible!==true||!key.feasible)return {exact:false,reason:"feasibility"};const i=task.input,g={n:i.vertices,root:i.root,E:i.constraintEdges,C:i.communicationEdges},T=i.targetRows.map(row=>row.reduce((m,j)=>m|(1<<j),0)),tab=spanTables(columns(g,T),T.length);if(!Array.isArray(response.treeEdges)||!Array.isArray(response.owners))return {exact:false,reason:"witness missing"};const t=tree(g,response.treeEdges);if(!t)return {exact:false,reason:"invalid rooted tree"};const d=evaluate(g,T,t,response.owners,tab);if(!d||!feasible(d,i.budget))return {exact:false,reason:"invalid ownership or resource cap"};const cost=price(d,i.weights),resources=Object.fromEntries(["depth","bits","links","shortcuts","peakWidth"].map(k=>[k,d[k]]));const exact=cost===key.design.cost&&response.cost===cost&&JSON.stringify(canonical(response.resources))===JSON.stringify(canonical(resources));return {exact,cost,resources,explanation_present:typeof response.explanation==="string"&&response.explanation.trim().length>0}}

export {campaign,evaluate,tree,spanTables,score};
function run(){const {report,tasks,keys}=campaign();let scorerChecks=0;for(let j=0;j<tasks.length;j++){const k=keys[j],d=k.design,response=k.feasible?{id:k.id,feasible:true,treeEdges:d.treeEdges,owners:d.owners,cost:d.cost,resources:Object.fromEntries(['depth','bits','links','shortcuts','peakWidth'].map(k=>[k,d[k]])),explanation:'self-check'}:{id:k.id,feasible:false};check(score(tasks[j],k,response).exact,'scorer positive');check(!score(tasks[j],k,{id:k.id,feasible:!k.feasible}).exact,'scorer negative');scorerChecks+=2}report.gym.scorerChecks=scorerChecks;return {report,tasks,keys}}
function read(path){return JSON.parse(readFileSync(new URL(path,import.meta.url),'utf8'))}
if(process.argv.includes('--check')){const a=run();check(JSON.stringify(a.report)===JSON.stringify(read('./report.json')),'report');check(JSON.stringify(a.tasks)===JSON.stringify(read('./gym/tasks.json')),'tasks');check(JSON.stringify(a.keys)===JSON.stringify(read('./gym/answer_key.json')),'keys');const {cases,...summary}=a.report;console.log(JSON.stringify(summary,null,2))}else if(process.argv[2]==='--score'){const tasks=read('./gym/tasks.json'),keys=read('./gym/answer_key.json'),responses=JSON.parse(readFileSync(process.argv[3],'utf8')),ids=new Set();console.log(JSON.stringify(responses.map(r=>{check(!ids.has(r.id),'duplicate');ids.add(r.id);const j=tasks.findIndex(t=>t.id===r.id);check(j>=0,'unknown id');return {id:r.id,...score(tasks[j],keys[j],r)}}),null,2))}
