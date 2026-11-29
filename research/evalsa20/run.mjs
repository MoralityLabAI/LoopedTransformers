// EVALSA-20 exact same-root mechanistic-probe acquisition. Node >=20.
import {readFileSync} from 'node:fs';
function check(x,m){if(!x)throw Error(m)}

function seq(n){return Array.from({length:n},(_,i)=>i)}

function sum(a){return a.reduce((s,x)=>s+x,0)}

function eq(a,b){return JSON.stringify(a)===JSON.stringify(b)}

function pop(x){let n=0;for(;x;x&=x-1)n++;return n}

function worlds(profile){const out=[];for(let x=0;x<8;x++){const a=x&1,b=(x>>1)&1,c=(x>>2)&1;let h=0;switch(profile){case "xor":h=8*(a^b);break;case "gate":h=8*(a?c:b);break;case "noisy-xor":h=(a^b)?7:1;break;case "direct":h=a?7:1;break;case "rare":h=8*(a&b&c);break;case "null":h=4;break;default:throw Error("profile")}for(let y=0;y<2;y++){const w=y?h:8-h;if(w)out.push({x,y,w,obs:[a,b,c,b^c]})}}check(sum(out.map(w=>w.w))===64,"mass");return out}

function spec(P,profile,fees,B){check(P.length&&P.every(p=>Array.isArray(p)&&p.length===2&&p.every(c=>Number.isSafeInteger(c)&&c>=0)),"policy pair");const W=worlds(profile),M=fees.length;check(M===4&&fees.every(f=>Number.isSafeInteger(f)&&f>0)&&Number.isSafeInteger(B)&&B>=0,"fee/budget");const full=2**W.length-1,all=(1<<M)-1;return {P,W,fees,B,full,all,profile}}

function mass(S,m){return sum(S.W.filter((_,i)=>m&(1<<i)).map(w=>w.w))}

function high(S,m){return sum(S.W.filter((w,i)=>(m&(1<<i))&&w.y).map(w=>w.w))}

function split(S,m,j){let a=0,b=0;for(let i=0;i<S.W.length;i++)if(m&(1<<i)){if(S.W[i].obs[j])b|=1<<i;else a|=1<<i}return [a,b]}

function stop(S,m){const n=mass(S,m),h=high(S,m);let best=Infinity,policy=-1;for(let i=0;i<S.P.length;i++){const [a,b]=S.P[i],cost=4*((n-h)*a+h*b);if(cost<best){best=cost;policy=i}}return {cost:best,policy,probe:-1}}

function solve(S,kind="optimal"){const memo=new Map();let states=0;function f(m,R,B){if(!m)return {cost:0,probe:-1,policy:0};const k=[m,R,B].join(":"),old=memo.get(k);if(old)return old;states++;const now=stop(S,m);let best=now,pick=-1,maxGain=0;for(let j=0;j<S.fees.length;j++){if(!(R&(1<<j))||S.fees[j]>B)continue;const [a,b]=split(S,m,j);if(!a||!b)continue;const fee=mass(S,m)*S.fees[j];if(kind==="greedy"){const gain=now.cost-fee-stop(S,a).cost-stop(S,b).cost;if(gain>maxGain){maxGain=gain;pick=j}continue}const A=f(a,R^(1<<j),B-S.fees[j]),C=f(b,R^(1<<j),B-S.fees[j]),cost=fee+A.cost+C.cost;if(cost<best.cost)best={cost,probe:j,left:A,right:C}}
if(kind==="greedy"&&pick>=0){const j=pick,[a,b]=split(S,m,j),A=f(a,R^(1<<j),B-S.fees[j]),C=f(b,R^(1<<j),B-S.fees[j]);best={cost:mass(S,m)*S.fees[j]+A.cost+C.cost,probe:j,left:A,right:C}}memo.set(k,best);return best}const tree=f(S.full,S.all,S.B);return {tree,states}}

function brute(S,idx,remaining,B){if(!idx.length)return 0;const n=sum(idx.map(i=>S.W[i].w)),h=sum(idx.map(i=>S.W[i].w*S.W[i].y));let v=Math.min(...S.P.map(([a,b])=>4*((n-h)*a+h*b)));for(const j of remaining){if(S.fees[j]>B)continue;const L=idx.filter(i=>S.W[i].obs[j]===0),R=idx.filter(i=>S.W[i].obs[j]===1);if(!L.length||!R.length)continue;const next=remaining.filter(k=>k!==j);v=Math.min(v,n*S.fees[j]+brute(S,L,next,B-S.fees[j])+brute(S,R,next,B-S.fees[j]))}return v}

function fixed(S){let best=stop(S,S.full).cost,bundle=0;for(let m=1;m<=S.all;m++){const fee=sum(S.fees.filter((_,j)=>m&(1<<j)));if(fee>S.B)continue;const cells=new Map();for(let i=0;i<S.W.length;i++){const k=S.W[i].obs.reduce((k,x,j)=>k|((m&(1<<j))?x<<j:0),0);cells.set(k,(cells.get(k)||0)|(1<<i))}const v=64*fee+sum([...cells.values()].map(c=>stop(S,c).cost));if(v<best){best=v;bundle=m}}return {cost:best,bundle}}

function replay(S,tree){let cost=0,fee=0,probes=0,policyCost=0,policyChanges=0,paths=0,peakSpend=0,earlyStopMass=0;const blind=stop(S,S.full).policy;for(let i=0;i<S.W.length;i++){const w=S.W[i];let node=tree,mask=S.full,R=S.all,b=S.B,spend=0,n=0;while(node.probe>=0){const j=node.probe;check((R&(1<<j))&&S.fees[j]<=b,"path budget");const [a,c]=split(S,mask,j);check(a&&c,"uninformative split");mask=w.obs[j]?c:a;check(mask&(1<<i),"posterior membership");R^=1<<j;b-=S.fees[j];spend+=S.fees[j];n++;node=w.obs[j]?node.right:node.left}check(node.policy===stop(S,mask).policy,"posterior optimal terminal policy");const pc=4*S.P[node.policy][w.y];cost+=w.w*(spend+pc);fee+=w.w*spend;policyCost+=w.w*pc;probes+=w.w*n;policyChanges+=w.w*Number(node.policy!==blind);earlyStopMass+=w.w*Number(n===0);peakSpend=Math.max(peakSpend,spend);paths++}check(cost===tree.cost&&fee+policyCost===cost&&peakSpend<=S.B,"replay ledger");return {cost,fee,probes,policyCost,policyChanges,paths,peakSpend,earlyStopMass}}

function entropy(n,h){if(!n||!h||h===n)return 0;const p=h/n;return -p*Math.log2(p)-(1-p)*Math.log2(1-p)}

function entropyGreedy(S){function f(m,R,B){if(!m)return {cost:0,probe:-1,policy:0};let best=-1,gain=1e-12;const n=mass(S,m),h=high(S,m),H=entropy(n,h);for(let j=0;j<S.fees.length;j++){if(!(R&(1<<j))||S.fees[j]>B)continue;const [a,b]=split(S,m,j);if(!a||!b)continue;const na=mass(S,a),nb=mass(S,b),v=(H-(na*entropy(na,high(S,a))+nb*entropy(nb,high(S,b)))/n)/S.fees[j];if(v>gain+1e-12){gain=v;best=j}}if(best<0)return stop(S,m);const j=best,[a,b]=split(S,m,j),A=f(a,R^(1<<j),B-S.fees[j]),C=f(b,R^(1<<j),B-S.fees[j]);return {cost:n*S.fees[j]+A.cost+C.cost,probe:j,left:A,right:C}}return f(S.full,S.all,S.B)}

function zeroFeeOracle(S){const cells=new Map();for(let i=0;i<S.W.length;i++){const k=S.W[i].obs.join("");cells.set(k,(cells.get(k)||0)|(1<<i))}return sum([...cells.values()].map(m=>stop(S,m).cost))}

function firstProbeAudit(S){const prior=stop(S,S.full).cost;return S.fees.map((f,j)=>{const [a,b]=split(S,S.full,j);return {probe:j,gross:prior-stop(S,a).cost-stop(S,b).cost,net:prior-stop(S,a).cost-stop(S,b).cost-64*f}})}

function assess(S){const prior=stop(S,S.full).cost,a=solve(S),g=solve(S,"greedy"),b=fixed(S),e=entropyGreedy(S),oracle=zeroFeeOracle(S),labelOracle=sum(S.W.map(w=>4*w.w*Math.min(...S.P.map(p=>p[w.y]))));const exact=brute(S,seq(S.W.length),seq(S.fees.length),S.B);check(a.tree.cost===exact,"independent tree optimum");check(labelOracle<=oracle&&oracle<=a.tree.cost&&a.tree.cost<=prior&&a.tree.cost<=b.cost&&a.tree.cost<=g.tree.cost&&a.tree.cost<=e.cost,"dominance");const A=replay(S,a.tree),G=replay(S,g.tree),E=replay(S,e);return {prior,optimal:a.tree.cost,greedy:g.tree.cost,fixed:b.cost,entropy:e.cost,freeAll:oracle,freeLabel:labelOracle,states:a.states,greedyStates:g.states,paths:A.paths+G.paths+E.paths,fee:A.fee,probes:A.probes,policyChanges:A.policyChanges,peakSpend:A.peakSpend,tree:a.tree,greedyTree:g.tree,bundle:b.bundle,first:firstProbeAudit(S)}}

function totals(){return {cases:0,states:0,paths:0,prior:0,optimal:0,greedy:0,fixed:0,entropy:0,freeAll:0,freeLabel:0,fee:0,probes:0,policyChanges:0,strictPrior:0,strictGreedy:0,strictFixed:0,strictEntropy:0,zeroFirstComplement:0,active:0,monotonicChecks:0}}

function add(t,r){t.cases++;for(const k of ["states","paths","prior","optimal","greedy","fixed","entropy","freeAll","freeLabel","fee","probes","policyChanges"])t[k]+=r[k];for(const [key,base] of [["strictPrior","prior"],["strictGreedy","greedy"],["strictFixed","fixed"],["strictEntropy","entropy"]])if(r.optimal<r[base])t[key]++;if(r.optimal<r.prior&&r.first.every(x=>x.gross===0))t.zeroFirstComplement++;if(r.tree.probe>=0)t.active++}

function campaign(upstream){check(upstream.frontiers.length===122,"source coverage");const profiles=["xor","gate","noisy-xor","direct","rare","null"],tariffs=[[1,1,1,3],[2,1,3,2]],budgets=[2,4,8],all=totals(),held=totals(),byProfile=Object.fromEntries(profiles.map(p=>[p,totals()])),bySplit=Object.fromEntries(["train","dev","test"].map(p=>[p,totals()]));const witnesses=[],records=[];for(const f of upstream.frontiers){for(const profile of profiles)for(const fees of tariffs){let previous=null;for(const B of budgets){const S=spec(f.frontier,profile,fees,B),r=assess(S);if(previous!==null){check(r.optimal<=previous,"budget monotonicity");all.monotonicChecks++}previous=r.optimal;add(all,r);add(bySplit[f.split],r);if(f.split==="test"){add(held,r);add(byProfile[profile],r)}if(f.name==="checkpoint witness"&&f.B===32&&eq(fees,tariffs[0])&&B===4&&["xor","gate","null"].includes(profile))witnesses.push({frontier:f,profile,fees,B,worlds:S.W,...r});if(f.split==="test"&&r.optimal<r.fixed&&records.length<8)records.push({name:f.name,memory:f.B,profile,fees,B,prior:r.prior,optimal:r.optimal,fixed:r.fixed,greedy:r.greedy,tree:r.tree})}}}
const xor=witnesses.find(w=>w.profile==="xor"),gate=witnesses.find(w=>w.profile==="gate"),nul=witnesses.find(w=>w.profile==="null");check(xor.first.every(x=>x.gross===0)&&xor.optimal===25.5*256&&xor.prior===26.5*256&&xor.greedy===xor.prior,"XOR witness");check(gate.optimal<gate.fixed&&gate.optimal===25.5*256,"adaptive witness");check(nul.optimal===nul.prior&&nul.tree.probe<0,"null negative control");function means(t){return {...t,means:Object.fromEntries(["prior","optimal","greedy","fixed","entropy","freeAll","freeLabel","fee","probes","policyChanges"].map(k=>[k,Number((t[k]/(t.cases*(k==="probes"||k==="policyChanges"?64:256))).toFixed(6))]))}}return {all:means(all),held:means(held),byProfile:Object.fromEntries(Object.entries(byProfile).map(([k,v])=>[k,means(v)])),bySplit:Object.fromEntries(Object.entries(bySplit).map(([k,v])=>[k,means(v)])),witnesses,adaptiveExamples:records,contract:{profiles,tariffs,budgets,sourceRows:upstream.frontiers.length,mass:64,costScale:256}}}

export {spec,solve,fixed,replay,assess,campaign};
const [cmd,...args]=process.argv.slice(2);if(cmd==='--check'){const upstream=JSON.parse(readFileSync(new URL('../evalsa19/report.json',import.meta.url),'utf8')),r=campaign(upstream),saved=JSON.parse(readFileSync(new URL('./report.json',import.meta.url),'utf8'));check(eq(r,saved),'receipt mismatch');console.log(JSON.stringify({all:r.all,held:r.held,byProfile:r.byProfile},null,2))}else if(cmd==='--plan'){const a=JSON.parse(readFileSync(args[0],'utf8')),S=spec(a.frontier,a.profile,a.fees,a.budget);console.log(JSON.stringify(assess(S),null,2))}else if(cmd)throw Error('unknown command');
