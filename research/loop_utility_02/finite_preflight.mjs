// LOOP-UTILITY-02: exact finite certificate-checker and controller preflight.
// Dependency-free. Run with node research/loop_utility_02/finite_preflight.mjs.
// All inputs are synthetic combinatorial instances. No model inference or timing.
function check(ok, why) { if (!ok) throw new Error(why); }
function coloringOK(n, k, edges, colors) {
  return Array.isArray(colors) && colors.length === n &&
    colors.every(c=>Number.isInteger(c) && c>=0 && c<k) &&
    edges.every(([i,j])=>colors[i]!==colors[j]);
}
function subsetOK(weights, target, ids) {
  return Array.isArray(ids) && new Set(ids).size===ids.length &&
    ids.every(i=>Number.isInteger(i)&&i>=0&&i<weights.length) &&
    ids.reduce((s,i)=>s+weights[i],0)===target;
}
function words(n,k) {
  return Array.from({length:k**n},(_,code)=>Array.from({length:n},(_,i)=>Math.floor(code/k**i)%k));
}
function colorSearch(n,k,edges) {
  // Stronger search baseline than enumerating full assignments: prune partial conflicts.
  const a=[];
  function visit() {
    if(a.length===n) return a.slice();
    const i=a.length;
    for(let c=0;c<k;c++) {
      if(edges.some(([u,v])=>v===i&&a[u]===c)) continue;
      a.push(c); const z=visit(); a.pop();
      if(z!==null) return z;
    }
    return null;
  }
  return visit();
}
function subsetSearch(weights,target) {
  // Exact subset-sum DP; reconstruct a witness. Toy positive integer weights.
  const reach=new Map([[0,[]]]);
  weights.forEach((w,i)=>{
    for(const [sum,ids] of [...reach.entries()]) {
      if(sum+w<=target&&!reach.has(sum+w)) reach.set(sum+w,[...ids,i]);
    }
  });
  return reach.get(target)??null;
}
// Fixed sequence of proposals, each with a declared integer synthetic cost.
// UNKNOWN is retryable; only definitive REJECT is cached. Each candidate is inert.
// The baseline is retained as an unverified diagnostic if unresolved, never certified.
function cascade(proposals,budget,verify,verifierCost=1) {
  let spent=0,calls=0; const rejected=new Set(), events=[];
  const baseline=proposals[0]?.candidate??null;
  for(const {candidate,cost} of proposals) {
    if(spent+cost>budget) break;
    spent+=cost;
    const key=JSON.stringify(candidate);
    if(rejected.has(key)) {events.push("DEDUP_REJECT");continue;}
    if(spent+verifierCost>budget) {events.push("BUDGET_EXHAUSTED");break;}
    spent+=verifierCost; calls++;
    const result=verify(candidate);
    events.push(result);
    if(result==="PASS") return {status:"CERTIFIED",candidate,spent,calls,events};
    if(result==="REJECT") rejected.add(key);
    else check(result==="UNKNOWN","unrecognized verdict");
  }
  return {status:"UNRESOLVED",candidate:null,baselineDiagnostic:baseline,spent,calls,events};
}
function F(x) {
  if(x<=1/4) return 1;
  if(x<=1/2) return 1+8*(x-1/4);
  if(x<=5/4) return 3-(8/3)*(x-1/2);
  return 1;
}
function run() {
  let graphInstances=0, graphWitnessChecks=0, graphSolved=0;
  for(let n=1;n<=4;n++) {
    const possible=[];
    for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)possible.push([i,j]);
    for(let mask=0;mask<2**possible.length;mask++) {
      const edges=possible.filter((_,i)=>(mask>>i)&1);
      for(const k of [2,3]) {
        let exists=false;
        for(const a of words(n,k)) {
          // Independent adjacency-row formulation of the checked predicate.
          let oracle=true;
          for(let i=0;i<n;i++) for(let j=i+1;j<n;j++)
            if(a[i]===a[j] && edges.some(e=>e[0]===i&&e[1]===j)) oracle=false;
          check(coloringOK(n,k,edges,a)===oracle,"coloring certificate");
          exists=exists||oracle; graphWitnessChecks++;
        }
        const answer=colorSearch(n,k,edges);
        check((answer!==null)===exists,"color search completeness");
        if(answer!==null){check(coloringOK(n,k,edges,answer),"color search witness");graphSolved++;}
        check(!coloringOK(n,k,edges,Array(n).fill(k)),"malformed color");
        graphInstances++;
      }
    }
  }
  let subsetInstances=0,subsetWitnessChecks=0,subsetSolved=0;
  for(let n=1;n<=4;n++) for(const w0 of words(n,3)) {
    const w=w0.map(x=>x+1);
    for(let target=0;target<=w.reduce((s,x)=>s+x,0)+1;target++){
      let exists=false;
      for(let mask=0;mask<2**n;mask++){
        const ids=w.map((_,i)=>i).filter(i=>(mask>>i)&1);
        const sum=w.reduce((s,x,i)=>s+(((mask>>i)&1)*x),0);
        const ok=sum===target;
        check(subsetOK(w,target,ids)===ok,"subset certificate");
        exists=exists||ok; subsetWitnessChecks++;
      }
      const answer=subsetSearch(w,target);
      check((answer!==null)===exists,"subset DP completeness");
      if(answer!==null){check(subsetOK(w,target,answer),"subset search witness");subsetSolved++;}
      check(!subsetOK(w,2*w[0],[0,0]),"duplicate index");
      subsetInstances++;
    }
  }
  let cascadeCases=0,acceptedCases=0;
  // Each outcome word labels the truth of three inert distinct candidates.
  // A sound but possibly incomplete verifier may PASS only true candidates.
  for(let truth=0;truth<8;truth++)for(let pass=0;pass<8;pass++){
    if((pass&~truth)!==0)continue;
    for(let budget=0;budget<=8;budget++){
      const p=[0,1,2].map(candidate=>({candidate,cost:1}));
      const r=cascade(p,budget,i=>(pass>>i)&1?"PASS":"UNKNOWN");
      check(r.spent<=budget && r.spent>=r.calls,"budget ledger");
      if(r.status==="CERTIFIED"){
        check(((truth>>r.candidate)&1)===1,"sound accepted candidate");
        acceptedCases++;
      }else{
        check(r.candidate===null&&r.baselineDiagnostic===0,"unresolved separation");
      }
      if((truth&1)&&(pass&1)&&budget>=2)
        check(r.status==="CERTIFIED"&&r.candidate===0,"verified baseline preserved");
      cascadeCases++;
    }
  }
  const repeated=[{candidate:7,cost:1},{candidate:7,cost:1}];
  let unknownCalls=0;
  const unknown=cascade(repeated,4,()=>++unknownCalls===1?"UNKNOWN":"PASS");
  check(unknown.calls===2&&unknown.status==="CERTIFIED"&&unknown.spent===4,"unknown retry");
  const reject=cascade(repeated,4,()=>"REJECT");
  check(reject.calls===1&&reject.spent===3&&reject.events[1]==="DEDUP_REJECT","no refund on dedup");
  // RK2 counterexample from LU01 publication scope. These particular points
  // are exact binary rationals; F(5/4)=1 by the constant-ray branch.
  let e=0,r=0;
  for(let j=0;j<2;j++){e+=F(e)/2;r+=F(r+F(r)/4)/2;}
  check(e===2&&r===1&&F(0)===1,"Euler/RK2 displacement counterexample");
  return {evidence:"finite synthetic engineering checks, no performance claim",
    graphInstances,graphWitnessChecks,graphSolved,subsetInstances,subsetWitnessChecks,subsetSolved,
    cascadeCases,acceptedCases,unknownRetry:"PASS",rejectDedup:"PASS",
    endpoint:{base:1,euler:2,rk2:1},verdict:"PASS"};
}

console.log(JSON.stringify(run(),null,2));
