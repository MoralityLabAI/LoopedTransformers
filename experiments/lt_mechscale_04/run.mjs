// LT-MECHSCALE-04: radical panels; Node.js 18+, no dependencies.
function run(){
 const widths=[8,12,16,20,24],R=12,E=24,records=[];
 const assert=(x,m)=>{if(!x)throw Error(m)};
 function rng(seed){let x=seed>>>0||1;return m=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%m}}
 function parity(x){x^=x>>>16;x^=x>>>8;x^=x>>>4;return (0x6996>>>(x&15))&1}
 function trial(n,root){
  const S=2**n,bit=Array.from({length:n},(_,i)=>1<<i),pairs=[];
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)pairs.push([i,j]);
  const qs=[0,...bit,...pairs.map(([i,j])=>bit[i]|bit[j])],querySet=new Set(qs);
  const rand=salt=>rng((salt+Math.imul(root+1,0x9e3779b9)+Math.imul(n,0x85ebca6b))>>>0);
  function rank(rows){const p=new Int32Array(n);let k=0;for(let x of rows){while(x){const j=31-Math.clz32(x);if(p[j])x^=p[j];else{p[j]=x;k++;break}}}return k}
  function nullspace(rows){const p=new Int32Array(n);for(let x of rows){while(x){const j=31-Math.clz32(x);if(p[j])x^=p[j];else{p[j]=x;break}}}
   const b=[];for(let j=0;j<n;j++)if(!p[j]){let x=bit[j];for(let k=j+1;k<n;k++)if(p[k]&&parity(p[k]&x))x^=bit[k];b.push(x)}
   assert(b.every(x=>rows.every(y=>!parity(x&y))),"bad nullspace");return b;
  }
  function basisRows(r){const a=bit.slice();for(let i=0;i<6*n;i++){let p=r(n),q=r(n-1);if(q>=p)q++;a[p]^=a[q]}return a}
  function inverseRows(rows){const a=rows.slice(),b=bit.slice();for(let j=0;j<n;j++){let k=j;while(k<n&&!(a[k]&bit[j]))k++;assert(k<n,"singular");[a[j],a[k]]=[a[k],a[j]];[b[j],b[k]]=[b[k],b[j]];for(let i=0;i<n;i++)if(i!==j&&(a[i]&bit[j])){a[i]^=a[j];b[i]^=b[j]}}assert(a.every((x,i)=>x===bit[i]),"inverse");return b}
  function apply(rows,s){let x=0;for(let j=0;j<n;j++)x|=parity(rows[j]&s)<<j;return x}
  const tr=rand(0xeae3b82d),gates=[];
  for(let j=0;j<n;j++){const a=[];while(a.length<4){let k=tr(n);if(!a.includes(k))a.push(k)}gates.push([...a,tr(2)])}
  const planted=basisRows(rand(0x336f409b)),inv=inverseRows(planted);
  function teacher(s,gs=gates){const x=apply(planted,s);let y=0;for(let j=0;j<n;j++){const [p,q,u,v,b]=gs[j];y|=(((x>>p&1)^(x>>q&1)^((x>>u&1)&(x>>v&1))^b))<<j}return apply(inv,y)}
  const controlGates=gates.map(x=>x.slice());let replacement=0;while(controlGates[0].slice(0,4).includes(replacement))replacement++;controlGates[0][0]=replacement;
  const ys=qs.map(s=>teacher(s)),constant=ys[0],linear=bit.map((_,i)=>ys[i+1]^constant),quad=pairs.map(([i,j],k)=>ys[1+n+k]^constant^linear[i]^linear[j]);
  function dense(s){let y=constant;for(let i=0;i<n;i++)if(s&bit[i])y^=linear[i];for(let k=0;k<pairs.length;k++){const [i,j]=pairs[k];if((s&bit[i])&&(s&bit[j]))y^=quad[k]}return y}
  const outM=Array.from({length:n},()=>new Int32Array(n)),outL=new Int32Array(n);
  for(let o=0;o<n;o++){for(let i=0;i<n;i++)if(linear[i]&bit[o])outL[o]|=bit[i];for(let k=0;k<pairs.length;k++)if(quad[k]&bit[o]){const [i,j]=pairs[k];outM[o][i]|=bit[j];outM[o][j]|=bit[i]}}
  // Rank-two test via the first two independent rows. A third nonzero vector outside their span rules out rank two.
  const scratch=new Int32Array(n);
  function plane(w){
   scratch.fill(0);for(let x=w;x;){const b=x&-x,j=31-Math.clz32(b);x^=b;const m=outM[j];for(let i=0;i<n;i++)scratch[i]^=m[i]}
   let a=0,b=0;for(const x of scratch){if(!x)continue;if(!a){a=x;continue}if(x===a)continue;if(!b){b=x;continue}if(x!==b&&x!==(a^b))return null}
   return b?[a,b,a^b].sort((x,y)=>x-y):null;
  }
  function linearMask(w){let l=0;for(let x=w;x;){const b=x&-x;x^=b;l^=outL[31-Math.clz32(b)]}return l}
  function constraints(u){const a=new Int32Array(n);for(let i=0;i<n;i++)for(let o=0;o<n;o++)if(parity(outM[o][i]&u))a[i]|=bit[o];return a}
  function panels(kind,cap){
   const inputs=kind===1?7:15,cache=Array.from({length:inputs+1},(_,i)=>constraints(i)),pan=[];
   if(kind===1)for(let a=1;a<=7;a++)pan.push([a]);else for(let a=1;a<=15;a++)for(let b=a+1;b<=15;b++)if(b<(a^b))pan.push([a,b]);
   assert(pan.length===(kind===1?7:35),"panel count");
   const seen=new Uint8Array(S),candidates=new Map(),dimensions=[],skipped=[];let rankTests=0,enumerations=0;
   for(const p of pan){const ns=nullspace(p.flatMap(u=>Array.from(cache[u])));dimensions.push(ns.length);if(ns.length>cap){skipped.push(p);continue}
    let w=0;for(let k=1;k<2**ns.length;k++){w^=ns[31-Math.clz32(k&-k)];enumerations++;if(seen[w])continue;seen[w]=1;rankTests++;const x=plane(w);if(x)candidates.set(w,x)}
   }
   return {candidates,rankTests,enumerations,dimensions,skipped,complete:skipped.length===0};
  }
  const one=panels(1,14),two=panels(2,16);
  const cand=[...two.candidates.keys()].sort((a,b)=>a-b),candSet=new Set(cand);
  let full=null;
  if(n<=16){const c=[];for(let w=1;w<S;w++)if(plane(w))c.push(w);full={rankTests:S-1,count:c.length,oneEqual:one.candidates.size===c.length&&c.every(x=>one.candidates.has(x)),twoEqual:cand.length===c.length&&c.every(x=>candSet.has(x))};if(one.complete)assert(full.oneEqual,"one-panel completeness");if(two.complete)assert(full.twoEqual,"two-panel completeness")}
  const recall=planted.filter(w=>candSet.has(w)).length;if(two.complete)assert(recall===n,"complete panel lost planted row");
  function options(w,pool,has,counters,planeOnly=false){
   const p=two.candidates.get(w)||plane(w),aopts=[];if(!p)return aopts;
   for(let i=0;i<3;i++)for(let j=i+1;j<3;j++){
    const a=p[i],b=p[j];if(!has.has(a)||!has.has(b))continue;
    if(planeOnly){const deps=[...new Set([w,a,b])].sort((x,y)=>x-y);if(rank(deps)===deps.length)aopts.push({deps});continue}
    const l=linearMask(w)^(a&b);if(!l)continue;
    for(const c of pool){counters.optionScans++;const d=c^l;if(c>=d||!has.has(d)||c===a||c===b||d===a||d===b)continue;
     if(rank([a,b,c,d])!==4)continue;const deps=[...new Set([w,a,b,c,d])].sort((x,y)=>x-y);if(rank(deps)===deps.length)aopts.push({a,b,c,d,deps})
    }
   }return aopts;
  }
  function validate(rows,counters){
   if(!rows||rows.length!==n||rank(rows)!==n)return null;
   const set=new Set(rows),gs=[];
   for(const w of rows){counters.validationRows++;const o=options(w,rows,set,counters)[0];if(!o)return null;gs.push([rows.indexOf(o.c),rows.indexOf(o.d),rows.indexOf(o.a),rows.indexOf(o.b),parity(w&constant)])}
   const back=inverseRows(rows),model=s=>{const x=apply(rows,s);let y=0;for(let j=0;j<n;j++){const [p,q,u,v,b]=gs[j];y|=(((x>>p&1)^(x>>q&1)^((x>>u&1)&(x>>v&1))^b))<<j}return apply(back,y)};
   assert(qs.every((s,i)=>model(s)===ys[i]),"invalid recovered ANF");return {rows:rows.slice(),gs,model}
  }
  function search(planeOnly){
   const counts={optionScans:0,validationRows:0,nodes:0,rankChecks:0,pruneRounds:0,cap:false};
   let pool=cand.slice();const opts=new Map(pool.map(w=>[w,options(w,pool,candSet,counts,planeOnly)]));
   const before=pool.reduce((s,w)=>s+opts.get(w).length,0);
   while(true){counts.pruneRounds++;const alive=new Set(pool);for(const w of pool)opts.set(w,opts.get(w).filter(o=>o.deps.every(x=>alive.has(x))));const next=pool.filter(w=>opts.get(w).length);if(next.length===pool.length)break;pool=next}
   const after=pool.reduce((s,w)=>s+opts.get(w).length,0),order=pool.slice().sort((a,b)=>opts.get(a).length-opts.get(b).length||a-b),seen=new Set();
   function merge(s,d){const a=[...new Set([...s,...d])].sort((x,y)=>x-y);counts.rankChecks++;return a.length<=n&&rank(a)===a.length?a:null}
   function dfs(s){
    if(counts.nodes>=100000){counts.cap=true;return null}counts.nodes++;const k=s.join(",");if(seen.has(k))return null;seen.add(k);const set=new Set(s);let best=null;
    for(const w of s){const o=opts.get(w);if(o.some(x=>x.deps.every(v=>set.has(v))))continue;const a=[];for(const x of o){const m=merge(s,x.deps);if(m)a.push(m)}if(!a.length)return null;if(best===null||a.length<best.length)best=a}
    if(best!==null){for(const m of best){const x=dfs(m);if(x||counts.cap)return x}return null}
    if(s.length===n)return s;
    for(const w of order)if(!set.has(w)){const m=merge(s,[w]);if(m){const x=dfs(m);if(x||counts.cap)return x}}return null;
   }
   const selected=rank(pool)===n?dfs([]):null,program=validate(selected,counts);
   if(!planeOnly&&selected)assert(program,"full constraints selected invalid");
   return {program,selected,counts,before,after,pool}
  }
  const guided=search(false),planeOnly=search(true),randomCounts={optionScans:0,validationRows:0,attempts:0,rankChecks:0};
  const rr=rand(0x7b879d37);let random=null;
  if(rank(cand)===n)for(let k=0;k<256;k++){randomCounts.attempts++;const pool=cand.slice(),a=[];for(let j=pool.length-1;j>0;j--){const i=rr(j+1);[pool[i],pool[j]]=[pool[j],pool[i]]}for(const w of pool){randomCounts.rankChecks++;if(rank([...a,w])===a.length+1)a.push(w);if(a.length===n)break}random=validate(a,randomCounts);if(random)break}
  const ceilingCounts={optionScans:0,validationRows:0},ceiling=validate(planted,ceilingCounts);assert(ceiling,"planted basis invalid");
  const er=rand(0x4e09e2c7),edges=[],edgeSet=new Set();
  while(edges.length<E){const s=er(S),b=er(n),t=s^bit[b],k=Math.min(s,t)*n+b;if(!querySet.has(s)&&!querySet.has(t)&&!edgeSet.has(k)){edgeSet.add(k);edges.push([s,b])}}
  function score(model,rows=null,gs=null){
   if(!model)return {valid:false,exact:false,finiteMatches:0,finiteEvaluated:0,delta:"0".repeat(E),one:"0".repeat(E),four:"0".repeat(E),rows:null,gates:null,plantedSet:false};
   const exact=qs.every((s,i)=>model(s)===ys[i]);let m=0,evalCount=0;
   if(n<=12){evalCount=S;for(let s=0;s<S;s++)m+=+(model(s)===teacher(s));assert((m===S)===exact,"finite/ANF mismatch")}
   const delta=[],one=[],four=[];for(const [s,b] of edges){const t=s^bit[b];let a=teacher(t),p=model(t);delta.push(+((teacher(s)^a)===(model(s)^p)));one.push(+(a===p));for(let j=1;j<4;j++){a=teacher(a);p=model(p)}four.push(+(a===p))}
   if(exact)assert([...delta,...one,...four].every(x=>x===1),"exact model rollout mismatch");
   return {valid:true,exact,finiteMatches:m,finiteEvaluated:evalCount,delta:delta.join(""),one:one.join(""),four:four.join(""),rows,gates:gs,plantedSet:!!rows&&rows.every(w=>planted.includes(w))};
  }
  const arms={};for(const [k,p] of [["guided",guided.program],["planeOnly",planeOnly.program],["random",random],["ceiling",ceiling]])arms[k]=score(p?.model,p?.rows??null,p?.gs??null);
  arms.dense=score(dense);arms.control=score(s=>teacher(s,controlGates));assert(arms.dense.exact&&!arms.control.exact,"ceiling/control");
  const panelRecord=p=>({rankTests:p.rankTests,enumerations:p.enumerations,dimensions:p.dimensions,skipped:p.skipped,complete:p.complete,candidateCount:p.candidates.size,plantedRecall:planted.filter(x=>p.candidates.has(x)).length});
  return {n,root,teacher:{planted,gates,controlGates},qs,ys,edges,one:panelRecord(one),two:panelRecord(two),full,candidates:cand,oneCandidates:[...one.candidates.keys()].sort((a,b)=>a-b),guided:{...guided.counts,selected:guided.selected,pool:guided.pool,before:guided.before,after:guided.after},planeOnly:{...planeOnly.counts,selected:planeOnly.selected,pool:planeOnly.pool,before:planeOnly.before,after:planeOnly.after},randomCounts,ceilingCounts,arms};
 }
 for(const n of widths)for(let root=0;root<R;root++)records.push(trial(n,root));
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,ones=s=>[...s].reduce((a,b)=>a+Number(b),0),stat=a=>({min:Math.min(...a),mean:mean(a),max:Math.max(...a)});
 const table=widths.map(n=>{
  const rs=records.filter(x=>x.n===n),a={};
  for(const k of Object.keys(rs[0].arms)){const xs=rs.map(x=>x.arms[k]);a[k]={valid:xs.filter(x=>x.valid).length,exact:xs.filter(x=>x.exact).length,planted:xs.filter(x=>x.plantedSet).length,delta:mean(xs.map(x=>ones(x.delta)/E)),four:mean(xs.map(x=>ones(x.four)/E)),finiteMatches:xs.reduce((s,x)=>s+x.finiteMatches,0),finiteEvaluated:xs.reduce((s,x)=>s+x.finiteEvaluated,0)}}
  const panel=k=>({complete:rs.filter(x=>x[k].complete).length,rankTests:stat(rs.map(x=>x[k].rankTests)),enumerations:stat(rs.map(x=>x[k].enumerations)),maxNullity:Math.max(...rs.flatMap(x=>x[k].dimensions)),skipped:rs.reduce((s,x)=>s+x[k].skipped.length,0),candidateCount:stat(rs.map(x=>x[k].candidateCount)),plantedFull:rs.filter(x=>x[k].plantedRecall===n).length,meanSavings:1-mean(rs.map(x=>x[k].rankTests))/(2**n-1),completeSavings:rs.filter(x=>x[k].complete).map(x=>1-x[k].rankTests/(2**n-1))});
  return {n,roots:R,queries:rs[0].qs.length,fullScan:2**n-1,one:panel("one"),two:panel("two"),fullAudit:n<=16?{oneMatches:rs.filter(x=>x.full.oneEqual).length,twoMatches:rs.filter(x=>x.full.twoEqual).length}:null,arms:a,guidedNodes:stat(rs.map(x=>x.guided.nodes)),guidedPruned:stat(rs.map(x=>x.guided.pool.length)),guidedOptionScans:stat(rs.map(x=>x.guided.optionScans)),guidedCaps:rs.filter(x=>x.guided.cap).length,planeNodes:stat(rs.map(x=>x.planeOnly.nodes)),planeCaps:rs.filter(x=>x.planeOnly.cap).length,randomAttempts:stat(rs.map(x=>x.randomCounts.attempts))};
 });
 const d=records.map(x=>+x.arms.guided.exact-+x.arms.random.exact),mu=mean(d);
 return {summary:{experiment:"LT-MECHSCALE-04",verdict:"REDESIGN_OR_PILOT_ONLY",roots:records.length,cases:records.length*E,primary:{mean:mu,sd:Math.sqrt(d.reduce((s,x)=>s+(x-mu)**2,0)/(d.length-1)),wins:d.filter(x=>x>0).length,losses:d.filter(x=>x<0).length,ties:d.filter(x=>x===0).length,floor:.1,calibratedSham:false,confirmationAllocated:false},table},records}
}
process.stdout.write(JSON.stringify(run())+'\n');
