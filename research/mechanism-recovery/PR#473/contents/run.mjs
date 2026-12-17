// LT-MECHSCALE-03: Node.js 18+, dependency-free.
function run(){
 const N=12,S=1<<N,R=64,E=24,LIMIT=100000;
 const assert=(x,m)=>{if(!x)throw Error(m)};
 const parity=new Uint8Array(S);for(let i=1;i<S;i++)parity[i]=parity[i>>1]^(i&1);
 const bit=Array.from({length:N},(_,i)=>1<<i),pairs=[];
 for(let i=0;i<N;i++)for(let j=i+1;j<N;j++)pairs.push([i,j]);
 const queryStates=[0,...bit,...pairs.map(([i,j])=>bit[i]|bit[j])],querySet=new Set(queryStates);
 function rng(root,salt){let x=(salt+Math.imul(root+1,0x9e3779b9))>>>0||1;return m=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%m}}
 function basisRows(r){const a=bit.slice();for(let i=0;i<72;i++){let p=r(N),q=r(N-1);if(q>=p)q++;a[p]^=a[q]}return a}
 function rank(rows){const piv=Array(N).fill(0);let k=0;for(let v of rows){while(v){const j=31-Math.clz32(v);if(piv[j])v^=piv[j];else{piv[j]=v;k++;break}}}return k}
 function maps(rows){const to=new Uint16Array(S),from=new Uint16Array(S),seen=new Uint8Array(S);for(let s=0;s<S;s++){let t=0;for(let j=0;j<N;j++)t|=parity[s&rows[j]]<<j;assert(!seen[t],"singular basis");seen[t]=1;to[s]=t;from[t]=s}return {to,from}}
 function teacher(root){
   const r=rng(root,0x7d81b30f),gates=[];
   for(let j=0;j<N;j++){const a=[];while(a.length<4){let x=r(N);if(!a.includes(x))a.push(x)}gates.push([...a,r(2)])}
   const rows=basisRows(rng(root,0x231d0b85)),{to,from}=maps(rows);
   function step(s,gs=gates){const x=to[s];let y=0;for(let j=0;j<N;j++){const [p,q,u,v,b]=gs[j];const z=((x>>p)&1)^((x>>q)&1)^(((x>>u)&1)&((x>>v)&1))^b;y|=z<<j}return from[y]}
   const shamGates=gates.map(a=>a.slice()),g=shamGates[0];let k=0;while(g.slice(0,4).includes(k))k++;g[0]=k;
   return {rows,gates,step,shamGates,sham:s=>step(s,shamGates)};
 }
 function learner(ys){
   const constant=ys[0],linear=bit.map((_,i)=>ys[1+i]^constant),quad=pairs.map(([i,j],k)=>ys[N+1+k]^linear[i]^linear[j]^constant);
   function dense(s){let y=constant;for(let i=0;i<N;i++)if(s&bit[i])y^=linear[i];for(let k=0;k<pairs.length;k++){const [i,j]=pairs[k];if((s&bit[i])&&(s&bit[j]))y^=quad[k]}return y}
   const outM=Array.from({length:N},()=>Array(N).fill(0)),outL=Array(N).fill(0);
   for(let o=0;o<N;o++){for(let i=0;i<N;i++)if(linear[i]&bit[o])outL[o]|=bit[i];for(let k=0;k<pairs.length;k++)if(quad[k]&bit[o]){const [i,j]=pairs[k];outM[o][i]|=bit[j];outM[o][j]|=bit[i]}}
   const planes=Array(S).fill(null),lc=new Uint16Array(S),hist=Array(N+1).fill(0),mats=new Uint16Array(S*N),candidates=[];
   for(let w=1;w<S;w++){const b=w&-w,j=31-Math.clz32(b),prev=w^b,rows=[];lc[w]=lc[prev]^outL[j];for(let i=0;i<N;i++){let x=mats[prev*N+i]^outM[j][i];mats[w*N+i]=x;rows.push(x)}const k=rank(rows);hist[k]++;if(k===2){let a=rows.find(x=>x),b=rows.find(x=>x&&x!==a);const p=[a,b,a^b].sort((x,y)=>x-y);planes[w]=p;candidates.push(w)}}
   assert(queryStates.every((s,i)=>dense(s)===ys[i]),"dense transcript");
   function gateOptions(w,pool,has,counts){
     const result=[],plane=planes[w];if(!plane)return result;
     for(let i=0;i<3;i++)for(let j=i+1;j<3;j++){
       const a=plane[i],b=plane[j];if(!has.has(a)||!has.has(b))continue;
       const l=lc[w]^(a&b);if(!l)continue;
       for(const c of pool){counts.optionScans++;const d=c^l;if(c>=d||!has.has(d)||c===a||c===b||d===a||d===b)continue;
         const u=[a,b,c,d];if(rank(u)!==4)continue;
         const deps=[...new Set([w,...u])].sort((x,y)=>x-y);if(rank(deps)!==deps.length)continue;
         result.push({a,b,c,d,deps});
       }
     }
     return result;
   }
   function validate(rows,counts){
     if(rows.length!==N||rank(rows)!==N)return null;
     const set=new Set(rows),gates=[];
     for(const w of rows){counts.validationRows++;const options=gateOptions(w,rows,set,counts);if(!options.length)return null;const {a,b,c,d}=options[0];gates.push([rows.indexOf(c),rows.indexOf(d),rows.indexOf(a),rows.indexOf(b),parity[w&constant]])}
     const {from}=maps(rows);
     const model=s=>{let y=0;for(let j=0;j<N;j++){const [p,q,u,v,b]=gates[j];let z=parity[s&rows[p]]^parity[s&rows[q]]^(parity[s&rows[u]]&parity[s&rows[v]])^b;y|=z<<j}return from[y]};
     assert(queryStates.every((s,i)=>model(s)===ys[i]),"sparse transcript mismatch");
     return {rows:rows.slice(),gates,model};
   }
   const counts={optionScans:0,validationRows:0,dfsAttempts:0,rankChecks:0,pruneRounds:0};
   let pool=candidates.slice(),opts=new Map();
   const has=new Set(pool);
   for(const w of pool)opts.set(w,gateOptions(w,pool,has,counts));
   const preOptions=[...opts.values()].reduce((s,x)=>s+x.length,0);
   while(true){counts.pruneRounds++;const old=pool,alive=new Set(old);for(const w of old)opts.set(w,opts.get(w).filter(o=>o.deps.every(v=>alive.has(v))));pool=old.filter(w=>opts.get(w).length);if(pool.length===old.length)break}
   const postOptions=pool.reduce((s,w)=>s+opts.get(w).length,0),order=pool.slice().sort((a,b)=>opts.get(a).length-opts.get(b).length||a-b);
   const visited=new Set();let cap=false;
   function merge(selected,dep){const a=[...new Set([...selected,...dep])].sort((a,b)=>a-b);counts.rankChecks++;return a.length<=N&&rank(a)===a.length?a:null}
   function dfs(selected){
     if(counts.dfsAttempts>=LIMIT){cap=true;return null}
     counts.dfsAttempts++;
     const key=selected.join(",");if(visited.has(key))return null;visited.add(key);
     const set=new Set(selected);
     let best=null;
     for(const w of selected){
       const o=opts.get(w);if(o.some(x=>x.deps.every(v=>set.has(v))))continue;
       const extensions=[];for(const x of o){const a=merge(selected,x.deps);if(a)extensions.push(a)}
       if(!extensions.length)return null;
       if(best===null||extensions.length<best.length)best=extensions;
     }
     if(best!==null){for(const a of best){const x=dfs(a);if(x||cap)return x}return null}
     if(selected.length===N)return validate(selected,counts);
     for(const w of order)if(!set.has(w)){const a=merge(selected,[w]);if(a){const x=dfs(a);if(x||cap)return x}}
     return null;
   }
   const guided=rank(pool)===N?dfs([]):null;
   return {dense,guided,validate,counts,rankHistogram:hist,candidates,pool,preOptions,postOptions,cap};
 }
 function edges(root){
   const r=rng(root,0x71a23d9c),a=[],seen=new Set();
   while(a.length<E){const s=r(S),b=r(N),t=s^bit[b],k=Math.min(s,t)*N+b;if(!querySet.has(s)&&!querySet.has(t)&&!seen.has(k)){seen.add(k);a.push([s,b])}}
   return a;
 }
 function score(model,t,a){if(!model)return {valid:false,exact:false,finiteMatches:0,delta:"0".repeat(E),one:"0".repeat(E),four:"0".repeat(E)};
   let m=0;for(let s=0;s<S;s++)m+=+(model(s)===t(s));
   const delta=[],one=[],four=[];for(const [s,b] of a){let x=s^bit[b],u=t(x),v=model(x);delta.push(+((t(s)^u)===(model(s)^v)));one.push(+(u===v));for(let j=1;j<4;j++){u=t(u);v=model(v)}four.push(+(u===v))}
   return {valid:true,exact:m===S,finiteMatches:m,delta:delta.join(""),one:one.join(""),four:four.join("")}
 }
 const teachers=Array.from({length:R},(_,i)=>teacher(i)),records=[];
 for(let root=0;root<R;root++){
   const t=teachers[root],ys=queryStates.map(s=>t.step(s)),l=learner(ys),e=edges(root);
   const randomCounts={optionScans:0,validationRows:0,attempts:0};let random=null;const rr=rng(root,0x9c7e15f9);
   for(let j=0;j<256;j++){randomCounts.attempts++;random=l.validate(basisRows(rr),randomCounts);if(random)break}
   const ceilingCounts={optionScans:0,validationRows:0},donorCounts={optionScans:0,validationRows:0};
   const ceiling=l.validate(t.rows,ceilingCounts),donor=l.validate(teachers[(root+1)%R].rows,donorCounts);
   assert(ceiling,"planted basis rejected");assert(t.rows.every(w=>l.candidates.includes(w)&&l.pool.includes(w)),"true basis pruned");
   const arms={};
   for(const [name,program] of [["guided",l.guided],["random",random],["ceiling",ceiling],["donor",donor]]){
     const a=score(program?.model,t.step,e);if(program)assert(a.exact,"sparse model finite mismatch");
     arms[name]={...a,rows:program?.rows??null,gates:program?.gates??null,plantedSet:!!program&&program.rows.every(w=>t.rows.includes(w))};
   }
   arms.dense=score(l.dense,t.step,e);assert(arms.dense.exact,"dense mismatch");
   arms.control=score(t.sham,t.step,e);assert(!arms.control.exact,"control must differ");
   records.push({root,teacher:{rows:t.rows,gates:t.gates,controlGates:t.shamGates},ys,edges:e,rankHistogram:l.rankHistogram,candidates:l.candidates,prunedCandidates:l.pool,preOptions:l.preOptions,postOptions:l.postOptions,search:{...l.counts,cap:l.cap},randomCounts,ceilingCounts,donorCounts,arms});
 }
 const avg=a=>a.reduce((s,x)=>s+x,0)/a.length,ones=s=>[...s].reduce((a,b)=>a+Number(b),0);
 const armNames=Object.keys(records[0].arms),summary={};
 for(const k of armNames){const a=records.map(r=>r.arms[k]);summary[k]={valid:a.filter(x=>x.valid).length,exact:a.filter(x=>x.exact).length,plantedSet:a.filter(x=>x.plantedSet).length,finiteMatches:a.reduce((s,x)=>s+x.finiteMatches,0),finiteEvaluated:a.filter(x=>x.valid).length*S,delta:avg(a.map(x=>ones(x.delta)/E)),one:avg(a.map(x=>ones(x.one)/E)),four:avg(a.map(x=>ones(x.four)/E))}}
 const d=records.map(r=>+r.arms.guided.exact-+r.arms.random.exact),mu=avg(d),sd=Math.sqrt(d.reduce((s,x)=>s+(x-mu)**2,0)/(R-1));
 const stat=a=>({min:Math.min(...a),mean:avg(a),max:Math.max(...a)});
 return {summary:{experiment:"LT-MECHSCALE-03",verdict:"REDESIGN_OR_PILOT_ONLY",roots:R,cases:R*E,oracleQueriesPerRoot:queryStates.length,primary:{mean:mu,rootSD:sd,wins:d.filter(x=>x>0).length,losses:d.filter(x=>x<0).length,ties:d.filter(x=>x===0).length,scientificFloor:.1,calibratedSham:false,confirmationAllocated:false},arms:summary,candidates:stat(records.map(x=>x.candidates.length)),pruned:stat(records.map(x=>x.prunedCandidates.length)),preOptions:stat(records.map(x=>x.preOptions)),postOptions:stat(records.map(x=>x.postOptions)),dfsAttempts:stat(records.map(x=>x.search.dfsAttempts)),optionScans:stat(records.map(x=>x.search.optionScans)),rankChecks:stat(records.map(x=>x.search.rankChecks)),caps:records.filter(x=>x.search.cap).length,randomAttempts:stat(records.map(x=>x.randomCounts.attempts)),randomOptionScans:stat(records.map(x=>x.randomCounts.optionScans)),randomValidationRows:stat(records.map(x=>x.randomCounts.validationRows)),rankMatricesPerRoot:S-1},queryStates,records};
}
process.stdout.write(JSON.stringify(run())+'\n');
