// LT-MECHSCALE-02: dependency-free Node.js 18+ runner.
function run() {
  const N=12,S=1<<N,K=79,ROOTS=64,M=24,SB=[5,9,13,17,25],GB=[13,25,40,60,79,96];
  const assert=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let x=seed>>>0||1;return m=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%m}}
  function random(root,salt){return rng((salt+Math.imul(root+1,0x9e3779b9))>>>0)}
  const basis=[0],pairs=[];
  for(let i=0;i<N;i++)basis.push(1<<i);
  for(let i=0;i<N;i++)for(let j=i+1;j<N;j++){const p=(1<<i)|(1<<j);pairs.push(p);basis.push(p)}
  const basisSet=new Set(basis),cand=[];
  for(const l of pairs)for(const a of pairs)if(!(l&a))for(let b=0;b<2;b++)cand.push([l,a,b]);
  assert(cand.length===5940&&basis.length===K,"class sizes");
  const ids=Array.from({length:cand.length},(_,i)=>i);
  const truth=Array(S);
  function predictionRow(s){
    if(!truth[s]){
      const row=new Uint8Array(cand.length);
      for(let j=0;j<cand.length;j++){const [l,a,b]=cand[j],x=s&l;row[j]=+(x!==0&&x!==l)^+((s&a)===a)^b}
      truth[s]=row;
    }
    return truth[s];
  }
  function sparseModel(cs){if(cs.some(x=>x.length===0))return null;const picks=cs.map(x=>x[0]);return s=>{const row=predictionRow(s);let y=0;for(let j=0;j<N;j++)y|=row[picks[j]]<<j;return y}}
  function fitSparse(xs,ys){
    let cs=Array.from({length:N},()=>ids),filter=0;
    for(let i=0;i<xs.length;i++){
      const row=predictionRow(xs[i]),y=ys[i];
      cs=cs.map((c,j)=>{filter+=c.length;return c.filter(k=>row[k]===(y>>j&1))});
    }
    return {cs,filter,select:0,model:sparseModel(cs)};
  }
  function buildTeacher(root){
    const r=random(root,0x412916ed),gates=Array.from({length:N},()=>ids[r(ids.length)]);
    const direct=sparseModel(gates.map(i=>[i]));
    const t=random(root,0xb0271f51),ops=[];
    for(let i=0;i<72;i++){let a=t(N),b=t(N-1);if(b>=a)b++;ops.push([a,b])}
    const forward=new Uint16Array(S),inverse=new Uint16Array(S),seen=new Uint8Array(S);
    for(let s=0;s<S;s++){let u=s;for(const [a,b] of ops)u^=(u>>b&1)<<a;assert(!seen[u],"basis map not invertible");seen[u]=1;forward[s]=u;inverse[u]=s;}
    for(let s=0;s<S;s++)assert(inverse[forward[s]]===s&&forward[inverse[s]]===s,"inverse mismatch");
    return {gates,ops,direct,conjugated:s=>forward[direct(inverse[s])]};
  }
  const features=Array.from({length:S},(_,s)=>basis.map((m,i)=>(s&m)===m?i:-1).filter(i=>i>=0));
  const bits=basis.map((_,i)=>1n<<BigInt(i));
  const vec=features.map(a=>a.reduce((x,i)=>x|bits[i],0n));
  function fitDense(xs,ys){
    const piv=Array(K).fill(null),rhs=Array(K).fill(0),coef=Array(K).fill(0);
    let rank=0,elimination=0,substitution=0,inconsistent=false;
    for(let j=0;j<xs.length;j++){
      let v=vec[xs[j]],y=ys[j];
      for(let i=0;i<K&&v;i++)if(v&bits[i]){
        if(piv[i]===null){piv[i]=v;rhs[i]=y;rank++;v=0n;y=0;break}
        v^=piv[i];y^=rhs[i];elimination++;
      }
      if(y!==0)inconsistent=true;
    }
    for(let i=K-1;i>=0;i--)if(piv[i]!==null){
      let y=rhs[i];for(let j=i+1;j<K;j++)if(piv[i]&bits[j]){y^=coef[j];substitution++}
      coef[i]=y;
    }
    const model=inconsistent?null:s=>features[s].reduce((x,i)=>x^coef[i],0);
    if(model)assert(xs.every((s,i)=>model(s)===ys[i]),"dense interpolation");
    return {model,rank,elimination,substitution};
  }
  function score(model,teacher,edges){
    if(!model)return {valid:false,exact:false,delta:"0".repeat(M),one:"0".repeat(M),four:"0".repeat(M)};
    const delta=[],one=[],four=[];
    for(const [s,b] of edges){let a=teacher(s^(1<<b)),p=model(s^(1<<b));delta.push(+((teacher(s)^a)===(model(s)^p)));one.push(+(a===p));for(let i=1;i<4;i++){a=teacher(a);p=model(p)}four.push(+(a===p))}
    return {valid:true,exact:basis.every(s=>model(s)===teacher(s)),delta:delta.join(""),one:one.join(""),four:four.join("")};
  }
  function evalEdges(root,view){
    const r=random(root,view?0xf1b1b512:0x65c174f3),edges=[],banned=new Set(),seen=new Set();
    while(edges.length<M){const s=r(S),b=r(N),t=s^(1<<b),k=Math.min(s,t)*N+b;if(!basisSet.has(s)&&!basisSet.has(t)&&!seen.has(k)){edges.push([s,b]);seen.add(k);banned.add(s);banned.add(t)}}
    return {edges,banned};
  }
  function fresh(r,banned,seen,local){let s;do{s=r(S)}while(banned.has(s)||seen.has(s)||(local&&local.has(s)));return s}
  function fixed(r,banned,prefix,teacher,trajectory=false,max=96){
    const xs=[],ys=[],seen=new Set();
    while(xs.length<max){
      const last=ys.at(-1);
      const s=xs.length<prefix.length?prefix[xs.length]:(trajectory&&last!==undefined&&!seen.has(last)&&!banned.has(last)?last:fresh(r,banned,seen));
      assert(!seen.has(s)&&!banned.has(s),"acquisition collision");
      xs.push(s);ys.push(teacher(s));seen.add(s);
    }
    return {xs,ys};
  }
  function adaptive(r,banned,teacher){
    const xs=[],ys=[],seen=new Set(),snapshots={};
    let cs=Array.from({length:N},()=>ids),filter=0,select=0;
    for(let q=1;q<=SB.at(-1);q++){
      let best=-1,chosen=-1;const pool=new Set();
      for(let i=0;i<16;i++){
        const s=fresh(r,banned,seen,pool);pool.add(s);const row=predictionRow(s);let value=0;
        for(const c of cs){let ones=0;for(const k of c)ones+=row[k];select+=c.length;value+=Math.min(ones,c.length-ones)/c.length}
        if(value>best){best=value;chosen=s}
      }
      const y=teacher(chosen),row=predictionRow(chosen);seen.add(chosen);xs.push(chosen);ys.push(y);
      cs=cs.map((c,j)=>{filter+=c.length;return c.filter(k=>row[k]===(y>>j&1))});
      assert(cs.every(c=>c.length>0),"direct adaptive excluded true class");
      if(SB.includes(q))snapshots[q]={cs,filter,select,model:sparseModel(cs)};
    }
    return {xs,ys,snapshots};
  }
  const all=[[],[]];let finite=0;
  for(let root=0;root<ROOTS;root++){
    const t=buildTeacher(root);
    for(let view=0;view<2;view++){
      const teacher=view?t.conjugated:t.direct,{edges,banned}=evalEdges(root,view);
      const rand=fixed(random(root,0x72be71c1+view*13),banned,[],teacher);
      const struct=fixed(random(root,0x18bc6931+view*13),banned,basis,teacher);
      const arms=[],seq={random:rand,structured:struct};
      if(!view){seq.trajectory=fixed(random(root,0xc38711d5),banned,[],teacher,true,SB.at(-1));seq.adaptive=adaptive(random(root,0x2b832ef7),banned,teacher)}
      const shifted=ys=>ys.slice(1).concat(ys[0]);
      for(const budget of SB)for(const name of (view?["random"]:["random","trajectory","adaptive"])){
        const a=seq[name],xs=a.xs.slice(0,budget),ys=a.ys.slice(0,budget);
        for(const sham of [false,true]){
          const f=!sham&&name==="adaptive"?a.snapshots[budget]:fitSparse(xs,sham?shifted(ys):ys);
          if(!sham&&!view)assert(f.model&&xs.every((s,i)=>f.model(s)===ys[i]),"direct sparse interpolation");
          const o=score(f.model,teacher,edges);
          arms.push({method:"sparse_"+name+(sham?"_sham":""),budget,counts:f.cs.map(c=>c.length),filter:f.filter,select:f.select,...o});
        }
      }
      for(const budget of GB)for(const name of ["random","structured"])for(const sham of (name==="structured"?[false,true]:[false])){
        const a=seq[name],xs=a.xs.slice(0,budget),ys=a.ys.slice(0,budget),f=fitDense(xs,sham?shifted(ys):ys),o=score(f.model,teacher,edges);
        if(!sham)assert(f.model,"true dense fit inconsistent");
        if(!sham&&name==="structured"&&budget===79){assert(f.rank===K&&o.exact,"degree two certificate");for(let s=0;s<S;s++){assert(f.model(s)===teacher(s),"finite state mismatch");finite++}}
        arms.push({method:"dense_"+name+(sham?"_sham":""),budget,rank:f.rank,elimination:f.elimination,substitution:f.substitution,...o});
      }
      const acquisition={};
      for(const [k,a] of Object.entries(seq)){
        assert(a.xs.every(s=>!banned.has(s))&&new Set(a.xs).size===a.xs.length,"readout overlap");
        acquisition[k]={xs:a.xs,ys:a.ys};
      }
      all[view].push({root,gates:t.gates,ops:view?t.ops:[],edges,acquisition,arms});
    }
  }
  const num=s=>[...s].reduce((a,b)=>a+Number(b),0),mean=a=>a.reduce((s,x)=>s+x,0)/a.length,summary=[];
  for(let v=0;v<2;v++)for(const {method,budget} of all[v][0].arms){
    const a=all[v].map(r=>r.arms.find(x=>x.method===method&&x.budget===budget));
    summary.push({view:v?"conjugated":"direct",method,budget,delta:mean(a.map(x=>num(x.delta)/M)),one:mean(a.map(x=>num(x.one)/M)),four:mean(a.map(x=>num(x.four)/M)),exactRoots:a.filter(x=>x.exact).length,validRoots:a.filter(x=>x.valid).length,meanFilter:mean(a.map(x=>x.filter||0)),meanSelect:mean(a.map(x=>x.select||0)),meanElimination:mean(a.map(x=>x.elimination||0)),meanSubstitution:mean(a.map(x=>x.substitution||0))});
  }
  const contrast=(a,b)=>all[0].map(r=>(num(r.arms.find(x=>x.method===a&&x.budget===13).delta)-num(r.arms.find(x=>x.method===b&&x.budget===13).delta))/M);
  const d=contrast("sparse_adaptive","sparse_random"),sham=contrast("sparse_adaptive_sham","sparse_random_sham"),mu=mean(d),sd=Math.sqrt(d.reduce((s,x)=>s+(x-mu)**2,0)/(ROOTS-1));
  assert(finite===ROOTS*2*S,"finite total");
  return {summary:{experiment:"LT-MECHSCALE-02",verdict:"REDESIGN_OR_PILOT_ONLY",unit:"teacher wiring root; two paired coordinate views",roots:ROOTS,casesPerViewPerCell:ROOTS*M,physicalDose:"single bit flip in observed coordinates",meaningfulFloor:0.10,primaryComparisons:1,readoutExposed:true,confirmationAllocated:false,finite:{passed:finite,expected:ROOTS*2*S},primary:{budget:13,mean:mu,sd,se:sd/Math.sqrt(ROOTS),wins:d.filter(x=>x>0).length,losses:d.filter(x=>x<0).length,ties:d.filter(x=>x===0).length,conditionalShamMean:mean(sham),conditionalShamMaxAbs:Math.max(...sham.map(Math.abs)),calibrated:false},cells:summary},direct:all[0],conjugated:all[1]};
}
process.stdout.write(JSON.stringify(run())+'\n');
