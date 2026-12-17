// LT-MECHSCALE-01. Node.js 18+; no dependencies.
function run() {
  const N=12,S=1<<N,K=79,roots=64,cases=24,budgets=[13,25,40,60,79,96];
  function assert(ok,msg){if(!ok)throw Error(msg)}
  function rng(seed){let x=seed>>>0||1;return m=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%m}}
  const masks=[0];for(let i=0;i<N;i++)masks.push(1<<i);for(let i=0;i<N;i++)for(let j=i+1;j<N;j++)masks.push((1<<i)|(1<<j));
  assert(masks.length===K,"basis size");
  const id=new Map(masks.map((m,i)=>[m,i]));
  const features=Array.from({length:S},(_,s)=>masks.map((m,i)=>(s&m)===m?i:-1).filter(i=>i>=0));
  const vectors=features.map(f=>f.reduce((v,i)=>v|(1n<<BigInt(i)),0n));
  const bits=masks.map((_,i)=>1n<<BigInt(i));
  function teacher(random){
    const gates=[],coeff=Array(K).fill(0);
    for(let j=0;j<N;j++){
      const a=[];while(a.length<4){const i=random(N);if(!a.includes(i))a.push(i)}
      const [p,q,u,v]=a,b=random(2);
      gates.push([p,q,u,v,b]);
      for(const m of [(1<<p),(1<<q),(1<<u)|(1<<v),...(b?[0]:[])])coeff[id.get(m)]^=1<<j;
    }
    const step=s=>gates.reduce((out,[p,q,u,v,b],j)=>out|((((s>>p&1)^(s>>q&1)^((s>>u&1)&(s>>v&1))^b))<<j),0);
    return {gates,coeff,step};
  }
  function acquire(random,prefix){const a=prefix.slice(),seen=new Set(a);while(a.length<budgets.at(-1)){let s=random(S);if(!seen.has(s)){seen.add(s);a.push(s)}}return a}
  function fit(xs,ys){
    const piv=Array(K).fill(null),rhs=Array(K).fill(0),coef=Array(K).fill(0);
    let eliminationXors=0,substitutionXors=0,rank=0;
    for(let j=0;j<xs.length;j++){
      let v=vectors[xs[j]],y=ys[j];
      for(let i=0;i<K&&v;i++){if(!(v&bits[i]))continue;
        if(piv[i]===null){piv[i]=v;rhs[i]=y;rank++;v=0n;y=0;break}
        v^=piv[i];y^=rhs[i];eliminationXors++;
      }
      assert(v===0n&&y===0,"inconsistent fit");
    }
    for(let i=K-1;i>=0;i--)if(piv[i]!==null){
      let y=rhs[i];for(let j=i+1;j<K;j++)if(piv[i]&bits[j]){y^=coef[j];substitutionXors++}
      coef[i]=y;
    }
    const step=s=>features[s].reduce((y,i)=>y^coef[i],0);
    assert(xs.every((s,i)=>step(s)===ys[i]),"fit does not interpolate");
    return {coef,rank,eliminationXors,substitutionXors,step};
  }
  function score(model,oracle,evals){
    const delta=[],one=[],four=[];
    for(const [s,b] of evals){const t=s^(1<<b);let a=oracle(t),p=model(t);
      delta.push(+((oracle(s)^a)===(model(s)^p)));one.push(+(a===p));
      for(let d=1;d<4;d++){a=oracle(a);p=model(p)}four.push(+(a===p));
    }
    return {delta:delta.join(""),one:one.join(""),four:four.join("")};
  }
  const rows=[];
  for(let root=0;root<roots;root++){
    const t=teacher(rng((0x4a1bc591+Math.imul(root+1,0x9e3779b9))>>>0));
    const active=acquire(rng((0xa31f8d23+Math.imul(root+1,0x85ebca6b))>>>0),masks);
    const passive=acquire(rng((0x398bc12d+Math.imul(root+1,0xc2b2ae35))>>>0),[]);
    const excluded=new Set([...active,...passive]),r=rng((0x873de125+Math.imul(root+1,0x27d4eb2d))>>>0),evals=[],seen=new Set();
    while(evals.length<cases){const s=r(S),b=r(N),flip=s^(1<<b),key=Math.min(s,flip)*N+b;if(!excluded.has(s)&&!excluded.has(flip)&&!seen.has(key)){seen.add(key);evals.push([s,b])}}
    const arms=[];
    for(const budget of budgets)for(const [name,states] of [["active",active],["passive",passive]]){
      const xs=states.slice(0,budget),ys=xs.map(t.step),f=fit(xs,ys);
      const exact=f.coef.every((v,i)=>v===t.coeff[i]);
      if(name==="active"&&budget>=K)assert(exact&&f.rank===K,"active recovery failed");
      if(name==="active"&&budget===K)for(let s=0;s<S;s++)assert(f.step(s)===t.step(s),"finite audit failed");
      arms.push({name,budget,rank:f.rank,exact,eliminationXors:f.eliminationXors,substitutionXors:f.substitutionXors,...score(f.step,t.step,evals)});
    }
    const xs=active.slice(0,K),ys=xs.map(t.step),shifted=ys.slice(1).concat(ys[0]),f=fit(xs,shifted);
    arms.push({name:"sham",budget:K,rank:f.rank,exact:f.coef.every((v,i)=>v===t.coeff[i]),eliminationXors:f.eliminationXors,substitutionXors:f.substitutionXors,...score(f.step,t.step,evals)});
    rows.push({root,gates:t.gates,active,passive,evals,arms});
  }
  const sumBits=s=>[...s].reduce((a,v)=>a+Number(v),0),summary=[];
  for(const budget of budgets)for(const name of ["active","passive",...(budget===K?["sham"]:[])]){
    const a=rows.map(r=>r.arms.find(a=>a.name===name&&a.budget===budget));
    summary.push({name,budget,delta:a.reduce((s,v)=>s+sumBits(v.delta),0)/(roots*cases),one:a.reduce((s,v)=>s+sumBits(v.one),0)/(roots*cases),four:a.reduce((s,v)=>s+sumBits(v.four),0)/(roots*cases),exactRoots:a.filter(v=>v.exact).length,meanRank:a.reduce((s,v)=>s+v.rank,0)/roots,meanEliminationXors:a.reduce((s,v)=>s+v.eliminationXors,0)/roots,meanSubstitutionXors:a.reduce((s,v)=>s+v.substitutionXors,0)/roots});
  }
  const effects=rows.map(r=>(sumBits(r.arms.find(a=>a.name==="active"&&a.budget===60).delta)-sumBits(r.arms.find(a=>a.name==="passive"&&a.budget===60).delta))/cases);
  const mean=effects.reduce((s,v)=>s+v,0)/roots,sd=Math.sqrt(effects.reduce((s,v)=>s+(v-mean)**2,0)/(roots-1));
  const shams=rows.map(r=>sumBits(r.arms.find(a=>a.name==="sham").delta)/cases);
  return {experiment:"LT-MECHSCALE-01",verdict:"REDESIGN_OR_PILOT_ONLY",evidence:["synthetic development pilot","exact finite audit within planted degree-two class"],unit:"generated wiring root",n_units:roots,n_cases:roots*cases,dose:"one-bit flip",meaningfulEffect:0.10,plannedPrimaryComparisons:1,readoutExposed:true,confirmationAllocated:false,finiteAudit:{roots,statesPerRoot:S,comparisons:roots*S,passed:roots*S},primary:{budget:60,activeMinusPassive:mean,rootSD:sd,descriptiveSE:sd/Math.sqrt(roots),wins:effects.filter(x=>x>0).length,losses:effects.filter(x=>x<0).length,ties:effects.filter(x=>x===0).length},sham:{budget:79,observedMaxRootRate:Math.max(...shams),prospectiveCalibration:false},summary,rows};
}
process.stdout.write(JSON.stringify(run())+'\n');
