// CATLOOP-11: exact counterexample-guided training, matched-budget CPU pilot.
function catloopCounterexample(){
  const cfg={seeds:[211,223,239,251,263,277,293,307],warmup:64,rounds:192,batch:16,challenge:8,lr:.8,scale:1000000,acquisitionDepth:32,certDepth:64,readout:256,arms:["fixed_balanced","yoked_random","yoked_hard_mining","counterexample"],checkEvery:16};
  const check=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  const ri=(r,n)=>Math.floor(r()*n);
  const transition=(y,o)=>o===2?1-y:o>=3?0:y;
  function exact(word){let p=0;for(let i=word.length-1;i>=0;i--){if(word[i]>=3)break;if(word[i]===2)p^=1}return p}
  function randomWord(r,n,y){for(let a=0;a<512;a++){const word=Array.from({length:n},()=>ri(r,5));if(exact(word)===y)return {word,y,draws:a+1}}throw Error("rejection sampling bound")}
  const sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));
  const quant=w=>Array.from(w,x=>Math.round(cfg.scale*sig(x)));
  function forward(w,word){const p=[0];for(const o of word){const a=sig(w[2*o]),b=sig(w[2*o+1]);p.push(a+(b-a)*p.at(-1))}return p}
  function lossgrad(w,x,g){const p=forward(w,x.word),pr=p.at(-1),y=x.y;let adj=(pr-y)/(pr*(1-pr));
    if(g)for(let i=x.word.length-1;i>=0;i--){const o=x.word[i],a=sig(w[2*o]),b=sig(w[2*o+1]);g[2*o]+=adj*(1-p[i])*a*(1-a);g[2*o+1]+=adj*p[i]*b*(1-b);adj*=b-a}
    return -y*Math.log(pr)-(1-y)*Math.log1p(-pr);
  }
  function step(w,rows){check(rows.length===cfg.batch,"batch size");const g=new Float64Array(10);for(const x of rows)lossgrad(w,x,g);for(let j=0;j<10;j++)w[j]-=cfg.lr*g[j]/rows.length}
  function exactPredict(q,word){let n=0n,d=1n,M=BigInt(cfg.scale);for(const o of word){let a=BigInt(q[2*o]),b=BigInt(q[2*o+1]);n=a*d+(b-a)*n;d*=M}return +(2n*n>=d)}
  function reach(q,D){
    const M=BigInt(cfg.scale),a=q.map(BigInt);let d=1n,s=[{lo:0n,hi:0n,lw:[],hw:[]},null],first=null;const rows=[];
    for(let t=1;t<=D;t++){
      const n=[null,null];
      for(let y=0;y<2;y++)if(s[y])for(let o=0;o<5;o++){
        const ny=transition(y,o),l=a[2*o],delta=a[2*o+1]-l;
        for(const [v,w] of [[s[y].lo,s[y].lw],[s[y].hi,s[y].hw]]){
          const z=l*d+delta*v,word=[...w,o];if(!n[ny])n[ny]={lo:z,hi:z,lw:word,hw:word};
          if(z<n[ny].lo){n[ny].lo=z;n[ny].lw=word}if(z>n[ny].hi){n[ny].hi=z;n[ny].hw=word}
        }
      }
      d*=M;s=n;
      const bad0=2n*s[0].hi>=d,bad1=2n*s[1].lo<d,passed=!bad0&&!bad1;
      const worst=[{word:s[0].hw,y:0},{word:s[1].lw,y:1}];
      if(!passed&&first===null){const w=worst[bad0?0:1];check(exact(w.word)===w.y&&exactPredict(q,w.word)!==w.y,"first failure replay");first={depth:t,word:w.word,y:w.y,predicted:1-w.y}}
      rows.push({depth:t,passed,worst});
    }
    return {safeThrough:first?first.depth-1:D,first,rows};
  }
  function brute(q,D){const p=Array(D).fill(true);function visit(w){if(w.length&&exactPredict(q,w)!==exact(w))p[w.length-1]=false;if(w.length<D)for(let o=0;o<5;o++)visit([...w,o])}visit([]);return p}
  const auditQ=[0,cfg.scale,0,cfg.scale,cfg.scale,0,0,0,0,0];
  check(reach(auditQ,64).safeThrough===64,"oracle certificate");
  let err=0;const x={word:[2,0,3,1,2,0,2],y:exact([2,0,3,1,2,0,2])},w=Float64Array.from({length:10},(_,i)=>(i-5)/10),g=new Float64Array(10);lossgrad(w,x,g);
  for(let j=0;j<10;j++){const a=w[j],e=1e-5;w[j]=a+e;const hi=lossgrad(w,x);w[j]=a-e;const lo=lossgrad(w,x);w[j]=a;err=Math.max(err,Math.abs((hi-lo)/(2*e)-g[j]))}
  check(err<1e-7,"finite difference parity");
  function sample(r,n,lo,hi){return Array.from({length:n},(_,i)=>randomWord(r,lo+ri(r,hi-lo+1),i%2))}
  function score(q,roots){const outcomes=roots.map(x=>+(exactPredict(q,x.word)===x.y));return {accuracy:outcomes.reduce((s,v)=>s+v,0)/outcomes.length,outcomes}}
  const results=[];
  for(const seed of cfg.seeds){
    const ir=rng(seed),initial=Float64Array.from({length:10},()=>.4*(ir()-.5)),warm=initial.slice(),r0=rng(seed+100000);
    for(let t=0;t<cfg.warmup;t++)step(warm,sample(r0,cfg.batch,1,16));
    const warmDepth=reach(quant(warm),cfg.certDepth).safeThrough;
    const models=Object.fromEntries(cfg.arms.map(a=>[a,warm.slice()])),stats=Object.fromEntries(cfg.arms.map(a=>[a,{tokens:0,challengeTokens:0,challengeDistinct:new Set(),draws:0,candidates:0,trace:[]}]));
    const rbg=rng(seed+200000),rfix=rng(seed+300000),ry=rng(seed+400000),rh=rng(seed+500000);
    for(let t=0;t<cfg.rounds;t++){
      // Only the counterexample arm determines the yoking schedule. The
      // controls receive its depths and target bits, never its chosen words.
      const c=reach(quant(models.counterexample),cfg.acquisitionDepth);
      const start=Math.min(c.first?c.first.depth:cfg.acquisitionDepth,cfg.acquisitionDepth-3);
      const witnesses=c.rows.slice(start-1,start+3).flatMap(v=>v.worst);
      check(witnesses.length===cfg.challenge,"challenge count");
      for(const x of witnesses)check(exact(x.word)===x.y,"witness label");
      const bg=sample(rbg,cfg.batch-cfg.challenge,1,16);
      const fixed=Array.from({length:cfg.challenge},(_,i)=>randomWord(rfix,1+(t*4+Math.floor(i/2))%cfg.acquisitionDepth,i%2));
      const yoked=witnesses.map(x=>randomWord(ry,x.word.length,x.y));
      let hardDraws=0;const hard=witnesses.map(x=>{
        const candidates=Array.from({length:8},()=>randomWord(rh,x.word.length,x.y));
        hardDraws+=candidates.reduce((s,v)=>s+v.draws,0);
        return candidates.reduce((best,v)=>lossgrad(models.yoked_hard_mining,v)>lossgrad(models.yoked_hard_mining,best)?v:best);
      });
      const choices={fixed_balanced:fixed,yoked_random:yoked,yoked_hard_mining:hard,counterexample:witnesses};
      for(const a of cfg.arms){
        const rows=choices[a],s=stats[a];
        s.tokens+=bg.reduce((z,x)=>z+x.word.length,0)+rows.reduce((z,x)=>z+x.word.length,0);s.challengeTokens+=rows.reduce((z,x)=>z+x.word.length,0);
        for(const x of rows)s.challengeDistinct.add(x.word.join(""));
        s.draws+=a==="counterexample"?0:a==="yoked_hard_mining"?hardDraws:rows.reduce((z,x)=>z+x.draws,0);
        s.candidates+=a==="counterexample"?0:a==="yoked_hard_mining"?cfg.challenge*8:cfg.challenge;
        step(models[a],[...bg,...rows]);
        if((t+1)%cfg.checkEvery===0)s.trace.push({round:t+1,depth:reach(quant(models[a]),cfg.certDepth).safeThrough});
      }
      check(stats.counterexample.tokens===stats.yoked_random.tokens&&stats.counterexample.tokens===stats.yoked_hard_mining.tokens,"token yoking");
    }
    const ordinary=sample(rng(seed+600000),cfg.readout,8,16),long=sample(rng(seed+700000),cfg.readout,18,28),stress=sample(rng(seed+800000),cfg.readout,48,64);
    for(const arm of cfg.arms){
      const q=quant(models[arm]),c=reach(q,cfg.certDepth),s=stats[arm];check(JSON.stringify(c.rows.slice(0,4).map(r=>r.passed))===JSON.stringify(brute(q,4)),"exhaustive reachability parity");
      const a=score(q,ordinary),b=score(q,long),d=score(q,stress);
      results.push({seed,arm,warmDepth,depth:c.safeThrough,firstFailure:c.first,certifiedAtDepth:c.rows.map(r=>r.passed),endpoints:q,accuracy:a.accuracy,longAccuracy:b.accuracy,stressAccuracy:d.accuracy,outcomes:a.outcomes,longOutcomes:b.outcomes,stressOutcomes:d.outcomes,selectedLabels:(cfg.warmup+cfg.rounds)*cfg.batch,adaptiveTokens:s.tokens,challengeTokens:s.challengeTokens,challengeDistinct:s.challengeDistinct.size,candidateDraws:s.draws,acceptedCandidatesScoredOrSampled:s.candidates,exactAcquisitionSweeps:arm==="counterexample"?cfg.rounds:0,trace:s.trace});
    }
  }
  const means=cfg.arms.map(arm=>{const rows=results.filter(x=>x.arm===arm);const avg=k=>rows.reduce((s,x)=>s+x[k],0)/rows.length;return {arm,meanDepth:avg("depth"),depths:rows.map(x=>x.depth),meanWarmDepth:avg("warmDepth"),accuracy:avg("accuracy"),longAccuracy:avg("longAccuracy"),stressAccuracy:avg("stressAccuracy"),adaptiveTokens:avg("adaptiveTokens"),challengeDistinct:avg("challengeDistinct"),candidateDraws:avg("candidateDraws")}});
  const paired=cfg.seeds.map(seed=>{const r=results.filter(x=>x.seed===seed),a=r.find(x=>x.arm==="counterexample"),b=r.find(x=>x.arm==="yoked_random");return {seed,witnessDepth:a.depth,randomDepth:b.depth,delta:a.depth-b.depth,tokenMatch:a.adaptiveTokens===b.adaptiveTokens}});
  return {schema:"catloop.counterexample.pilot.v1",config:cfg,gradientMaxAbsError:err,means,paired,results,modelCalls:0,evidence:{unit:"paired initialization plus independently seeded synthetic banks",nUnits:8,nCasesPerArmPerSeed:256,primary:"certified compositional depth counterexample minus yoked random",secondary:"fixed and hard-mining comparisons; sampled readout diagnostic",physicalDose:"64 shared warmup + 192 acquisition updates, 16 terminal prefix labels per update; 8 shared background and 8 challenges in acquisition",meaningfulEffect:"two certified visits",matchedShamFloor:null,plannedPrimaryComparisons:1,actualPrimaryComparisons:1,exploratoryComparisons:2,readout:"public finite certificate adaptively used for acquisition; independent public random word banks used only after training",power:"unplanned; developmental evidence only",controls:"same initial model and background examples; yoked challenge lengths and oracle bits; same training token count; acquisition compute and raw oracle evaluations differ and are separately counted",verdict:"development diagnostic; exact finite certificate applies to quantized parameters only"}};
}
console.log(JSON.stringify(catloopCounterexample(),null,2));
