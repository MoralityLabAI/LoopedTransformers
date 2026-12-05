// CATLOOP-09: portable CPU synthetic recurrent acquisition diagnostic.
// Run: node research/catloop/alignment.mjs > alignment.json
function catloopAlignment() {
  const cfg={seeds:[7,19,43,67,97],width:8,steps:48,batch:12,lr:.12,readout:192,goalBatch:24,goalWeights:[.10,.15,.60,.15],arms:["fixed","max_loss","alignment","lookahead"],families:["short_suffix","barriers","long_suffix","alternating_context"]};
  function assert(x,m){if(!x)throw Error(m)}
  function random(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  const rndInt=(r,n)=>Math.floor(r()*n);
  // Inner-to-outer unary matrix expression word. T=transpose; Z=+0;
  // I=right-multiply identity; A=add a formal matrix; M=right-multiply a formal matrix.
  // Goal: is the outermost operator of its restricted normal form T?
  function reduce(word){const stack=[];for(const o of word){if(o===0||o===1)continue;if(o===2&&stack.at(-1)===2)stack.pop();else stack.push(o)}return stack}
  function oracle(word){let t=0;for(let i=word.length-1;i>=0;i--){const o=word[i];if(o===3||o===4)break;if(o===2)t^=1}return t}
  function makeRoot(r,f,ood,id){
    const n=(ood?18:8)+rndInt(r,ood?11:9), y=r()<.5?0:1;
    for(let attempt=0;attempt<256;attempt++){
      const word=[];
      for(let j=0;j<n;j++){
        let choices;
        if(f===0)choices=j<n-4?[0,1,3,4]:[0,1,2,2];
        if(f===1)choices=[0,1,2,2,3,4];
        if(f===2)choices=j<2?[3,4]:[0,1,2,2];
        if(f===3)choices=j%2===0?[0,1,2,3]:[0,1,2,2,4];
        word.push(choices[rndInt(r,choices.length)]);
      }
      const a=oracle(word),b=+(reduce(word).at(-1)===2);
      assert(a===b,"independent oracle disagreement");
      if(a===y)return {id,f,word,y};
    }
    throw Error("rejection bound");
  }
  function pool(seed,n,ood,tag,mixture){const r=random(seed);return Array.from({length:n},(_,i)=>{let f;if(mixture){const p=r();let c=0;f=3;for(let j=0;j<4;j++){c+=cfg.goalWeights[j];if(p<c){f=j;break}}}else f=i%4;return makeRoot(r,f,ood,tag+":"+i)})}
  const H=cfg.width,P=H*H+5*H+H+H+1, u=H*H,b=u+5*H,v=b+H,c=v+H;
  function init(seed){const r=random(seed);return Float64Array.from({length:P},()=>.36*(r()-.5))}
  const sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));
  const softplus=x=>Math.max(x,0)+Math.log1p(Math.exp(-Math.abs(x)));
  function run(w,root,grad){
    let state=new Float64Array(H);const tape=grad?[state]:null;
    for(const o of root.word){const h=new Float64Array(H);for(let j=0;j<H;j++){let s=w[b+j]+w[u+5*j+o];for(let k=0;k<H;k++)s+=w[j*H+k]*state[k];h[j]=Math.tanh(s)}state=h;if(grad)tape.push(h)}
    let z=w[c];for(let j=0;j<H;j++)z+=w[v+j]*state[j];const pr=sig(z),loss=softplus(z)-root.y*z;
    if(grad){const dz=pr-root.y;grad[c]+=dz;let adj=new Float64Array(H);for(let j=0;j<H;j++){grad[v+j]+=dz*state[j];adj[j]=dz*w[v+j]}
      for(let t=root.word.length-1;t>=0;t--){const h=tape[t+1],prev=tape[t],o=root.word[t],next=new Float64Array(H);
        for(let j=0;j<H;j++){const q=adj[j]*(1-h[j]*h[j]);grad[b+j]+=q;grad[u+5*j+o]+=q;for(let k=0;k<H;k++){grad[j*H+k]+=q*prev[k];next[k]+=w[j*H+k]*q}}adj=next}
    }
    return {loss,passed:+(+(pr>=.5)===root.y)};
  }
  function batch(w,roots,withGrad){const g=withGrad?new Float64Array(P):null;let loss=0,correct=0;const outcomes=[];for(const root of roots){const r=run(w,root,g);loss+=r.loss;correct+=r.passed;outcomes.push(r.passed)}if(g)for(let j=0;j<P;j++)g[j]/=roots.length;return {loss:loss/roots.length,accuracy:correct/roots.length,g,outcomes}}
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const update=(w,g)=>Float64Array.from(w,(x,i)=>x-cfg.lr*g[i]);
  const maxIndex=a=>a.reduce((best,x,i)=>x>a[best]?i:best,0);
  // Exhaust the restricted word language up to length 6. The independent
  // stack and reverse-suffix oracles must agree; check gradient by finite differences.
  let domain=0;
  function visit(word){assert(oracle(word)===+(reduce(word).at(-1)===2),"finite oracle parity");domain++;if(word.length<6)for(let i=0;i<5;i++)visit([...word,i])}
  visit([]);
  let w=init(121),root={word:[2,0,3,1,2,0,2],y:0},g=new Float64Array(P);run(w,root,g);let err=0;
  for(let i=0;i<P;i++){const old=w[i],e=1e-5;w[i]=old+e;const hi=run(w,root,null).loss;w[i]=old-e;const lo=run(w,root,null).loss;w[i]=old;err=Math.max(err,Math.abs((hi-lo)/(2*e)-g[i]))}
  assert(err<1e-7,"finite difference failure");
  const results=[];
  for(const seed of cfg.seeds){
    const initial=init(seed);
    // Each independent initialization gets independent generated roots. The
    // identical per-step proposals/calibration bank are reused within paired arms.
    const sr=random(seed+200000), steps=Array.from({length:cfg.steps},(_,t)=>({
      train:Array.from({length:4},(_,f)=>Array.from({length:cfg.batch},(_,i)=>makeRoot(sr,f,false,`s${seed}:train:${t}:${f}:${i}`))),
      dev:Array.from({length:4},(_,f)=>Array.from({length:cfg.batch},(_,i)=>makeRoot(sr,f,false,`s${seed}:dev:${t}:${f}:${i}`))),
      goal:pool((seed*100003+t*331+900000)>>>0,cfg.goalBatch,false,`s${seed}:goal:${t}`,true)}));
    const readout=pool(seed+3100000,cfg.readout,false,`s${seed}:readout`,true);
    const ood=pool(seed+4100000,cfg.readout,true,`s${seed}:ood`,true);
    for(const arm of cfg.arms){
      let weights=initial.slice();const trace=[];
      for(let t=0;t<cfg.steps;t++){
        const s=steps[t];
        // The same candidate gradients, calibration losses, goal gradient and
        // lookahead losses are computed in every arm for an equal compute contract.
        const candidates=s.train.map(roots=>batch(weights,roots,true).g);
        const losses=s.dev.map(roots=>batch(weights,roots,false).loss);
        const goal=batch(weights,s.goal,true);
        const aligns=candidates.map(d=>dot(goal.g,d));
        const next=candidates.map(d=>update(weights,d));
        const gains=next.map(p=>goal.loss-batch(p,s.goal,false).loss);
        const selected=arm==="fixed"?t%4:arm==="max_loss"?maxIndex(losses):arm==="alignment"?maxIndex(aligns):maxIndex(gains);
        trace.push({t,selected,losses,aligns,gains,updateNorm2:dot(candidates[selected],candidates[selected])});
        weights=next[selected];
      }
      const final=batch(weights,readout,false),shift=batch(weights,ood,false);
      const familyScores=cfg.families.map((_,f)=>{const rows=readout.map((r,i)=>[r,i]).filter(([r])=>r.f===f);return {n:rows.length,correct:rows.reduce((sum,[,i])=>sum+final.outcomes[i],0)}});
      results.push({seed,arm,accuracy:final.accuracy,loss:final.loss,oodAccuracy:shift.accuracy,oodLoss:shift.loss,familyScores,outcomes:final.outcomes,oodOutcomes:shift.outcomes,trace});
    }
  }
  const means=cfg.arms.map(arm=>{const rows=results.filter(x=>x.arm===arm);return {arm,accuracy:rows.reduce((s,x)=>s+x.accuracy,0)/rows.length,oodAccuracy:rows.reduce((s,x)=>s+x.oodAccuracy,0)/rows.length,loss:rows.reduce((s,x)=>s+x.loss,0)/rows.length,oodLoss:rows.reduce((s,x)=>s+x.oodLoss,0)/rows.length}});
  const paired=cfg.seeds.map(seed=>{const a=results.filter(x=>x.seed===seed);return {seed,arms:a.map(x=>({arm:x.arm,accuracy:x.accuracy,oodAccuracy:x.oodAccuracy,delta:x.accuracy-a[0].accuracy,oodDelta:x.oodAccuracy-a[0].oodAccuracy}))}});
  return {schema:"catloop.alignment.pilot.v1",config:cfg,parameters:P,oracleExhaustiveWords:domain,gradientMaxAbsError:err,means,paired,results,modelCalls:0,evidence:{unit:"paired initialization plus independent generated corpus per seed",nUnits:5,nCasesPerArmPerSeed:192,primary:"final in-distribution exact binary readout versus fixed",secondary:"longer word readout",physicalDose:"48 SGD updates; 576 selected training roots per arm; all four candidates and identical calibration workload computed in every arm",minimumMeaningfulEffect:.05,matchedShamFloor:null,plannedComparisons:3,actualComparisons:3,readout:"public synthetic diagnostic; no sealed confirmation; goal calibration used only for acquisition",power:"unplanned, no confirmation claimed",controls:"same initialization, root banks and workload within seed",verdict:"development_diagnostic",provenance:"exact restricted-word normalizer and independent reverse scan; finite differences; shared recurrent weights"}};
}
console.log(JSON.stringify(catloopAlignment(),null,2));
