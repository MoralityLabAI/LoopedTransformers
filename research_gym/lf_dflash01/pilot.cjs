"use strict";
function runPilot(){
  "use strict";
  const D=12,V=8,K=8,H=16,TRAIN=32,DEV=16,ARMS=["final","first","fusion","delta"],SEEDS=[31,37],FITS=[101,103];
  function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296;};}
  function vec(n,r,scale=1){return Array.from({length:n},()=>scale*(2*r()-1));}
  function argmax(a){let j=0;for(let i=1;i<a.length;i++)if(a[i]>a[j])j=i;return j;}
  function check(x,m){if(!x)throw Error(m);}
  function teacher(seed){
    const r=rng(seed), W=Array.from({length:D},()=>vec(D,r,1.5/Math.sqrt(D))), E=Array.from({length:V},()=>vec(D,r,0.8)), O=Array.from({length:V},()=>vec(D,r,1/Math.sqrt(D)));
    function step(s){
      let h=s.h.map((x,i)=>0.65*x+E[s.t][i]);const visits=[];
      for(let l=0;l<4;l++){h=W.map((row,i)=>Math.tanh(0.55*h[i]+0.3*E[s.t][i]+row.reduce((a,x,j)=>a+x*h[j],0)));visits.push(h);}
      const t=argmax(O.map(row=>row.reduce((a,x,j)=>a+x*h[j],0)));
      return {token:t,state:{h,t},visits};
    }
    return step;
  }
  // Each root has a distinct random initial context and prompt token.
  function root(seed){const r=rng(seed);return {h:vec(D,r,2),t:Math.floor(r()*V)};}
  function trace(step,s){const states=[],tokens=[];for(let i=0;i<H;i++){states.push(s);const a=step(s);tokens.push(a.token);s=a.state;}return {states,tokens};}
  function feature(visits,arm){
    let a;
    if(arm==="first")a=Array(4).fill(visits[0]);
    else if(arm==="final")a=Array(4).fill(visits[3]);
    else if(arm==="fusion")a=visits;
    else a=[visits[0],...visits.slice(1).map((v,l)=>v.map((x,i)=>x-visits[l][i]))];
    return [...a.flat(),1];
  }
  function rows(step,tr,arm){
    return tr.states.slice(0,H-K+1).map((s,i)=>({x:feature(step(s).visits,arm),y:tr.tokens.slice(i,i+K)}));
  }
  const P=4*D+1;
  function fit(data,seed){
    const r=rng(seed), W=Array.from({length:K},()=>Array.from({length:V},()=>vec(P,r,.025)));
    for(let ep=0;ep<8;ep++){
      const order=data.map((_,i)=>i);for(let i=order.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]];}
      for(const id of order){const {x,y}=data[id];for(let k=0;k<K;k++){
        const logits=W[k].map(w=>w.reduce((a,z,i)=>a+z*x[i],0)), max=Math.max(...logits), ex=logits.map(z=>Math.exp(z-max)), sum=ex.reduce((a,b)=>a+b,0);
        for(let v=0;v<V;v++){const g=.065*((v===y[k]?1:0)-ex[v]/sum);for(let j=0;j<P;j++)W[k][v][j]+=g*x[j];}
      }}
    }
    return x=>W.map(w=>argmax(w.map(row=>row.reduce((a,z,i)=>a+z*x[i],0))));
  }
  function accept(proposed,truth){let a=0;while(a<proposed.length&&a<truth.length&&proposed[a]===truth[a])a++;return a;}
  // Serial reference verifier; the next state is always the verified target's.
  function verifyRound(step,state,proposed,remaining){
    let accepted=0,calls=0;const emitted=[];
    for(const token of proposed.slice(0,remaining)){
      const next=step(state);calls++;state=next.state;emitted.push(next.token);
      if(token!==next.token)return {state,accepted,calls,emitted};
      accepted++;
    }
    if(emitted.length<remaining){const next=step(state);calls++;state=next.state;emitted.push(next.token);}
    return {state,accepted,calls,emitted};
  }
  const inc=s=>({token:s+1,state:s+1});
  const v1=verifyRound(inc,0,[1,9,3],4),v2=verifyRound(inc,0,[1,2],4),v3=verifyRound(inc,0,[1,2,3],1);
  check(v1.accepted===1&&v1.calls===2&&v1.state===2&&v1.emitted.join()==="1,2","mismatch rollback");
  check(v2.accepted===2&&v2.calls===3&&v2.emitted.join()==="1,2,3","bonus");
  check(v3.accepted===1&&v3.calls===1&&v3.emitted.join()==="1","horizon");
  check(accept([1,9,3],[1,2,3])===1,"prefix metric");
  const records=[],preflights=[];
  for(const seed of SEEDS){
    const step=teacher(seed);
    const train=Array.from({length:TRAIN},(_,i)=>trace(step,root(seed*100000+1000+i*7919)));
    const dev=Array.from({length:DEV},(_,i)=>{const id=seed*100000+500000+i*7919;const s=root(id);return {id,s,tr:trace(step,s)};});
    const seen=new Set(Array.from({length:TRAIN},(_,i)=>seed*100000+1000+i*7919));check(dev.every(x=>!seen.has(x.id)),"split overlap");
    for(const arm of ARMS){
      const data=train.flatMap(tr=>rows(step,tr,arm));
      for(const fitSeed of FITS){
        const predict=fit(data,fitSeed);
        for(const {id,s,tr} of dev){
          const offline=rows(step,tr,arm);
          const proposals=offline.map(({x,y})=>({p:predict(x),y}));
          const offlinePrefixSums=Object.fromEntries([2,4,8].map(k=>[k,proposals.reduce((a,{p,y})=>a+accept(p.slice(0,k),y),0)]));
          for(const k of [2,4,8]){
            let state=s, emitted=[],rounds=0,accepted=0,targetCalls=0,draftTokens=0,featureCalls=0,plannedVerifySlots=0;
            while(emitted.length<H){
              const n=Math.min(k,H-emitted.length);
              const proposed=predict(feature(step(state).visits,arm)).slice(0,n);featureCalls++;
              const rem=H-emitted.length;const a=verifyRound(step,state,proposed,rem);
              plannedVerifySlots+=Math.min(n+1,rem);
              emitted.push(...a.emitted);state=a.state;rounds++;accepted+=a.accepted;targetCalls+=a.calls;draftTokens+=n;
            }
            check(emitted.join()===tr.tokens.join(),"greedy mismatch");
            check(targetCalls===H,"serial verifier cost");
            records.push({teacher_seed:seed,root_id:id,fit_seed:fitSeed,arm,k,offline_positions:offline.length,offline_accepted:offlinePrefixSums[k],emitted:H,rounds,accepted,target_calls:targetCalls,extra_feature_target_calls:featureCalls,draft_tokens:draftTokens,planned_parallel_verify_slots:plannedVerifySlots,parity:true});
          }
        }
      }
    }
    const pilot=dev.map(({id})=>{
      const find=(arm,fitSeed)=>records.find(x=>x.teacher_seed===seed&&x.root_id===id&&x.arm===arm&&x.fit_seed===fitSeed&&x.k===8).offline_accepted;
      const denom=(H-K+1)*K;
      return {unit_id:String(id),paired_effect:(find("fusion",101)+find("fusion",103)-find("final",101)-find("final",103))+"/"+(2*denom),sham_effects:[(find("final",101)-find("final",103))+"/"+denom]};
    });
    preflights.push({schema_version:1,experiment_id:"LF-DFLASH-01/teacher-"+seed,independent_unit:"random initial context conditional on frozen synthetic teacher",alpha:"0.05",scientific_min_effect:"0.05",target_effect:"0.10",measurement_resolution:"1/144",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,pilot});
  }
  const summary=ARMS.flatMap(arm=>[2,4,8].map(k=>{
    const a=records.filter(x=>x.arm===arm&&x.k===k),sum=f=>a.reduce((s,x)=>s+f(x),0);
    return {arm,k,rows:a.length,offline_prefix_fraction:sum(x=>x.offline_accepted)/sum(x=>x.offline_positions*k),emitted_per_round:sum(x=>x.emitted)/sum(x=>x.rounds),target_calls:sum(x=>x.target_calls),extra_feature_target_calls:sum(x=>x.extra_feature_target_calls),planned_parallel_verify_slots:sum(x=>x.planned_parallel_verify_slots),parity_failures:a.filter(x=>!x.parity).length};
  }));
  return {schema:"lf-dflash-01-synthetic-engineering/v1",scope:"exposed synthetic engineering; random frozen tied RNN, serial verification, no native KV or acceleration claim",parameters_per_drafter:K*V*P,train_roots_per_teacher:TRAIN,dev_roots_per_teacher:DEV,teacher_seeds:SEEDS,fit_seeds:FITS,tests:4,summary,records,preflights};
}
process.stdout.write(JSON.stringify(runPilot(), null, 2)+"\n");
