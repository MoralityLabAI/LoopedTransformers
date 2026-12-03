#!/usr/bin/env node
import { writeFileSync } from 'node:fs';
// Original finite synthetic development pilot; no external dependencies.
function runPilot() {
  "use strict";
  const models=Array.from({length:32},(_,i)=>i);
  const depths=[1,2,4,8,16], shards=["proof","logbook","procedural","repair"];
  const teacher=3;
  const check=(v,msg)=>{if(!v)throw Error(msg)};
  const sum=a=>a.reduce((x,y)=>x+y,0);
  const mean=a=>sum(a)/a.length;
  const dot=(a,b)=>sum(a.map((v,i)=>v*b[i]));
  const bits=(n,i)=>Array.from({length:n},(_,j)=>(i>>j)&1);
  function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296;};}
  function step(m,s,x){
    const q=s&1,z=s>>1;
    const v=((m&1)?q:0)^((m&2)?x:0)^((m&4)?z:0)^((m&8)?1:0);
    const w=(m&16)?x:z^x;
    return v+2*w;
  }
  function trace(m,e){
    let s=e.s;
    return e.x.map(x=>{s=step(m,s,x);return s&1;});
  }
  const last=a=>a[a.length-1];
  const correct=(m,e,t=teacher)=>Number(last(trace(m,e))===last(trace(t,e)));
  function episodes(r,n,len,p,init=4){
    return Array.from({length:n},()=>({s:Math.floor(r()*init),x:Array.from({length:len},()=>Number(r()<p))}));
  }
  function losses(data){return models.map(m=>data.map(es=>mean(es.map(e=>1-correct(m,e)))));}
  function posterior(L,h){
    const E=L.map(l=>-dot(l,h)), mx=Math.max(...E);
    const w=E.map(e=>Math.exp(e-mx));return w.map(x=>x/sum(w));
  }
  function cov(p,a,b){return dot(p,a.map((v,i)=>v*b[i]))-dot(p,a)*dot(p,b);}
  function obs(es){return models.map(m=>mean(es.map(e=>correct(m,e))));}
  function update(p,l,dose){
    const w=p.map((v,i)=>v*Math.exp(-dose*l[i]));return w.map(v=>v/sum(w));
  }
  const contrast=(p,o,l)=>-cov(p,o,l);
  const dose=.4, eps=1e-4, h=[2,2,2,2];
  const roots=[];
  let maxError=0;
  for(let root=0;root<12;root++){
    const r=rng(8101+root);
    const train=[episodes(r,24,4,.5,2),episodes(r,24,6,.1,2),episodes(r,24,2,.8,2),episodes(r,24,5,.5,4)];
    const L=losses(train), p=posterior(L,h);
    const dev=depths.map(d=>episodes(r,32,d,.5));
    const readout=depths.map(d=>episodes(r,32,d,.5));
    const O=dev.map(obs), target=O[3], evaluation=obs(readout[3]);
    const atlas=O.map(o=>shards.map((_,j)=>contrast(p,o,L.map(l=>l[j]))));
    for(let k=0;k<depths.length;k++)for(let j=0;j<shards.length;j++){
      const a=h.map((v,i)=>v+(i===j?eps:0)), b=h.map((v,i)=>v-(i===j?eps:0));
      const fd=(dot(posterior(L,a),O[k])-dot(posterior(L,b),O[k]))/(2*eps);
      maxError=Math.max(maxError,Math.abs(fd-atlas[k][j]));
    }
    const g=atlas[3], centered=g.map(v=>v-mean(g)), norm=Math.sqrt(dot(centered,centered));
    const d=centered.map(v=>norm===0?0:dose*v/norm);
    const plus=h.map((v,i)=>v+d[i]), minus=h.map((v,i)=>v-d[i]);
    check(Math.abs(sum(plus)-sum(h))<1e-10&&plus.every(v=>v>=0),"mixture budget");
    const sham=[dose/Math.sqrt(2),-dose/Math.sqrt(2),0,0];
    const base=dot(p,evaluation);
    const gain=w=>dot(posterior(L,h.map((v,i)=>v+w[i])),evaluation)-base;
    const candidates=Array.from({length:24},(_,i)=>episodes(r,1,1+i%8,.5)[0]);
    const scores=candidates.map((e,i)=>{
      const l=models.map(m=>1-correct(m,e));
      return {i,pred:contrast(p,target,l),real:dot(update(p,l,dose),evaluation)-base,length:e.x.length};
    });
    const top=[...scores].sort((a,b)=>b.pred-a.pred||a.i-b.i)[0];
    const long=[...scores].sort((a,b)=>b.length-a.length||a.i-b.i)[0];
    roots.push({root,atlas,baseline:base,mixture:{selected:gain(d),opposite:gain(d.map(v=>-v)),fixed_sham:gain(sham),predicted:dot(g,d),delta:d},taste:{selected:top.real,longest:long.real,uniform:mean(scores.map(s=>s.real)),candidates:scores},train_sizes:train.map(e=>e.length),dev_sizes:dev.map(e=>e.length),readout_sizes:readout.map(e=>e.length)});
  }
  check(maxError<1e-8,"covariance derivative");
  function partition(m){
    let classes=[0,1,0,1], rounds=0;
    while(true){
      const keys=classes.map((c,s)=>[c,classes[step(m,s,0)],classes[step(m,s,1)]].join(":"));
      const next=keys.map(k=>[...new Set(keys)].indexOf(k));
      if(next.every((v,i)=>v===classes[i]))return {classes,rounds};
      classes=next;rounds++;check(rounds<=4,"partition termination");
    }
  }
  const quotient=models.map(m=>{
    const witnesses=[];
    for(let q=0;q<2;q++)for(let x=0;x<2;x++)if((step(m,q,x)&1)!==(step(m,q+2,x)&1))witnesses.push({q,x});
    const refined=partition(m);
    for(let s=0;s<4;s++)for(let t=0;t<4;t++)if(refined.classes[s]===refined.classes[t])for(let x=0;x<2;x++)check(refined.classes[step(m,s,x)]===refined.classes[step(m,t,x)],"quotient congruence");
    check((new Set(refined.classes).size===2)===(witnesses.length===0),"witness agreement");
    return {model:m,witnesses,refined};
  });
  const train=Array.from({length:2},(_,s)=>({s,x:[0,0,0,0]}));
  const finite=[];
  for(let n=1;n<=4;n++)for(let i=0;i<2**n;i++)for(let s=0;s<4;s++)finite.push({s,x:bits(n,i)});
  const same=(a,b)=>a.every((v,i)=>v===b[i]);
  const distill=models.map(m=>({model:m,terminal:train.every(e=>correct(m,e)),trajectory:train.every(e=>same(trace(m,e),trace(teacher,e))),finite_terminal:mean(finite.map(e=>correct(m,e))),finite_trajectory:mean(finite.map(e=>Number(same(trace(m,e),trace(teacher,e)))))}));
  check(distill.every(m=>!m.trajectory||m.terminal),"distillation inclusion");
  check(distill.some(m=>m.terminal&&!m.trajectory),"counterexample needed");
  const regimes=[3,2], noise=.15;
  const adaptive=[];
  for(let i=0;i<128;i++){
    const r=rng(29101+i*101), truth=regimes[Number(r()<.5)];
    const cal=episodes(r,5,3,.5), test=episodes(r,12,5,.5);
    let weights=[.5,.5];
    const observed=cal.map(e=>last(trace(truth,e))^Number(r()<noise));
    for(let j=0;j<cal.length;j++){
      weights=weights.map((v,k)=>v*(last(trace(regimes[k],cal[j]))===observed[j]?1-noise:noise));
      weights=weights.map(v=>v/sum(weights));
    }
    const a=regimes[weights[1]>weights[0]?1:0];
    adaptive.push({root:i,regime:truth,posterior:weights,adaptive:mean(test.map(e=>correct(a,e,truth))),static:mean(test.map(e=>correct(regimes[0],e,truth))),oracle:1});
  }
  check(adaptive.every(r=>Math.abs(sum(r.posterior)-1)<1e-12),"posterior normalization");
  const mixtureSummary=Object.fromEntries(["selected","opposite","fixed_sham","predicted"].map(k=>[k,mean(roots.map(r=>r.mixture[k]))]));
  const tasteSummary=Object.fromEntries(["selected","longest","uniform"].map(k=>[k,mean(roots.map(r=>r.taste[k]))]));
  const summary={
    evidence:"PUBLIC_DEVELOPMENT_ONLY: finite Gibbs model, no neural checkpoint, no LLC estimate",
    gates:{sealed_readout:false,preregistered_confirmation:false,planned_comparisons:6,minimum_effect:0.05,physical_dose:dose,sham_floor:"unqualified; 12 development roots, one fixed equal-L2 dose",resolution:"not established; no promotion",verdict:"PILOT_ONLY"},
    "DG-SLT-01":{n_units:roots.length,unit:"generated corpus world",...mixtureSummary},
    "LT-SLT-01":{n_units:roots.length,shape:[depths.length,shards.length],depths,shards,maximum_derivative_error:maxError,mean_atlas:depths.map((_,i)=>shards.map((_,j)=>mean(roots.map(r=>r.atlas[i][j]))))},
    "RT-SLT-01":{n_units:roots.length,unit:"generated corpus world",...tasteSummary},
    "CT-SLT-01":{finite_models:models.length,valid_q_quotients:quotient.filter(q=>q.witnesses.length===0).length,invalid_q_quotients:quotient.filter(q=>q.witnesses.length>0).length,evidence:"exhaustive finite domain only"},
    "LCD-SLT-01":{finite_models:models.length,finite_cases:finite.length,terminal_compatible:distill.filter(m=>m.terminal).length,trajectory_compatible:distill.filter(m=>m.trajectory).length,terminal_only_witnesses:distill.filter(m=>m.terminal&&!m.trajectory).map(m=>m.model),worst_terminal_compatible_ood_trace:Math.min(...distill.filter(m=>m.terminal).map(m=>m.finite_trajectory)),worst_trajectory_compatible_ood_trace:Math.min(...distill.filter(m=>m.trajectory).map(m=>m.finite_trajectory))},
    "SM-SLT-01":{n_units:adaptive.length,unit:"generated regime root",adaptive:mean(adaptive.map(r=>r.adaptive)),static:mean(adaptive.map(r=>r.static)),oracle:1}
  };
  return {summary,roots,quotient,distill,adaptive};
}
const result = runPilot();
const json = JSON.stringify(process.argv.includes('--summary') ? result.summary : result, null, 2) + '\n';
const outIndex = process.argv.indexOf('--out');
if (outIndex >= 0) {
  if (!process.argv[outIndex + 1]) throw Error('missing --out path');
  writeFileSync(process.argv[outIndex + 1], json, {flag: 'wx'});
} else {
  process.stdout.write(json);
}
