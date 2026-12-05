// CATLOOP-18–20: finite relevance, neural transfer, bounded acquisition.
function closeTail(){
 const cfg={seeds:[611,631,647,661,673,691,709,727],width:8,updates:96,batch:12,lr:.018,auxWeight:.5,trainLen:[6,12],testLen:[16,24],cal:96,test:192,arms:["terminal","B","C","XOR","D","A","invB","noisyB"],profiles:[[8,1,1],[1,8,1],[1,1,8]],goals:["B","C","XOR"],tieChannels:["B","C","XOR","D","invB"]};
 const H=cfg.width,K=H*H+H,head=9*K,P=head+4*(H+1),ck=(x,m)=>{if(!x)throw Error(m)},mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
 const bits=s=>[s>>3&1,s>>2&1,s>>1&1,s&1],answer=(s,g)=>{const [,b,c]=bits(s);return g===0?b:g===1?c:b^c};
 function tr(s,o){if(!o)return s;if(o<=4)return s^(1<<(4-o));return s&~(1<<(8-o))}
 function oracle(w){let a=[0,0,0,0];for(const o of w){if(o>=1&&o<=4)a[o-1]^=1;if(o>=5)a[o-5]=0}return 8*a[0]+4*a[1]+2*a[2]+a[3]}
 let oracleWords=0;function enumerate(w){ck(w.reduce(tr,0)===oracle(w),"oracle mismatch");oracleWords++;if(w.length<4)for(let o=0;o<9;o++)enumerate(w.concat(o))}enumerate([]);
 function channel(s,name){const [a,b,c,d]=bits(s);return name==="A"?a:name==="B"||name==="noisyB"?b:name==="C"?c:name==="D"?d:name==="XOR"?b^c:1-b}
 // Exact integer masses: 4 copies per uniform state, BSC 1/4 for noisyB.
 function mi(counts){let total=counts.flat(2).reduce((s,x)=>s+x,0),v=0;for(const a of counts){let n=a.flat().reduce((s,x)=>s+x,0);for(let y=0;y<a.length;y++)for(let z=0;z<2;z++){const c=a[y][z];if(c)v+=c/total*Math.log2(c*n/(a[y].reduce((s,x)=>s+x,0)*a.reduce((s,x)=>s+x[z],0)))}}return v}
 const finite=[];
 for(const name of cfg.arms.slice(1)){
  const full=Array.from({length:2},()=>Array.from({length:8},()=>[0,0])),goal=Array.from({length:3},()=>Array.from({length:2},()=>Array.from({length:2},()=>[0,0])));
  for(let s=0;s<16;s++)for(let k=0;k<4;k++){let z=channel(s,name);if(name==="noisyB"&&k===0)z^=1;const a=s>>3;full[a][s&7][z]++;for(let g=0;g<3;g++)goal[g][a][answer(s,g)][z]++}
  const totalMI=mi(full),goalMI=goal.map(mi);
  const accuracyGain=goal.map(c=>{let n=0,correct=0,base=0;for(const a of c){n+=a.flat().reduce((s,x)=>s+x,0);base+=Math.max(...a.map(r=>r[0]+r[1]));for(let z=0;z<2;z++)correct+=Math.max(...a.map(r=>r[z]))}return (correct-base)/n});
  finite.push({name,totalMI,goalMI,accuracyGain,fullCounts:full,goalCounts:goal,profileMI:cfg.profiles.map(w=>w.reduce((s,v,i)=>s+v*goalMI[i],0)/10),profileBayesGain:cfg.profiles.map(w=>w.reduce((s,v,i)=>s+v*accuracyGain[i],0)/10)});
 }
 ck(cfg.tieChannels.every(t=>Math.abs(finite.find(x=>x.name===t).totalMI-1)<1e-12),"equal MI");
 ck(finite.find(x=>x.name==="D").goalMI.every(v=>v===0),"nuisance independence");
 let draws=0;
 function bank(seed,n,lo,hi,used){
  ck(n%48===0,"balanced block");const r=rng(seed),rows=[];
  for(let block=0;block<n/48;block++){
   const cells=Array.from({length:48},(_,i)=>[i%16,Math.floor(i/16)]);
   for(let i=cells.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[cells[i],cells[j]]=[cells[j],cells[i]]}
   for(const [state,g] of cells){
    let found=false;for(let attempt=0;attempt<4096;attempt++){draws++;let len=lo+Math.floor(r()*(hi-lo+1)),word=Array.from({length:len},()=>Math.floor(r()*9)),key=word.join("");if(used.has(key)||word.reduce(tr,0)!==state)continue;ck(oracle(word)===state,"root");used.add(key);const u=r();rows.push({word,state,g,y:answer(state,g),aux:Object.fromEntries(cfg.arms.slice(1).map(t=>[t,channel(state,t)^+(t==="noisyB"&&u<.25)]))});found=true;break}ck(found,"sampling bound");
   }
  }return rows;
 }
 const sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x)),sp=x=>Math.max(x,0)+Math.log1p(Math.exp(-Math.abs(x))),bit=x=>+(x>=0);
 function init(seed){const r=rng(seed),w=new Float64Array(P);for(let o=0;o<9;o++){const off=o*K;for(let j=0;j<H;j++){for(let k=0;k<H;k++)w[off+j*H+k]=(r()-.5)*.65+(j===k?.55:0);w[off+H*H+j]=(r()-.5)*.25}}for(let j=head;j<P;j++)w[j]=(r()-.5)*.65;return w}
 function step(w,h,o){const a=new Float64Array(H),off=o*K;for(let j=0;j<H;j++){let z=w[off+H*H+j];for(let k=0;k<H;k++)z+=w[off+j*H+k]*h[k];a[j]=Math.tanh(z)}return a}
 function logit(w,h,g){let off=head+g*(H+1),z=w[off+H];for(let j=0;j<H;j++)z+=w[off+j]*h[j];return z}
 function loss(w,x,arm,g){
  const hs=[new Float64Array(H)];for(const o of x.word)hs.push(step(w,hs.at(-1),o));const h=hs.at(-1);let adj=new Float64Array(H),l=0;
  for(const [q,y,scale] of [[x.g,x.y,1],[3,x.aux[arm],arm==="terminal"?0:cfg.auxWeight]]){if(!scale)continue;const z=logit(w,h,q),dz=scale*(sig(z)-y),off=head+q*(H+1);l+=scale*(sp(z)-y*z);if(g){g[off+H]+=dz;for(let j=0;j<H;j++){g[off+j]+=dz*h[j];adj[j]+=dz*w[off+j]}}}
  if(g)for(let t=x.word.length-1;t>=0;t--){const off=x.word[t]*K,next=new Float64Array(H);for(let j=0;j<H;j++){const a=adj[j]*(1-hs[t+1][j]**2);g[off+H*H+j]+=a;for(let k=0;k<H;k++){g[off+j*H+k]+=a*hs[t][k];next[k]+=a*w[off+j*H+k]}}adj=next}
  return l;
 }
 const costs={trainUpdates:0,trainForward:0,trainReverse:0,calForward:0,testForward:0};
 function evaluate(w,rows,kind){let totals=[0,0,0],correct=[0,0,0],losses=[0,0,0],outcomes=[];for(const x of rows){let h=new Float64Array(H);for(const o of x.word)h=step(w,h,o);const z=logit(w,h,x.g),p=+(bit(z)===x.y);totals[x.g]++;correct[x.g]+=p;losses[x.g]+=sp(z)-x.y*z;outcomes.push(p);costs[kind+"Forward"]+=x.word.length}
  const accuracy=correct.map((n,g)=>n/totals[g]),ce=losses.map((n,g)=>n/totals[g]);return {totals,correct,accuracy,ce,outcomes,profileAccuracy:cfg.profiles.map(w=>w.reduce((s,v,i)=>s+v*accuracy[i],0)/10),profileCE:cfg.profiles.map(w=>w.reduce((s,v,i)=>s+v*ce[i],0)/10)}
 }
 const results=[],gradientErrors={},budgetRows=[];
 for(const seed of cfg.seeds){
  const used=new Set(),train=bank(seed+100000,cfg.updates*cfg.batch,6,12,used),cal=bank(seed+200000,cfg.cal,16,24,used),test=bank(seed+300000,cfg.test,16,24,used);ck(used.size===train.length+cal.length+test.length,"split custody");
  const tokens=rows=>rows.reduce((s,r)=>s+r.word.length,0),token4=tokens(train.slice(0,4*cfg.batch));budgetRows.push({seed,trainTokens:tokens(train),token4,calTokens:tokens(cal),testTokens:tokens(test)});
  if(seed===cfg.seeds[0])for(const arm of cfg.arms){const w=init(seed),g=new Float64Array(P),x=train[0];loss(w,x,arm,g);let e=0;for(let j=0;j<P;j++){const old=w[j],d=1e-5;w[j]=old+d;const hi=loss(w,x,arm);w[j]=old-d;const lo=loss(w,x,arm);w[j]=old;e=Math.max(e,Math.abs((hi-lo)/(2*d)-g[j]))}ck(e<1e-7,"gradient");gradientErrors[arm]=e}
  for(const arm of cfg.arms){
   const w=init(seed),m=new Float64Array(P),v=new Float64Array(P),stages=[];let cal4;
   for(let t=1;t<=cfg.updates;t++){
    const g=new Float64Array(P);for(const x of train.slice((t-1)*cfg.batch,t*cfg.batch)){loss(w,x,arm,g);costs.trainForward+=x.word.length;costs.trainReverse+=x.word.length}
    const c1=1-.9**t,c2=1-.999**t;for(let j=0;j<P;j++){const z=g[j]/cfg.batch;m[j]=.9*m[j]+.1*z;v[j]=.999*v[j]+.001*z*z;w[j]-=cfg.lr*(m[j]/c1)/(Math.sqrt(v[j]/c2)+1e-8)}costs.trainUpdates++;
    if(t===4)cal4=evaluate(w,cal,"cal");
    if(t===48||t===96)stages.push({t,...evaluate(w,test,"test")});
   }
   results.push({seed,arm,cal4,stages,labels:train.length,auxLabels:arm==="terminal"?0:train.length});
  }
 }
 const decisions=[];
 for(const seed of cfg.seeds){const r=results.filter(x=>x.seed===seed);for(let profile=0;profile<3;profile++){
   const relevance=cfg.goals[profile],selected=r.reduce((a,b)=>b.cal4.profileCE[profile]<a.cal4.profileCE[profile]?b:a),at=(name,t)=>r.find(x=>x.arm===name).stages.find(x=>x.t===t).profileAccuracy[profile];
   for(const t of [48,96])decisions.push({seed,profile,t,relevance,relevanceAccuracy:at(relevance,t),tieAverage:mean(cfg.tieChannels.map(x=>at(x,t))),h4Target:selected.arm,h4Accuracy:at(selected.arm,t),terminal:at("terminal",t),nuisance:at("D",t),hindsightBest:Math.max(...r.map(x=>at(x.arm,t)))});
 }}
 const summaries=[];
 for(let profile=0;profile<3;profile++)for(const t of [48,96]){const r=decisions.filter(x=>x.profile===profile&&x.t===t),v={profile:cfg.goals[profile],t};for(const k of ["relevanceAccuracy","tieAverage","h4Accuracy","terminal","nuisance","hindsightBest"])v[k]=mean(r.map(x=>x[k]));summaries.push(v)}
 const primary=cfg.seeds.map(seed=>({seed,delta:mean(decisions.filter(x=>x.seed===seed&&x.t===96).map(x=>x.relevanceAccuracy-x.tieAverage))}));
 const means=cfg.arms.map(arm=>({arm,at96:cfg.goals.map((_,i)=>mean(results.filter(x=>x.arm===arm).map(x=>x.stages[1].accuracy[i]))),at48:cfg.goals.map((_,i)=>mean(results.filter(x=>x.arm===arm).map(x=>x.stages[0].accuracy[i])))}));
 const perDecision={relevance:{updates:96,forward:mean(budgetRows.map(x=>x.trainTokens)),reverse:mean(budgetRows.map(x=>x.trainTokens)),calForward:0},h4:{updates:124,forward:mean(budgetRows.map(x=>x.trainTokens+7*x.token4)),reverse:mean(budgetRows.map(x=>x.trainTokens+7*x.token4)),calForward:8*mean(budgetRows.map(x=>x.calTokens))}};
 return {schema:"catloop.tail.pilot.v1",cfg,parameters:P,oracleWords,finite,gradientErrors,means,summaries,primary,meanPrimary:mean(primary.map(x=>x.delta)),decisions,results,cost:{actual:costs,perDecision,budgetRows,generatorDraws:draws,finiteMassRowsPerChannel:64,scope:"Recurrent visits, not wall time. H4 measures all 8 arms then continues cached selected branch; no cold atlas savings claim. Finite enumeration counts separately."},modelCalls:0,evidence:"Public synthetic development; oracle auxiliary targets; balanced states and goals; eight paired model/corpus units; retrospective goal mixtures; no prospective inference or native mechanism claim."};
}
console.log(JSON.stringify(closeTail()));
