import fs from 'node:fs';
function information15(teachers,probes){
  const cfg={teacherSeeds:[401,419,443,467,491,503],replicas:2,width:6,updates:96,batch:12,lr:.018,auxWeight:.5,checkpoints:[48,96],alignmentSteps:[1,24,48,72,96],goalBatch:32,test:192,arms:["terminal","visible","clean","flip10","flip25","flip40","flip50","inverted","random_null","shuffled"],flipRates:{clean:0,flip10:.1,flip25:.25,flip40:.4,flip50:.5,inverted:1}};
  const H=cfg.width,K=H*H+H,head=6*K,P=head+2*(H+1);
  const ck=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  function tr(s,o){if(o===0)return s;if(o===1)return s^2;if(o===2)return s^1;if(o===3)return ((s&1)<<1)|(s>>1);if(o===4)return s&1;return s&2}
  function reference(w){let a=0,b=0;for(const o of w){if(o===1)a=1-a;if(o===2)b=1-b;if(o===3){const t=a;a=b;b=t}if(o===4)a=0;if(o===5)b=0}return 2*a+b}
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),bit=x=>+(x>=0),sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x)),sp=x=>Math.max(0,x)+Math.log1p(Math.exp(-Math.abs(x)));
  function bank(seed,n,lo,hi,tag,balanced,excluded,legacy){
    const r=rng(seed),rows=[],seen=new Set();
    for(let i=0;i<n;i++){
      let found=false;
      for(let j=0;j<4096;j++){
        const len=lo+Math.floor(r()*(hi-lo+1)),word=Array.from({length:len},()=>Math.floor(r()*6)),key=word.join("");
        if(excluded&&(excluded.has(key)||seen.has(key)))continue;
        const state=word.reduce(tr,0);
        if((balanced?state:state>>1)!==i%(balanced?4:2))continue;
        ck(state===reference(word),"oracle mismatch");
        const pick=legacy?Math.floor(r()*len):1+Math.floor(r()*(len-2));
        rows.push({id:tag+":"+i,word,state,pick});seen.add(key);found=true;break;
      }ck(found,"bank bound");
    }
    if(excluded)for(const key of seen)excluded.add(key);
    return {rows,seen};
  }
  function priorWords(seed){
    const c=teachers.cfg,t=bank(seed+100000,c.updates*c.batch,3,12,"13train",false,null,true),used=new Set(t.seen);
    for(const [offset,n,lo,hi] of [[200000,c.fit,6,16],[300000,c.dev,6,16],[400000,c.test,6,16],[500000,c.test,24,40],[600000,c.patch,6,16]])bank(seed+offset,n,lo,hi,"13",true,used,true);
    const s=seed+10000;
    bank(s+2000000,2304,6,12,"14train",false,used,false);
    bank(s+3000000,192,13,20,"14test",true,used,false);
    bank(s+4000000,192,32,48,"14long",true,used,false);
    return used;
  }
  function init(seed){
    const r=rng(seed),w=new Float64Array(P);
    for(let o=0;o<6;o++){const off=o*K;for(let j=0;j<H;j++){for(let k=0;k<H;k++)w[off+j*H+k]=(r()-.5)*.65+(j===k?.55:0);w[off+H*H+j]=(r()-.5)*.25}}
    for(let j=head;j<P;j++)w[j]=(r()-.5)*.65;
    return w;
  }
  function step(w,h,o){
    const a=new Float64Array(H),off=o*K;
    for(let j=0;j<H;j++){let z=w[off+H*H+j];for(let k=0;k<H;k++)z+=w[off+j*H+k]*h[k];a[j]=Math.tanh(z)}
    return a;
  }
  function hidden(w,word){let h=new Float64Array(H);for(const o of word)h=step(w,h,o);return h}
  function logit(w,h,k=0){const off=head+k*(H+1);let z=w[off+H];for(let j=0;j<H;j++)z+=w[off+j]*h[j];return z}
  function targets(rows,teacher,probe,seed){
    const axis=teacher.weights.slice(head,head+H),p=probe.headNull,r=rng(seed+1300000);
    ck(p.length===H+1&&Math.abs(dot(axis,p.slice(0,H)))<1e-9,"head null certificate");
    const raw=Array.from({length:H},()=>r()-.5),k=dot(raw,axis)/dot(axis,axis),dir=raw.map((x,i)=>x-k*axis[i]);
    ck(Math.abs(dot(dir,axis))<1e-9&&dot(dir,dir)>1e-12,"random null");
    for(const row of rows){
      const word=row.word.slice(0,row.pick+1),h=hidden(teacher.weights,word),s=reference(word);
      row.A=s>>1;row.B=s&1;row.visible=bit(logit(teacher.weights,h));
      row.clean=bit(dot(p.slice(0,H),Array.from(h))+p[H]);
      const u=r();
      for(const [name,rate] of Object.entries(cfg.flipRates))row[name]=row.clean^+(u<rate);
      row.randomScore=dot(dir,Array.from(h));
    }
    for(let v=0;v<2;v++){
      const group=rows.filter(x=>x.visible===v),n=group.reduce((s,x)=>s+x.clean,0),ordered=group.slice().sort((a,b)=>b.randomScore-a.randomScore||(a.id<b.id?-1:1));
      ordered.forEach((x,i)=>x.random_null=+(i<n));
      const sh=group.map(x=>x.clean);
      for(let i=sh.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[sh[i],sh[j]]=[sh[j],sh[i]]}
      group.forEach((x,i)=>x.shuffled=sh[i]);
      ck(group.reduce((s,x)=>s+x.random_null,0)===n&&group.reduce((s,x)=>s+x.shuffled,0)===n,"prevalence yoking");
    }
    function information(arm){
      const n=rows.length,counts=Array.from({length:2},()=>Array.from({length:2},()=>[0,0]));
      for(const x of rows)counts[x.A][x.B][x[arm]]++;
      let mi=0,entropy=0;
      for(let a=0;a<2;a++){
        const t=counts[a],nb=t.map(x=>x[0]+x[1]),nz=[t[0][0]+t[1][0],t[0][1]+t[1][1]],na=nb[0]+nb[1];
        if(!na)continue;
        for(let b=0;b<2;b++){if(nb[b])entropy-=nb[b]/n*Math.log2(nb[b]/na);for(let z=0;z<2;z++)if(t[b][z])mi+=t[b][z]/n*Math.log2(t[b][z]*na/(nb[b]*nz[z]))}
      }
      return {arm,conditionalMI:mi,conditionalEntropy:entropy,hiddenAgreement:rows.reduce((s,x)=>s+(x[arm]===x.B),0)/n,flipFromTeacher:rows.reduce((s,x)=>s+(x[arm]!==x.clean),0)/n,counts};
    }
    const infos=cfg.arms.filter(x=>x!=="terminal").map(information);
    ck(Math.abs(infos.find(x=>x.arm==="clean").conditionalMI-infos.find(x=>x.arm==="inverted").conditionalMI)<1e-12,"inversion MI symmetry");
    return {randomDirection:dir,information:infos,teacherVisibleAccuracy:rows.reduce((s,x)=>s+(x.visible===x.A),0)/rows.length};
  }
  function loss(w,row,arm,g,mode="both"){
    const h=[new Float64Array(H)],T=row.word.length;
    for(const o of row.word)h.push(step(w,h[h.length-1],o));
    let adj=new Float64Array(H),value=0;
    for(let t=T-1;t>=0;t--){
      for(let k=0;k<2;k++){
        const sc=k===0?+(t===T-1&&mode!=="aux"):(arm!=="terminal"&&t===row.pick&&mode!=="terminal"?cfg.auxWeight:0);
        if(!sc)continue;
        const y=k===0?row.state>>1:row[arm],off=head+k*(H+1),z=logit(w,h[t+1],k),dz=sc*(sig(z)-y);
        value+=sc*(sp(z)-y*z);
        if(g){g[off+H]+=dz;for(let j=0;j<H;j++){g[off+j]+=dz*h[t+1][j];adj[j]+=dz*w[off+j]}}
      }
      if(g){const off=row.word[t]*K,next=new Float64Array(H);for(let j=0;j<H;j++){const q=adj[j]*(1-h[t+1][j]**2);g[off+H*H+j]+=q;for(let k=0;k<H;k++){g[off+j*H+k]+=q*h[t][k];next[k]+=q*w[off+j*H+k]}}adj=next}
    }return value;
  }
  function batch(w,rows,arm,mode="both",grad=true){
    const g=grad?new Float64Array(P):null;let value=0;
    for(const r of rows)value+=loss(w,r,arm,g,mode);
    if(g)for(let j=0;j<P;j++)g[j]/=rows.length;
    return {g,value:value/rows.length};
  }
  function adam(w,m,v,g,t){
    const nw=w.slice(),nm=m.slice(),nv=v.slice(),delta=new Float64Array(P),c1=1-.9**t,c2=1-.999**t;
    for(let j=0;j<P;j++){nm[j]=.9*m[j]+.1*g[j];nv[j]=.999*v[j]+.001*g[j]*g[j];delta[j]=-cfg.lr*(nm[j]/c1)/(Math.sqrt(nv[j]/c2)+1e-8);nw[j]+=delta[j]}
    return {w:nw,m:nm,v:nv,delta};
  }
  function diagnostics(w,m,v,g,train,goal,arm,t){
    const gt=batch(w,train,arm,"terminal").g,ga=batch(w,train,arm,"aux").g,gg=batch(w,goal,"terminal","terminal").g;
    ck(g.every((x,i)=>Math.abs(x-gt[i]-ga[i])<1e-10),"gradient decomposition");
    const body=a=>a.slice(0,head),gb=body(gg),ab=body(ga),tb=body(gt);
    const norm=x=>Math.sqrt(dot(x,x)),den=norm(gb)*norm(ab);
    const full=adam(w,m,v,g,t),terminal=adam(w,m,v,gt,t);
    const increment=full.delta.map((x,i)=>x-terminal.delta[i]),predicted=-dot(gb,body(increment));
    const base=batch(terminal.w,goal,"terminal","terminal",false).value,actual=batch(full.w,goal,"terminal","terminal",false).value;
    return {update:t,goalGradientNorm:norm(gb),auxGradientNorm:norm(ab),terminalGradientNorm:norm(tb),auxGoalDot:dot(gb,ab),auxGoalCosine:den>1e-20?dot(gb,ab)/den:0,auxTerminalDot:dot(ab,tb),incrementalAdamNorm:norm(body(increment)),predictedMarginalGoalDecrease:predicted,actualMarginalGoalDecrease:base-actual};
  }
  function score(w,rows){
    let a=0,b=0,c=0,l=0;const outcomes=[];
    for(const r of rows){const h=hidden(w,r.word),y=r.state>>1,z=logit(w,h),v=+(bit(z)===y),s=+(bit(logit(w,step(w,h,3)))===(r.state&1)),aux=bit(logit(w,h,1));a+=v;b+=v*s;c+=+(aux===(r.state&1));l+=sp(z)-y*z;outcomes.push(""+v+s+aux)}
    const n=rows.length;return {accuracy:a/n,semantic:b/n,auxAgreement:c/n,ce:l/n,outcomes};
  }
  ck(teachers.schema==="catloop.quotient.pilot.v1"&&probes.schema==="bpd.catloop.direct_readout.v1","pinned schemas");
  const results=[],targetReceipts=[],gradientErrors={};
  for(const teacherSeed of cfg.teacherSeeds){
    const teacher=teachers.results.find(x=>x.seed===teacherSeed&&x.arm==="terminal"),probe=probes.results.find(x=>x.seed===teacherSeed&&x.trainingArm==="terminal");
    ck(teacher&&probe&&teacher.weights.length===head+H+1,"teacher shape");
    const used=priorWords(teacherSeed),prior=used.size;
    for(let rep=0;rep<cfg.replicas;rep++){
      const seed=teacherSeed+20000+rep*100000,prev=used.size;
      const train=bank(seed+5000000,cfg.updates*cfg.batch,6,12,seed+":train",false,used,false).rows;
      const goals=cfg.alignmentSteps.map((t,i)=>bank(seed+6000000+1000*i,cfg.goalBatch,32,48,seed+":goal:"+t,true,used,false).rows);
      const ordinary=bank(seed+7000000,cfg.test,13,20,seed+":test",true,used,false).rows;
      const long=bank(seed+8000000,cfg.test,32,48,seed+":long",true,used,false).rows;
      ck(used.size===prev+train.length+goals.length*cfg.goalBatch+ordinary.length+long.length,"split custody");
      const receipt=targets(train,teacher,probe,seed);
      targetReceipts.push({teacherSeed,rep,seed,priorWordsExcluded:prior,additionalWordsExcluded:prev-prior,...receipt});
      if(teacherSeed===cfg.teacherSeeds[0]&&rep===0){
        for(const arm of cfg.arms){const w=init(seed),g=new Float64Array(P),row=train[0];loss(w,row,arm,g);let err=0;
          for(let j=0;j<P;j++){const old=w[j],e=1e-5;w[j]=old+e;const hi=loss(w,row,arm);w[j]=old-e;const lo=loss(w,row,arm);w[j]=old;err=Math.max(err,Math.abs((hi-lo)/(2*e)-g[j]))}
          ck(err<1e-7,"gradient parity");gradientErrors[arm]=err}
      }
      for(const arm of cfg.arms){
        let w=init(seed),m=new Float64Array(P),v=new Float64Array(P);const stages=[],align=[];
        for(let t=1;t<=cfg.updates;t++){
          const rows=train.slice((t-1)*cfg.batch,t*cfg.batch),g=batch(w,rows,arm).g;
          const i=cfg.alignmentSteps.indexOf(t);
          if(i>=0)align.push(diagnostics(w,m,v,g,rows,goals[i],arm,t));
          const next=adam(w,m,v,g,t);w=next.w;m=next.m;v=next.v;
          if(cfg.checkpoints.includes(t))stages.push({update:t,ordinary:score(w,ordinary),long:score(w,long)});
        }
        results.push({teacherSeed,rep,seed,arm,labels:train.length,auxLabels:arm==="terminal"?0:train.length,tokens:train.reduce((s,x)=>s+x.word.length,0),stages,alignment:align,weights:Array.from(w)});
      }
    }
  }
  const means=[];
  for(const arm of cfg.arms){
    const rows=results.filter(x=>x.arm===arm),infos=targetReceipts.map(x=>x.information.find(y=>y.arm===arm)).filter(Boolean),avg=(xs,f)=>xs.reduce((s,x)=>s+f(x),0)/xs.length;
    for(const update of cfg.checkpoints){
      const s=rows.map(x=>x.stages.find(y=>y.update===update)),d=rows.flatMap(x=>x.alignment.filter(z=>z.update<=update));
      means.push({arm,update,conditionalMI:infos.length?avg(infos,x=>x.conditionalMI):null,hiddenAgreement:infos.length?avg(infos,x=>x.hiddenAgreement):null,actualFlip:infos.length?avg(infos,x=>x.flipFromTeacher):null,ordinary:avg(s,x=>x.ordinary.accuracy),long:avg(s,x=>x.long.accuracy),longSemantic:avg(s,x=>x.long.semantic),meanAuxGoalCosine:avg(d,x=>x.auxGoalCosine),meanPredictedMarginalDecrease:avg(d,x=>x.predictedMarginalGoalDecrease),meanActualMarginalDecrease:avg(d,x=>x.actualMarginalGoalDecrease),positiveMarginalFraction:avg(d,x=>+(x.actualMarginalGoalDecrease>0))});
    }
  }
  const paired=[];
  for(const t of targetReceipts){
    const r=results.filter(x=>x.seed===t.seed),s=arm=>r.find(x=>x.arm===arm).stages.at(-1).long.accuracy;
    paired.push({teacherSeed:t.teacherSeed,rep:t.rep,seed:t.seed,clean:s("clean"),flip50:s("flip50"),delta:s("clean")-s("flip50"),inverted:s("inverted"),random:s("random_null"),visible:s("visible")});
  }
  const clusters=cfg.teacherSeeds.map(seed=>{const a=paired.filter(x=>x.teacherSeed===seed);return {teacherSeed:seed,meanDelta:a.reduce((s,x)=>s+x.delta,0)/a.length}});
  return {schema:"catloop.information.pilot.v1",cfg,parameters:P,gradientErrors,targetReceipts,means,paired,clusters,results,modelCalls:0,evidence:{unit:"12 paired student corpus/initialization units nested in six fixed teacher clusters",primary:"clean minus flip50 long-word terminal exact accuracy at 96 updates",minimumEffect:.05,plannedPrimaryComparisons:1,secondary:"all dose arms, inverted, nuisance and shuffled; early checkpoint and gradient diagnostics exploratory",readout:"public development, new exact words, no prospective population power or sealed confirmation",controls:"equal active prefix target counts, positions, optimizer state initialization, training words, auxiliary weight; conditional prevalence yoking for random and shuffled; nested independent Bernoulli flips",scope:"teacher information extracted from structured synthetic recurrent network; no native checkpoint, no causal necessity or universal information law"}};
}
if(process.argv.length!==4)throw Error('usage: node information.mjs quotient_summary.json direct_readout_summary.json');
console.log(JSON.stringify(information15(JSON.parse(fs.readFileSync(process.argv[2],'utf8')),JSON.parse(fs.readFileSync(process.argv[3],'utf8')))));
