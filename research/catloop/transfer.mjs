import fs from 'node:fs';
function transfer14(teachers,probes){
  const cfg={seeds:[401,419,443,467,491,503],width:6,updates:192,batch:12,lr:.018,auxWeight:.5,checkpoints:[48,96,192],arms:["terminal","visible_prefix","teacher_null","random_null","shuffled_null","oracle_hidden"],test:192};
  const H=cfg.width,K=H*H+H,head=6*K,params=head+2*(H+1);
  const check=(v,m)=>{if(!v)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  function tr(s,o){if(o===0)return s;if(o===1)return s^2;if(o===2)return s^1;if(o===3)return ((s&1)<<1)|(s>>1);if(o===4)return s&1;return s&2}
  function ref(word){let a=0,b=0;for(const o of word){if(o===1)a=1-a;if(o===2)b=1-b;if(o===3){const t=a;a=b;b=t}if(o===4)a=0;if(o===5)b=0}return a*2+b}
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));
  const sp=x=>Math.max(0,x)+Math.log1p(Math.exp(-Math.abs(x)));
  const bit=x=>+(x>=0);
  function bank(seed,n,lo,hi,tag,balanced,excluded,legacy){
    const r=rng(seed),rows=[],seen=new Set();
    for(let i=0;i<n;i++){
      let accepted=false;
      for(let j=0;j<4096;j++){
        const len=lo+Math.floor(r()*(hi-lo+1)),word=Array.from({length:len},()=>Math.floor(r()*6)),key=word.join("");
        if(excluded&&(excluded.has(key)||seen.has(key)))continue;
        const s=word.reduce(tr,0);
        if((balanced?s:s>>1)!==i%(balanced?4:2))continue;
        check(s===ref(word),"oracle parity");
        const pick=legacy?Math.floor(r()*len):1+Math.floor(r()*(len-2));
        rows.push({id:tag+":"+i,word,state:s,pick});
        seen.add(key);accepted=true;break;
      }
      check(accepted,"bank rejection bound");
    }
    if(excluded)for(const key of seen)excluded.add(key);
    return {rows,seen};
  }
  function legacyWords(seed){
    const c=teachers.cfg,old=bank(seed+100000,c.updates*c.batch,3,12,"oldtrain",false,null,true),used=new Set(old.seen);
    for(const [offset,n,lo,hi] of [[200000,c.fit,6,16],[300000,c.dev,6,16],[400000,c.test,6,16],[500000,c.test,24,40],[600000,c.patch,6,16]])bank(seed+offset,n,lo,hi,"old",true,used,true);
    return used;
  }
  function init(seed){const r=rng(seed),w=new Float64Array(params);
    for(let o=0;o<6;o++){const off=o*K;for(let j=0;j<H;j++){for(let k=0;k<H;k++)w[off+j*H+k]=(r()-.5)*.65+(j===k?.55:0);w[off+H*H+j]=(r()-.5)*.25}}
    for(let j=head;j<params;j++)w[j]=(r()-.5)*.65;
    return w;
  }
  function step(w,h,o){const a=new Float64Array(H),off=o*K;for(let j=0;j<H;j++){let z=w[off+H*H+j];for(let k=0;k<H;k++)z+=w[off+j*H+k]*h[k];a[j]=Math.tanh(z)}return a}
  function hidden(w,word){let h=new Float64Array(H);for(const o of word)h=step(w,h,o);return h}
  function logits(w,h,which){const off=head+which*(H+1);let z=w[off+H];for(let j=0;j<H;j++)z+=w[off+j]*h[j];return z}
  function project(a,axis){const k=dot(a,axis)/dot(axis,axis);return a.map((v,i)=>v-k*axis[i])}
  function assignTargets(rows,teacher,probe,seed){
    const axis=teacher.weights.slice(head,head+H),p=probe.headNull;
    check(p.length===H+1&&Math.abs(dot(p.slice(0,H),axis))<1e-9,"teacher head-null pin");
    const r=rng(seed+1300000),dir=project(Array.from({length:H},()=>r()-.5),axis);
    const norm=Math.sqrt(dot(dir,dir));check(norm>1e-9,"random null norm");
    for(const row of rows){
      const prefix=row.word.slice(0,row.pick+1),h=hidden(teacher.weights,prefix),s=ref(prefix),hv=bit(logits(teacher.weights,h,0));
      const latent=bit(dot(p.slice(0,H),Array.from(h))+p[H]);
      row.prefixState=s;row.teacherVisible=hv;row.teacherHidden=latent;row.oracleHidden=s&1;row.randomScore=dot(dir,Array.from(h))/norm;
    }
    // Match latent prevalence exactly within the teacher-visible strata.
    // The random direction itself is never fitted to semantic labels.
    for(let v=0;v<2;v++){
      const group=rows.filter(x=>x.teacherVisible===v);
      const count=group.reduce((s,x)=>s+x.teacherHidden,0);
      const ordered=group.slice().sort((a,b)=>b.randomScore-a.randomScore||(a.id<b.id?-1:1));
      ordered.forEach((row,i)=>row.randomHidden=+(i<count));
      const sh=group.map(x=>x.teacherHidden);
      for(let i=sh.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[sh[i],sh[j]]=[sh[j],sh[i]]}
      group.forEach((row,i)=>row.shuffledHidden=sh[i]);
      check(group.reduce((s,x)=>s+x.randomHidden,0)===count&&group.reduce((s,x)=>s+x.shuffledHidden,0)===count,"stratum prevalence");
    }
    const fields=["teacherHidden","randomHidden","shuffledHidden","teacherVisible","oracleHidden"];
    return {n:rows.length,randomDirection:dir,targets:fields.map(field=>({field,ones:rows.reduce((s,x)=>s+x[field],0),hiddenAgreement:rows.reduce((s,x)=>s+(x[field]===x.oracleHidden),0)/rows.length})),teacherVisibleAccuracy:rows.reduce((s,x)=>s+(x.teacherVisible===(x.prefixState>>1)),0)/rows.length};
  }
  const target=(r,arm)=>arm==="visible_prefix"?r.teacherVisible:arm==="teacher_null"?r.teacherHidden:arm==="random_null"?r.randomHidden:arm==="shuffled_null"?r.shuffledHidden:r.oracleHidden;
  function loss(w,row,arm,g){
    const h=[new Float64Array(H)],T=row.word.length;
    for(const o of row.word)h.push(step(w,h[h.length-1],o));
    let adj=new Float64Array(H),value=0;
    for(let t=T-1;t>=0;t--){
      for(let k=0;k<2;k++){
        const sc=k===0?+(t===T-1):(arm!=="terminal"&&t===row.pick?cfg.auxWeight:0);
        if(!sc)continue;
        const y=k===0?row.state>>1:target(row,arm),off=head+k*(H+1),z=logits(w,h[t+1],k),dz=sc*(sig(z)-y);
        value+=sc*(sp(z)-y*z);
        if(g){g[off+H]+=dz;for(let j=0;j<H;j++){g[off+j]+=dz*h[t+1][j];adj[j]+=dz*w[off+j]}}
      }
      if(g){
        const off=row.word[t]*K,next=new Float64Array(H);
        for(let j=0;j<H;j++){const q=adj[j]*(1-h[t+1][j]**2);g[off+H*H+j]+=q;for(let k=0;k<H;k++){g[off+j*H+k]+=q*h[t][k];next[k]+=q*w[off+j*H+k]}}
        adj=next;
      }
    }
    return value;
  }
  function score(w,rows){
    let visible=0,aux=0,swap=0,joint=0,ce=0;const outcomes=[];
    for(const x of rows){
      const h=hidden(w,x.word),z=logits(w,h,0),y=x.state>>1,v=+(bit(z)===y),a=+(bit(logits(w,h,1))===(x.state&1)),s=+(bit(logits(w,step(w,h,3),0))===(x.state&1));
      visible+=v;aux+=a;swap+=s;joint+=+(v&&s);ce+=sp(z)-y*z;
      outcomes.push(""+v+a+s);
    }
    const n=rows.length;
    return {visible:visible/n,auxHidden:aux/n,swapHidden:swap/n,semantic:joint/n,ce:ce/n,outcomes};
  }
  const results=[],targetReceipts=[],gradientErrors={};
  check(teachers.schema==="catloop.quotient.pilot.v1"&&probes.schema==="bpd.catloop.direct_readout.v1","input schemas");
  for(const teacherSeed of cfg.seeds){
    const teacher=teachers.results.find(x=>x.seed===teacherSeed&&x.arm==="terminal"),probe=probes.results.find(x=>x.seed===teacherSeed&&x.trainingArm==="terminal");
    check(teacher&&probe&&teacher.weights.length===head+H+1&&teacher.ref.cols.join(",")==="0,4","source shape");
    const used=legacyWords(teacherSeed),prior=used.size,seed=teacherSeed+10000;
    const train=bank(seed+2000000,cfg.updates*cfg.batch,6,12,seed+":train",false,used,false).rows;
    const ordinary=bank(seed+3000000,cfg.test,13,20,seed+":test",true,used,false).rows;
    const long=bank(seed+4000000,cfg.test,32,48,seed+":long",true,used,false).rows;
    check(used.size===prior+train.length+ordinary.length+long.length,"word custody");
    const targetReceipt=assignTargets(train,teacher,probe,seed);
    targetReceipts.push({seed,teacherSeed,priorWordsExcluded:prior,...targetReceipt});
    if(teacherSeed===cfg.seeds[0]){
      for(const arm of cfg.arms){
        const w=init(seed),g=new Float64Array(params),x=train[0];
        loss(w,x,arm,g);let error=0;
        for(let j=0;j<params;j++){const z=w[j],e=1e-5;w[j]=z+e;const a=loss(w,x,arm);w[j]=z-e;const b=loss(w,x,arm);w[j]=z;error=Math.max(error,Math.abs((a-b)/(2*e)-g[j]))}
        check(error<1e-7,"gradient finite difference");gradientErrors[arm]=error;
      }
    }
    for(const arm of cfg.arms){
      const w=init(seed),m=new Float64Array(params),v=new Float64Array(params),stages=[],lossTrace=[];
      for(let t=1;t<=cfg.updates;t++){
        const g=new Float64Array(params);let l=0;
        for(let i=(t-1)*cfg.batch;i<t*cfg.batch;i++)l+=loss(w,train[i],arm,g);
        const c1=1-.9**t,c2=1-.999**t;
        for(let j=0;j<params;j++){const z=g[j]/cfg.batch;m[j]=.9*m[j]+.1*z;v[j]=.999*v[j]+.001*z*z;w[j]-=cfg.lr*(m[j]/c1)/(Math.sqrt(v[j]/c2)+1e-8)}
        if(t%24===0)lossTrace.push({update:t,batchLoss:l/cfg.batch});
        if(cfg.checkpoints.includes(t))stages.push({update:t,ordinary:score(w,ordinary),long:score(w,long)});
      }
      results.push({seed,teacherSeed,arm,selectedWords:train.length,selectedTokens:train.reduce((s,r)=>s+r.word.length,0),terminalLabels:train.length,auxiliaryLabels:arm==="terminal"?0:train.length,stages,lossTrace,weights:Array.from(w)});
    }
  }
  const means=[];
  for(const arm of cfg.arms)for(const update of cfg.checkpoints){
    const a=results.filter(x=>x.arm===arm).map(x=>x.stages.find(z=>z.update===update)),mean=(part,key)=>a.reduce((s,x)=>s+x[part][key],0)/a.length;
    means.push({arm,update,visible:mean("ordinary","visible"),longVisible:mean("long","visible"),semantic:mean("ordinary","semantic"),longSemantic:mean("long","semantic"),auxHidden:mean("ordinary","auxHidden"),longAuxHidden:mean("long","auxHidden"),ce:mean("ordinary","ce")});
  }
  const paired=cfg.seeds.map(s=>{
    const a=results.filter(x=>x.teacherSeed===s),end=x=>x.stages.at(-1).long.visible,teacher=a.find(x=>x.arm==="teacher_null");
    return {teacherSeed:s,teacher:end(teacher),terminal:end(a.find(x=>x.arm==="terminal")),visiblePrefix:end(a.find(x=>x.arm==="visible_prefix")),randomNull:end(a.find(x=>x.arm==="random_null")),shuffled:end(a.find(x=>x.arm==="shuffled_null")),oracle:end(a.find(x=>x.arm==="oracle_hidden"))};
  });
  return {schema:"catloop.transfer.pilot.v1",cfg,parameters:params,gradientErrors,targetReceipts,means,paired,results,modelCalls:0,evidence:{unit:"six paired teacher/student initialization and corpus units",primary:"192-update long-word terminal accuracy, teacher_null versus visible_prefix",secondary:"random-null, shuffled-null, terminal and oracle hidden controls; early checkpoints descriptive",meaningfulEffect:0.05,matchedShamFloor:null,power:"no prospective confirmation; six units",training:"2304 unique words per arm; all active auxiliaries use identical prefix positions and number of targets; terminal-only has no auxiliary; same terminal loss weight; fixed alpha=0.5",readout:"new exact words, excluding every prior teacher bank word per seed; readouts longer than training, never used for training or selection; public shared grammar",controls:"random direction projected into actual teacher head nullspace; random threshold by rank and shuffling match teacher-hidden label counts within teacher-visible strata",verdict:"development diagnostic, not a native-model or mechanistic causal claim"}};
}
if(process.argv.length!==4)throw Error('usage: node transfer.mjs quotient_summary.json direct_readout_summary.json');
console.log(JSON.stringify(transfer14(JSON.parse(fs.readFileSync(process.argv[2],'utf8')),JSON.parse(fs.readFileSync(process.argv[3],'utf8')))));
