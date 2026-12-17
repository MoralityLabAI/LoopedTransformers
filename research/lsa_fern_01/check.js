function checks(){
  let n=0;const assert=(c,msg)=>{if(!c)throw Error(msg);n++};const near=(a,b,t=1e-9)=>Math.abs(a-b)<=t;
  const norm=(v,e)=>{const r=Math.sqrt(v.reduce((s,x)=>s+x*x,0)/v.length+e);return v.map(x=>x/r)};
  const h=[2,-3,4],sc=[.5,2,10];
  for(const a of sc)assert(norm(h,0).every((x,i)=>near(x,norm(h.map(v=>a*v),0)[i])),"ideal projective invariance");
  const z=[1e-6,1e-6],eps=1e-6;
  const n1=norm(z,eps)[0],n2=norm(z.map(x=>2*x),eps)[0];
  assert(n2/n1>1.99999&&n2/n1<2,"epsilon boundary");
  const r=Math.sqrt(1+eps), rad=eps/(r*r*r), tan=1/r, step=1e-5;
  assert(near((norm([1+step,1+step],eps)[0]-norm([1-step,1-step],eps)[0])/(2*step),rad,1e-9),"radial derivative");
  assert(near((norm([1+step,1-step],eps)[0]-norm([1-step,1+step],eps)[0])/(2*step),tan,1e-9),"tangent derivative");
  // Exact integer numerator/denominator test for every overlap subset.
  let dupCases=0;
  for(let m=1;m<=5;m++){
    for(let mask=0;mask<(1<<m);mask++){
      let a=0n,b=0n,c=0n,d=0n;
      for(let j=0;j<m;j++){
        const mass=BigInt(j+2),value=BigInt(3*j-2);
        a+=mass*value;b+=mass;
        if(mask&(1<<j)){c+=mass*value+mass*value;d+=mass+mass}
        else{c+=2n*mass*value;d+=2n*mass}
      }
      assert(a*d===c*b,"duplication mass");dupCases++;
    }
  }
  // Distinct values break duplication equivalence.
  assert((2*3+2*7)/4!== (2*3+2*9)/4,"different bank values");
  const b=1024,L=2048,W=256,p=2,c=6,d=2,M=2**20;
  const abs=R=>b*((p+c+d)*L+(R>1?c*W:0))/M;
  const dec=R=>b*((p+c+d)*L+c*(R-1)*W)/M;
  assert(abs(1)===20,"T1 cache");
  for(const R of [2,4,64,1024,32768])assert(abs(R)===21.5,"abstract cache constant");
  for(const [R,v] of [[1,20],[2,21.5],[64,114.5],[1024,1554.5],[32768,49170.5]])assert(dec(R)===v,"per-depth cache arithmetic");
  assert(dec(64)+b*d*(64-1)*L/M===366.5,"adaptive extra coda");
  assert(p+c*4+d===28&&c*32768===196608&&p+c*32768+d===196612,"stack visit counts");
  let u=[1,0];const seen=new Set();for(let t=0;t<4;t++){seen.add(u.join(","));assert(u[0]**2+u[1]**2===1,"bounded clock");u=[-u[1],u[0]]}
  assert(seen.size===4&&u[0]===1&&u[1]===0,"directional clock");
  return {status:"PASS",assertions:n,exact_overlap_cases:dupCases,epsilon_scale_ratio:n2/n1,radial_eigenvalue:rad,tangent_eigenvalue:tan,abstract_MiB:[20,21.5],incremental_MiB_R64_R1024_R32768:[dec(64),dec(1024),dec(32768)],scope:"Standalone mathematical/reference arithmetic; no model tests"};
}
console.log(JSON.stringify(checks(), null, 2));
