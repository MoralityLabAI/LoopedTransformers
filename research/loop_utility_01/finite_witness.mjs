// Exact finite witnesses for LSA-02U. No neural model or external data.
// Run: node research/loop_utility_01/finite_witness.mjs
function requireLaw(ok, label) {
  if (!ok) throw new Error(label);
}
function abs(n) { return n < 0n ? -n : n; }
function countTransitions(rows) {
  const t = [0,0,0,0]; // 00, 01, 10, 11
  for (const [b,c] of rows) t[2*b+c]++;
  return t;
}
function gateScore2(rows, mask, cost2) {
  return rows.reduce((v,[b,c],i) =>
    v + ((mask >> i) & 1)*(2*(c-b)-cost2),0);
}
function run() {
  let tables=0, gates=0, partitions=0, affine=0;
  for (let n=1;n<=5;n++) {
    for (let t=0;t<4**n;t++) {
      const rows=Array.from({length:n},(_,i)=>{
        const z=(t>>(2*i))&3; return [z>>1,z&1];
      });
      const [n00,n01,n10,n11]=countTransitions(rows);
      requireLaw(n00+n01+n10+n11===n,"count partition");
      requireLaw(rows.reduce((s,[b,c])=>s+c-b,0)===n01-n10,"signed utility");
      tables++;
      for (const q of [0,1,2]) {
        const v=rows.map(([b,c])=>2*(c-b)-q);
        const oracle=v.reduce((s,x)=>s+Math.max(x,0),0);
        let groupBest=-Infinity;
        const groupOracle=[0,1].reduce((s,j)=>
          s+Math.max(0,v.reduce((a,x,i)=>a+(i%2===j?x:0),0)),0);
        let actualBest=-Infinity;
        for(let mask=0;mask<2**n;mask++){
          const score=gateScore2(rows,mask,q);
          const regret=v.reduce((s,x,i)=>s+Math.max(x,0)-(((mask>>i)&1)*x),0);
          requireLaw(oracle-score===regret && regret>=0,"oracle regret");
          actualBest=Math.max(actualBest,score);
          const groupConstant=rows.every((_,i)=>i<2 ||
            ((mask>>i)&1)===((mask>>(i%2))&1));
          if(groupConstant) groupBest=Math.max(groupBest,score);
          gates++;
        }
        requireLaw(actualBest===oracle,"oracle attainability");
        requireLaw(groupBest===groupOracle && groupOracle<=oracle,"feature quotient");
        partitions++;
      }
    }
  }
  // For F(z)=m*z+b, K equal Euler substeps from integer x.
  // z_K=num/den, den=K^K. Check endpoint-deviation inequality using BigInt.
  for(let m=-5n;m<=5n;m++)
    for(let b=-4n;b<=4n;b++)
      for(let x=-3n;x<=3n;x++)
        for(let k=1n;k<=12n;k++){
          let num=x, den=1n;
          for(let j=0n;j<k;j++){num=(k+m)*num+b*den; den*=k;}
          const base=x+m*x+b, L=abs(m), M=abs(m*x+b);
          const err=abs(num-den*base);
          if(L===0n) requireLaw(err===0n,"constant field");
          else requireLaw(err*L<=M*((k+L)**k-(1n+L)*den),"endpoint bound");
          if(m>=0n && L>0n)
            requireLaw(err*L===M*((k+L)**k-(1n+L)*den),"sharp affine witness");
          if(k===1n) requireLaw(err===0n,"K=1 identity");
          affine++;
        }
  // Illustrative discordance counts only: no denominator or independence asserted.
  const illustrative=Array.from({length:55},(_,i)=>i<30?[0,1]:[1,0]);
  const [,,regressions]=countTransitions(illustrative);
  requireLaw(regressions===25,"example regressions");
  requireLaw(illustrative.reduce((s,[b,c])=>s+c-b,0)===5,"example net");
  requireLaw(illustrative.reduce((s,[b,c])=>s+Math.max(0,c-b),0)===30,"example oracle");
  // L1=x+1, L2=2x, x=1, K=2: block-mode=19/4; layer-mode=9/2.
  const G=x=>2*x+2, damp=x=>(x+G(x))/2;
  requireLaw(damp(damp(1))===19/4 && (1+1)*(3/2)**2===9/2,"mode separation");
  // Base=2, refined=9/4. Threshold 17/8 gives different predictions.
  requireLaw(2<17/8 && 9/4>17/8,"decision boundary crossing");
  return {evidence_class:"exact finite domain; no neural result",
    binary_tables:tables, binary_gate_cost_checks:gates,
    feature_partition_cost_checks:partitions, affine_endpoint_checks:affine,
    example:{repairs:30,regressions:25,net:5,oracle_gain:30},
    block_mode:"19/4",layer_mode:"9/2",base_endpoint:4,
    scalar_endpoint:{base:"2",euler_k2:"9/4",threshold:"17/8"},
    verdict:"PASS"};
}

console.log(JSON.stringify(run(), null, 2));
