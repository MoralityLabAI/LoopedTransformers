"""Exact finite deterministic backend tests, independent of torch."""
import itertools, unittest
from native_driver import generate, benchmark

class Mock:
    def __init__(self,offset=0): self.offset=offset
    def predict(self,c): return (sum(c)*3+len(c))%5
    def prefill(self,p): return list(p),self.predict(p)
    def length(self,c): return len(c)
    def argmax(self,l): return l
    def margin(self,l): return float(l)
    def draft(self,c,a,k):
        d=[a]; c=list(c)+d
        for j in range(1,k):
            t=(self.predict(c)+int(j==self.offset))%5; d.append(t); c.append(t)
        return d
    def advance(self,c,ts):
        # Mutable cache is allowed. Cropping must remove rejected suffix.
        c=list(c); ls=[]
        for t in ts: c.append(t); ls.append(self.predict(c))
        return c,ls
    def crop(self,c,n): return c[:n]
    def audit(self,c,ref,l,rl): assert c==ref and l==rl
    def sync(self): pass
    def reset_peak(self): pass
    def peak(self): return {'allocated':0,'reserved':0}
    def metadata(self): return {'device':'mock','checkpoint_sha256':'mock'}
    def greedy(self,p,n,eos=None,cap=None):
        c=list(p); out=[]
        for _ in range(n if cap is None else min(n,cap-len(p))):
            t=self.predict(c); c.append(t); out.append(t)
            if t==eos: break
        return {'tokens':out,'prefill_s':1e-6,'decode_s':1e-5,'counts':[len(out),len(out),0,0]}

class DriverTest(unittest.TestCase):
    def test_finite(self):
        checked=0
        for p in itertools.product(range(5),repeat=2):
            for k,offset,n,eos,cap in itertools.product((1,3,5),range(5),(0,1,2,7),(None,0,1,2,3,4),(2,4,9)):
                b=Mock(offset); expected=b.greedy(list(p),n,eos,cap)['tokens']; got=generate(b,list(p),n,k,eos=eos,cap=cap,audit=True)
                self.assertEqual(got['tokens'],expected); checked+=1
        self.assertEqual(checked,27000)
    def test_gate(self):
        for p in itertools.product(range(5),repeat=2):
            b=Mock(2); self.assertEqual(generate(b,list(p),20,5,(1.,3.),(1,3,5),audit=True)['tokens'],b.greedy(list(p),20)['tokens'])
    def test_benchmark(self):
        r=benchmark(Mock(2),[{'id':'a','tokens':[0,1]},{'id':'b','tokens':[1,3]}],[{'name':'w3','width':3},{'name':'w5','width':5}],n=8,repeats=3)
        self.assertEqual(r['parity_cases'],4); self.assertEqual(len(r['rows']),18)
    def test_bad_bounds(self):
        for p,n,k,cap in [([],1,3,5),([1],-1,3,5),([1],1,0,5),([1,2],1,3,1)]:
            with self.assertRaises(ValueError): generate(Mock(),p,n,k,cap=cap)

if __name__=='__main__': unittest.main()
