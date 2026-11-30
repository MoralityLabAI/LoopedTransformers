"""Deterministic synthetic operational tests, no model or GPU needed."""
from pathlib import Path
import tempfile,json
from journal import Journal, encoded, atomic, key, sha


def reject(f, cls=ValueError):
    try: f()
    except cls: return
    raise AssertionError('expected rejection')


def run():
    m={'roots':[{'root_id':'a'},{'root_id':'b'}], 'depths':[3,4], 'arms':[('plain',0.),('post_scale',.25),('history_rotate',.25)]}
    def row(k): return dict(zip(('root','depth','arm','beta'),k), correct=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'campaign'
        j=Journal(d,m)
        with j.open():
            j.parity([{'same_top1':True}]);j.put(row(j.plan[0]));j.put(row(j.plan[1]));j.put(row(j.plan[2]))
            reject(j.finish);reject(lambda:j.put(row(j.plan[2])))
            def concurrent():
                with Journal(d,m,True).open(): pass
            reject(concurrent,RuntimeError)
        def changed():
            with Journal(d,{**m,'depths':[4]},True).open(): pass
        reject(changed)
        (d/'cells'/'.partial-crash').write_text('{')
        k=Journal(d,m,True)
        with k.open():
            assert len(k.rows)==3;k.parity([{'same_top1':True}]);reject(lambda:k.parity([{'same_top1':False}]))
            for cell in k.plan:
                if cell not in k.rows:k.put(row(cell))
            k.finish()
        other=Path(tmp)/'fresh';fresh=Journal(other,m)
        with fresh.open():
            fresh.parity([{'same_top1':True}])
            for cell in fresh.plan:fresh.put(row(cell))
            fresh.finish()
        assert (d/'records.jsonl').read_bytes()==(other/'records.jsonl').read_bytes()
        assert (d/'complete.json').read_bytes()==(other/'complete.json').read_bytes()
        with Journal(d,m,True).open() as done: assert len(done.rows)==len(done.plan)
        p=d/'cells'/'000002.json';original=p.read_bytes();bad=json.loads(original);bad['record']['correct']=False;p.write_bytes(encoded(bad))
        def resume():
            with Journal(d,m,True).open(): pass
        reject(resume);p.write_bytes(original)
        bad=json.loads(original);bad['record']['arm']='history_rotate';bad['record_sha256']=sha(encoded(bad['record']));p.write_bytes(encoded(bad));reject(resume);p.write_bytes(original)
        p.unlink();reject(resume);p.write_bytes(original)
        (d/'records.jsonl').write_text('corrupt');reject(resume)
    print('PASS: interruption/resume byte parity, plan mismatch, lock, incomplete, duplicate, parity drift, tamper, wrong key, missing cell, completed-output corruption')


if __name__=='__main__':run()
