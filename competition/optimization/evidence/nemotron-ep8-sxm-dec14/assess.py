"""Diagnostic comparisons only. No substitution for the three-repeat Halo grid."""
import json, math, statistics, sys
from pathlib import Path
from scripts.benchmarks.reference.judging import check_step1_loss,check_loss_band,LOSS_MEAN_FLOOR
def read(folder):
    d=Path(folder)
    m,r=[json.loads((d/f'{n}.json').read_bytes()) for n in ['measure','recording']]
    assert m['row']=='nemotron-3.5-lightning-sft-lora-ep8' and m['world_size']==8
    assert len(r['batch_digests'])==8 and all(r['batch_digests'].values())
    assert len(r['losses'])==25 and all(map(math.isfinite,r['losses']))
    return m,r
def screen(left,right):
    a,u=read(left)
    b,v=read(right)
    for k in ('row','point','kit','data_sha256','batch_digests_sha256','gpu_name','world_size'):
        assert a[k]==b[k],k
    assert u['batch_digests']==v['batch_digests']
    x,y=u['losses'],v['losses']
    d=abs(statistics.mean(y[1:])/statistics.mean(x[1:])-1)
    return dict(control=left,candidate=right,stock_tps=a['rate'],candidate_tps=b['rate'],
                rate_ratio=b['rate']/a['rate'],wall_ratio=a['seconds']/b['seconds'],
                allocated_gib=[m['peak_mem_allocated_gib'] for m in (a,b)],
                peak_gib=[m['peak_mem_reserved_gib'] for m in (a,b)],
                matched_all_ranks=True,step1=check_step1_loss([x[0]],[y[0]]),
                band=check_loss_band([x],y,None),diagnostic_mean_drift=d,within_mean_floor=d<=LOSS_MEAN_FLOOR)
if __name__=='__main__':
    print(json.dumps(screen(*sys.argv[1:]),indent=2))
