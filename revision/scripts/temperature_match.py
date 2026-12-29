"""Descriptive comparison of whole hypoxic runs with nonhypoxic segments.
Use only primary (symmetric) perturbations. No fitting, sampling or inference.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 23, 37, 53, 71)
PARTS = ('train', 'val', 'test')
CALIPER = 1.0

def prefix(v):
    return np.concatenate([np.zeros_like(v[:1]), np.cumsum(v, axis=0)])

def compare(site, work):
    d = np.load(work / (site + '.npz'))
    ix = np.concatenate([d['ix_'+p] for p in PARTS])
    part = np.repeat(np.arange(3), [len(d['ix_'+p]) for p in PARTS])
    x = d['x']
    h = x[ix, 2] < 2
    month = pd.date_range('2020-01-01', periods=len(x), freq='h').month.to_numpy()[ix]
    # Average the 72 preceding temperatures for each target. Overlap retains its multiplicity.
    wt = np.lib.stride_tricks.sliding_window_view(x[:,0],72)[ix-72].mean(1)
    # Round only the matching key, to avoid numerical ambiguity at exactly 1 C.
    assert np.allclose(np.round(wt,9),wt)
    eff = np.stack([np.load(work / site / str(r) / 'effects.npz')['effect']
                    for r in SEEDS], axis=1).astype(float)
    assert eff.shape == (len(ix),len(SEEDS),8) and np.isfinite(eff).all()
    counts = prefix(h.astype(int))
    temps = prefix(wt)
    sums = prefix(eff)
    # An event is a maximal consecutive run, interrupted by gaps or partition changes.
    cuts = np.flatnonzero(np.r_[True,(np.diff(ix)!=1)|(np.diff(part)!=0)|(h[:-1]!=h[1:]),True])
    for period, sel in [('Record',part>=0),('Test',part==2)]:
        events = [(a,b) for a,b in zip(cuts,cuts[1:]) if h[a] and sel[a]]
        total = int(h[sel].sum())
        assert sum(b-a for a,b in events) == total
        used, starts = 0, []
        hyp = np.zeros_like(sums[0])
        ref = hyp.copy()
        wt_diff = abs_wt_diff = 0.
        mult = np.zeros(len(ix)+1)
        for a,b in events:
            length = b-a
            # Consecutive eligible nonhypoxic targets in the same partition and start month.
            c = np.flatnonzero((part==part[a]) & (month==month[a]) & ~h)
            c = c[c+length<=len(ix)]
            c = c[(part[c+length-1]==part[a]) & (ix[c+length-1]-ix[c]==length-1)
                  & (counts[c+length]==counts[c])]
            diff = ((temps[b]-temps[a])-(temps[c+length]-temps[c]))/length
            ok = np.abs(np.round(diff,9)) <= CALIPER
            c = c[ok]
            if not len(c):
                continue
            assert (part[c]==part[a]).all() and sel[c].all()
            starts.append(len(c))
            wt_diff += length * diff[ok].mean()
            abs_wt_diff += length * np.abs(diff[ok]).mean()
            used += length
            hyp += sums[b]-sums[a]
            # Each admissible start gets equal weight within event. Sum before normalizing.
            ref += (sums[c+length]-sums[c]).mean(0)
            mult[c] += 1./len(c)
            mult[c+length] -= 1./len(c)
        weight=np.cumsum(mult[:-1])
        assert np.all(np.abs(weight[h|~sel])<1e-8)
        assert np.isclose(weight.sum(),used)
        np.testing.assert_allclose((eff*weight[:,None,None]).sum(0),ref,atol=1e-7)
        for k,seed in enumerate(SEEDS):
            row = dict(site=site,period=period,seed=seed,events=len(events),hours=total,
                       matched_events=len(starts),matched_hours=used,
                       excluded_events=len(events)-len(starts),excluded_hours=total-used,
                       min_starts=min(starts) if starts else 0,
                       median_starts=np.median(starts) if starts else 0,
                       distinct_control_hours=int((weight>1e-8).sum()))
            if used:
                a,b=hyp[k]/used,ref[k]/used
                s1,s2=100*a[2]/a.sum(),100*b[2]/b.sum()
                row.update(mean_WT_gap_C=wt_diff/used,mean_abs_WT_gap_C=abs_wt_diff/used,
                           I_EC_hyp=a[2],I_EC_control=b[2],delta_I_EC=a[2]-b[2],
                           S_EC_hyp=s1,S_EC_control=s2,delta_S_EC=s1-s2,
                           I_WT_hyp=a[0],I_WT_control=b[0],delta_I_WT=a[0]-b[0],
                           other_hyp=a.sum()-a[2],other_control=b.sum()-b[2],
                           other_pct=100*((a.sum()-a[2])/(b.sum()-b[2])-1))
            yield row

def main(work=ROOT/'work', results=ROOT/'results'):
    out=pd.DataFrame([row for i in range(3,10) for row in compare(f'N{i}',work)])
    out.to_csv(results/'S19_Temperature.csv', index=False)
    print(out.groupby(['site','period'])[['events','matched_events','hours','matched_hours','distinct_control_hours',
         'mean_abs_WT_gap_C','delta_S_EC','delta_I_EC','delta_I_WT','other_pct']].median().round(5).to_string())

if __name__=='__main__':
    main()
