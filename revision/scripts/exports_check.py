"""Optional audit requiring confidential earlier station exports and xlrd."""
from pathlib import Path
import numpy as np,pandas as pd,xlrd
W=Path(__file__).resolve().parents[1]
D=W/'work'
R=W/'results'
def earlier(i):
    return W/'exports'/f'N{i}.xls'
series=[];pairs=[]
for i in range(1,10):
    s=f'N{i}'
    sh=xlrd.open_workbook(str(earlier(i))).sheet_by_index(0)
    a=pd.DataFrame([sh.row_values(k)[:10] for k in range(3,sh.nrows)])
    a.index=pd.to_datetime(a.pop(0),errors='raise')
    assert a.index.is_unique
    u=a.apply(pd.to_numeric,errors='coerce')
    g=pd.date_range('2020-01-01',periods=30642,freq='h')
    w=u.reindex(g)
    d=np.load(D/(s+'.npz'));x=d['x']
    eq=np.isclose(w,x,rtol=0,atol=1e-6)
    # Only compare with linear interpolation between two numeric on-grid endpoints.
    lin=np.isclose(w.interpolate(limit_area='inside'),x,rtol=0,atol=1e-6)
    for j,channel in enumerate(['WT','pH','DO','EC','Turb','CODMn','AN','TP','TN']):
        v=w.iloc[:,j].notna().to_numpy()
        series.append([s,channel,len(a),len(g),a.index.isin(g).sum(),v.sum(),(v&(g.hour%4==0)).sum(),eq[:,j].sum(),(~v&lin[:,j]).sum()])
    if i<3:continue
    ix=np.concatenate([d['ix_'+k] for k in ('train','val','test')])
    good=eq[ix,2]
    H=x[ix,2]<2
    fits=[np.load(D/s/str(r)/'effects.npz') for r in (11,23,37,53,71)]
    alarm=np.mean([f['base'] for f in fits],axis=0)<2
    for label,sel in [('Record',ix>=0),('Test',ix>=26045)]:
        a=sel&good
        h=a&H
        for r,f in zip((11,23,37,53,71),fits):
            e=f['effect'].astype(float)
            def delta(m):
                if not (m&H).any():return [np.nan,np.nan]
                low=e[m&H].mean(0);all_=e[m].mean(0)
                return [low[2]-all_[2],100*(low[2]/low.sum()-all_[2]/all_.sum())]
            pairs.append([s,label,r,sel.sum(),(sel&H).sum(),a.sum(),h.sum(),(h&alarm).sum(),(a&~H&alarm).sum(),*delta(sel),*delta(a)])
pd.DataFrame(series,columns='site channel export_rows grid_hours on_grid numeric numeric_at_4h equal linear_match'.split()).to_csv(R/'S16_Export.csv',index=False)
pd.DataFrame(pairs,columns='site period seed n hyp verified_n verified_hyp verified_ensemble_hits verified_ensemble_false_alarms delta_I delta_S verified_delta_I verified_delta_S'.split()).to_csv(R/'S17_Targets.csv',index=False)

