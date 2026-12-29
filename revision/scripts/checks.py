"""Fixed-fit checks. Run after stats.py. No training or model selection."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
W=Path(__file__).resolve().parents[1]
D=W/'work'
R=W/'results'
seeds=[11,23,37,53,71]
splits=['train','val','test']
bounds=[0,21449,26045,30642]
rows=[];blocks=[]
B=2000
for j in range(3,10):
 s=f'N{j}'
 d=np.load(D/(s+'.npz'))
 ix=np.concatenate([d['ix_'+k] for k in splits])
 x=d['x']
 H=x[ix,2]<2
 part=np.searchsorted(bounds[1:],ix,side='right')
 # Physical half-width. The background is held fixed for all EC offsets.
 widths=.2*d['iqr']*d['sd']
 # Fraction of the uniform offset interval that takes at least one EC reading
 # outside the observation screen. The same offset applies to the whole history.
 ec=np.lib.stride_tricks.sliding_window_view(x[:,3],72)[ix-72]
 assert (ec.min()>=20 and ec.max()<=65000)
 w=widths[2]
 risk=lambda margin:np.maximum(0,w-margin)/(2*w)
 out=risk(ec.min(1)-20)+risk(65000-ec.max(1))
 neg=risk(ec.min(1))
 arr=np.stack([np.load(D/s/str(r)/'effects.npz')['effect'] for r in seeds],1).astype(float)
 z=np.stack([arr[:,:,2],arr.sum(2)],-1)
 for label,sel in [('Record',part>=0),('Test',part==2)]:
  h=sel&H
  avg=lambda a,k:a[k].mean() if k.any() else np.nan
  rows.append([s,label,*widths,sel.sum(),h.sum(),avg(out,sel),avg(out,h),avg(neg,sel),avg(neg,h)])
  ev=np.count_nonzero(h&np.r_[True,(np.diff(ix)>1)|(~h[:-1])])
  for L in (48,72,168):
   seed=2612000+j*1000+L+300*(label=='Test')
   rng=np.random.default_rng(seed)
   tot=np.zeros((B,5,2));low=np.zeros_like(tot);n=np.zeros(B);nh=np.zeros(B)
   occupied=0;count=0
   for k in np.unique(part[sel]):
    a=(part==k)&sel
    group=(ix[a]-bounds[k]-72)//L
    m=(bounds[k+1]-bounds[k]-72+L-1)//L
    b=np.zeros((m,5,2));q=np.zeros_like(b)
    np.add.at(b,group,z[a]);np.add.at(q,group,z[a]*H[a,None,None])
    u=np.bincount(group,minlength=m)
    v=np.bincount(group[H[a]],minlength=m)
    count+=m;occupied+=np.count_nonzero(v)
    wt=rng.multinomial(m,np.ones(m)/m,size=B).astype(float)
    tot+=(wt@b.reshape(m,-1)).reshape(B,5,2)
    low+=(wt@q.reshape(m,-1)).reshape(B,5,2)
    n+=wt@u;nh+=wt@v
    np.testing.assert_allclose(b.sum(0),z[a].sum(0))
    np.testing.assert_allclose(q.sum(0),z[a&H].sum(0))
   good=nh>0
   ci=np.full((4,5),np.nan)
   if ev>=5 and occupied>=5:
    t=tot[good];p=low[good]
    ci[:2]=np.percentile(100*(p[:,:,0]/p[:,:,1]-t[:,:,0]/t[:,:,1]),[2.5,97.5],axis=0)
    ci[2:]=np.percentile(p[:,:,0]/nh[good,None]-t[:,:,0]/n[good,None],[2.5,97.5],axis=0)
   for r,v in zip(seeds,ci.T):
    blocks.append([s,label,r,L,seed,count,occupied,ev,B,good.sum(),*v])
pd.DataFrame(rows,columns='site period WT pH EC Turb CODMn AN TP TN n hyp p_out p_out_hyp p_negative p_negative_hyp'.split()).to_csv(R/'S13_Offsets.csv',index=False)
pd.DataFrame(blocks,columns='site period seed hours rng_seed blocks hyp_blocks events draws usable lo_S hi_S lo_I hi_I'.split()).to_csv(R/'S14_Blocks.csv',index=False)

