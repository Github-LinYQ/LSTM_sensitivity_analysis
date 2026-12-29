"""Use the original fits. Integrate only over offsets compatible with the EC screen."""
import numpy as np, pandas as pd, torch, json
from pathlib import Path
from model import LSTMModel,sha
import stats
W=Path(__file__).resolve().parents[1]
D=W/'work'
R=W/'results'
@torch.inference_mode()
def integrate(model,inputs,a,b,scale,n=4):
    # Uniform measure on [-a,b]. Normalize the two halves by their actual lengths.
    u,v=np.polynomial.legendre.leggauss(n)
    u=(u+1)/2
    off=np.c_[-a[:,None]*u,b[:,None]*u]
    wt=np.c_[a[:,None]*v,b[:,None]*v]/(2*(a+b)[:,None])
    assert np.allclose(wt.sum(1),1)
    out=[]
    for k in range(0,len(inputs),256):
        sl=slice(k,k+256)
        x=torch.as_tensor(inputs[sl],device='cuda')
        z=x[:,None].repeat(1,2*n,1,1)
        z[:,:,:,2]+=torch.as_tensor(off[sl]/scale,device='cuda',dtype=x.dtype)[:,:,None]
        y=model(z.flatten(0,1)).reshape(len(x),2*n)
        out.append((np.abs((y-model(x)).cpu().numpy())*wt[sl]).sum(1))
    return np.concatenate(out)
stats.records=[];stats.features=[]
for j in range(3,10):
    site=f'N{j}'
    d=np.load(D/(site+'.npz'))
    parts=['train','val','test']
    ix=np.concatenate([d['ix_'+p] for p in parts])
    part=np.repeat(range(3),[len(d['ix_'+p]) for p in parts])
    X=np.concatenate([d['X_'+p] for p in parts])
    y=d['x'][ix,2]
    ec=np.lib.stride_tricks.sliding_window_view(d['x'][:,3],72)[ix-72]
    scale=d['sd'][2];width=.2*d['iqr'][2]*scale
    a=np.minimum(width,ec.min(1)-20);b=np.minimum(width,65000-ec.max(1))
    assert (a>=0).all() and (b>=0).all() and (a+b>0).all()
    assert (ec.min(1)-a>=20-1e-9).all() and (ec.max(1)+b<=65000+1e-9).all()
    change=(a<width)|(b<width)
    control=np.flatnonzero(~change)[::100]
    effects=[]
    for r in stats.seeds:
        folder=D/site/str(r)
        params=json.loads((folder/'config.json').read_text())['hyperparameters']
        assert sha(folder/'model.pt')==json.loads((folder/'result.json').read_text())['sha']
        m=LSTMModel(params['hidden_size'],params['num_layers'],params['dropout']).cuda().eval()
        m.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
        f=np.load(folder/'effects.npz')['effect'].astype(float)
        check=integrate(m,X[control],a[control],b[control],scale)
        err=np.max(np.abs(check-f[control,2]))
        assert err<1e-4
        if change.any():
            f[change,2]=integrate(m,X[change],a[change],b[change],scale)
        print(site,r,change.sum(),len(control),err,flush=True)
        effects.append(f)
    E=np.stack(effects,1)
    for label,sel in [('Record',part>=0),('Test',part==2)]:
        stats.stats(site,label,E[sel],ix[sel],y[sel],part[sel])
df=pd.DataFrame(stats.records,columns='site seed period n n_hyp events usable min_candidates I_all I_hyp delta_I S_all S_hyp delta_S lo hi abs_lo abs_hi ref_lo ref_hi p'.split())
for _,g in df.groupby(['period','seed']):
    p=g.p.dropna().sort_values()
    df.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(np.arange(len(p),0,-1)*p.values))
df.to_csv(R/'S15_Bounded.csv',index=False)

