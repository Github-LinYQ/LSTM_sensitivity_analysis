from pathlib import Path
import numpy as np,pandas as pd,json,os,hashlib
W=Path(__file__).resolve().parents[1];D=W/'work';R=W/'results';R.mkdir(exist_ok=True)
F=['WT','pH','EC','Turb','CODMn','AN','TP','TN']
S=['N'+str(i) for i in range(3,10)]
seeds=[11,23,37,53,71]
B=2000
def runs(mask,ix):
 b=np.flatnonzero(np.r_[True,(np.diff(ix)!=1)|(mask[:-1]!=mask[1:]),True])
 return list(zip(b[:-1],b[1:]))
def response(x):return x[...,0]*100/x[...,1]
def qs(a):return np.nanpercentile(a,[2.5,97.5],axis=0)
def stats(s,group,X,ix,y,part):
 rng=np.random.default_rng(251200+int(s[1])*2+(group=='Test'))
 H=y<2
 if not H.any():return
 A=X.mean(0);L=X[H].mean(0)
 for q,r in enumerate(seeds):
  for g,mat in [('All eligible',A[q]),('Hypoxia',L[q])]:
   for f,iv in zip(F,mat):
    features.append([s,r,group,g,f,iv,100*iv/mat.sum()])
 obs=100*(L[:,2]/L.sum(1)-A[:,2]/A.sum(1));absd=L[:,2]-A[:,2]
 z=np.stack([X[:,:,2],X.sum(2)],axis=-1)
 M=pd.DatetimeIndex(pd.Timestamp('2020-01-01')+pd.to_timedelta(ix,unit='h')).month.to_numpy()
 CS=np.concatenate([np.zeros((1,5,2)),np.cumsum(z,0)])
 totals=np.zeros((B,5,2));hyp=np.zeros_like(totals);null=np.zeros_like(totals)
 nh=np.zeros(B);nt=np.zeros(B);events=[];nc=[]
 for g in np.unique(part):
  loc=np.flatnonzero(part==g);off=loc[0]
  blocks=[]
  for i,j in runs(H[loc],ix[loc]):
   i+=off;j+=off
   if H[i]:
    blocks.append((i,j));events.append((i,j))
    length=j-i;opt=loc[:len(loc)-length+1]
    opt=opt[(M[opt]==M[i])&(ix[opt+length-1]-ix[opt]==length-1)]
    assert i in opt
    nc.append(len(opt))
    start=rng.choice(opt,B,replace=True)
    null+=CS[start+length]-CS[start]
   else:blocks.extend((b,min(j,b+72)) for b in range(i,j,72))
  a,b=np.array(blocks).T
  wt=rng.multinomial(len(a),np.full(len(a),1/len(a)),B).astype(float)
  sums=(CS[b]-CS[a]).reshape(len(a),10)
  totals+=(wt@sums).reshape(B,5,2)
  hyp+=(wt[:,H[a]]@sums[H[a]]).reshape(B,5,2)
  nh+=wt@((b-a)*H[a]);nt+=wt@(b-a)
 good=nh>0
 low,up=qs(response(hyp[good])-response(totals[good]))
 al,ah=qs(hyp[good,:,0]/nh[good,None]-totals[good,:,0]/nt[good,None])
 ref=response(null)-response(CS[-1]);nl,nu=qs(ref)
 p=np.minimum(1,2*(1+np.minimum((ref>=obs).sum(0),(ref<=obs).sum(0)))/(B+1))
 for q,r in enumerate(seeds):
  vals=[low[q],up[q],al[q],ah[q],nl[q],nu[q],p[q]] if len(events)>=5 else [np.nan]*7
  records.append([s,r,group,len(ix),H.sum(),len(events),good.sum(),min(nc),A[q,2],L[q,2],absd[q],response(z.mean(0))[q],response(z[H].mean(0))[q],obs[q],*vals])
def shapstats(s,phi,X,pred,y,ix):
 rng=np.random.default_rng(251300+int(s[1]))
 # fixed grid, all observations in a block have a common bootstrap multiplicity
 block=(ix-26045-72)//72
 m=1+block.max()
 weights=rng.multinomial(m,np.full(m,1/m),B).astype(float)
 lo,hi=np.percentile(pred,[30,70])
 for label,sel in [('All',np.ones(len(y),bool)),('Low',pred<=lo),('Middle',(pred>lo)&(pred<=hi)),('High',pred>hi)]:
  imp=np.abs(phi[sel]).mean(0)
  for j,f in enumerate(F):
   slopes=[np.nan]*3
   if j<3:
    a=X[sel,j];b=phi[sel,j]
    totals=np.column_stack([np.bincount(block[sel],weights=z,minlength=m) for z in (np.ones_like(a),a,b,a*a,a*b)])
    def beta(v):
     n,x,y,x2,xy=v.T
     return (n*xy-x*y)/(n*x2-x*x)
    slopes=[beta(totals.sum(0)),*qs(beta(weights@totals))]
   sh.append([s,label,f,sel.sum(),(y[sel]<2).sum(),pred[sel].min(),pred[sel].max(),imp[j],100*imp[j]/imp.sum(),*slopes])
features=[];records=[];sh=[];quality=[]
if __name__=='__main__':
 for s in S:
  assert (D/s/'71/effects.npz').is_file(), 'Run inference for all stations first'
  d=np.load(D/(s+'.npz'));parts=['train','val','test']
  ix=np.concatenate([d['ix_'+p] for p in parts]);y=d['x'][ix,2]
  part=np.repeat(np.arange(3),[len(d['ix_'+p]) for p in parts]);test=part==2
  assert np.array_equal(y<2,np.concatenate([d['y_'+p].ravel() for p in parts])<2)
  effects=[];phi=[];pred=[]
  for r in seeds:
   folder=D/s/str(r)
   o=np.load(folder/'effects.npz');e=o['effect'].astype(float);effects.append(e)
   assert np.isfinite(e).all() and (e>=0).all()
   phi.append(o['shap']);pred.append(o['base'][test])
   assert np.max(abs(phi[-1].sum(1)+o['reference']-pred[-1]))<.0001
   ev=o['fine'];mask=o['ix']
   def ratio(u):return 100*u.mean(0)[2]/u.mean(0).sum()
   perf=json.loads((folder/'result.json').read_text());p=json.loads((folder/'config.json').read_text())['hyperparameters']
   assert perf['sha']==hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()
   quality.append([s,r,*[p[v] for v in ['hidden_size','num_layers','dropout','learning_rate']],*[perf[v] for v in ['best_epoch','epochs','val_mse','rmse','mae','r2','kge']],abs(ev-e[mask]).mean(),ratio(ev[y[mask]<2])-ratio(e[y<2]),ratio(ev)-ratio(e[mask])])
  effects=np.stack(effects,1)
  stats(s,'Record',effects,ix,y,part)
  stats(s,'Test',effects[test],ix[test],y[test],part[test])
  X=d['X_test'].mean(1)*d['sd']+d['mu']
  shapstats(s,np.mean(phi,0).astype(float),X,np.mean(pred,0),y[test],ix[test])
  print('done',s,flush=True)
 df=pd.DataFrame(records,columns='site seed period n n_hyp events usable min_candidates I_all I_hyp delta_I S_all S_hyp delta_S lo hi abs_lo abs_hi ref_lo ref_hi p'.split())
 for _,g in df.groupby(['period','seed']):
  p=g.p.dropna().sort_values();df.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(np.arange(len(p),0,-1)*p.values))
 df.to_csv(R/'S5_EC.csv',index=False)
 pd.DataFrame(features,columns='site seed period subset feature I_mg_L share_pct'.split()).to_csv(R/'S4_Responses.csv',index=False)
 pd.DataFrame(sh,columns='site group feature n n_hyp min_pred max_pred mean_abs_phi pct slope lo hi'.split()).to_csv(R/'S6_SHAP.csv',index=False)
 pd.DataFrame(quality,columns='site seed hidden layers dropout_param lr best_epoch epochs val_mse RMSE MAE R2 KGE quadrature_MAD hyp_share_check_pp subset_share_check_pp'.split()).to_csv(R/'S3_Models.csv',index=False)
 print(df[['site','seed','period','delta_I','delta_S','lo','hi','holm']].round(4).to_string(index=False))
