from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
W=Path(__file__).resolve().parents[1]
D=W/'work'
D.mkdir(exist_ok=True)
F=['WT','pH','DO','EC','Turb','CODMn','AN','TP','TN']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
qs=[];ct=[];params={}
for i in range(1,10):
 s='N'+str(i)
 f,=(W/'input').glob(f'{i}.*.csv')
 d=pd.read_csv(f,encoding='gbk')
 t=pd.DatetimeIndex(pd.to_datetime(d.iloc[:,0],format='%Y/%m/%d-%H:%M:%S'))
 assert t.equals(pd.date_range('2020-01-01',periods=30642,freq='h'))
 x=d.iloc[:,1:10].to_numpy(float)
 lo=[5,5,0,20,0,0,0,0,0];hi=[40,10,20,65000,np.inf,np.inf,np.inf,np.inf,np.inf]
 flag=(x<lo)|(x>hi)|~np.isfinite(x)
 ok=~flag.any(1)
 qs.append([s,*flag.sum(0),int((~ok).sum()),int((x[:,3]<20).sum()),int((x[:,3]>65000).sum()),int((x[:,2]<2).sum()),int(((x[:,2]<2)&ok).sum())])
 data={'x':x,'ok':ok}
 train=ok&(np.arange(len(t))<21449)
 m=np.array([np.median(x[train&(t.month==j),3]) for j in range(1,13)])
 anc=pd.DatetimeIndex([pd.Timestamp(y,j,16) for y in range(2019,2025) for j in range(1,13)])
 bg=np.interp((t-t[0]).total_seconds(),(anc-t[0]).total_seconds(),np.tile(m,6))
 z=np.delete(x,2,1);z[:,2]-=bg
 mu=z[train].mean(0);sd=z[train].std(0)
 data.update(mu=mu,sd=sd,bg=bg)
 vals=(z-mu)/sd
 for name,a,b in [('train',0,21449),('val',21449,26045),('test',26045,30642)]:
  ix=a+72+np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok[a:b],73).all(1))
  assert ix.min()>=a+72 and ix.max()<b
  data['ix_'+name]=ix
  data['X_'+name]=vals[ix[:,None]-np.arange(72,0,-1)].astype('f')
  data['y_'+name]=x[ix,2,None].astype('f')
  h=ix[x[ix,2]<2];ct.append([s,name,b-a-72,len(ix),len(h),int((np.diff(h)>1).sum()+bool(len(h))),str(t[ix.min()]),str(t[ix.max()])])
 data['iqr']=np.subtract(*np.percentile(data['X_train'].reshape(-1,8),[75,25],axis=0))
 path=D/(s+'.npz');np.savez(path,**data)
 params[s]=dict(input=str(f),sha=sha(f),monthly=m.tolist(),mu=mu.tolist(),sd=sd.tolist(),iqr=data['iqr'].tolist(),output_sha=sha(path))
pd.DataFrame(qs,columns=['site']+F+['any_flag','EC_low','EC_high','raw_hyp','eligible_hyp']).to_csv(D/'QC.csv',index=False)
pd.DataFrame(ct,columns='site split possible valid hyp events first last'.split()).to_csv(D/'counts.csv',index=False)
(D/'manifest.json').write_text(json.dumps(dict(sites=params,lo=lo,hi=list(map(str,hi)),script=sha(Path(__file__)),numpy=np.__version__,pandas=pd.__version__),ensure_ascii=False,indent=2),encoding='utf8')

