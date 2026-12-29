from describe import *
import json
def sat(t):
 k=(t+273.15)/100
 return np.exp(-173.4292+249.6339/k+143.3483*np.log(k)-21.8492*k)*1.42903
print(sat(20),sat(30),(sat(30)-sat(20))/10)
rows=[];cross=[];checks=[]
for i in range(3,10):
 s='N'+str(i)
 assert (D/s/'71/effects.npz').is_file()
 o=np.load(D/(s+'.npz'));x=o['x'];test=o['ix_test']; y=x[test,2]
 eligible=o['ok']&(x[:,3]>=50)&(x[:,3]<=55000)&(x[:,0]>=8)&(x[:,0]<=38)&(x[:,1]>=5.5)&(x[:,1]<=9.5)&(x[:,4]<=1000)&(x[:,6]<=x[:,8])
 ix=np.concatenate([o['ix_'+p] for p in ['train','val','test']])
 keep=np.lib.stride_tricks.sliding_window_view(eligible,73).all(1)[ix-72]
 models=[np.load(D/s/str(r)/'effects.npz') for r in [11,23,37,53,71]]
 pred=np.stack([f['base'][-len(test):] for f in models]).mean(0)
 H=y<2;alarm=pred<2;err=pred-y
 rows.append([s,len(test),sum(H),sum(alarm),sum(H&alarm),sum(~H&alarm),np.sqrt(np.mean(err**2)),np.sqrt(np.mean(err[H]**2)) if H.any() else np.nan,err[H].mean() if H.any() else np.nan,np.sqrt(np.mean((x[test-1,2]-y)**2))])
 for seed,f in zip([11,23,37,53,71],models):
  a=f['effect'].astype(float)
  def pct(v):
   if not len(v):return np.nan
   return 100*v[:,2].sum()/v.sum()
  for period,mask in [('Record',np.ones(len(ix),bool)),('Test',np.isin(ix,test))]:
   h=mask&(x[ix,2]<2)
   cross.append([s,seed,period,mask.sum(),h.sum(),(keep&mask).sum(),(keep&h).sum(),pct(a[h])-pct(a[mask]),pct(a[h&keep])-pct(a[mask&keep])])
   sub=f['ix'];b=f['fine'].astype(float)
   val=a.copy();val[h]=b[h[sub]]
   checks.append([s,seed,period,pct(a[h])-pct(a[mask]),pct(val[h])-pct(val[mask]),pct(b[h[sub]])-pct(b[mask[sub]]),pct(a[h&sub])-pct(a[mask&sub])])
df=pd.DataFrame(rows,columns='site test_n hyp_n predicted_hyp true_positives false_positives ensemble_RMSE hyp_RMSE hyp_bias persistence_RMSE'.split())
df.to_csv(R/'S10_Test.csv',index=False)
pd.DataFrame(cross,columns='site seed period n hyp strict_n strict_hyp delta_S strict_delta_S'.split()).to_csv(R/'S11_Strict.csv',index=False)
pd.DataFrame(checks,columns='site seed period delta_S refined_hyp_delta_S subset_16 subset_8'.split()).to_csv(R/'S12_Integration.csv',index=False)
print(df.round(3).to_string(index=False))

