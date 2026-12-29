import numpy as np,pandas as pd
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,dates as md,ticker as tk
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
W=Path(__file__).resolve().parents[1];D=W/'work';R=W/'results'

P=W/'figures';P.mkdir(exist_ok=True)
from figure_style import WIDTH, export, loglabel
blue='#146C91';red='#BC4B22';green='#16816D';ink='#173546';pale='#E7F2F6';orange='#FBE7DC'
def save(fig,n):
 export(fig,P/f'Fig{n}')
def grid(ax,axis='y'):
 ax.set_axisbelow(True);ax.grid(axis=axis,color='#E0E7EA',lw=.65)
if __name__=='__main__':
 sites=['N'+str(i) for i in range(1,10)]
 fg,axs=plt.subplots(3,3,figsize=(WIDTH,5.82),sharey=True,constrained_layout=True)
 t=pd.date_range('2020-01-01',periods=30642,freq='h')
 q=pd.read_csv(D/'QC.csv')
 loc=[[114.48,23.18],[114.25,23.15],[113.89,23.12],[113.75,23.14],[113.75,23.06],[113.67,23.13],[113.51,23.05],[113.52,23.01],[113.60,22.92]]
 q['lon_E'],q['lat_N']=np.array(loc).T
 corr=pd.read_csv(R/'S7_Daily.csv')[['prior_adj_all','prior_adj_low']]
 priorlag=pd.read_csv(R/'S8_Prior_lags.csv')
 rows=[];lags=[];harm=[];temp=[]
 for i,(s,ax) in enumerate(zip(sites,axs.flat)):
  d=np.load(D/(s+'.npz'));x=d['x'];ok=d['ok']
  h=(x[:,2]<2)&ok
  q.loc[i,'events']=np.count_nonzero(h&~np.r_[False,h[:-1]])
  df=pd.DataFrame(x[:,[0,2,3]],columns=['WT','DO','EC'],index=t)
  day=df[ok].resample('D').mean()[df[ok].resample('D').size()>=18]
  q.loc[i,'days']=len(day)
  q.loc[i,'DO_median']=np.median(x[ok,2]);q.loc[i,'EC_median']=np.median(x[ok,3])
  temp.append(day.DO.rename(s))
  wet=day.index.month.isin([5,6,7,8,9])
  co=[]
  for mask,color in [(wet,blue),(~wet,red)]:
   xx=day.EC[mask].values; yy=day.DO[mask].values
   v=np.log10(xx);b,a=np.polyfit(v,yy,1);r=np.corrcoef(v,yy)[0,1];co+=[len(xx),r,b]
   ax.scatter(xx,yy,s=3,c=color,alpha=.28,linewidths=0,rasterized=True)
   ax.plot([min(xx),max(xx)],a+b*np.array([min(v),max(v)]),lw=1.3,c=color)
  ax.set_xscale('log');ax.xaxis.set_major_locator(tk.LogLocator(base=10,subs=[1,2,5] if day.EC.max()/day.EC.min()<20 else [1]))
  ax.xaxis.set_major_formatter(tk.FuncFormatter(lambda x,_:f'{x:g}'));ax.xaxis.set_minor_formatter(tk.NullFormatter())
  ax.tick_params(labelsize=10);ax.set_xticks([[60,100,180],[100,200,300],[100,200,400],[50,100,200],[300,450,650],[100,1000],[1000,10000],[1000,10000],[100,1000,10000]][i]);ax.set_title(s,fontsize=11,pad=3)
  grid(ax);ax.set_ylim(0,17);ax.set_yticks([0,5,10,15])
  ax.text(.45,.965,f'Wet  {co[1]:+.2f}'.replace('-','−'),bbox=dict(fc='white',ec='none',pad=.2),color=blue,ha='right',va='top',transform=ax.transAxes,fontsize=10)
  ax.text(.95,.965,f'Dry  {co[4]:+.2f}'.replace('-','−'),bbox=dict(fc='white',ec='none',pad=.2),color=red,ha='right',va='top',transform=ax.transAxes,fontsize=10)
  if i%3==0:ax.set_ylabel('DO (mg/L)')
  if i>=6:ax.set_xlabel('EC (µS/cm)')
  mon=day.groupby(day.index.month).median()
  anchors=pd.DatetimeIndex([pd.Timestamp(y,j,16) for y in range(2019,2025) for j in range(1,13)])
  an=day.copy()
  for c in an:an[c]-=np.interp((day.index-t[0]).days,(anchors-t[0]).days,np.tile(mon[c],6))
  for frame in [day,an]:
   low=frame.DO<=frame.DO.quantile(.05)
   co+=[frame.WT.corr(frame.DO),frame.WT[low].corr(frame.DO[low])]
  rows.append([s,*co,*corr.iloc[i,-2:].values])
  lag=priorlag[priorlag.site==s].set_index('feature').drop(columns='site')
  for v in ['WT','pH','EC']:lags.append([s,v,*lag.loc[v].values])
  # Independent descriptive harmonic check with common frequencies, no gap filling.
  hours=np.flatnonzero(ok);z=x[ok,3]-d['bg'][ok]
  M=np.column_stack([np.ones(len(z))]+[fn(2*np.pi*hours/period) for period in (12.4206,23.9345,354.367) for fn in [np.cos,np.sin]])
  coef=np.linalg.lstsq(M,z,rcond=None)[0]
  harm.append([s,len(z),*np.linalg.norm(coef[1:].reshape(3,2),axis=1),1-np.var(z-M@coef)/np.var(z)])
 save(fg,5)
 q.to_csv(R/'S1_Screening.csv',index=False)
 pd.read_csv(D/'counts.csv').to_csv(R/'S2_Windows.csv',index=False)
 stat=pd.DataFrame(rows,columns='site wet_n wet_r wet_b dry_n dry_r dry_b raw_all raw_low adj_all adj_low prior_adj_all prior_adj_low'.split())
 stat.to_csv(R/'S7_Daily.csv',index=False)
 lg=pd.DataFrame(lags,columns=['site','feature']+[f'lag{j}' for j in range(72,0,-1)])
 lg.to_csv(R/'S8_Prior_lags.csv',index=False)
 ha=pd.DataFrame(harm,columns=['site','hours','M2','K1','MSf','R2']);ha.to_csv(R/'S9_Harmonics.csv',index=False)
 print(q[['site','eligible_hyp','events','days','DO_median','EC_median']].to_string(index=False));print(stat.round(3).to_string(index=False));print(ha.round(5).to_string(index=False))
 fig=plt.figure(figsize=(WIDTH,2.27))
 ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
 for j,(txt,tt,fc) in enumerate([('Training','Jan 2020 – Jun 2022',pale),('Validation','Jun 2022 – Dec 2022','#E3F3EB'),('Test','Dec 2022 – Jun 2023',orange)]):
  xl=.006+j*.333
  ax.add_patch(Rectangle((xl,.694),.322,.29,fc=fc))
  ax.text(xl+.161,.89,txt,weight='bold',ha='center',va='center',fontsize=11)
  ax.text(xl+.161,.762,tt,ha='center',va='center')
 ax.text(.02,.539,'Eight predictors',weight='bold',fontsize=11)
 ax.text(.02,.412,'WT, pH, EC anomaly, Turb,')
 ax.text(.02,.303,'CODMn, AN, TP and TN')
 for j in range(72):
  ax.add_patch(Rectangle((.315+j*.0063,.36),.0056,.21,fc=blue if j<71 else green))
 ax.text(.315,.23,'t − 72 h',ha='left');ax.text(.768,.23,'t − 1 h',ha='right')
 ax.text(.54,.615,'72 hourly inputs',ha='center',weight='bold')
 ax.annotate('',(.864,.467),(.775,.467),arrowprops=dict(arrowstyle='->',color=ink,lw=1.2))
 ax.text(.923,.467,'DO at t',va='center',ha='center',color=red,weight='bold',fontsize=11)
 ax.plot([.008,.992],[.16,.16],c='#BDD1D8',lw=.7)
 ax.text(.5,.072,'Each 72-hour history and its target lie within a single screened segment within one partition.',ha='center',va='center')
 save(fig,2)
 fig,axs=plt.subplots(3,1,figsize=(WIDTH,4.1),sharex=True,constrained_layout=True)
 for j,ax in enumerate(axs):
  for k,c in enumerate([blue,red,green]):
   ts=temp[3*j+k].reindex(pd.date_range('2020-01-01','2023-06-30'))
   ax.plot(ts.index.to_numpy(),ts.to_numpy(),c=c,lw=.52,label=ts.name)
  ax.set_ylabel('DO (mg/L)');ax.set_ylim(0,16);ax.legend(loc='upper right',ncol=3,fontsize=10,handlelength=1.4,columnspacing=1.1,borderaxespad=.05);grid(ax)
  ax.axhline(2,c=ink,ls=':',lw=.8);ax.set_xlim(t[0],t[-1]);ax.xaxis.set_major_locator(md.MonthLocator(bymonth=[1,7]));ax.xaxis.set_major_formatter(md.DateFormatter('%b %Y'))
 save(fig,3)
 fig,axs=plt.subplots(2,1,figsize=(WIDTH,3.19),sharex=True,constrained_layout=True)
 for ax,col,c,label in zip(axs,['DO_median','EC_median'],[blue,green],['DO (mg/L)','EC (µS/cm)']):
  ax.bar(sites,q[col].values,color=c,width=.58);ax.set_ylabel(label);grid(ax);ax.set_ylim(0,q[col].max()*1.22)
  for j,v in enumerate(q[col]):ax.annotate(f'{v:.2f}' if col[0]=='D' else f'{v:.1f}',(j,v),xytext=(0,3),textcoords='offset points',ha='center',fontsize=10)
 save(fig,4)
 fig,axs=plt.subplots(3,3,figsize=(WIDTH,5.0),sharex=True)
 for i,ax in enumerate(axs.flat):
  for f,c in zip(['WT','pH','EC'],[blue,green,red]):
   a=lg[(lg.site==sites[i])&(lg.feature==f)].values[0,2:].astype(float);ax.plot(np.arange(72,0,-1),a,c=c,label=f,lw=1.3)
  ax.set_title(sites[i],fontsize=11,pad=3);ax.set_yscale('log');ax.set_xlim(72,1);ax.set_xticks([72,48,24,1]);ax.yaxis.set_major_formatter(tk.FuncFormatter(loglabel));ax.yaxis.set_minor_formatter(tk.NullFormatter());grid(ax)
  if i>5:ax.set_xlabel('Lag (h)')
  if not i:fig.legend(*ax.get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.52,1.012),columnspacing=1.5,handlelength=1.5)
 fig.subplots_adjust(left=.12,right=.985,bottom=.114,top=.887,wspace=.34,hspace=.32)
 fig.text(.022,.5,'Median absolute attribution (mg/L)',fontsize=10,rotation=90,ha='center',va='center')
 save(fig,'S1')



