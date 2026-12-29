from describe import *
from matplotlib.colors import LinearSegmentedColormap
H=pd.read_csv(R/'S6_SHAP.csv');E=pd.read_csv(R/'S5_EC.csv')
F=['WT','pH','EC','Turb','CODMn','AN','TP','TN']
S=H.site.unique()
colors=[blue,green,red,'#8976A3','#DCA34A','#5D8799','#9B645F','#A8B694']
fig,ax=plt.subplots(figsize=(WIDTH,3.0),constrained_layout=True)
M=H[H.group=='All'].pivot(index='site',columns='feature',values='pct')[F].values
col=LinearSegmentedColormap.from_list('sea',['#F4F9F9','#B0DFDF','#318699','#103955'])
im=ax.imshow(M,cmap=col,vmin=0,vmax=max(40,M.max()),aspect='auto')
for (i,j),v in np.ndenumerate(M):
 ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>max(40,M.max())*.55 else ink,weight='bold' if v>=sorted(M[i])[-2] else 'normal',fontsize=10)
ax.set_xticks(range(8),F);ax.xaxis.tick_top();ax.set_yticks(range(len(S)),S)
ax.tick_params(length=0,pad=4)
fig.colorbar(im,ax=ax,pad=.025,aspect=22,label='Share (%)')
save(fig,6)
fig,axes=plt.subplots(1,3,sharey=True,figsize=(WIDTH,3.26))
for ax,g,lab in zip(axes,['Low','Middle','High'],['Low','Middle','High']):
 ax.set_title(lab+' predictions',fontsize=11)
 T=H[H.group==g].pivot(index='site',columns='feature',values='pct')[F]
 left=np.zeros(len(S))
 for i,f in enumerate(F):
  ax.barh(S,T[f].values,left=left,height=.67,label=f,color=colors[i],edgecolor='white',lw=.4);left+=T[f].values
 ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Share (%)')
axes[0].invert_yaxis()
fig.subplots_adjust(left=.065,right=.974,top=.898,bottom=.26,wspace=.20)
fig.legend(*axes[1].get_legend_handles_labels(),ncol=8,loc='lower center',bbox_to_anchor=(.5,-.009),columnspacing=1.06,handletextpad=.38,handlelength=1.05,fontsize=10)
save(fig,7)
fig,axes=plt.subplots(2,1,figsize=(WIDTH,4.08),constrained_layout=True,gridspec_kw={'height_ratios':[4,3]})
for ax,ss in zip(axes,[S[:4],S[4:]]):
 for j,(g,c,m) in enumerate(zip(['Low','Middle','High'],[blue,green,red],['o','s','^'])):
  q=H[(H.group==g)&(H.feature=='EC')].set_index('site').loc[ss]
  b=q.slope.to_numpy()*100;lo=q.lo.to_numpy()*100;hi=q.hi.to_numpy()*100
  ax.hlines(np.arange(len(ss))+.23*(j-1),lo,hi,color=c,lw=1.6)
  ax.scatter(b,np.arange(len(ss))+.23*(j-1),s=19,marker=m,c=c,label=g,zorder=4)
 ax.axvline(0,color=ink,lw=.95,ls='--');ax.set_yticks(np.arange(len(ss)),ss);ax.invert_yaxis();grid(ax,'x')
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3)
axes[1].xaxis.set_major_locator(tk.MultipleLocator(.004))
axes[1].set_xlabel('Change in EC attribution (mg/L) per 100 µS/cm')
save(fig,8)
from matplotlib.patches import Patch
fig,axes=plt.subplots(2,1,figsize=(WIDTH,5.09))
for ax,key,title,limits in zip(axes,['delta_I','delta_S'],['a   Change in absolute EC response (mg/L)','b   Change in EC share (percentage points)'],[(-.052,.155),(-7.5,17)]):
 ax.set_title(title,fontsize=11,pad=5,loc='left')
 ax.axhline(0,c=ink,lw=1.05,zorder=2)
 for j,(period,c) in enumerate([('Record',blue),('Test',red)]):
  for k,s in enumerate(S):
   v=E[(E.site==s)&(E.period==period)].sort_values('seed')
   pos=k+(.187 if j else -.187)
   if len(v)==0 or v.events.iloc[0]<5:
    ax.text(pos,limits[1]*.065,'—',ha='center',va='center',color=ink,fontsize=10)
    continue
   vals=v[key].to_numpy()
   assert len(vals)==5
   ax.bar(pos,np.median(vals),width=.346,color=c,alpha=.94,zorder=2)
   ax.scatter(pos+np.linspace(-.117,.117,5),vals,facecolors='white',edgecolors=ink,linewidths=.72,s=16,zorder=4)
 ax.set_xlim(-.53,len(S)-.47);ax.set_ylim(limits);grid(ax)
 ax.set_xticks(np.arange(len(S)),S);ax.tick_params(axis='x',length=0,pad=5)
 ax.spines['bottom'].set_visible(False)
fig.subplots_adjust(left=.09,right=.99,top=.86,bottom=.15,hspace=.43)
counts=E.groupby(['site','period']).events.first().unstack().fillna(0).astype(int)
axes[1].set_xticks(np.arange(len(S)),[f"{s}\n{counts.loc[s,'Record']} / {counts.loc[s,'Test']}" for s in S])
axes[1].set_xlabel('Hypoxic events (pooled / test)',labelpad=4)
fig.legend(handles=[Patch(fc=blue,label='Pooled record'),Patch(fc=red,label='Test period'),Line2D([],[],marker='o',ls='',markeredgecolor=ink,markerfacecolor='white',label='Individual fit')],loc='lower center',bbox_to_anchor=(.5,.924),ncol=3,fontsize=10)
save(fig,9)

# Individual model intervals
fig,axes=plt.subplots(1,2,sharey=True,figsize=(WIDTH,5.1))
for ax,group in zip(axes,['Record','Test']):
 for i,s in enumerate(S):
  t=E[(E.site==s)&(E.period==group)]
  if not len(t) or t.events.iloc[0]<5:
   ax.text(.5,i,'No event' if not len(t) else 'One event',transform=ax.get_yaxis_transform(),color='#596B76',ha='center',va='center');continue
  for j,(_,row) in enumerate(t.iterrows()):
   y=i+(j-2)*.145;c=red if row.holm<.05 else blue
   ax.plot([row.lo,row.hi],[y,y],c=c,lw=1.3);ax.scatter(row.delta_S,y,s=19,color=c,zorder=5)
 ax.set_title('Pooled record' if group=='Record' else 'Test period')
 ax.axvline(0,c=ink,ls='--',lw=.8);ax.set_yticks(range(len(S)),S);grid(ax,'x')
axes[0].invert_yaxis()
fig.subplots_adjust(left=.07,right=.974,top=.92,bottom=.115,wspace=.128)
fig.text(.5,.025,'Change in EC share (percentage points)',ha='center')
save(fig,'S2')

