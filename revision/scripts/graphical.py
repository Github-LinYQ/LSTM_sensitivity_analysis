"""Draw the graphical abstract from Data S18."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from figure_style import WIDTH,export
W=Path(__file__).resolve().parents[1]
data=pd.read_csv(W/'results/S18_Decomposition.csv')
g=data.groupby(['site','period','design']).median(numeric_only=True)
a=g.loc['N5','Record','Symmetric'];b=g.loc['N9','Test','Symmetric'];c=g.loc['N9','Test','Restricted']
ink='#173546';teal='#087769';blue='#146C91';brick='#B44820';muted='#385668';line='#B5C9D1'
fig=plt.figure(figsize=(WIDTH,WIDTH*.40),facecolor='white')
def label(x,y,s,color=ink,bold=False,align='left',size=10):
    fig.text(x,y,s,size=size,weight='bold' if bold else 'normal',color=color,ha=align,va='center')
def rule(x,y,x2,y2):
    fig.add_artist(Line2D([x,x2],[y,y2],color=line,lw=.78,transform=fig.transFigure))
def val(v,n):return f'{v:+.{n}f}'.replace('-','−')
label(.5,.929,'A larger sensitivity share can mask a weaker response to conductivity',ink,True,'center',12)
label(.5,.817,'Dissolved oxygen predictions during hypoxia in the Dongjiang Estuary',muted,False,'center')
rule(.015,.751,.985,.751)
rule(.493,.692,.493,.169)
label(.022,.659,'N5   Pooled record',ink,True,size=11)
label(.022,.551,'Change in absolute response',muted)
ax=fig.add_axes([.211,.292,.24,.214])
ax.set_xlim(-52,0);ax.set_ylim(-.61,1.61);ax.axis('off')
for pos,n,v,col in [(1,'EC',a.change_EC_pct,blue),(0,'Other seven (sum)',a.change_other7_pct,brick)]:
    ax.barh(pos,v,height=.76,color=col)
    ax.text(-53,pos,n,va='center',ha='right',color=ink)
    ax.text(v+1.7,pos,val(v,1)+'%',color='white',weight='bold',va='center',ha='left')
ax.axvline(0,lw=1,color=ink)
label(.022,.207,'EC share rose by '+val(a.delta_S_EC_pp,2)[1:]+' percentage points.',teal,True)
label(.517,.659,'N9   Test period',ink,True,size=11)
label(.517,.551,'Change in absolute EC response (mg/L)',muted)
ax2=fig.add_axes([.674,.292,.292,.214])
ax2.set_xlim(-.0048,.0048);ax2.set_ylim(-.61,1.61);ax2.axis('off')
ax2.axvline(0,color=ink,lw=.82)
for y,n,r,col in [(1,'Symmetric',b,blue),(0,'Restricted',c,brick)]:
    x=r.delta_I_EC
    ax2.text(-.005,y,n,va='center',ha='right')
    ax2.plot([0,x],[y,y],color=col,lw=2)
    ax2.scatter(x,y,color=col,s=19)
    ax2.text(x+(.00035 if x>0 else -.00035),y,val(x,4),ha='left' if x>0 else 'right',va='center',color=col,weight='bold')
label(.517,.207,'EC share rose under both offset ranges.',teal,True)
rule(.015,.135,.985,.135)
label(.5,.062,'EC = electrical conductivity anomaly. Medians compare hypoxic with all eligible hours.',muted,False,'center')
export(fig,W/'figures/Graphical_abstract')

