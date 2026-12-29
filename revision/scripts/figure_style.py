"""Common print layout for the Dongjiang figures. Width 160 mm."""
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.text import Text
from matplotlib.font_manager import FontProperties,findfont
from matplotlib import ticker as tk
from pathlib import Path

WIDTH=np.nextafter(16/2.54,np.inf)
DPI=508
FONT='Times New Roman'
def style():
    for w in ('normal','bold'):
        findfont(FontProperties(family=FONT,weight=w),fallback_to_default=False)
    mpl.rcParams.update({'font.family':FONT,'font.size':10,'axes.labelsize':10,
        'axes.titlesize':11,'axes.titleweight':'bold','axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#8195A0','text.color':'#173546',
        'axes.labelcolor':'#173546','xtick.color':'#263F50','ytick.color':'#263F50',
        'legend.frameon':False,'legend.fontsize':10,'xtick.labelsize':10,'ytick.labelsize':10,
        'pdf.fonttype':42,'axes.unicode_minus':True,'xtick.major.size':2.8,'ytick.major.size':2.8,
        'figure.facecolor':'white','figure.constrained_layout.h_pad':.05,
        'figure.constrained_layout.w_pad':.05,'savefig.bbox':None})
def loglabel(v,_):
    n=int(round(np.log10(v)))
    return '10'+str(n).translate(str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹')) if np.isclose(v,10.**n) else ''
def export(fig,dest):
    path=Path(dest)
    path.parent.mkdir(exist_ok=True,parents=True)
    assert np.isclose(fig.get_figwidth(),WIDTH)
    fig.set_dpi(150)
    fig.canvas.draw()
    w,h=fig.bbox.width,fig.bbox.height
    renderer=fig.canvas.get_renderer()
    off=set()
    for ax in fig.axes:
        for axis in (ax.xaxis,ax.yaxis):
            lo,hi=sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if tick.get_loc()<lo-1e-12 or tick.get_loc()>hi+1e-12:off.update([tick.label1,tick.label2])
    strings=[]
    for t in fig.findobj(Text):
        if t in off or not t.get_visible() or not t.get_text():continue
        b=t.get_window_extent(renderer)
        if b.width<=1 or b.height<=1:continue
        if b.x0< -1 or b.x1>w+1 or b.y0< -1 or b.y1>h+1:
            print('Check margins',path.name,repr(t.get_text()),np.round(b.extents,1),w,h)
        assert t.get_fontproperties().get_name()==FONT
        assert t.get_fontsize()==10 or (10<t.get_fontsize()<=13 and t.get_weight()=='bold'), (path,t.get_text(),t.get_fontsize())
        strings.append(t.get_fontsize())
    print(path.name,'/ 160 mm /',len(strings),'labels /',FONT,sorted(set(strings)),'pt')
    fig.savefig(path.with_suffix('.png'),dpi=DPI)
    fig.savefig(path.with_suffix('.pdf'),dpi=400)
    plt.close(fig)
style()

