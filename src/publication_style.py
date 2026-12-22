"""Typography and final layout at the physical size of each exported figure."""
import re
from matplotlib.text import Text
from matplotlib.legend import Legend
from matplotlib.font_manager import FontProperties

def style_figure(fig,stem):
    match=re.search(r'figure(S?\d+)_',stem.name)
    if not match: return
    key=match[1]
    if 'functional_plus' in stem.name: key='S6'
    dims={'1':(189,177),'2':(189,191),'3':(190,159),'4':(189,143),'5':(189,153),'6':(189,125),'7':(189,175),'8':(189,146),'9':(190,170),'S1':(213,160),'S2':(220,256),'S3':(212,154),'S4':(212,165),'S5':(212,139),'S6':(213,154),'S7':(190,147)}
    expected_axes={'1':6,'2':9,'3':8,'4':16,'5':4,'6':5,'7':5,'8':4,'9':9,'S1':4,'S2':5,'S3':3,'S4':6,'S5':5,'S6':5,'S7':16}
    if key not in dims or len(fig.axes)!=expected_axes[key]:return
    fig.set_size_inches(*[v/25.4 for v in dims[key]])
    for t in fig.findobj(Text):
        t.set_text(t.get_text().replace("10⁻³⁰⁰","1e−300").replace("log₁₀","log10").replace("log₂","log2"))
    fig.canvas.draw()
    for ax in fig.axes:
        ax.tick_params(axis="both",which="major",labelsize=5)
    for t in fig.findobj(Text):
        v=t.get_text().strip()
        if not v: continue
        orig=t.get_fontsize()
        panel=v in list('abcdefg') and orig>=7.5
        size=8 if panel else (5 if orig<5.1 else 6 if orig<6.4 else 7)
        w='bold' if panel else t.get_weight()
        t.set_fontproperties(FontProperties(family='Arial',size=size,weight=w,style=t.get_style()))
    adjust(fig,key)

def adjust(fig,key):
    a=fig.axes

    def move(i,dx=0,dy=0,dw=0,dh=0):
        x,y,w,h=a[i].get_position().bounds
        a[i].set_position((x+dx,y+dy,w+dw,h+dh))
    def vert(ax):
        for t in ax.get_xticklabels():
            t.set_rotation(90)
            t.set_ha('center')
            t.set_va('top')
            t.set_rotation_mode('default')
    def coords(ax,d):
        for t in ax.texts:
            if t.get_text() in d:t.set_position(d[t.get_text()])
    if key=='1':
        move(3,dw=-.045)
        for t in list(a[3].texts)[1:]: t.remove()
        a[2]._left_title.set_text('Assay coverage by study')
        a[3]._left_title.set_text('Gene coverage by assay')
        coords(a[1],{'AML':(22,61),'CLL':(24,88),'HCC':(22,99)})
    if key=='2':
        move(1,dw=-.037)
        move(2,dx=-.022)
        move(8,dx=-.022)
        vert(a[2])
        for t in a[1].texts:
            if t.get_text()=='PIK3CA':t.set_position((2,7))
        for i,loc in [(3,[.03,.09,.15,.21,.33,.77]),(5,[.08,.28,.36,.44,.53,.68,.88,.955])]:
            ax=a[i]
            labels=sorted([(t.xy,t.get_text()) for t in ax.texts if hasattr(t,'xy')],key=lambda v:v[0][0])
            for t in list(ax.texts)[1:]:t.remove()
            ax.set_ylim(top=ax.get_ylim()[1]*12)
            for (xy,v),x in zip(labels,loc,strict=True):
                ax.annotate(v,xy,xytext=(x,.965),textcoords='axes fraction',fontsize=5,ha='center',va='top',
                            arrowprops=dict(arrowstyle='-',shrinkA=.4,shrinkB=3.5,lw=.45,color='#42484C'))
        move(7,dy=.067,dh=-.067)
        a[7].get_legend().set_bbox_to_anchor((1,-.36))
    if key=='3':
        vert(a[3])
        a[5].xaxis.label.set_size(5)
        a[5].xaxis.set_label_coords(.43,-.060)
    if key=='6':vert(a[2])
    if key=='S5':vert(a[1])
    if key=='7':
        leg=a[1].get_legend()
        leg.set_bbox_to_anchor((.03,1.03))
        for t,v in zip(leg.texts,['Control','Additional, q < 0.05','q ≥ 0.05']):t.set_text(v)
        for t in a[2].texts[:6]:
            t.set_text(t.get_text().replace('q=','').replace('Δ=','').replace('e-','e−'))
        a[2].text(-.72,.985,'Δ\nq',transform=a[2].get_xaxis_transform(),ha='right',va='top',fontsize=5)
        a[2].get_legend().set_bbox_to_anchor((0,-.003))
        a[2].texts[6].set_position((.98,.075))
        a[3].texts[-2].set_text('37,719 tests\n130 sensitising\n393 lower response\n3 values capped at 16')
        coords(a[4],{'BRAF':(-20,5),'CREBBP':(-12,-4),'PIK3CA':(5,1),'PIK3R1':(-4,-9)})
        a[3].texts[3].set_position((-.158,4.8))
    if key in ('8','S3'):
        legends=a[0].findobj(Legend)
        legends[0].set_bbox_to_anchor((.5,-.18))
        legends[1].set_bbox_to_anchor((.5,-.33))
        if key=='8': vert(a[1])
    if key=='9':
        a[0]._left_title.set_text('Survival screen')
        a[0].texts[3].set_ha('left')
        a[0].texts[3].set_position((3,2))
        a[2].child_axes[0].set_visible(False)
        a[2]._left_title.set_text('Interval-specific HR')
        a[3]._left_title.set_text('Restricted mean survival')
        a[3].xaxis.label.set_text('RMST difference (months)')
        move(3,dx=-.009)
        for j in (5,7):
            for t in a[j].texts:
                if t.get_text()=='No. at risk': t.set_text('At risk')
                if t.get_text().isdigit() and t.get_position()[0]==12:t.remove()
        for i in (4,6):
            a[i].set_xticks([0,24,36,60,84,120])
    if key=='S4':
        move(0,dw=-.035)
        a[3]._left_title.set_text('PH tests across 2,612 fitted contexts')
    if key=='S6':
        coords(a[0],{'PIK3CA':(-23,6),'ERBB2':(7,-7),'NFE2L2':(-15,11),'CTNNB1':(-10,-9)})
        for i,t in enumerate(list(a[4].texts)):
            xy=t.xy
            s=t.get_text()
            t.remove()
            a[4].annotate(s,xy,xytext=(.96,.94-.073*i),ha='right',va='center',textcoords='axes fraction',fontsize=5,
                       arrowprops=dict(arrowstyle='-',lw=.45,color='#555555'),bbox=dict(fc='white',ec='none',pad=.2))
    if key=='7':
        a[1].get_legend().set_bbox_to_anchor((.23,1.028))
        a[2].texts[-1].set_x(-.56)
    if key=='8':
        move(3,dy=-.015)
    if key=='9':
        for j in [5,7]:
            for t in list(a[j].texts):
                if t.get_text().isdigit() and t.get_position()[0]==24:t.remove()
        for j in [4,6]:a[j].set_xticks([0,36,60,84,120])
        a[2].texts[-1].remove()
    if key=='S6':
        for t in list(a[4].texts):
            xy=t.xy
            s=t.get_text()
            t.remove()
            idx=['RAC1','EGFR','PIK3CA–ALP','PIK3CA–TAS','BRAF','PIK3CA–COP','KRAS']
            i=next(k for k,v in enumerate(idx) if s.startswith(v))
            a[4].annotate(s,xy,xytext=(.03,.14+i*.097),ha='left',va='center',textcoords='axes fraction',fontsize=5,
                       arrowprops=dict(arrowstyle='-',lw=.45,color='#555555'),bbox=dict(fc='white',ec='none',pad=.2))
    from matplotlib.ticker import LogFormatterMathtext, FuncFormatter
    for ax in a:
        for axis in [ax.xaxis,ax.yaxis]:
            if isinstance(axis.get_major_formatter(),LogFormatterMathtext) or any('mathdefault{10' in t.get_text() for t in axis.get_majorticklabels()):
                axis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:g}'.replace('e+0','e') if x>0 else '0'))
    for t in fig.findobj(Text):
        if '$q=' in t.get_text(): t.set_text(t.get_text().replace('$q=10^{-5}$','q = 1e−5').replace('$q=10^{-10}$','q = 1e−10'))
    for ax in fig.findobj():
        if hasattr(ax,'xaxis') and hasattr(ax,'yaxis') and hasattr(ax,'get_xticklabels'):
            for axis in [ax.xaxis,ax.yaxis]:
                if isinstance(axis.get_major_formatter(),LogFormatterMathtext) or any('mathdefault{10' in t.get_text() for t in axis.get_majorticklabels()):
                    axis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:g}'.replace('e+0','e')))
    for t in fig.findobj(Text):
        if t.get_text()==r'$q\leq10^{-120}$':t.set_text('q ≤ 1e−120')
    if key == '3':
        a[7].patches[0].set_y(-.035)
        a[7].patches[0].set_height(.965)
        a[7].patches[0].set_clip_on(False)
        for t in a[4].texts:
            t.set_fontsize(4.5)
    if key == '5':
        # Reserve a clear strip inside each forest plot for a three-row key.
        for ax in (a[0], a[3]):
            legend = ax.get_legend()
            labels = [t.get_text() for t in legend.texts]
            bottom, top = ax.get_ylim()
            ax.set_ylim(bottom, top + (top - bottom) * .23)
            ax.legend(legend.legend_handles, labels, loc='upper right', ncol=1,
                      prop=FontProperties(family='Arial', size=5), frameon=False,
                      borderaxespad=.25, handlelength=1.8, labelspacing=.30,
                      handletextpad=.5)
