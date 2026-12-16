"""Step 11C.3 figures, Springer LNCS text width (122 mm), Okabe-Ito palette.
Vector PDF (TrueType embedded) + 600 dpi PNG. Primary unit = 14 elements."""
from pathlib import Path
import json, numpy as np

TEXT_WIDTH_IN = 122/25.4
METHODS = ['Saliency','ISM','SQUID-Ridge','SQUID-GE']
SHORT   = {'Saliency':'Saliency','ISM':'ISM','SQUID-Ridge':'SQUID\nRidge','SQUID-GE':'SQUID\nGE'}
CSAL, COTH, CNEU = '#E69F00', '#0072B2', '#999999'

def _style():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'sans-serif',
        'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
        'font.size':7.5,'axes.titlesize':7.5,'axes.labelsize':7.5,
        'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,
        'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,
        'xtick.major.size':2.5,'ytick.major.size':2.5,
        'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02})
    return plt

def _save(fig,out,name):
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/f'{name}.pdf'); fig.savefig(out/f'{name}.png',dpi=600)
    import matplotlib.pyplot as plt; plt.close(fig); print('  wrote',name)

def make(stats_path,out_dir):
    S=json.load(open(stats_path)); P=S['primary_14_elements']
    out=Path(out_dir); plt=_style()
    units=P['units']; pu=P['per_unit']

    # --- A: paired differences by method ---
    fig,ax=plt.subplots(figsize=(TEXT_WIDTH_IN,2.5))
    rng=np.random.default_rng(0)
    for i,m in enumerate(METHODS):
        v=np.array([pu[m][u] for u in units])
        ax.scatter(i+rng.uniform(-.13,.13,len(v)),v,s=7,alpha=.55,
                   color=(CSAL if m=='Saliency' else COTH),linewidths=0,zorder=2)
        st=P['per_method'][m]
        ax.errorbar(i,st['mean'],yerr=[[st['mean']-st['ci95'][0]],[st['ci95'][1]-st['mean']]],
                    fmt='_',ms=16,mew=1.6,capsize=3,lw=1.2,color='black',zorder=3)
    ax.axhline(0,color=CNEU,lw=.7,ls='--',zorder=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[m] for m in METHODS])
    ax.set_ylabel('paired difference in Pearson $r$\n(ResidualBind-32 $-$ Basenji-32)')
    ax.set_xlim(-.5,3.5)
    ax.set_ylim(-0.26,0.21)
    ax.text(.985,.975,'ResidualBind-32 better',transform=ax.transAxes,ha='right',va='top',fontsize=6,color=CNEU)
    ax.text(.985,.025,'Basenji-32 better',transform=ax.transAxes,ha='right',va='bottom',fontsize=6,color=CNEU)
    ax.set_title('Paired model differences per method\n14 elements, 95% cluster-bootstrap CI',fontsize=7.5)
    _save(fig,out,'figA_paired_differences')

    # --- B: interaction contrast per element ---
    C=np.array([pu['contrast'][u] for u in units]); o=np.argsort(C)
    fig,ax=plt.subplots(figsize=(TEXT_WIDTH_IN,2.4))
    ax.bar(range(len(C)),C[o],color=[CSAL if x>0 else COTH for x in C[o]],width=.72,linewidth=0)
    ax.axhline(0,color='black',lw=.7)
    it=P['interaction']
    ax.axhline(it['mean'],color='black',lw=1.0,ls='-')
    ax.axhspan(it['ci95'][0],it['ci95'][1],color='black',alpha=.10,lw=0)
    ax.set_xticks(range(len(C))); ax.set_xticklabels([units[i] for i in o],rotation=55,ha='right')
    ax.set_ylabel('interaction contrast\nSaliency $-$ mean(ISM, Ridge, GE)')
    ax.set_title(f"Exploratory interaction contrast  (mean {it['mean']:+.4f}, "
                 f"95% CI [{it['ci95'][0]:+.4f}, {it['ci95'][1]:+.4f}], exact p = {it['p_signflip_exact']:.4f})")
    _save(fig,out,'figB_interaction_contrast')

    # --- C: leave-one-element-out ---
    loo=P['loo']; names=[r['dropped'] for r in loo]; mc=np.array([r['mean_contrast'] for r in loo])
    o=np.argsort(mc)
    fig,ax=plt.subplots(figsize=(TEXT_WIDTH_IN,2.4))
    ax.axhspan(it['ci95'][0],it['ci95'][1],color='black',alpha=.10,lw=0,label='full-sample 95% CI')
    ax.axhline(it['mean'],color='black',lw=1.0,label='full-sample mean')
    ax.axhline(0,color=CNEU,lw=.7,ls='--')
    ax.scatter(range(len(mc)),mc[o],s=16,color=COTH,zorder=3,linewidths=0)
    ax.set_xticks(range(len(mc))); ax.set_xticklabels([names[i] for i in o],rotation=55,ha='right')
    ax.set_ylabel('mean interaction contrast\nwith element removed')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.42),ncol=2,handlelength=1.6)
    ax.set_ylim(min(-0.004,it['ci95'][0]-0.004),max(mc)+0.012)
    ax.set_title('Leave-one-element-out robustness of the interaction contrast',fontsize=7.5)
    _save(fig,out,'figC_leave_one_out')

    # --- E: per-method leave-one-out -> where does the model preference reverse? ---
    fig,ax=plt.subplots(figsize=(TEXT_WIDTH_IN,2.3))
    for i,m in enumerate(METHODS):
        full=P['per_method'][m]['mean']
        vals=np.array([r['mean_'+m] for r in loo])
        rev=np.sign(vals)!=np.sign(full)
        ax.scatter(vals[~rev],np.full((~rev).sum(),i),s=13,color=COTH,alpha=.75,linewidths=0,zorder=2)
        if rev.any():
            ax.scatter(vals[rev],np.full(rev.sum(),i),s=30,color='#D55E00',marker='D',
                       linewidths=0,zorder=4,label='preference reverses' if i==1 else None)
            for v,nm in zip(vals[rev],[names[j] for j in np.where(rev)[0]]):
                ax.annotate(nm,(v,i),textcoords='offset points',xytext=(0,7),
                            ha='center',fontsize=5.5,color='#D55E00')
        ax.scatter([full],[i],s=46,marker='|',color='black',zorder=5,
                   label='full sample (14 elements)' if i==0 else None)
    ax.axvline(0,color='black',lw=.8)
    ax.set_yticks(range(4)); ax.set_yticklabels([m.replace('SQUID-','SQUID ') for m in METHODS])
    ax.invert_yaxis(); ax.set_ylim(3.6,-0.6)
    ax.set_xlabel('mean paired difference (ResidualBind-32 $-$ Basenji-32), one element removed')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.30),ncol=2,fontsize=6,handlelength=1.4)
    ax.text(.01,.015,'Basenji-32 favoured',transform=ax.transAxes,fontsize=5.5,color=CNEU,va='bottom')
    ax.text(.99,.015,'ResidualBind-32 favoured',transform=ax.transAxes,fontsize=5.5,color=CNEU,
            va='bottom',ha='right')
    ax.set_title('Removing HBG1 alone reverses the model preference\nfor ISM, SQUID-Ridge and SQUID-GE',fontsize=7.5)
    _save(fig,out,'figE_per_method_leave_one_out')

    # --- D: forest plot, per-method means with Holm p ---
    fig,ax=plt.subplots(figsize=(TEXT_WIDTH_IN,2.0))
    ys=range(len(METHODS))
    for i,m in enumerate(METHODS):
        st=P['per_method'][m]
        ax.plot([st['ci95'][0],st['ci95'][1]],[i,i],lw=1.4,
                color=(CSAL if m=='Saliency' else COTH),solid_capstyle='butt')
        ax.plot([st['mean']],[i],'o',ms=4.5,color=(CSAL if m=='Saliency' else COTH))
        ax.text(1.02,i,f"p={st['p_signflip_exact']:.3f}  Holm={st['p_holm']:.3f}",
                transform=ax.get_yaxis_transform(),va='center',fontsize=6)
    ax.axvline(0,color=CNEU,lw=.7,ls='--')
    ax.set_yticks(list(ys)); ax.set_yticklabels([m.replace('SQUID-','SQUID ') for m in METHODS])
    ax.invert_yaxis(); ax.set_xlabel('mean paired difference (ResidualBind-32 $-$ Basenji-32)')
    ax.set_title('Per-method model preference, exact sign-flip tests (secondary, Holm-adjusted)')
    _save(fig,out,'figD_forest_per_method')

if __name__=='__main__':
    import sys; make(sys.argv[1],sys.argv[2])
