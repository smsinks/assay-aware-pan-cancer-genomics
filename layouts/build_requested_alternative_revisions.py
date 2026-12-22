"""Build the author-requested second-round alternative figure set.

The active manuscript figures are immutable inputs.  Preferred manuscript layouts are
re-exported into the isolated alternative directory, with true Arial Bold panel labels
overlaid in every output format.  New panels use regular-weight Arial headings.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

from alternative_style import ARIAL_BOLD, COLORS, MAIN, ROOT, SOURCE, SUPP, aligned_panel_labels, apply_style, export, figsize, panel_label, save, title
from build_alternative_main_figures import _forest
import build_alternative_main_figures as alt_main
import build_alternative_supplementary_figures as alt_supp

ACTIVE=ROOT/'results'/'figures'
ACTIVE_SUPP=ACTIVE/'supplementary'
ACTIVE_SOURCE=ROOT/'results'/'source_data'
TABLES=ROOT/'results'/'tables'


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path,low_memory=False)


def refresh_source_data() -> None:
    """Keep only source tables used by the current requested alternatives."""
    for path in SOURCE.glob('*.csv'): path.unlink()
    patterns=['figure1_*','figure2_*','figure3_*','figure4_*','figure5_*','figure6_*','figure7_*','figure8_*','figure9_*','figureS1_*','figureS3_*','figureS4_*','figureS5_*','figureS6_*','figureS7_*']
    for pattern in patterns:
        for source in ACTIVE_SOURCE.glob(pattern+'.csv'):
            shutil.copy2(source,SOURCE/source.name)


def _svg_panel_positions(svg_path: Path) -> list[tuple[str,float,float]]:
    text=svg_path.read_text(encoding='utf-8')
    match=re.search(r'width="([0-9.]+)pt" height="([0-9.]+)pt"',text)
    if not match: return []
    width,height=map(float,match.groups()); out=[]
    pattern=r'<text style="[^"]*font-size: 9\.5px;[^"]*" x="([0-9.]+)" y="([0-9.]+)"[^>]*>([a-z])</text>'
    for x,y,label in re.findall(pattern,text): out.append((label,float(x)/width,1-float(y)/height))
    return out


def _place_base(ax, png_path: Path, svg_path: Path, *, overlay_letters: bool=True) -> None:
    image=np.asarray(Image.open(png_path).convert('RGB')); ax.imshow(image,aspect='auto'); ax.axis('off')
    if overlay_letters:
        for label,x,y in _svg_panel_positions(svg_path):
            ax.text(x,y,label,transform=ax.transAxes,ha='left',va='center',fontproperties=ARIAL_BOLD,fontsize=9.5,color=COLORS['black'],bbox={'facecolor':'white','edgecolor':'none','pad':.15},zorder=1000)


def manuscript_reexport(active_stem: Path, destination: Path) -> None:
    image=Image.open(active_stem.with_suffix('.png')); ratio=image.width/image.height
    height_mm=min(165,180/ratio)
    fig=plt.figure(figsize=figsize(height_mm)); ax=fig.add_axes([0,0,1,1]); _place_base(ax,active_stem.with_suffix('.png'),active_stem.with_suffix('.svg')); save(fig,destination)


def manuscript_preferred_main() -> None:
    mapping={
        3:('figure3_integrated_heatmap','alternative_figure3_integrated_heatmap'),
        5:('figure5_conditioned_interactions','alternative_figure5_conditioned_interactions'),
        6:('figure6_pathway_landscape','alternative_figure6_pathway_landscape'),
        7:('figure7_functional_evidence','alternative_figure7_functional_evidence'),
        9:('figure9_survival','alternative_figure9_survival'),
    }
    for _,(source,dest) in mapping.items(): manuscript_reexport(ACTIVE/source,MAIN/dest)


def manuscript_supplement_s1_s4() -> None:
    mapping={1:'figureS1_complete_coverage',3:'figureS3_expanded_network'}
    for number,source in mapping.items(): manuscript_reexport(ACTIVE_SUPP/source,SUPP/f'alternative_figureS{number}_{source.removeprefix("figureS"+str(number)+"_")}')
    landscape_s2()
    supplementary_s4_survival_revised()


def supplementary_s4_survival_revised() -> None:
    """Rebuild the manuscript survival diagnostics with RMST as panel b."""
    endpoint=read(ACTIVE_SOURCE/'figureS4_panel_a_endpoint_eligibility.csv')
    rmst=read(TABLES/'survival_rmst_differences.csv')
    variance=read(ACTIVE_SOURCE/'figureS4_panel_c_variance_sensitivity.csv')
    ph=read(ACTIVE_SOURCE/'figureS4_panel_d_ph_diagnostics.csv')
    residuals=read(ACTIVE_SOURCE/'figureS4_panel_e_scaled_schoenfeld.csv')
    smooth=read(ACTIVE_SOURCE/'figureS4_panel_e_time_varying_smooth.csv')
    meta=read(ACTIVE_SOURCE/'figureS4_panel_f_study_meta_analysis.csv')

    fig,axes=plt.subplots(2,3,figsize=figsize(145,220)); axes=axes.ravel()

    # a, availability of the overall-survival endpoint.
    endpoint=endpoint.reset_index(drop=True); y=np.arange(len(endpoint))
    state_colours=np.where(endpoint.primaryEligible,COLORS['blue'],np.where(endpoint.zeroTimeSensitivityEligible,COLORS['orange'],COLORS['light']))
    axes[0].barh(y,endpoint.nPatients,color=state_colours)
    axes[0].set_yticks(y,endpoint.plotLabel,fontsize=4.2); axes[0].set_xscale('symlog',linthresh=10)
    axes[0].set_xlabel('Selected patients (log scale)'); title(axes[0],'Overall-survival endpoint eligibility')
    for yi,value in zip(y,endpoint.nPatients): axes[0].text(value,yi,f' {value:,}',va='center',fontsize=3.8)

    # b, the requested 60-month RMST panel previously labelled g in S5.
    r=rmst[rmst.horizonMonths.eq(60)].sort_values('rmstDifferenceMonths').reset_index(drop=True); y=np.arange(len(r))
    axes[1].barh(y,r.rmstDifferenceMonths,color=np.where(r.rmstDifferenceMonths.lt(0),COLORS['vermillion'],COLORS['blue']))
    axes[1].set_yticks(y,r.context,fontsize=3.1); axes[1].axvline(0,color=COLORS['black'],lw=.7)
    axes[1].set_xlabel('60-month RMST difference (months)'); title(axes[1],'Restricted mean survival time')

    # c, clustered-to-model-based uncertainty ratios.
    variance=variance.sort_values('seRatioClusteredToModelBased').reset_index(drop=True); y=np.arange(len(variance))
    scope_colours=np.where(variance.scope.eq('pan-cancer'),COLORS['purple'],COLORS['blue'])
    axes[2].scatter(variance.seRatioClusteredToModelBased,y,s=11,c=scope_colours,edgecolors='white',linewidth=.25)
    axes[2].axvline(1,color=COLORS['grey'],ls='--',lw=.7); axes[2].set_yticks(y,variance.context,fontsize=3.15)
    axes[2].set_xlabel('Study-clustered SE / model-based SE'); title(axes[2],'Variance sensitivity')
    axes[2].legend(handles=[Line2D([],[],marker='o',ls='',color=COLORS['blue'],label='Cancer-specific'),Line2D([],[],marker='o',ls='',color=COLORS['purple'],label='Pan-cancer')],loc='lower right',fontsize=4.1,frameon=False)

    # d, coefficient-level proportional-hazards diagnostics.
    ph=ph.sort_values('negativeLog10P').reset_index(drop=True); y=np.arange(len(ph))
    ph_colours=np.where(ph.phFdr.lt(.05),COLORS['vermillion'],np.where(ph.phTestP.lt(.05),COLORS['orange'],COLORS['light']))
    axes[3].scatter(ph.negativeLog10P,y,s=10,c=ph_colours,edgecolors='white',linewidth=.2)
    axes[3].axvline(-np.log10(.05),color=COLORS['grey'],ls='--',lw=.7); axes[3].set_yticks(y,ph.label,fontsize=2.75)
    axes[3].set_xlabel('−log10 proportional-hazards test P'); title(axes[3],'Proportional-hazards diagnostics')

    # e, scaled Schoenfeld residuals and the fitted time-varying coefficient.
    context='KEAP1–STK11 (LUAD)'; res=residuals[residuals.context.eq(context)]; sm=smooth[smooth.context.eq(context)].sort_values('eventTimeMonths')
    axes[4].scatter(res.eventTimeMonths,res.scaledSchoenfeldBeta,s=2,color=COLORS['light'],alpha=.28,rasterized=True)
    axes[4].fill_between(sm.eventTimeMonths.to_numpy(float),sm.ciLowCoefficient.to_numpy(float),sm.ciHighCoefficient.to_numpy(float),color=COLORS['orange'],alpha=.18,lw=0)
    axes[4].plot(sm.eventTimeMonths,sm.coefficient,color=COLORS['vermillion'],lw=1.3); axes[4].axhline(0,color=COLORS['grey'],ls='--',lw=.7)
    axes[4].set_xlim(left=0); axes[4].set_xlabel('Months after reported survival origin'); axes[4].set_ylabel('Scaled Schoenfeld β')
    title(axes[4],'LUAD KEAP1–STK11 residual diagnostic')

    # f, conventional and random-effects study-level pooled estimates.
    meta=meta.sort_values('plotRow',ascending=False).reset_index(drop=True); y=np.arange(len(meta))
    axes[5].errorbar(meta.pooledHazardRatio,y,xerr=[meta.pooledHazardRatio-meta.pooledCiLow,meta.pooledCiHigh-meta.pooledHazardRatio],fmt='o',ms=3,color=COLORS['blue'],capsize=1.5,label='Study-stratified Cox')
    axes[5].errorbar(meta.randomHazardRatio,y+.16,xerr=[meta.randomHazardRatio-meta.randomCiLow,meta.randomCiHigh-meta.randomHazardRatio],fmt='s',ms=2.7,color=COLORS['purple'],capsize=1.5,label='Random-effects studies')
    axes[5].axvline(1,color=COLORS['grey'],ls='--',lw=.7); axes[5].set_xscale('log',base=2); axes[5].set_yticks(y,meta.displayContext,fontsize=4)
    axes[5].set_xlabel('A+B versus A−/B− HR (95% CI)'); title(axes[5],'Study-level heterogeneity')
    axes[5].legend(loc='lower right',fontsize=4.1,frameon=False)
    for yi,value in zip(y,meta.iSquaredPercent): axes[5].text(axes[5].get_xlim()[1],yi,f'I²={value:.0f}%',ha='right',va='center',fontsize=3.5,color=COLORS['grey'])

    export(r,'alternative_s4_panel_b_60_month_rmst.csv'); export(variance,'alternative_s4_panel_c_variance_sensitivity.csv'); export(ph,'alternative_s4_panel_d_ph_diagnostics.csv'); export(smooth,'alternative_s4_panel_e_time_varying_effect.csv'); export(meta,'alternative_s4_panel_f_study_meta_analysis.csv')
    fig.subplots_adjust(left=.13,right=.985,top=.955,bottom=.08,hspace=.42,wspace=.55)
    aligned_panel_labels(
        fig,
        [
            (("a", axes[0]), ("b", axes[1]), ("c", axes[2])),
            (("d", axes[3]), ("e", axes[4]), ("f", axes[5])),
        ],
    )
    save(fig,SUPP/'alternative_figureS4_survival_diagnostics')


def landscape_s2() -> None:
    heat=read(TABLES/'pathway_mutation_by_cancer_complete.csv'); rep=read(TABLES/'pathway_gene_representation.csv')
    pathways=rep.pathway.tolist(); cancers=heat.groupby('cancer').nAnalysisSamples.max().sort_values(ascending=False).index.tolist(); halves=[cancers[:45],cancers[45:]]
    fig=plt.figure(figsize=figsize(145)); outer=GridSpec(2,2,figure=fig,height_ratios=[7.2,1],hspace=.34,wspace=.20)
    vmax=np.nanpercentile(heat.wesMutationPct,99)
    for j,subset in enumerate(halves):
        sub=GridSpecFromSubplotSpec(1,2,subplot_spec=outer[0,j],width_ratios=[4.7,1.25],wspace=.04); ax_h=fig.add_subplot(sub[0,0]); ax_n=fig.add_subplot(sub[0,1])
        matrix=heat[heat.cancer.isin(subset)].pivot(index='cancer',columns='pathway',values='wesMutationPct').reindex(index=subset,columns=pathways); im=ax_h.imshow(matrix,aspect='auto',cmap='Blues',vmin=0,vmax=vmax)
        ax_h.set_yticks(np.arange(len(matrix)),matrix.index,fontsize=2.8); ax_h.set_xticks(np.arange(len(pathways)),pathways,rotation=50,ha='right',fontsize=3.2); ax_h.tick_params(length=0)
        for r in range(len(matrix)):
            for c in range(len(pathways)):
                v=matrix.iat[r,c]
                if np.isfinite(v): ax_h.text(c,r,f'{v:.0f}',ha='center',va='center',fontsize=1.9,color='white' if v>.55*vmax else COLORS['black'])
        counts=heat[heat.cancer.isin(subset)].groupby('cancer')[['nDocumentedWesWgs','nTargetedPanel']].max().reindex(subset); y=np.arange(len(counts)); ax_n.barh(y,counts.nTargetedPanel,color=COLORS['purple'],alpha=.65); ax_n.barh(y,counts.nDocumentedWesWgs,color=COLORS['blue'],alpha=.85); ax_n.set_yticks([]); ax_n.set_xscale('log'); ax_n.invert_yaxis(); ax_n.tick_params(axis='x',labelsize=3)
        title(ax_h,f'Cancer families {j*45+1}–{j*45+len(subset)}'); panel_label(ax_h,chr(97+j),x=-.10,y=1.02)
    ax_rep=fig.add_subplot(outer[1,:]); ax_rep.bar(np.arange(len(rep)),rep.representationPct,color=COLORS['orange']); ax_rep.set_xticks(np.arange(len(rep)),rep.pathway,rotation=35,ha='right',fontsize=3.7); ax_rep.set_ylabel('Genes represented (%)',fontsize=4.5); ax_rep.set_ylim(0,105)
    cax=fig.add_axes([.82,.06,.14,.015]); cb=fig.colorbar(im,cax=cax,orientation='horizontal'); cb.set_label('WES/WGS mutation prevalence (%)',fontsize=4.3); cb.ax.tick_params(labelsize=3.5)
    export(heat,'alternative_s2_complete_pathway_landscape.csv'); fig.subplots_adjust(left=.055,right=.98,top=.96,bottom=.12); save(fig,SUPP/'alternative_figureS2_pathway_all_cancers_landscape')


def figure8_augmented() -> None:
    # Use the manuscript source tables and visual grammar for a–c.
    import importlib.util,sys
    if str(ROOT/'src') not in sys.path: sys.path.insert(0,str(ROOT/'src'))
    spec=importlib.util.spec_from_file_location('active_fig78',ROOT/'src'/'24_figures7_to8.py'); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    contexts=read(ACTIVE_SOURCE/'figure8_main_edge_contexts.csv'); edges=read(ACTIVE_SOURCE/'figure8_main_edge_aggregates.csv'); nodes=read(ACTIVE_SOURCE/'figure8_main_nodes.csv'); modules=read(ACTIVE_SOURCE/'figure8_module_by_cancer_complete.csv'); composition=read(ACTIVE_SOURCE/'figure8_panel_c_cancer_context_composition.csv'); all_pairs=read(TABLES/'cooccurrence_curated_adjusted_sensitivity.csv')
    fig=plt.figure(figsize=figsize(145)); gs=GridSpec(3,2,figure=fig,width_ratios=[1.48,1],height_ratios=[.9,1.0,.82],hspace=.35,wspace=.34); ax_a=fig.add_subplot(gs[:,0]); ax_b=fig.add_subplot(gs[0,1]); ax_c=fig.add_subplot(gs[1,1]); ax_f=fig.add_subplot(gs[2,1])
    module._draw_network(ax_a,edges,nodes,seed=31,label_size=4.15,show_module_legend=True); module._draw_module_matrix(ax_b,contexts,modules); module._draw_context_composition(ax_c,composition,xlabel='Literature-guided display contexts')
    sig=all_pairs[all_pairs.noBurden_full_fdr.lt(.05)].copy(); sig['canonicalPair']=sig.apply(lambda r:'–'.join(sorted([r.geneA,r.geneB])),axis=1); switching=sig.groupby('canonicalPair').primaryDirection.nunique(); selected=switching[switching.gt(1)].index; matrix=sig[sig.canonicalPair.isin(selected)].groupby(['canonicalPair','cancer']).noBurden_full_or.first().unstack(); matrix=matrix.loc[matrix.notna().sum(axis=1).nlargest(10).index]; matrix=np.log2(matrix); vmax=max(1,np.nanpercentile(np.abs(matrix),98)); ax_f.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax); ax_f.set_yticks(np.arange(len(matrix)),matrix.index,fontsize=3.4); ax_f.set_xticks(np.arange(len(matrix.columns)),matrix.columns,rotation=55,ha='right',fontsize=3.2); title(ax_f,'Cancer-specific direction switching')
    panel_label(ax_a,'a',x=-.03,y=1.00); panel_label(ax_b,'b',x=-.20,y=1.02); panel_label(ax_c,'c',x=-.20,y=1.02); panel_label(ax_f,'f',x=-.20,y=1.02)
    export(matrix.reset_index(),'alternative_figure8_panel_f_direction_switching.csv'); fig.subplots_adjust(left=.04,right=.985,top=.965,bottom=.09); save(fig,MAIN/'alternative_figure8_manuscript_plus_direction_switching')


def supplementary_s5_survival_augmented() -> None:
    rmst=read(TABLES/'survival_rmst_differences.csv'); joint=read(TABLES/'survival_joint_state_and_interaction_summary.csv'); meta=read(TABLES/'survival_study_meta_analysis.csv')
    fig=plt.figure(figsize=figsize(160,220)); gs=GridSpec(2,3,figure=fig,height_ratios=[1.55,1],hspace=.36,wspace=.48); base=fig.add_subplot(gs[0,:]); _place_base(base,ACTIVE_SUPP/'figureS4_survival_diagnostics.png',ACTIVE_SUPP/'figureS4_survival_diagnostics.svg')
    ax_g=fig.add_subplot(gs[1,0]); ax_h=fig.add_subplot(gs[1,1]); ax_i=fig.add_subplot(gs[1,2])
    r=rmst[rmst.horizonMonths.eq(60)].sort_values('rmstDifferenceMonths'); ax_g.barh(np.arange(len(r)),r.rmstDifferenceMonths,color=np.where(r.rmstDifferenceMonths.lt(0),COLORS['vermillion'],COLORS['blue'])); ax_g.set_yticks(np.arange(len(r)),r.context,fontsize=2.8); ax_g.axvline(0,color=COLORS['black']); ax_g.set_xlabel('60-month RMST difference (months)'); title(ax_g,'Restricted mean survival time'); panel_label(ax_g,'g',x=-.28)
    interaction=joint.sort_values('multiplicativeInteractionHazardRatio'); _forest(ax_h,interaction,'multiplicativeInteractionHazardRatio','multiplicativeInteractionCiLow','multiplicativeInteractionCiHigh','context',colours=[COLORS['blue']]*len(interaction)); ax_h.tick_params(axis='y',labelsize=2.7); ax_h.set_xlabel('A×B interaction HR'); title(ax_h,'Formal multiplicative interaction'); panel_label(ax_h,'h',x=-.28)
    m=meta.dropna(subset=['randomHazardRatio']).sort_values('randomHazardRatio'); _forest(ax_i,m,'randomHazardRatio','randomCiLow','randomCiHigh','context',colours=[COLORS['purple']]*len(m)); ax_i.tick_params(axis='y',labelsize=2.7); ax_i.set_xlabel('Random-effects HR'); title(ax_i,'Study-level meta-analysis'); panel_label(ax_i,'i',x=-.28)
    export(rmst,'alternative_s5_rmst.csv'); export(joint,'alternative_s5_formal_interactions.csv'); export(meta,'alternative_s5_study_meta_analysis.csv'); fig.subplots_adjust(left=.08,right=.985,top=.985,bottom=.08); save(fig,SUPP/'alternative_figureS5_manuscript_survival_plus_time_resolved_panels')


def supplementary_s6_hallmark_augmented() -> None:
    data=read(TABLES/'hallmark_mutation_by_cancer_complete.csv'); fig=plt.figure(figsize=figsize(145,220)); gs=GridSpec(2,2,figure=fig,height_ratios=[1.55,1],hspace=.32,wspace=.38); base=fig.add_subplot(gs[0,:]); _place_base(base,ACTIVE_SUPP/'figureS5_hallmark_landscape.png',ACTIVE_SUPP/'figureS5_hallmark_landscape.svg',overlay_letters=False)
    ax_b=fig.add_subplot(gs[1,0]); ax_f=fig.add_subplot(gs[1,1]); sizes=data.groupby('hallmark').nHallmarkGenes.max().sort_values(); ax_b.barh(np.arange(len(sizes)),sizes,color=COLORS['orange']); ax_b.set_yticks(np.arange(len(sizes)),sizes.index,fontsize=4); ax_b.set_xlabel('Represented genes'); title(ax_b,'Hallmark gene-set size'); panel_label(ax_b,'b',x=-.18)
    width=data.mutationCiHighPct-data.mutationCiLowPct; scatter=ax_f.scatter(data.nDocumentedWesWgs,width,s=4,c=data.mutationPctDocumentedWesWgs,cmap='viridis',alpha=.42); ax_f.set_xscale('log'); ax_f.set_xlabel('Documented WES/WGS denominator'); ax_f.set_ylabel('95% CI width (percentage points)'); title(ax_f,'Estimate precision'); panel_label(ax_f,'f',x=-.18); cb=fig.colorbar(scatter,ax=ax_f,fraction=.035,pad=.025); cb.set_label('Hallmark-mutant tumours (%)',fontsize=4.5); cb.ax.tick_params(labelsize=4)
    export(data,'alternative_s6_hallmark_complete.csv'); fig.subplots_adjust(left=.08,right=.985,top=.985,bottom=.08); save(fig,SUPP/'alternative_figureS6_manuscript_hallmark_plus_coverage_panels')


def supplementary_s7_functional_augmented() -> None:
    # Every panel is redrawn from tabular source data; no manuscript-image
    # composite remains in this supplementary figure.
    crispr=read(ACTIVE_SOURCE/'figureS6_panel_a_crispr_lineage_adjustment.csv')
    prism_adjustment=read(ACTIVE_SOURCE/'figureS6_panel_b_prism_lineage_adjustment.csv')
    three=read(TABLES/'functional_three_group_comparator_sensitivity.csv')
    loo=read(TABLES/'functional_leave_one_lineage_out.csv')
    prism=read(ACTIVE_SOURCE/'figure7_prism_complete.csv')

    fig=plt.figure(figsize=figsize(138,220))
    # Six virtual columns make all five panels the same width while centring the
    # two lower panels beneath the three upper panels.
    gs=GridSpec(2,6,figure=fig,hspace=.43,wspace=.82)
    ax_a=fig.add_subplot(gs[0,0:2]); ax_b=fig.add_subplot(gs[0,2:4]); ax_c=fig.add_subplot(gs[0,4:6])
    ax_d=fig.add_subplot(gs[1,1:3]); ax_e=fig.add_subplot(gs[1,3:5])

    # a, lineage adjustment for same-gene CRISPR effects.
    sig=crispr.significantAtFdr05.fillna(False).to_numpy(bool)
    lo=min(crispr.unadjustedEffect.min(),crispr.adjustedEffect.min()); hi=max(crispr.unadjustedEffect.max(),crispr.adjustedEffect.max()); pad=.07*(hi-lo)
    ax_a.plot([lo-pad,hi+pad],[lo-pad,hi+pad],ls='--',lw=.7,color=COLORS['grey'])
    ax_a.scatter(crispr.loc[~sig,'unadjustedEffect'],crispr.loc[~sig,'adjustedEffect'],s=12,color=COLORS['light'],edgecolors='white',linewidth=.25)
    ax_a.scatter(crispr.loc[sig,'unadjustedEffect'],crispr.loc[sig,'adjustedEffect'],s=15,color=COLORS['blue'],edgecolors='white',linewidth=.25)
    labelled=crispr.assign(magnitude=crispr.adjustedEffect.abs()).nlargest(8,'magnitude')
    for row in labelled.itertuples(): ax_a.annotate(row.gene,(row.unadjustedEffect,row.adjustedEffect),xytext=(2,2),textcoords='offset points',fontsize=4)
    rho=crispr[['unadjustedEffect','adjustedEffect']].corr(method='spearman').iloc[0,1]
    ax_a.text(.04,.95,f'Spearman ρ = {rho:.2f}',transform=ax_a.transAxes,va='top',fontsize=5)
    ax_a.set_xlim(lo-pad,hi+pad); ax_a.set_ylim(lo-pad,hi+pad); ax_a.set_xlabel('Unadjusted CRISPR effect'); ax_a.set_ylabel('Lineage-adjusted CRISPR effect')
    title(ax_a,'Lineage adjustment of CRISPR effects')

    # b, lineage adjustment across the complete PRISM screen.
    x=prism_adjustment.unadjustedSensitisation.to_numpy(float); y=prism_adjustment.adjustedSensitisation.to_numpy(float)
    limits=np.nanpercentile(np.r_[x,y],[.25,99.75]); ax_b.hexbin(x,y,gridsize=42,mincnt=1,cmap='Greys',bins='log',linewidths=0,rasterized=True)
    positive=prism_adjustment.positiveAtFdr05.fillna(False).to_numpy(bool)
    ax_b.scatter(x[positive],y[positive],s=2.2,color=COLORS['vermillion'],alpha=.36,edgecolors='none',rasterized=True)
    ax_b.plot(limits,limits,ls='--',lw=.7,color=COLORS['grey']); ax_b.set_xlim(limits); ax_b.set_ylim(limits)
    rho=prism_adjustment[['unadjustedSensitisation','adjustedSensitisation']].corr(method='spearman').iloc[0,1]
    ax_b.text(.04,.95,f'Spearman ρ = {rho:.2f}',transform=ax_b.transAxes,va='top',fontsize=5)
    ax_b.set_xlabel('Unadjusted sensitisation'); ax_b.set_ylabel('Lineage-adjusted sensitisation')
    title(ax_b,'Lineage adjustment of drug response')

    # c, canonical-hotspot, other-alteration and unaltered CRISPR comparison.
    cr=three[three.analysisLayer.str.startswith('CRISPR')].dropna(subset=['hotspotVsUnalteredEffect']).copy()
    cr=cr.assign(order=cr.hotspotVsUnalteredEffect.abs()).sort_values('order'); y=np.arange(len(cr))
    ax_c.hlines(y,cr.hotspotVsUnalteredEffect,cr.otherVsUnalteredEffect,color=COLORS['light'],lw=.8)
    ax_c.scatter(cr.hotspotVsUnalteredEffect,y,s=13,color=COLORS['blue'],label='Canonical hotspot')
    ax_c.scatter(cr.otherVsUnalteredEffect,y,s=13,color=COLORS['orange'],marker='s',label='Other alteration')
    ax_c.set_yticks(y,cr.gene,fontsize=3.8); ax_c.axvline(0,ls='--',lw=.7,color=COLORS['grey'])
    ax_c.set_xlabel('CRISPR effect versus no retained alteration'); title(ax_c,'Three-state mutation comparison')
    ax_c.legend(loc='lower right',fontsize=4,frameon=False)

    # d, the largest leave-one-lineage-out effect ranges.
    ranges=loo.groupby(['analysisLayer','context'],as_index=False).effect.agg(['min','max','median']).reset_index(); ranges['span']=ranges['max']-ranges['min']
    show=ranges.nlargest(20,'span').sort_values('median').reset_index(drop=True); y=np.arange(len(show))
    layer_colours=np.where(show.analysisLayer.str.startswith('CRISPR'),COLORS['blue'],COLORS['purple'])
    ax_d.hlines(y,show['min'],show['max'],color=layer_colours,lw=1.1); ax_d.scatter(show['median'],y,s=10,color=COLORS['black'],zorder=3)
    ax_d.set_yticks(y,show.context,fontsize=3.25); ax_d.axvline(0,ls='--',lw=.7,color=COLORS['grey']); ax_d.set_xlabel('Effect after omitting one lineage')
    title(ax_d,'Leave-one-lineage-out stability')

    # e, full multiple-testing landscape for the PRISM analysis.
    y=-np.log10(prism.adjustedFdr.clip(lower=1e-300)); positive=(prism.adjustedFdr.lt(.05)&prism.adjustedSensitisation.gt(0)).to_numpy(bool)
    ax_e.scatter(prism.adjustedSensitisation[~positive],y[~positive],s=2,color=COLORS['light'],alpha=.24,edgecolors='none',rasterized=True)
    ax_e.scatter(prism.adjustedSensitisation[positive],y[positive],s=3,color=COLORS['purple'],alpha=.5,edgecolors='none',rasterized=True)
    ax_e.axhline(-np.log10(.05),ls='--',lw=.7,color=COLORS['grey']); ax_e.axvline(0,ls=':',lw=.6,color=COLORS['grey'])
    candidates=prism.loc[positive].assign(score=y[positive]).nlargest(7,'score')
    for row in candidates.itertuples(): ax_e.annotate(f'{row.gene}–{row.compound}',(row.adjustedSensitisation,-np.log10(max(row.adjustedFdr,1e-300))),xytext=(2,2),textcoords='offset points',fontsize=3.5)
    ax_e.set_xlabel('Lineage-adjusted sensitisation'); ax_e.set_ylabel('−log10 FDR'); title(ax_e,'Complete PRISM screen')

    export(crispr,'alternative_s7_panel_a_crispr_lineage_adjustment.csv'); export(prism_adjustment,'alternative_s7_panel_b_prism_lineage_adjustment.csv'); export(three,'alternative_s7_panel_c_three_state_functional.csv'); export(loo,'alternative_s7_panel_d_leave_one_lineage_out.csv'); export(prism,'alternative_s7_panel_e_prism_complete.csv')
    # This alternative is the author-approved active Supplementary Figure 6.
    # Publish the exact plotted data for its added panels under the active source-data
    # contract so the figure, legend and reader-facing workbook remain synchronized.
    cr.to_csv(ACTIVE_SOURCE/'figureS6_panel_c_three_state_comparison.csv',index=False)
    show.to_csv(ACTIVE_SOURCE/'figureS6_panel_d_leave_one_lineage_out_stability.csv',index=False)
    prism.to_csv(ACTIVE_SOURCE/'figureS6_panel_e_prism_complete.csv',index=False)
    fig.subplots_adjust(left=.09,right=.985,top=.955,bottom=.08)
    aligned_panel_labels(
        fig,
        [
            (('a', ax_a), ('b', ax_b), ('c', ax_c)),
            (('d', ax_d), ('e', ax_e)),
        ],
    )
    save(fig,SUPP/'alternative_figureS7_manuscript_functional_plus_robustness_panels')


def main() -> None:
    apply_style()
    refresh_source_data()
    alt_main.figure1(); alt_main.figure2(); alt_main.figure4()
    manuscript_preferred_main(); figure8_augmented(); manuscript_supplement_s1_s4(); supplementary_s5_survival_augmented(); supplementary_s6_hallmark_augmented(); supplementary_s7_functional_augmented(); alt_supp.s8(); alt_supp.s9(); alt_supp.s10()


if __name__=='__main__': main()
