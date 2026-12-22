"""Generate isolated alternative Supplementary Figures S1--S10.

Only frozen project tables are used.  No manuscript, active figure, submission or
workbook artefact is read-write; all generated material is placed below
``results/alternate_figures``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alternative_style import ALT, ARIAL_BOLD, ARIAL_REGULAR, COLORS, ROOT, SOURCE, SUPP, apply_style, export, figsize, panel_label, rounded_legend, save, title
from build_alternative_main_figures import _finite_log2, _forest, _heatmap, _identity, _network_axis, ONCO_COLORS, ONCO_STATE

TABLES=ROOT/"results"/"tables"
ACTIVE=ROOT/"results"/"source_data"
PROCESSED=ROOT/"data"/"processed"


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path,low_memory=False)


def s1() -> None:
    cancer=read(ACTIVE/"figureS1_panel_a_cancer_coverage.csv")
    shifts=read(ACTIVE/"figureS1_panel_b_prevalence_shift.csv")
    studies=read(ACTIVE/"figureS1_panels_c_d_study_coverage.csv")
    exclusion=read(TABLES/"cohort_exclusion_summary.csv")
    stages=read(TABLES/"cohort_stage_counts_corrected.csv")
    panels=pd.read_parquet(PROCESSED/"panel_gene_membership.parquet")
    samples=pd.read_parquet(PROCESSED/"analysis_samples_curated.parquet")
    assay=pd.read_parquet(PROCESSED/"sample_assay.parquet")
    fig,ax=plt.subplots(2,4,figsize=figsize(180)); ax=ax.ravel()
    show=cancer.nlargest(32,"nEligibleSamples").sort_values("nEligibleSamples")
    show=show.copy(); show['assayCoveredEquivalentTumours']=show.nCallableSampleGenePairs/1341
    ax[0].barh(np.arange(len(show)),show.nEligibleSamples,color=COLORS['light']); ax[0].barh(np.arange(len(show)),show.assayCoveredEquivalentTumours,color=COLORS['blue']); ax[0].set_yticks(np.arange(len(show)),show.cancerGroup,fontsize=3.5); ax[0].set_xscale('log'); ax[0].set_xlabel('Tumours / gene-coverage equivalent'); title(ax[0],'Cancer-family assay coverage'); panel_label(ax[0],'a',x=-.28)
    ax[1].scatter(shifts.freqPctCanonical,shifts.freqPctCurated,s=3,c=shifts.delta.abs(),cmap='magma',alpha=.35,rasterized=True); lim=max(shifts.freqPctCanonical.max(),shifts.freqPctCurated.max()); ax[1].plot([0,lim],[0,lim],ls='--',color=COLORS['grey']); ax[1].set_xlabel('Earlier prevalence (%)'); ax[1].set_ylabel('Assay-aware prevalence (%)'); title(ax[1],'Prevalence shift'); panel_label(ax[1],'b',x=-.18)
    targeted_fraction=100*studies.nTargetedSamples/studies.nEligibleSamples.clip(lower=1); ax[2].scatter(studies.nEligibleSamples,studies.callableFractionPct,s=4,c=targeted_fraction,cmap='viridis',alpha=.5); ax[2].set_xscale('log'); ax[2].set_xlabel('Tumours per study'); ax[2].set_ylabel('Assay-covered observations (%)'); title(ax[2],'Study coverage'); panel_label(ax[2],'c',x=-.18)
    ax[3].hist(studies.callableFractionPct,bins=np.linspace(0,100,25),color=COLORS['blue']); ax[3].set_xlabel('Assay-covered observations (%)'); ax[3].set_ylabel('Studies'); title(ax[3],'Study coverage distribution'); panel_label(ax[3],'d',x=-.18)
    excluded=exclusion[~exclusion.exclusionReason.eq('Eligible specimen')].nlargest(8,'nSamples').sort_values('nSamples'); ax[4].barh(np.arange(len(excluded)),excluded.nSamples,color=COLORS['orange']); ax[4].set_yticks(np.arange(len(excluded)),excluded.exclusionReason,fontsize=4); ax[4].set_xlabel('Excluded specimens'); title(ax[4],'Cohort attrition by category'); panel_label(ax[4],'e',x=-.28)
    ps=panels.groupby('genePanelId').entrezGeneId.nunique(); ax[5].hist(ps,bins=22,color=COLORS['purple']); ax[5].set_xlabel('Compendium genes on panel'); ax[5].set_ylabel('Targeted panels'); title(ax[5],'Targeted-panel gene counts'); panel_label(ax[5],'f',x=-.18)
    key='patientKey' if 'patientKey' in samples else 'patientId'; eligible=samples[samples.tissueEligible]
    per=eligible.groupby(key).size(); bins=[1,2,3,4,5,10,np.inf]; labels=['1','2','3','4','5–9','≥10']; counts=pd.cut(per,bins=bins,right=False,labels=labels).value_counts().reindex(labels).fillna(0); ax[6].bar(np.arange(len(counts)),counts,color=COLORS['green']); ax[6].set_xticks(np.arange(len(counts)),counts.index); ax[6].set_yscale('log'); ax[6].set_xlabel('Eligible tissue specimens per patient'); ax[6].set_ylabel('Patients'); title(ax[6],'Repeated eligible specimens'); panel_label(ax[6],'g',x=-.18)
    selected=samples[samples.analysisEligible]; comp=selected.sampleTypeGroup.value_counts(); ax[7].barh(np.arange(len(comp)),comp,color=COLORS['sky']); ax[7].set_yticks(np.arange(len(comp)),comp.index,fontsize=4); ax[7].set_xscale('log'); ax[7].set_xlabel('Selected tumours'); title(ax[7],'Selected specimen composition'); panel_label(ax[7],'h',x=-.22)
    export(excluded,'alternative_s1_cohort_attrition.csv'); export(ps.rename('nCompendiumGenes').reset_index(),'alternative_s1_targeted_panel_sizes.csv'); export(per.rename('nEligibleSpecimens').reset_index(),'alternative_s1_specimens_per_patient.csv')
    fig.subplots_adjust(left=.08,right=.985,top=.96,bottom=.08,hspace=.48,wspace=.46); save(fig,SUPP/'alternative_figureS1_cohort_and_study_coverage')


def s2() -> None:
    gene=read(TABLES/'gene_frequencies_curated.csv').copy(); gene['naivePct']=100*gene.nMutated/132181; gene['deltaPct']=gene.freqPct-gene.naivePct; gene['foldChange']=gene.freqPct/gene.naivePct.replace(0,np.nan); gene['awareRank']=gene.freqPct.rank(ascending=False); gene['naiveRank']=gene.naivePct.rank(ascending=False); gene['rankShift']=gene.naiveRank-gene.awareRank
    heat=read(ACTIVE/'figure3_integrated_heatmap.csv'); heat['naivePct']=100*heat.nMutated/heat.nEligibleSamples.replace(0,np.nan); heat['deltaPct']=heat.prevalencePct-heat.naivePct
    fig,ax=plt.subplots(2,3,figsize=figsize(178)); ax=ax.ravel()
    ax[0].scatter(gene.naivePct,gene.freqPct,s=4,c=gene.deltaPct,cmap='magma',alpha=.45); lim=gene.freqPct.max(); ax[0].plot([0,lim],[0,lim],ls='--',color=COLORS['grey']); ax[0].set_xlabel('Naïve prevalence (%)'); ax[0].set_ylabel('Assay-aware prevalence (%)'); title(ax[0],'All 1,341 genes'); panel_label(ax[0],'a',x=-.18)
    top=gene.nlargest(25,'deltaPct').sort_values('deltaPct'); ax[1].barh(np.arange(len(top)),top.deltaPct,color=COLORS['orange']); ax[1].set_yticks(np.arange(len(top)),top.gene,fontsize=4); ax[1].set_xlabel('Absolute prevalence difference (percentage points)'); title(ax[1],'Largest denominator effects'); panel_label(ax[1],'b',x=-.22)
    ax[2].hist(gene.foldChange.replace([np.inf,-np.inf],np.nan).dropna(),bins=np.geomspace(1,max(1.01,gene.foldChange.quantile(.995)),30),color=COLORS['purple']); ax[2].set_xscale('log',base=2); ax[2].set_xlabel('Assay-aware / naïve prevalence'); ax[2].set_ylabel('Genes'); title(ax[2],'Relative prevalence change'); panel_label(ax[2],'c',x=-.18)
    genes=gene.nlargest(28,'deltaPct').gene; cancers=heat.groupby('cancerGroup').nEligibleSamples.max().nlargest(28).index; mat=heat[heat.gene.isin(genes)&heat.cancerGroup.isin(cancers)].pivot(index='gene',columns='cancerGroup',values='deltaPct').reindex(index=genes,columns=cancers); vmax=max(1,np.nanpercentile(np.abs(mat),99)); ax[3].imshow(mat,aspect='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax); ax[3].set_yticks(np.arange(len(mat)),mat.index,fontsize=3.3); ax[3].set_xticks(np.arange(len(mat.columns)),mat.columns,rotation=60,ha='right',fontsize=3.2); title(ax[3],'Cancer-family denominator distortion'); panel_label(ax[3],'d',x=-.15)
    rank=gene.reindex(gene.rankShift.abs().nlargest(25).index).sort_values('rankShift'); ax[4].barh(np.arange(len(rank)),rank.rankShift,color=np.where(rank.rankShift.gt(0),COLORS['green'],COLORS['vermillion'])); ax[4].set_yticks(np.arange(len(rank)),rank.gene,fontsize=4); ax[4].axvline(0,color=COLORS['black']); ax[4].set_xlabel('Rank gain after assay-aware denominator'); title(ax[4],'Recurrence-rank changes'); panel_label(ax[4],'e',x=-.22)
    examples=gene.nlargest(12,'deltaPct').sort_values('freqPct'); y=np.arange(len(examples)); ax[5].barh(y,examples.freqPct,color=COLORS['blue'],label='Assay-aware'); ax[5].barh(y,examples.naivePct,color=COLORS['light'],label='Naïve'); ax[5].set_yticks(y,examples.gene,fontsize=4.3); ax[5].set_xlabel('Prevalence (%)'); title(ax[5],'Illustrative denominator contrasts'); panel_label(ax[5],'f',x=-.20); rounded_legend(ax[5],fontsize=4.5)
    export(gene,'alternative_s2_gene_denominator_effects.csv'); export(heat[['cancerGroup','gene','prevalencePct','naivePct','deltaPct','nCallable','nEligibleSamples']],'alternative_s2_cancer_gene_denominator_effects.csv')
    fig.subplots_adjust(left=.075,right=.985,top=.96,bottom=.08,hspace=.46,wspace=.42); save(fig,SUPP/'alternative_figureS2_denominator_consequences')


def s3() -> None:
    heat=read(TABLES/'pathway_mutation_by_cancer_complete.csv'); rep=read(TABLES/'pathway_gene_representation.csv'); membership=read(PROCESSED/'sanchez_vega_pathway_membership.csv')
    fig=plt.figure(figsize=figsize(180)); gs=GridSpec(2,3,figure=fig,height_ratios=[1.6,1],width_ratios=[2.4,1,1],hspace=.38,wspace=.36); ax=[fig.add_subplot(gs[0,:2]),fig.add_subplot(gs[0,2]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1]),fig.add_subplot(gs[1,2])]
    cancers=heat.groupby('cancer').nDocumentedWesWgs.max().nlargest(55).index; pathways=rep.pathway.tolist(); mat=heat[heat.cancer.isin(cancers)].pivot(index='cancer',columns='pathway',values='wesMutationPct').reindex(index=cancers,columns=pathways); im=ax[0].imshow(mat,aspect='auto',cmap='YlGnBu',vmin=0,vmax=np.nanpercentile(mat,99)); ax[0].set_yticks(np.arange(len(mat)),mat.index,fontsize=3); ax[0].set_xticks(np.arange(len(pathways)),pathways,rotation=55,ha='right',fontsize=4); title(ax[0],'Complete WES/WGS pathway landscape'); panel_label(ax[0],'a',x=-.07)
    ax[1].barh(np.arange(len(rep)),rep.representationPct,color=COLORS['orange']); ax[1].set_yticks(np.arange(len(rep)),rep.pathway,fontsize=4); ax[1].invert_yaxis(); ax[1].set_xlim(0,105); ax[1].set_xlabel('Published genes represented (%)'); title(ax[1],'Pathway representation'); panel_label(ax[1],'b',x=-.23)
    cov=heat[['cancer','pathway','medianTargetedTemplateCoveragePct']].dropna(); data=[cov.loc[cov.pathway.eq(p),'medianTargetedTemplateCoveragePct'] for p in pathways]; ax[2].boxplot(data,showfliers=False,patch_artist=True,boxprops={'facecolor':COLORS['purple'],'alpha':.6}); ax[2].set_xticks(np.arange(1,len(pathways)+1),pathways,rotation=55,ha='right',fontsize=4); ax[2].set_ylabel('Targeted-panel pathway coverage (%)'); title(ax[2],'Partial pathway coverage'); panel_label(ax[2],'c',x=-.18)
    top=membership[membership.usedInMutationOnlyAnalysis.fillna(False)].groupby(['pathway','gene']).size().rename('records').reset_index(); top=top.sort_values(['pathway','records'],ascending=[True,False]).groupby('pathway').head(5); pivot=top.pivot(index='gene',columns='pathway',values='records').fillna(0); ax[3].imshow(pivot.gt(0),aspect='auto',cmap=ListedColormap(['white',COLORS['green']])); ax[3].set_yticks(np.arange(len(pivot)),pivot.index,fontsize=3.2); ax[3].set_xticks(np.arange(len(pivot.columns)),pivot.columns,rotation=55,ha='right',fontsize=3.8); title(ax[3],'Leading represented pathway genes'); panel_label(ax[3],'d',x=-.16)
    small=heat[heat.nDocumentedWesWgs.between(1,499)].copy(); ax[4].scatter(small.nDocumentedWesWgs,small.wesMutationPct,s=4,c=small.medianTargetedTemplateCoveragePct,cmap='viridis',alpha=.5); ax[4].set_xscale('log'); ax[4].set_xlabel('WES/WGS denominator'); ax[4].set_ylabel('Pathway mutation prevalence (%)'); title(ax[4],'Smaller cancer families'); panel_label(ax[4],'e',x=-.18)
    export(rep,'alternative_s3_pathway_representation.csv'); export(cov,'alternative_s3_targeted_pathway_coverage.csv'); export(top,'alternative_s3_top_pathway_genes.csv')
    fig.subplots_adjust(left=.07,right=.985,top=.96,bottom=.10); save(fig,SUPP/'alternative_figureS3_complete_pathway_landscape')


def s4() -> None:
    data=read(TABLES/'cooccurrence_curated_adjusted_sensitivity.csv'); loo=read(TABLES/'pairwise_leave_one_study_out_primary.csv'); hetero=read(TABLES/'pairwise_study_heterogeneity_primary.csv'); null=read(ACTIVE/'figureS3_interactome_null_distribution.csv')
    fig,ax=plt.subplots(2,4,figsize=figsize(182)); ax=ax.ravel()
    specs=[('totalBurden_full_or','leaveTwoOut_full_or','Total burden','Leave-two-out'),('noBurden_full_or','leaveTwoOut_full_or','No burden','Leave-two-out')]
    for k,(xc,yc,xl,yl) in enumerate(specs):
        use=data[data[xc].gt(0)&data[yc].gt(0)]; x=_finite_log2(use[xc]); y=_finite_log2(use[yc]); _identity(ax[k],x,y,colour=np.where(np.sign(x)==np.sign(y),COLORS['blue'],COLORS['vermillion']),size=3,alpha=.22); ax[k].axvline(0,color=COLORS['light']); ax[k].axhline(0,color=COLORS['light']); ax[k].set_xlabel(xl+' log2 OR'); ax[k].set_ylabel(yl+' log2 OR'); title(ax[k],xl+' versus '+yl); panel_label(ax[k],chr(97+k),x=-.18)
    primary=data.noBurden_full_fdr.lt(.05); lto=data.leaveTwoOut_full_fdr.lt(.05); stable=data.signStableNoBurdenLeaveTwoOut.fillna(False); cats=np.select([~stable,primary&lto,primary&~lto,~primary&lto],['Direction changed','Significant in both','Primary only','Leave-two-out only'],default='Neither'); counts=pd.Series(cats).value_counts(); ax[2].barh(np.arange(len(counts)),counts,color=COLORS['purple']); ax[2].set_yticks(np.arange(len(counts)),counts.index,fontsize=4); ax[2].set_xlabel('Associations'); title(ax[2],'Significance transitions'); panel_label(ax[2],'c',x=-.20)
    loo['log2Or']=np.log2(loo.leaveOneStudyOutOr.clip(lower=1e-8)); ranges=loo.groupby(['cancer','pair']).log2Or.agg(['min','max','median']).reset_index(); show=ranges.assign(span=lambda x:x['max']-x['min']).nlargest(22,'span'); y=np.arange(len(show)); ax[3].hlines(y,show['min'],show['max'],color=COLORS['orange']); ax[3].scatter(show['median'],y,s=8,color=COLORS['black']); ax[3].set_yticks(y,show.cancer+' '+show.pair,fontsize=3.2); ax[3].axvline(0,ls='--',color=COLORS['grey']); ax[3].set_xlabel('Leave-one-study-out log2 OR'); title(ax[3],'Largest study-omission ranges'); panel_label(ax[3],'d',x=-.26)
    h=hetero.dropna(subset=['heterogeneityI2Pct']).sort_values('heterogeneityI2Pct',ascending=False).head(25).sort_values('heterogeneityI2Pct'); ax[4].barh(np.arange(len(h)),h.heterogeneityI2Pct,color=COLORS['vermillion']); ax[4].set_yticks(np.arange(len(h)),h.cancer+' '+h.pair,fontsize=3.2); ax[4].set_xlim(0,100); ax[4].set_xlabel('I² (%)'); title(ax[4],'Study-level heterogeneity'); panel_label(ax[4],'e',x=-.26)
    info=data.noBurden_full_nInformativeStrata.dropna(); ax[5].hist(info,bins=np.geomspace(1,info.max(),28),color=COLORS['blue']); ax[5].set_xscale('log'); ax[5].set_yscale('log'); ax[5].set_xlabel('Informative strata'); ax[5].set_ylabel('Associations'); title(ax[5],'Information per association'); panel_label(ax[5],'f',x=-.18)
    for j,(network,metric) in enumerate([('main','nDirect'),('expanded','nWithinTwoSteps')],start=6):
        n=null[null.network.eq(network)]; ax[j].hist(n[metric],bins=30,color=COLORS['light']); observed=11 if metric=='nDirect' else 37; ax[j].axvline(observed,color=COLORS['vermillion'],lw=1.3); ax[j].set_xlabel(metric.replace('n','Observed ',1)); ax[j].set_ylabel('Permutations'); title(ax[j],network.capitalize()+' network null'); panel_label(ax[j],chr(97+j),x=-.18)
    export(ranges,'alternative_s4_leave_one_study_out_ranges.csv'); export(h,'alternative_s4_heterogeneity_examples.csv'); export(pd.DataFrame({'classification':cats}),'alternative_s4_significance_transitions.csv')
    fig.subplots_adjust(left=.075,right=.985,top=.96,bottom=.08,hspace=.48,wspace=.46); save(fig,SUPP/'alternative_figureS4_pairwise_robustness')


def s5() -> None:
    models=read(TABLES/'survival_curated_pair_models.csv'); ph=read(TABLES/'survival_ph_diagnostics.csv'); smooth=read(TABLES/'survival_time_varying_hazard_ratios.csv'); piece=read(TABLES/'survival_piecewise_hazard_ratios.csv'); rmst=read(TABLES/'survival_rmst_differences.csv'); joint=read(TABLES/'survival_joint_state_and_interaction_summary.csv'); meta=read(TABLES/'survival_study_meta_analysis.csv'); sensitivity=read(TABLES/'survival_model_sensitivity_summary.csv')
    fig,ax=plt.subplots(2,4,figsize=figsize(184)); ax=ax.ravel()
    primary=models[(models.model.eq('four-group primary'))&(models.term.eq('Both'))&(models.varianceEstimator.eq('model-based'))]; show=primary.sort_values('phTestP').head(29); ax[0].barh(np.arange(len(show)), -np.log10(show.phTestP.clip(lower=1e-300)),color=np.where(show.phTestP.lt(.05),COLORS['orange'],COLORS['grey'])); ax[0].set_yticks(np.arange(len(show)),show.context,fontsize=2.8); ax[0].axvline(-np.log10(.05),ls='--',color=COLORS['black']); title(ax[0],'All 29 primary A+B PH tests'); panel_label(ax[0],'a',x=-.26)
    principal=['KEAP1–STK11 (LUAD)','KRAS–TP53 (PAAD)','PIK3CA–TP53 (BRCA)','STK11–TP53 (LUAD)'];
    for context,part in smooth[smooth.context.isin(principal)].groupby('context'): ax[1].plot(part.eventTimeMonths,part.hazardRatio,label=context,lw=1)
    ax[1].axhline(1,ls='--',color=COLORS['black']); ax[1].set_yscale('log',base=2); ax[1].set_xlabel('Months'); ax[1].set_ylabel('Time-varying HR'); title(ax[1],'Time-varying effects'); panel_label(ax[1],'b',x=-.18); rounded_legend(ax[1],fontsize=3.5)
    pm=piece.pivot(index='context',columns='interval',values='hazardRatio').reindex(columns=['0–12 months','12–36 months','>36 months']); vmax=max(4,np.nanpercentile(pm,98)); ax[2].imshow(pm,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=.2,vcenter=1,vmax=vmax)); ax[2].set_yticks(np.arange(len(pm)),pm.index,fontsize=2.7); ax[2].set_xticks(np.arange(3),['0–12','12–36','>36']); title(ax[2],'Piecewise HRs: all models'); panel_label(ax[2],'c',x=-.22)
    r=rmst[rmst.horizonMonths.eq(60)].sort_values('rmstDifferenceMonths'); ax[3].barh(np.arange(len(r)),r.rmstDifferenceMonths,color=np.where(r.rmstDifferenceMonths.lt(0),COLORS['vermillion'],COLORS['blue'])); ax[3].set_yticks(np.arange(len(r)),r.context,fontsize=2.8); ax[3].axvline(0,color=COLORS['black']); ax[3].set_xlabel('60-month RMST difference (months)'); title(ax[3],'Restricted mean survival'); panel_label(ax[3],'d',x=-.24)
    interaction=joint.sort_values('multiplicativeInteractionHazardRatio'); _forest(ax[4],interaction,'multiplicativeInteractionHazardRatio','multiplicativeInteractionCiLow','multiplicativeInteractionCiHigh','context',colours=[COLORS['blue']]*len(interaction)); ax[4].tick_params(axis='y',labelsize=2.7); ax[4].set_xlabel('A×B interaction HR'); title(ax[4],'Formal multiplicative interaction'); panel_label(ax[4],'e',x=-.28)
    m=meta.dropna(subset=['randomHazardRatio']).sort_values('randomHazardRatio'); _forest(ax[5],m,'randomHazardRatio','randomCiLow','randomCiHigh','context',colours=[COLORS['purple']]*len(m)); ax[5].tick_params(axis='y',labelsize=2.7); ax[5].set_xlabel('Random-effects HR'); title(ax[5],'Study-level meta-analysis'); panel_label(ax[5],'f',x=-.28)
    sens=sensitivity[sensitivity.term.eq('Both') if 'term' in sensitivity else sensitivity.model.notna()].copy(); piv=sens.pivot_table(index='context',columns='model',values='hazardRatio',aggfunc='first'); cols=[c for c in piv if 'primary' in c or 'zero-time' in c or 'complete-case' in c]; ax[6].imshow(np.log2(piv[cols]),aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2); ax[6].set_yticks(np.arange(len(piv)),piv.index,fontsize=2.7); ax[6].set_xticks(np.arange(len(cols)),[c.replace('four-group ','') for c in cols],rotation=50,ha='right',fontsize=3.2); title(ax[6],'Model sensitivity'); panel_label(ax[6],'g',x=-.22)
    ax[7].scatter(primary.nPatients,primary.hazardRatio,s=np.clip(primary.nEvents/100,5,40),c=-np.log10(primary.fdr.clip(lower=1e-300)),cmap='viridis',alpha=.75); ax[7].set_xscale('log'); ax[7].set_yscale('log',base=2); ax[7].axhline(1,ls='--',color=COLORS['grey']); ax[7].set_xlabel('Patients'); ax[7].set_ylabel('A+B versus A−/B− HR'); title(ax[7],'Effect size and cohort scale'); panel_label(ax[7],'h',x=-.18)
    export(primary,'alternative_s5_all_29_primary_models.csv'); export(piece,'alternative_s5_piecewise_hazard_ratios.csv'); export(rmst,'alternative_s5_rmst.csv'); export(joint,'alternative_s5_formal_interactions.csv')
    fig.subplots_adjust(left=.08,right=.985,top=.96,bottom=.09,hspace=.48,wspace=.48); save(fig,SUPP/'alternative_figureS5_survival_diagnostics')


def s6() -> None:
    data=read(TABLES/'hallmark_mutation_by_cancer_complete.csv'); tiers=read(TABLES/'hallmark_by_tier.csv')
    cancers=data.groupby('cancerGroup').nDocumentedWesWgs.max().nlargest(55).index; hallmarks=data.hallmark.drop_duplicates(); mat=data[data.cancerGroup.isin(cancers)].pivot(index='cancerGroup',columns='hallmark',values='mutationPctDocumentedWesWgs').reindex(index=cancers,columns=hallmarks)
    fig,ax=plt.subplots(2,3,figsize=figsize(178)); ax=ax.ravel(); ax[0].imshow(mat,aspect='auto',cmap='YlGnBu',vmin=0,vmax=100); ax[0].set_yticks(np.arange(len(mat)),mat.index,fontsize=3); ax[0].set_xticks(np.arange(len(mat.columns)),mat.columns,rotation=55,ha='right',fontsize=3.8); title(ax[0],'Hallmark prevalence across cancer families'); panel_label(ax[0],'a',x=-.16)
    sizes=data.groupby('hallmark').nHallmarkGenes.max().sort_values(); ax[1].barh(np.arange(len(sizes)),sizes,color=COLORS['orange']); ax[1].set_yticks(np.arange(len(sizes)),sizes.index,fontsize=4); ax[1].set_xlabel('Represented genes'); title(ax[1],'Hallmark gene-set size'); panel_label(ax[1],'b',x=-.22)
    t=tiers.pivot(index='hallmark',columns='tier',values='frequencyPct').fillna(0); left=np.zeros(len(t));
    for col,colour in zip(t.columns,[COLORS['vermillion'],COLORS['orange'],COLORS['sky'],COLORS['grey']]): ax[2].barh(np.arange(len(t)),t[col],left=left,color=colour,label=col); left+=t[col]
    ax[2].set_yticks(np.arange(len(t)),t.index,fontsize=4); ax[2].set_xlabel('Mutated tumours (%)'); title(ax[2],'Evidence-tier composition'); panel_label(ax[2],'c',x=-.22); rounded_legend(ax[2],fontsize=4)
    corr=mat.corr(); ax[3].imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1); ax[3].set_xticks(np.arange(len(corr)),corr.columns,rotation=55,ha='right',fontsize=3.5); ax[3].set_yticks(np.arange(len(corr)),corr.index,fontsize=3.5); title(ax[3],'Hallmark prevalence correlation'); panel_label(ax[3],'d',x=-.18)
    mean=data.groupby('cancerGroup').mutationPctDocumentedWesWgs.mean().sort_values(); ax[4].barh(np.arange(len(mean)),mean,color=COLORS['green']); ax[4].set_yticks(np.arange(len(mean)),mean.index,fontsize=3); ax[4].set_xlabel('Mean hallmark prevalence (%)'); title(ax[4],'Pan-hallmark cancer burden'); panel_label(ax[4],'e',x=-.22)
    width=(data.mutationCiHighPct-data.mutationCiLowPct); ax[5].scatter(data.nDocumentedWesWgs,width,s=3,c=data.mutationPctDocumentedWesWgs,cmap='viridis',alpha=.35); ax[5].set_xscale('log'); ax[5].set_xlabel('WES/WGS denominator'); ax[5].set_ylabel('95% CI width (percentage points)'); title(ax[5],'Estimate precision'); panel_label(ax[5],'f',x=-.18)
    export(data,'alternative_s6_hallmark_complete.csv'); export(tiers,'alternative_s6_hallmark_by_tier.csv'); fig.subplots_adjust(left=.075,right=.985,top=.96,bottom=.09,hspace=.46,wspace=.42); save(fig,SUPP/'alternative_figureS6_hallmark_analysis')


def s7() -> None:
    three=read(TABLES/'functional_three_group_comparator_sensitivity.csv'); loo=read(TABLES/'functional_leave_one_lineage_out.csv'); crispr=read(ACTIVE/'figure7_crispr_complete.csv'); prism=read(ACTIVE/'figure7_prism_complete.csv'); dist=read(ACTIVE/'figure7_panel_c_crispr_distributions.csv')
    fig,ax=plt.subplots(2,4,figsize=figsize(184)); ax=ax.ravel()
    cr=three[three.analysisLayer.str.startswith('CRISPR')].dropna(subset=['hotspotVsUnalteredEffect']).head(18); y=np.arange(len(cr)); ax[0].scatter(cr.hotspotVsUnalteredEffect,y,color=COLORS['blue'],label='Hotspot'); ax[0].scatter(cr.otherVsUnalteredEffect,y,color=COLORS['orange'],label='Other alteration'); ax[0].set_yticks(y,cr.gene,fontsize=4); ax[0].axvline(0,ls='--',color=COLORS['black']); title(ax[0],'Three-state CRISPR comparison'); panel_label(ax[0],'a',x=-.22); rounded_legend(ax[0],fontsize=4)
    pr=three[three.analysisLayer.str.startswith('PRISM')].dropna(subset=['hotspotVsUnalteredSensitisation']).sort_values('hotspotVsUnalteredFdr').head(18); ax[1].barh(np.arange(len(pr)),pr.hotspotVsUnalteredSensitisation,color=np.where(pr.hotspotVsUnalteredFdr.lt(.05),COLORS['vermillion'],COLORS['grey'])); ax[1].set_yticks(np.arange(len(pr)),pr.gene+' · '+pr.compound,fontsize=3.2); ax[1].set_xlabel('Hotspot sensitisation'); title(ax[1],'Three-state drug comparison'); panel_label(ax[1],'b',x=-.26)
    ls=loo.groupby('context').agg(minimum=('effect','min'),maximum=('effect','max'),median=('effect','median')).reset_index(); show=ls.assign(span=lambda x:x.maximum-x.minimum).nlargest(24,'span'); y=np.arange(len(show)); ax[2].hlines(y,show.minimum,show.maximum,color=COLORS['orange']); ax[2].scatter(show['median'],y,s=8,color=COLORS['black']); ax[2].set_yticks(y,show.context,fontsize=3); ax[2].axvline(0,ls='--',color=COLORS['grey']); title(ax[2],'Leave-one-lineage-out ranges'); panel_label(ax[2],'c',x=-.26)
    counts=dist.groupby(['gene','genotypeGroup']).size().unstack(fill_value=0); counts.plot.bar(stacked=True,ax=ax[3],color=[COLORS['light'],COLORS['blue']],legend=False); ax[3].set_ylabel('Cell-line models'); ax[3].tick_params(axis='x',labelrotation=55,labelsize=3.5); title(ax[3],'Model counts by genotype'); panel_label(ax[3],'d',x=-.18)
    ax[4].scatter(crispr.unadjustedEffect,crispr.adjustedEffect,s=4,c=-np.log10(crispr.adjustedFdr.clip(lower=1e-300)),cmap='viridis',alpha=.45); _identity(ax[4],crispr.unadjustedEffect.to_numpy(),crispr.adjustedEffect.to_numpy(),colour=COLORS['grey'],size=.01,alpha=0); ax[4].set_xlabel('Unadjusted effect'); ax[4].set_ylabel('Lineage-adjusted effect'); title(ax[4],'CRISPR lineage adjustment'); panel_label(ax[4],'e',x=-.18)
    ax[5].scatter(prism.unadjustedSensitisation,prism.adjustedSensitisation,s=2,c=np.where(prism.adjustedFdr.lt(.05),COLORS['vermillion'],COLORS['light']),alpha=.3,rasterized=True); ax[5].axhline(0,color=COLORS['grey']); ax[5].axvline(0,color=COLORS['grey']); ax[5].set_xlabel('Unadjusted sensitisation'); ax[5].set_ylabel('Lineage-adjusted sensitisation'); title(ax[5],'PRISM lineage adjustment'); panel_label(ax[5],'f',x=-.18)
    ax[6].scatter(prism.adjustedSensitisation,-np.log10(prism.adjustedFdr.clip(lower=1e-300)),s=2,c=COLORS['purple'],alpha=.25,rasterized=True); ax[6].axhline(-np.log10(.05),ls='--',color=COLORS['black']); ax[6].set_xlabel('Adjusted sensitisation'); ax[6].set_ylabel('−log10 FDR'); title(ax[6],'Complete PRISM screen'); panel_label(ax[6],'g',x=-.18)
    nline=crispr.groupby('nInformativeLineages').size(); ax[7].bar(nline.index,nline.values,color=COLORS['green']); ax[7].set_xlabel('Informative lineages'); ax[7].set_ylabel('Genes'); title(ax[7],'Lineage information'); panel_label(ax[7],'h',x=-.18)
    export(three,'alternative_s7_three_state_functional.csv'); export(loo,'alternative_s7_leave_one_lineage_out.csv'); fig.subplots_adjust(left=.08,right=.985,top=.96,bottom=.09,hspace=.48,wspace=.48); save(fig,SUPP/'alternative_figureS7_functional_robustness')


def _supp_oncoprint(ax, cancer: str, prefix: str, letter: str) -> None:
    frame=read(ACTIVE/f'{prefix}_oncoprint.csv'); prev=read(ACTIVE/f'{prefix}_prevalence.csv'); genes=prev.gene.tolist(); matrix=np.vstack([frame[g].map(ONCO_STATE).fillna(0).to_numpy() for g in genes]); ax.imshow(matrix,aspect='auto',interpolation='nearest',cmap=ListedColormap(ONCO_COLORS),vmin=0,vmax=len(ONCO_COLORS)-1,rasterized=True); ax.set_yticks(np.arange(len(genes)),genes,fontsize=4); ax.set_xticks([]); title(ax,f'{cancer}: {len(frame):,} tumours'); panel_label(ax,letter,x=-.09)


def s8() -> None:
    mapping=[('BRCA','figureS7_panel_a_brca'),('PAAD','figureS7_panel_b_paad'),('SKCM','figureS7_panel_c_skcm'),('Portal-defined or legacy GBM','figureS7_panel_d_gbm')]; fig,ax=plt.subplots(2,2,figsize=figsize(145));
    for axis,(item,letter) in zip(ax.ravel(),zip(mapping,'abcd')): _supp_oncoprint(axis,item[0],item[1],letter)
    handles=[Patch(color=colour,label=label) for label,colour in zip(ONCO_STATE,ONCO_COLORS)]; fig.legend(handles=handles,ncol=4,loc='lower center',frameon=False,fontsize=5); fig.subplots_adjust(left=.07,right=.985,top=.96,bottom=.11,hspace=.30,wspace=.18); save(fig,SUPP/'alternative_figureS8_additional_oncoprints')


def s9() -> None:
    conflict=read(TABLES/'assay_callability_conflicts.csv'); study=read(TABLES/'assay_discordance_study_sensitivity.csv'); prev=read(TABLES/'offpanel_prevalence_sensitivity.csv'); pair=read(TABLES/'pairwise_assay_discordant_specimen_sensitivity.csv'); surv=read(TABLES/'survival_assay_discordance_exclusion_sensitivity.csv')
    fig,ax=plt.subplots(2,3,figsize=figsize(176)); ax=ax.ravel()
    st=study[study.studyId.ne('ALL')].nlargest(18,'nMutationRecords').sort_values('nMutationRecords'); ax[0].barh(np.arange(len(st)),st.nMutationRecords,color=COLORS['orange']); ax[0].set_yticks(np.arange(len(st)),st.studyId,fontsize=3.7); ax[0].set_xlabel('Off-panel mutation records'); title(ax[0],'Concentration by study'); panel_label(ax[0],'a',x=-.24)
    genes=conflict[conflict.recordLevel.eq('Study-panel-gene')].groupby('gene').nMutationRecords.sum().nlargest(20).sort_values(); ax[1].barh(np.arange(len(genes)),genes,color=COLORS['purple']); ax[1].set_yticks(np.arange(len(genes)),genes.index,fontsize=4); ax[1].set_xlabel('Off-panel records'); title(ax[1],'Most affected genes'); panel_label(ax[1],'b',x=-.20)
    ps=study[study.studyId.ne('ALL')].groupby('genePanelId').nMutationRecords.sum().nlargest(15).sort_values(); ax[2].barh(np.arange(len(ps)),ps,color=COLORS['blue']); ax[2].set_yticks(np.arange(len(ps)),ps.index,fontsize=3.7); ax[2].set_xlabel('Off-panel records'); title(ax[2],'Affected panel assignments'); panel_label(ax[2],'c',x=-.20)
    sens=prev[prev.sensitivityCondition.ne('strict documented assay scope')]; ax[3].hist(sens.deltaPrevalencePctVsStrict.dropna(),bins=30,color=COLORS['green']); ax[3].set_xlabel('Prevalence change versus strict scope (pp)'); ax[3].set_ylabel('Gene-condition rows'); title(ax[3],'Prevalence sensitivity'); panel_label(ax[3],'d',x=-.18)
    ax[4].scatter(pair.excludeDiscordantNoBurden_full_or,pair.excludeDiscordantLeaveTwoOut_full_or,s=8,c=np.where(pair.leaveTwoOutDirectionStableAfterDiscordantExclusion,COLORS['blue'],COLORS['vermillion']),alpha=.65); ax[4].set_xscale('log',base=2); ax[4].set_yscale('log',base=2); ax[4].set_xlabel('No-burden OR after exclusion'); ax[4].set_ylabel('Leave-two-out OR after exclusion'); title(ax[4],'Pairwise sensitivity'); panel_label(ax[4],'e',x=-.18)
    if {'primaryHazardRatio','excludeDiscordantHazardRatio'}.issubset(surv): x=surv.primaryHazardRatio; y=surv.excludeDiscordantHazardRatio
    else:
        num=[c for c in surv if c.lower().endswith('hazardratio')]; x=surv[num[0]]; y=surv[num[-1]]
    ax[5].scatter(x,y,s=10,c=COLORS['purple']); lim=[min(x.min(),y.min()),max(x.max(),y.max())]; ax[5].plot(lim,lim,ls='--',color=COLORS['grey']); ax[5].set_xscale('log',base=2); ax[5].set_yscale('log',base=2); ax[5].set_xlabel('Primary HR'); ax[5].set_ylabel('After discordant-specimen exclusion HR'); title(ax[5],'Survival sensitivity'); panel_label(ax[5],'f',x=-.18)
    export(study,'alternative_s9_assay_discordance_by_study.csv'); export(prev,'alternative_s9_prevalence_sensitivity.csv'); export(pair,'alternative_s9_pairwise_sensitivity.csv'); fig.subplots_adjust(left=.075,right=.985,top=.96,bottom=.09,hspace=.45,wspace=.42); save(fig,SUPP/'alternative_figureS9_assay_discordance')


def s10() -> None:
    fig,ax=plt.subplots(figsize=figsize(104)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    stages=[('Portal retrieval','535 studies'),('Eligibility','428 studies\n370,924 records'),('Specimen identity','227,245 canonical\nspecimens'),('Tissue selection','144,139 eligible\ntissue specimens'),('Patient selection','132,181 tumours'),('Assay scope','1,341 genes\nunassayed retained'),('Analytical layers','prevalence · pairs · pathways\nfunctional · survival'),('Release outputs','figures · source tables\nvalidation contracts')]
    xs=[.12,.37,.62,.87]*2; ys=[.72]*4+[.28]*4
    for i,((heading,sub),x,y) in enumerate(zip(stages,xs,ys)):
        box=FancyBboxPatch((x-.105,y-.105),.21,.21,boxstyle='round,pad=.012,rounding_size=.025',facecolor='#F6F8FA',edgecolor=COLORS['blue'] if i<5 else COLORS['green'],linewidth=1); ax.add_patch(box); ax.text(x,y+.035,heading,ha='center',fontproperties=ARIAL_REGULAR,fontsize=6); ax.text(x,y-.035,sub,ha='center',va='top',fontsize=5)
        if i in [0,1,2,4,5,6]: ax.annotate('',xy=(xs[i+1]-.11,ys[i+1]),xytext=(x+.11,y),arrowprops={'arrowstyle':'-|>','lw':1,'color':COLORS['grey']})
    ax.annotate('',xy=(xs[4]-.11,ys[4]),xytext=(xs[3],ys[3]-.115),arrowprops={'arrowstyle':'-|>','lw':1,'color':COLORS['grey'],'connectionstyle':'arc3,rad=.25'})
    checks=['row-count assertions','deduplication contracts','assay-coverage checks','FDR-family checks','CMH verification','survival genotype coding','zero-time sensitivity','source-data reconciliation']; ax.text(.5,.94,'Executable analysis and validation workflow',ha='center',fontproperties=ARIAL_REGULAR,fontsize=9); ax.text(.5,.08,'Automated checks:  '+'   •   '.join(checks),ha='center',fontsize=4.8)
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02); save(fig,SUPP/'alternative_figureS10_reproducibility_workflow')


def main() -> None:
    apply_style()
    for builder in (s1,s2,s3,s4,s5,s6,s7,s8,s9,s10):
        print('Building '+builder.__name__,flush=True); builder()


if __name__=='__main__':
    main()
