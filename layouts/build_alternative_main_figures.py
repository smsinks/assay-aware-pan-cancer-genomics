"""Generate isolated alternative main figures for author review.

The alternatives make the additional analytical layers visible without changing any
active publication artefact.  Figures 3 and 6 are integrated landscapes and therefore
deliberately have no panel letters.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alternative_style import (
    ALT,
    ARIAL_BOLD,
    ARIAL_REGULAR,
    COLORS,
    MAIN,
    ROOT,
    SOURCE,
    apply_style,
    export,
    figsize,
    panel_label,
    rounded_legend,
    save,
    title,
)

TABLES = ROOT / "results" / "tables"
SOURCE_ACTIVE = ROOT / "results" / "source_data"
COMPLETE = ROOT / "results" / "submission_tables"
PROCESSED = ROOT / "data" / "processed"

BLUE_RED = plt.get_cmap("RdBu_r")
ROLE_COLORS = {"Oncogenes": COLORS["vermillion"], "TSGs": COLORS["blue"], "Oncogene/TSG": COLORS["purple"], "Other": COLORS["grey"]}
ASSAY_COLORS = {"WES/WGS": COLORS["blue"], "Targeted panel": COLORS["purple"], "Unverified mutation-profile membership": COLORS["grey"]}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def _finite_log2(values: pd.Series) -> np.ndarray:
    values = pd.to_numeric(values, errors="coerce").to_numpy(float)
    return np.log2(np.clip(values, 1e-8, 1e8))


def _identity(ax, x, y, *, colour=None, size=5, alpha=.28) -> None:
    mask = np.isfinite(x) & np.isfinite(y)
    if colour is None:
        colour = COLORS["blue"]
    ax.scatter(np.asarray(x)[mask], np.asarray(y)[mask], s=size, c=np.asarray(colour)[mask] if not isinstance(colour, str) else colour, alpha=alpha, edgecolors="none", rasterized=True)
    low = float(np.nanpercentile(np.r_[np.asarray(x)[mask], np.asarray(y)[mask]], 1))
    high = float(np.nanpercentile(np.r_[np.asarray(x)[mask], np.asarray(y)[mask]], 99))
    ax.plot([low, high], [low, high], ls="--", lw=.8, color=COLORS["grey"])


def _forest(ax, frame, estimate, low, high, labels, *, colours=None, ref=1.0, log=True, marker="o") -> None:
    y = np.arange(len(frame))[::-1]
    est = pd.to_numeric(frame[estimate], errors="coerce").to_numpy(float)
    lo = pd.to_numeric(frame[low], errors="coerce").to_numpy(float)
    hi = pd.to_numeric(frame[high], errors="coerce").to_numpy(float)
    colours = colours if colours is not None else [COLORS["blue"]] * len(frame)
    for yi, value, lower, upper, colour in zip(y, est, lo, hi, colours):
        if np.isfinite(value) and np.isfinite(lower) and np.isfinite(upper):
            ax.errorbar(value, yi, xerr=[[value-lower], [upper-value]], fmt=marker, ms=3.5, lw=.8, capsize=1.8, color=colour)
    ax.axvline(ref, ls="--", lw=.75, color=COLORS["black"])
    ax.set_yticks(y, frame[labels].astype(str))
    if log:
        ax.set_xscale("log", base=2)


def _heatmap(ax, matrix: pd.DataFrame, *, cmap="Blues", vmin=None, vmax=None, centre=None, numbers=False, number_size=3.4) -> None:
    values = matrix.to_numpy(float)
    norm = TwoSlopeNorm(vmin=vmin if vmin is not None else np.nanmin(values), vcenter=centre, vmax=vmax if vmax is not None else np.nanmax(values)) if centre is not None else None
    image = ax.imshow(values, aspect="auto", interpolation="nearest", cmap=cmap, vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm)
    ax.set_xticks(np.arange(matrix.shape[1]), matrix.columns, rotation=55, ha="right")
    ax.set_yticks(np.arange(matrix.shape[0]), matrix.index)
    if numbers:
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                value = values[r, c]
                if np.isfinite(value):
                    ax.text(c, r, f"{value:.0f}" if abs(value) >= 1 else f"{value:.1f}", ha="center", va="center", fontsize=number_size, color="white" if value > .58*np.nanmax(values) else COLORS["black"])
    return image


def figure1() -> None:
    studies = _read(COMPLETE / "curated_study_completeness.csv")
    labelled_studies = _read(SOURCE_ACTIVE / "figure1_panel_c_study_completeness.csv")
    cancer = _read(SOURCE_ACTIVE / "figure1_panel_b_cancer_callability.csv")
    assay_by_cancer = _read(SOURCE_ACTIVE / "figure1_panel_a_assay_by_cancer.csv")
    stage = _read(TABLES / "cohort_stage_counts_corrected.csv")
    exclusions = _read(TABLES / "cohort_exclusion_summary.csv")
    complete = _read(COMPLETE / "curated_cancer_gene_prevalence_complete.csv")
    gene = _read(TABLES / "gene_frequencies_curated.csv")
    panels = pd.read_parquet(PROCESSED / "panel_gene_membership.parquet")
    assay = pd.read_parquet(PROCESSED / "sample_assay.parquet")
    samples = pd.read_parquet(PROCESSED / "analysis_samples_curated.parquet")
    selected = samples.loc[samples.analysisEligible, ["sampleId", "studyId"]]
    assay_selected = assay.merge(selected, on=["sampleId", "studyId"], how="inner")

    # Two-lane landscape requested for the production figure: the two broad cohort
    # summaries share the upper lane, while the three supporting analyses are
    # distributed evenly across the lower lane.
    fig = plt.figure(figsize=figsize(175, 220))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.45, 1], hspace=.43, wspace=.78)
    ax_a = fig.add_subplot(gs[0, 0:3]); ax_b = fig.add_subplot(gs[0, 3:6])
    ax_d = fig.add_subplot(gs[1, 0:2]); ax_e = fig.add_subplot(gs[1, 2:4]); ax_f = fig.add_subplot(gs[1, 4:6])

    top_codes = assay_by_cancer.groupby("broadCancerCode").nSamples.sum().nlargest(20).index
    wide = assay_by_cancer[assay_by_cancer.broadCancerCode.isin(top_codes)].pivot_table(index="broadCancerCode", columns="assayLabel", values="nSamples", aggfunc="sum", fill_value=0)
    wide = wide.loc[wide.sum(axis=1).sort_values().index]
    left = np.zeros(len(wide))
    assay_colours = {"WES/WGS": COLORS["blue"], "Targeted panel": COLORS["purple"], "Unverified profile": COLORS["grey"]}
    for column in wide.columns:
        vals = wide[column].to_numpy(); ax_a.barh(np.arange(len(wide)), vals, left=left, color=assay_colours.get(column, COLORS["sky"]), label=column); left += vals
    ax_a.set_yticks(np.arange(len(wide)), wide.index); ax_a.set_xlabel("Selected tumours"); title(ax_a, "Assay composition across major cancer families",wrap=False); panel_label(ax_a,"a",x=-.09,y=1.035)
    rounded_legend(ax_a,title="Sequencing assay",title_fontsize=4.8,ncol=2,loc="lower right",fontsize=4.5)

    assay_colours_b={
        "WES/WGS only":COLORS["blue"],
        "Targeted panel only":COLORS["purple"],
        "Mixed WES/WGS and targeted panel":COLORS["green"],
    }
    for assay_stratum,group in cancer.groupby("assayStratum",sort=False):
        ax_b.scatter(
            group["rank"],group["callableFractionPct"],
            s=np.clip(np.sqrt(group.nEligibleSamples)*1.65,7,48),
            color=assay_colours_b.get(assay_stratum,COLORS["grey"]),
            alpha=.84,edgecolors="white",linewidth=.28,zorder=2,
        )
    # Fixed anchors retain a broad set of recognizable cancer landmarks without
    # allowing automatic labels to obscure the 89-family point cloud.
    label_positions={
        "BRCA":(8,51),"COADREAD":(8,66),"LUAD":(13,57),"SARC":(12,38),
        "UCEC":(17,46),"MDS":(16,9),"AML":(21,62),"HCC":(22,98),
        "CLL":(25,89),"LUSC":(29,72),"NSCLC":(36,51),"USARC":(39,27),
        "GCT":(49,34),"MDS_MPN":(49,18),"PCPG":(60,95),
        "ADRENAL_GLAND":(75,40),"NHL":(79,28),
    }
    indexed_cancer=cancer.set_index("cancerGroup")
    for code,(text_x,text_y) in label_positions.items():
        if code not in indexed_cancer.index:
            continue
        row=indexed_cancer.loc[code]
        ax_b.annotate(
            code,(row["rank"],row["callableFractionPct"]),xytext=(text_x,text_y),
            textcoords="data",ha="left" if text_x>=row["rank"] else "right",
            va="center",fontsize=4.05,color=COLORS["black"],
            arrowprops={"arrowstyle":"-","color":COLORS["grey"],"lw":.35},zorder=4,
        )
    ax_b.set_xlim(-2,len(cancer)+4); ax_b.set_ylim(-2,103)
    ax_b.set_xlabel("Cancer-family rank by eligible cases"); ax_b.set_ylabel("Assay-covered sample–gene pairs (%)")
    title(ax_b,"Family-level gene coverage",wrap=False); panel_label(ax_b,"b",x=-.09,y=1.035)
    family_handles=[
        Line2D([],[],marker="o",ls="",mfc=assay_colours_b["WES/WGS only"],mec="white",markersize=4,label="WES/WGS only"),
        Line2D([],[],marker="o",ls="",mfc=assay_colours_b["Targeted panel only"],mec="white",markersize=4,label="Targeted panel only"),
        Line2D([],[],marker="o",ls="",mfc=assay_colours_b["Mixed WES/WGS and targeted panel"],mec="white",markersize=4,label="Mixed WES/WGS and targeted panel"),
    ]
    rounded_legend(
        ax_b,handles=family_handles,title="Cancer-family assay composition",
        title_fontsize=4.2,ncol=3,loc="lower right",borderaxespad=.45,fontsize=3.55,
    )

    plot=labelled_studies.copy(); plot["callableFractionPct"]=100*plot.callableFraction; plot["pointSize"]=np.clip(np.sqrt(plot.nEligibleSamples)*1.4,5,48)
    for assay_stratum,group in plot.groupby("assayStratum",sort=False):
        colour=assay_colours_b.get(assay_stratum,COLORS["grey"]); zero=group.nMutationRecords.eq(0)
        ax_d.scatter(group.loc[~zero,"nEligibleSamples"],group.loc[~zero,"callableFractionPct"],s=group.loc[~zero,"pointSize"],color=colour,alpha=.68,edgecolors="white",linewidth=.28,zorder=2)
        ax_d.scatter(group.loc[zero,"nEligibleSamples"],group.loc[zero,"callableFractionPct"],s=np.maximum(group.loc[zero,"pointSize"],18),facecolors="white",edgecolors=colour,alpha=1,linewidth=.78,zorder=3)
    ax_d.set_xscale("log"); ax_d.set_xlabel("Eligible tumours per contributing study"); ax_d.set_ylabel("Assay-covered sample–gene pairs (%)"); ax_d.set_ylim(-2,103)
    labelled=plot[plot.displayCancerLabel.fillna("").ne("")]
    offsets=[(7,7),(-25,7),(7,-10),(-26,-8),(7,9),(-24,9),(7,-10)]
    for (row,offset) in zip(labelled.itertuples(),offsets): ax_d.annotate(row.displayCancerLabel,(row.nEligibleSamples,row.callableFractionPct),xytext=offset,textcoords="offset points",fontsize=4.5,arrowprops={"arrowstyle":"-","lw":.4,"color":COLORS["grey"]})
    study_handles=[
        Line2D([],[],marker="o",ls="",mfc=assay_colours_b["WES/WGS only"],mec="white",markersize=4,label="WES/WGS only"),
        Line2D([],[],marker="o",ls="",mfc=assay_colours_b["Targeted panel only"],mec="white",markersize=4,label="Targeted panel only"),
        Line2D([],[],marker="o",ls="",mfc=assay_colours_b["Mixed WES/WGS and targeted panel"],mec="white",markersize=4,label="Mixed WES/WGS and targeted panel"),
        Line2D([],[],marker="o",ls="",mfc="white",mec=COLORS["grey"],mew=.8,markersize=4,label=f"No mutation events (n={int(plot.nMutationRecords.eq(0).sum())})"),
    ]
    title(ax_d,"Selected contributing-study markers",wrap=False,fontsize=5.8); panel_label(ax_d,"c",x=-.09,y=1.035)
    rounded_legend(ax_d,handles=study_handles,title=f"Contributing studies (n={len(plot)})",title_fontsize=4.2,ncol=2,loc="lower left",bbox_to_anchor=(0,1.17),borderaxespad=0,fontsize=3.6)

    gene_cov = complete.groupby("gene",as_index=False).agg(nCallableWesWgs=("nCallableWesWgs","sum"),nCallableTargeted=("nCallableTargeted","sum"),nCallable=("nCallable","sum"))
    gene_cov["wesPct"] = 100*gene_cov.nCallableWesWgs/54249
    gene_cov["targetedPct"] = 100*gene_cov.nCallableTargeted/77779
    gene_cov["allPct"] = 100*gene_cov.nCallable/132181
    for column,label,colour in [("wesPct","WES/WGS",COLORS["blue"]),("targetedPct","Targeted panels",COLORS["purple"]),("allPct","Combined",COLORS["green"])]:
        values=np.sort(gene_cov[column].clip(0,100)); ax_e.plot(values, np.arange(1,len(values)+1)/len(values),label=label,color=colour,lw=1.4)
    ax_e.set_xlabel("Tumours assay-covered for a gene (%)"); ax_e.set_ylabel("Cumulative proportion of 1,341 genes"); ax_e.set_xlim(0,101); title(ax_e,"Distribution of assay-defined gene coverage",wrap=False,fontsize=5.8); panel_label(ax_e,"d",x=-.09,y=1.035); rounded_legend(ax_e,title="Assay class",title_fontsize=4.5,loc="upper left",fontsize=4.4)
    for name in ["TP53","KRAS","PIK3CA","MUC16","LRP1B"]:
        row=gene_cov[gene_cov.gene.eq(name)]
        if len(row): ax_e.axvline(row.iloc[0].allPct,color=COLORS["grey"],lw=.4,alpha=.45); ax_e.text(row.iloc[0].allPct,.03,name,rotation=90,va="bottom",ha="right",fontsize=4)

    panel_sizes=panels.groupby("genePanelId").entrezGeneId.nunique().rename("nCompendiumGenes")
    panel_cases=assay_selected[assay_selected.assayType.eq("Targeted panel")].groupby("genePanelId").size().rename("nTumours")
    panel_summary=pd.concat([panel_sizes,panel_cases],axis=1).fillna(0).reset_index(); panel_summary["coveragePct"]=100*panel_summary.nCompendiumGenes/1341
    shown=panel_summary[panel_summary.nTumours.gt(0)].nlargest(18,"nTumours").sort_values("nTumours").copy()
    compact_panel_names={
        "Papaemmanuil_NEJM_2016_MDS_2013_panel":"MDS 2013 panel",
        "bcc_unige_2016_cancer_panel":"BCC UNIGE panel",
        "glioma_mskcc_2019_fmi_t5":"Glioma FMI panel",
        "sarc_mskcc_panel":"SARC MSK panel",
    }
    shown["displayPanel"]=shown.genePanelId.replace(compact_panel_names)
    ax_f.barh(np.arange(len(shown)),shown.nTumours,color=COLORS["purple"],alpha=.75)
    ax_f.set_yticks(np.arange(len(shown)),shown.displayPanel,fontsize=4.3); ax_f.set_xscale("log"); ax_f.set_xlabel("Assigned tumours")
    ax_top=ax_f.twiny(); ax_top.scatter(shown.coveragePct,np.arange(len(shown)),s=12,color=COLORS["orange"],zorder=3); ax_top.set_xlabel("Compendium covered (%)",color=COLORS["orange"]); ax_top.tick_params(axis="x",colors=COLORS["orange"],labelsize=4.5)
    panel_handles=[Patch(facecolor=COLORS["purple"],alpha=.75,label="Assigned tumours"),Line2D([],[],marker="o",ls="",mfc=COLORS["orange"],mec=COLORS["orange"],markersize=4,label="Compendium coverage")]
    title(ax_f,"Major targeted panels: size and use",wrap=False,fontsize=5.8); panel_label(ax_f,"e",x=-.09,y=1.035)
    rounded_legend(ax_f,handles=panel_handles,ncol=1,loc="lower right",fontsize=3.8)

    export(plot,"alternative_figure1_panel_c_selected_studies.csv"); export(gene_cov,"alternative_figure1_panel_d_gene_coverage_distribution.csv"); export(panel_summary,"alternative_figure1_panel_e_targeted_panel_sizes.csv")
    fig.subplots_adjust(left=.07,right=.985,top=.955,bottom=.085); save(fig,MAIN/"alternative_figure1_cohort_and_coverage")


def figure2() -> None:
    prevalence=_read(TABLES/"gene_frequencies_curated.csv")
    cmc=_read(TABLES/"cmc_evidence_curated.csv")
    hotspots=_read(SOURCE_ACTIVE/"figure2_panel_d_hotspot_context.csv")
    hotspot_catalogue=_read(TABLES/"mutation_hotspots_curated.csv")
    mutations=pd.read_parquet(
        PROCESSED/"mutations_curated.parquet",
        columns=["sampleId","entrezGeneId","mutationType","proteinChange"],
    )

    # The hotspot context heatmap occupies the former assay-concordance position.
    # Three protein-coordinate lollipop tracks then share the two vacated lower
    # positions, while the CMC composition panel remains at lower right.
    fig=plt.figure(figsize=figsize(145))
    grid=GridSpec(2,3,figure=fig,height_ratios=[1,1.16],hspace=.43,wspace=.42)
    ax_a=fig.add_subplot(grid[0,0])
    ax_b=fig.add_subplot(grid[0,1])
    ax_c=fig.add_subplot(grid[0,2])
    lollipop_grid=GridSpecFromSubplotSpec(2,1,subplot_spec=grid[1,0:2],hspace=.48)
    lollipop_axes=[]
    protein_axes=[]
    for index in range(2):
        track=GridSpecFromSubplotSpec(2,1,subplot_spec=lollipop_grid[index,0],height_ratios=[4.2,1.15],hspace=.02)
        lollipop_axes.append(fig.add_subplot(track[0,0]))
        protein_axes.append(fig.add_subplot(track[1,0]))
    ax_f=fig.add_subplot(grid[1,2])

    top=prevalence.nlargest(24,"freqPct").sort_values("freqPct")
    ax_a.barh(np.arange(len(top)),top.freqPct,color=[ROLE_COLORS.get(x,COLORS["grey"]) for x in top.roleInCancer]); ax_a.set_yticks(np.arange(len(top)),top.gene); ax_a.set_xlabel("Assay-aware prevalence (%)"); title(ax_a,"Pan-cancer gene prevalence",wrap=False); panel_label(ax_a,"a",x=-.18)
    role_handles=[
        Patch(color=ROLE_COLORS["Oncogenes"],label="Oncogene"),
        Patch(color=ROLE_COLORS["TSGs"],label="Tumour suppressor"),
        Patch(color=ROLE_COLORS["Oncogene/TSG"],label="Dual role"),
        Patch(color=ROLE_COLORS["Other"],label="Other"),
    ]
    rounded_legend(ax_a,handles=role_handles,title="Gene role",ncol=2,loc="lower right",fontsize=3.8,title_fontsize=4.1)

    merged=prevalence.merge(cmc,on="gene",how="inner"); coverage_min=float(merged.pctCuratedSamplesProfilingGene.min()); coverage_max=float(merged.pctCuratedSamplesProfilingGene.max()); coverage_norm=plt.Normalize(coverage_min,coverage_max); scatter_b=ax_b.scatter(merged.freqPct,merged.pctTierMatched,s=np.clip(np.sqrt(merged.nMutationRecords),4,38),c=merged.pctCuratedSamplesProfilingGene,cmap="viridis",norm=coverage_norm,alpha=.55,edgecolors="none"); ax_b.set_xscale("log"); ax_b.set_xlabel("Assay-aware prevalence (%)"); ax_b.set_ylabel("CMC tier 1–3 matches (%)"); title(ax_b,"Recurrence and mutation-level evidence",wrap=False); panel_label(ax_b,"b",x=-.18)
    for name in ["TP53","KRAS","PIK3CA","MUC16","APC"]:
        row=merged[merged.gene.eq(name)]
        if len(row): ax_b.annotate(name,(row.iloc[0].freqPct,row.iloc[0].pctTierMatched),xytext=(2,2),textcoords="offset points",fontsize=4.5)
    coverage_values=[40,70,100]
    size_values=[100,1_000,10_000]
    # A narrow four-line key uses the data-sparse north-west corner without
    # extending across the high-evidence observations.
    key_x,key_y,key_w,key_h=.025,.735,.455,.245
    ax_b.add_patch(FancyBboxPatch(
        (key_x,key_y),key_w,key_h,transform=ax_b.transAxes,
        boxstyle="round,pad=.012,rounding_size=.018",facecolor="white",
        edgecolor="#C9CED3",linewidth=.55,alpha=.96,zorder=20,
    ))
    ax_b.text(key_x+.025,key_y+key_h-.040,"Assay coverage (%)",transform=ax_b.transAxes,
              ha="left",va="center",fontsize=3.85,color=COLORS["black"],zorder=22)
    marker_x=[key_x+.070,key_x+.215,key_x+.360]
    coverage_y=key_y+key_h-.098
    for x_pos,value in zip(marker_x,coverage_values):
        ax_b.scatter(x_pos,coverage_y,s=10,color=plt.get_cmap("viridis")(coverage_norm(value)),
                     edgecolors="none",alpha=.78,transform=ax_b.transAxes,zorder=22,clip_on=False)
        ax_b.text(x_pos+.027,coverage_y,f"{value}%",transform=ax_b.transAxes,
                  ha="left",va="center",fontsize=3.55,color=COLORS["black"],zorder=22)
    ax_b.text(key_x+.025,key_y+.092,"Mutation records (n)",transform=ax_b.transAxes,
              ha="left",va="center",fontsize=3.85,color=COLORS["black"],zorder=22)
    size_y=key_y+.037
    for x_pos,value in zip(marker_x,size_values):
        marker_area=float(np.clip(np.sqrt(value),4,38))
        ax_b.scatter(x_pos,size_y,s=marker_area,color=COLORS["grey"],edgecolors="none",
                     alpha=.68,transform=ax_b.transAxes,zorder=22,clip_on=False)
        ax_b.text(x_pos+.027,size_y,f"{value:,}",transform=ax_b.transAxes,
                  ha="left",va="center",fontsize=3.55,color=COLORS["black"],zorder=22)

    hotspots["geneAa"]=hotspots.gene.astype(str)+" "+hotspots.aa.astype(str); hot=hotspots.groupby(["geneAa","broadCancerCode"],as_index=False).nSamples.sum(); row_order=[f"{r.gene} {r.aa}" for r in hotspot_catalogue.itertuples()]; top_c=hot.groupby("broadCancerCode").nSamples.sum().nlargest(11).index; mat=hot[hot.broadCancerCode.isin(top_c)].pivot(index="geneAa",columns="broadCancerCode",values="nSamples").fillna(0).reindex(index=row_order,columns=top_c); row_pct=100*mat.div(mat.sum(axis=1).replace(0,np.nan),axis=0); heatmap_c=ax_c.imshow(row_pct,aspect="auto",cmap="Blues",vmin=0,vmax=max(50,np.nanpercentile(row_pct,98))); ax_c.set_yticks(np.arange(len(mat)),mat.index,fontsize=3.5); ax_c.set_xticks(np.arange(len(mat.columns)),mat.columns,rotation=55,ha="right",fontsize=3.4)
    for r in range(len(mat)):
        for c in range(len(mat.columns)):
            count=int(mat.iat[r,c])
            if count: ax_c.text(c,r,str(count),ha="center",va="center",fontsize=2.7,color="white" if row_pct.iat[r,c]>28 else COLORS["black"])
    title(ax_c,"Recurrent hotspot distribution",wrap=False); panel_label(ax_c,"c",x=-.18)
    colourbar_c=fig.colorbar(heatmap_c,ax=ax_c,fraction=.035,pad=.025)
    colourbar_c.ax.set_title("Share\n(%)",fontsize=3.7,pad=2)
    colourbar_c.ax.tick_params(labelsize=3.7,length=1.5)

    # Full protein-coordinate mutation landscapes.  All protein-altering variants
    # observed in at least three selected tumours are shown; only the dominant
    # variants receive leader labels.  Canonical protein lengths and feature
    # coordinates are from reviewed UniProtKB entries (annotation 10 June 2026).
    protein_specifications={
        "KRAS":{"entrezGeneId":3845,"length":189,"accession":"P01116","domains":[
            (1,165,"GTPase",COLORS["green"]),(166,185,"HVR",COLORS["orange"]),
        ]},
        "PIK3CA":{"entrezGeneId":5290,"length":1068,"accession":"P42336","domains":[
            (16,105,"ABD",COLORS["sky"]),(187,289,"RBD",COLORS["green"]),
            (330,487,"C2",COLORS["purple"]),(517,694,"Helical",COLORS["orange"]),
            (765,1051,"Catalytic",COLORS["vermillion"]),
        ]},
        "BRAF":{"entrezGeneId":673,"length":766,"accession":"P15056","domains":[
            (155,227,"RBD",COLORS["green"]),(234,280,"C1",COLORS["purple"]),
            (457,717,"Kinase",COLORS["vermillion"]),
        ]},
    }
    mutation_class_colours={
        "Missense":COLORS["blue"],"Truncating":COLORS["vermillion"],
        "In-frame indel":COLORS["green"],"Splice":COLORS["purple"],
        "Other":COLORS["grey"],
    }
    def mutation_class(value: str) -> str:
        value=str(value)
        if "Missense" in value: return "Missense"
        if any(token in value for token in ["Frame_Shift","Nonsense","Nonstop"]): return "Truncating"
        if "In_Frame" in value: return "In-frame indel"
        if "Splice" in value: return "Splice"
        return "Other"

    lollipop_source=[]
    domain_source=[]
    displayed_lollipop_genes=["KRAS","PIK3CA"]
    for index,(gene,ax,domain_ax) in enumerate(zip(displayed_lollipop_genes,lollipop_axes,protein_axes)):
        specification=protein_specifications[gene]
        gene_mutations=mutations.loc[
            mutations.entrezGeneId.eq(specification["entrezGeneId"])
            & mutations.proteinChange.notna(),
            ["sampleId","mutationType","proteinChange"],
        ].copy()
        gene_mutations["mutationClass"]=gene_mutations.mutationType.map(mutation_class)
        gene_mutations["proteinPosition"]=pd.to_numeric(
            gene_mutations.proteinChange.astype(str).str.extract(r"(\d+)",expand=False),
            errors="coerce",
        )
        gene_mutations=gene_mutations.loc[
            gene_mutations.proteinPosition.between(1,specification["length"])
        ]
        variants=(gene_mutations.groupby(
            ["proteinChange","mutationClass","proteinPosition"],as_index=False
        ).sampleId.nunique().rename(columns={"sampleId":"nTumours"}))
        variants=variants.loc[variants.nTumours.ge(3)].sort_values(
            ["nTumours","proteinPosition"],ascending=[False,True]
        ).reset_index(drop=True)
        variants.insert(0,"gene",gene)
        variants["displayLabel"]=False
        if gene=="KRAS":
            label_variants=["G12D","G12V","G12C","G13D","Q61H","A146T"]
            variants.loc[variants.proteinChange.isin(label_variants),"displayLabel"]=True
        else:
            variants.loc[variants.head(8).index,"displayLabel"]=True
        variants["markerArea"]=np.clip(8+18*np.log10(variants.nTumours),12,110)
        lollipop_source.append(variants)

        # Fine stems for the complete recurrent landscape, with class-coloured
        # heads and proportional areas for the number of affected tumours.
        for mutation_class_name,part in variants.groupby("mutationClass",sort=False):
            colour=mutation_class_colours[mutation_class_name]
            ax.vlines(part.proteinPosition,0,part.nTumours,color=colour,lw=.42,alpha=.38,zorder=1)
            ax.scatter(
                part.proteinPosition,part.nTumours,s=part.markerArea,color=colour,
                edgecolors="white",linewidth=.28,alpha=.88,zorder=2,rasterized=True,
            )
        ax.set_yscale("symlog",linthresh=10,linscale=.8)
        upper=float(variants.nTumours.max()*1.8)
        ax.set_ylim(0,upper); ax.set_xlim(0,specification["length"])
        ticks=[0,10,100,1_000]
        if variants.nTumours.max()>2_000:
            ticks.append(int(np.ceil(variants.nTumours.max()/1_000)*1_000))
        ax.set_yticks(ticks,[f"{value:,}" for value in ticks])
        ax.set_xticks([]); ax.set_ylabel("Tumours\n(symlog scale)",fontsize=4.6)
        ax.tick_params(axis="y",labelsize=4.1)
        ax.set_title(
            f"{gene} protein mutation landscape",loc="left",y=1.08,pad=0,
            fontproperties=ARIAL_REGULAR,fontsize=5.5,
        )
        if index==0: panel_label(ax,"d",x=-.10,y=1.08)
        elif index==1: panel_label(ax,"e",x=-.10,y=1.08)

        # Leader labels are spread around recurrent positions; the four largest
        # heads additionally carry their tumour counts.
        labelled=variants.loc[variants.displayLabel].copy()
        same_position_rank=labelled.groupby("proteinPosition").cumcount()
        same_position_size=labelled.groupby("proteinPosition").proteinPosition.transform("size")
        for rank,(row,position_rank,position_size) in enumerate(zip(
            labelled.itertuples(),same_position_rank,same_position_size
        )):
            label_x=row.proteinPosition+(position_rank-(position_size-1)/2)*.045*specification["length"]
            label_x=float(np.clip(label_x,.018*specification["length"],.982*specification["length"]))
            label_y=.67+.085*(rank%3)
            ax.annotate(
                row.proteinChange,(row.proteinPosition,row.nTumours),
                xytext=(label_x,label_y),textcoords=ax.get_xaxis_transform(),ha="center",va="bottom",
                rotation=90,fontsize=3.15,color=COLORS["black"],
                arrowprops={"arrowstyle":"-","color":mutation_class_colours[row.mutationClass],"lw":.35},
                clip_on=True,zorder=4,
            )
        for row in labelled.head(4).itertuples():
            ax.text(
                row.proteinPosition,row.nTumours,f"{int(row.nTumours):,}",
                ha="center",va="center",fontsize=2.8,color="white",
                fontproperties=ARIAL_BOLD,zorder=5,
            )

        # Canonical protein and reviewed functional domains.
        length=specification["length"]
        domain_ax.set_xlim(0,length); domain_ax.set_ylim(0,1)
        domain_ax.add_patch(plt.Rectangle((0,.31),length,.40,facecolor="#C8CCC7",edgecolor="white",lw=.4))
        for start,end,label,colour in specification["domains"]:
            domain_ax.add_patch(plt.Rectangle((start,.28),end-start+1,.46,facecolor=colour,edgecolor="white",lw=.45))
            text_colour="white" if colour not in [COLORS["sky"],COLORS["yellow"]] else COLORS["black"]
            domain_ax.text((start+end)/2,.51,label,ha="center",va="center",fontsize=3.45,color=text_colour,clip_on=True)
            domain_source.append({
                "gene":gene,"uniprotAccession":specification["accession"],
                "proteinLength":length,"domain":label,"start":start,"end":end,
                "uniprotAnnotationDate":"2026-06-10",
            })
        tick_step=50 if length<=200 else (200 if length<=800 else 250)
        ticks=list(range(0,length+1,tick_step))
        if ticks[-1]!=length: ticks.append(length)
        domain_ax.set_xticks(ticks,[str(value) for value in ticks],fontsize=3.8)
        domain_ax.set_yticks([]); domain_ax.set_xlabel("Protein position (aa)" if index==len(lollipop_axes)-1 else "",fontsize=4.5,labelpad=1)
        domain_ax.tick_params(axis="x",length=1.8,pad=1)
        domain_ax.spines[["left","right","top"]].set_visible(False)
        domain_ax.spines["bottom"].set_position(("axes",.12))
        domain_ax.text(length,.82,f"{length} aa",ha="right",va="bottom",fontsize=3.6,color=COLORS["grey"])

    class_handles=[Line2D([],[],marker="o",ls="",mfc=colour,mec="white",mew=.3,markersize=4,label=label) for label,colour in mutation_class_colours.items()]
    legend=rounded_legend(
        lollipop_axes[0],handles=class_handles,
        title="Protein alteration class · head area indicates affected tumours",
        ncol=5,loc="lower right",bbox_to_anchor=(1,1.18),fontsize=3.35,title_fontsize=3.7,
        borderaxespad=0,handletextpad=.25,columnspacing=.55,
    )

    comp=cmc.nlargest(24,"nMutationRecords").sort_values("nMutationRecords")
    categories=[("nCMCtier1","Tier 1",COLORS["vermillion"]),("nCMCtier2","Tier 2",COLORS["orange"]),("nCMCtier3","Tier 3",COLORS["yellow"]),("nCMCother","Other CMC",COLORS["sky"]),("nNotrepresented","No exact match",COLORS["light"])]
    left=np.zeros(len(comp)); denom=comp.nMutationRecords.to_numpy(float)
    for column,label,colour in categories:
        vals=100*comp[column].to_numpy(float)/np.maximum(denom,1); ax_f.barh(np.arange(len(comp)),vals,left=left,color=colour,label=label); left+=vals
    ax_f.set_yticks(np.arange(len(comp)),comp.gene); ax_f.set_xlim(0,100); ax_f.set_xlabel("Mutation records (%)"); title(ax_f,"CMC evidence composition",wrap=False); panel_label(ax_f,"f",x=-.18); rounded_legend(ax_f,title="CMC evidence",ncol=2,loc="lower right",fontsize=4.0,title_fontsize=4.3)

    export(hotspots,"alternative_figure2_panel_c_hotspot_distribution.csv")
    export(pd.concat(lollipop_source,ignore_index=True),"alternative_figure2_panels_d_e_hotspot_lollipops.csv")
    export(pd.DataFrame(domain_source),"alternative_figure2_panels_d_e_protein_domains.csv")
    export(comp,"alternative_figure2_panel_f_cmc_composition.csv")
    fig.subplots_adjust(left=.08,right=.985,top=.96,bottom=.075); save(fig,MAIN/"alternative_figure2_recurrence_and_evidence")


def figure3() -> None:
    heat=_read(SOURCE_ACTIVE/"figure3_integrated_heatmap.csv")
    columns=_read(SOURCE_ACTIVE/"figure3_column_annotations.csv")
    rows=_read(SOURCE_ACTIVE/"figure3_row_annotations.csv")
    global_prev=_read(SOURCE_ACTIVE/"figure3_panel_c_pan_cancer_prevalence.csv")
    genes=rows.gene.tolist(); cancers=columns.cancerGroup.tolist()
    aware=heat.pivot(index="gene",columns="cancerGroup",values="prevalencePct").reindex(index=genes,columns=cancers)
    callable_n=heat.pivot(index="gene",columns="cancerGroup",values="nCallable").reindex(index=genes,columns=cancers)
    eligible=heat.pivot(index="gene",columns="cancerGroup",values="nEligibleSamples").reindex(index=genes,columns=cancers)
    mutated=heat.pivot(index="gene",columns="cancerGroup",values="nMutated").reindex(index=genes,columns=cancers)
    naive=100*mutated/eligible.replace(0,np.nan); delta=aware-naive
    distortion=pd.DataFrame({"cancerGroup":cancers,"medianAbsoluteDeltaPct":delta.abs().median(axis=0).reindex(cancers).to_numpy(),"unassayedFractionPct":100*(1-callable_n.sum(axis=0)/eligible.sum(axis=0)).reindex(cancers).to_numpy()})

    fig=plt.figure(figsize=figsize(142)); gs=GridSpec(4,4,figure=fig,height_ratios=[.7,.36,.36,4.8],width_ratios=[.9,8.8,1.15,.1],hspace=.05,wspace=.08)
    ax_size=fig.add_subplot(gs[0,1]); ax_target=fig.add_subplot(gs[1,1]); ax_dist=fig.add_subplot(gs[2,1]); ax_ann=fig.add_subplot(gs[3,0]); ax_heat=fig.add_subplot(gs[3,1]); ax_prev=fig.add_subplot(gs[3,2])
    x=np.arange(len(cancers)); ax_size.bar(x,columns.nCases,color=COLORS["light"]); ax_size.set_xlim(-.5,len(cancers)-.5); ax_size.set_ylabel("Cases"); ax_size.set_xticks([])
    ax_target.imshow(columns.targetedFractionPct.to_numpy()[None,:],aspect="auto",cmap="PuRd",vmin=0,vmax=100); ax_target.set_yticks([0],["Targeted\n(%)"]); ax_target.set_xticks([])
    ax_dist.imshow(distortion.medianAbsoluteDeltaPct.to_numpy()[None,:],aspect="auto",cmap="Oranges",vmin=0,vmax=max(1,distortion.medianAbsoluteDeltaPct.quantile(.98))); ax_dist.set_yticks([0],["Median |Δ|\n(pp)"]); ax_dist.set_xticks([])
    im=ax_heat.imshow(aware.to_numpy(float),aspect="auto",cmap="Blues",vmin=0,vmax=np.nanpercentile(aware,99)); ax_heat.set_yticks(np.arange(len(genes)),genes); ax_heat.set_xticks(np.arange(len(cancers)),cancers,rotation=90,fontsize=4.2); ax_heat.tick_params(axis="y",labelsize=5)
    vmax=np.nanpercentile(aware,99)
    for r in range(len(genes)):
        for c in range(len(cancers)):
            value=aware.iloc[r,c]; n=callable_n.iloc[r,c]
            if not np.isfinite(value): txt="—"
            elif n<50: txt="·"
            elif value<.5 and value>0: txt="<1"
            else: txt=f"{value:.0f}"
            ax_heat.text(c,r,txt,ha="center",va="center",fontsize=1.85,color="white" if np.isfinite(value) and value>.58*vmax else COLORS["black"])
    role_map={"Oncogenes":0,"TSGs":1,"Oncogene/TSG":2,"Other":3}; role_colors=[COLORS["vermillion"],COLORS["blue"],COLORS["purple"],COLORS["grey"]]
    role_values=np.array([role_map.get(x,3) for x in rows.role])[:,None]; ax_ann.imshow(role_values,aspect="auto",cmap=ListedColormap(role_colors),vmin=0,vmax=3); ax_ann.set_yticks([]); ax_ann.set_xticks([0],["Role"],rotation=60,ha="right")
    gp=global_prev.set_index("gene").reindex(genes); ax_prev.barh(np.arange(len(genes)),gp.prevalencePct,color=[ROLE_COLORS.get(x,COLORS["grey"]) for x in rows.role]); ax_prev.invert_yaxis(); ax_prev.set_yticks([]); ax_prev.set_xlabel("Pan-cancer\nprevalence (%)")
    handles=[Patch(color=role_colors[i],label=label) for i,label in enumerate(["Oncogene","Tumour suppressor","Dual role","Other"])]
    fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.5,.005),frameon=False,fontsize=5)
    cbar=fig.colorbar(im,ax=ax_prev,fraction=.18,pad=.20); cbar.set_label("Assay-aware prevalence (%)",fontsize=5); cbar.ax.tick_params(labelsize=4)
    export(distortion,"alternative_figure3_denominator_distortion_track.csv")
    fig.subplots_adjust(left=.075,right=.985,top=.965,bottom=.17); save(fig,MAIN/"alternative_figure3_integrated_landscape_no_panel_letters")


ONCO_STEMS = {
    "LUAD": "figure4_panel_a_luad",
    "LUSC": "figure4_panel_b_lusc",
    "COADREAD": "figure4_panel_c_coadread",
    "UCEC": "figure4_panel_d_ucec",
}
ONCO_STATE = {
    "Unassayed": 0,
    "Assay-covered, no mutation": 1,
    "Missense": 2,
    "Truncating/splice": 3,
    "In-frame": 4,
    "Multiple classes": 5,
    "Other protein-altering": 6,
}
ONCO_COLORS = ["#FFFFFF", "#E5E7E9", COLORS["blue"], COLORS["vermillion"], COLORS["green"], COLORS["purple"], COLORS["orange"]]


def _categorical_track(values: pd.Series) -> tuple[np.ndarray, ListedColormap]:
    categories = pd.Index(values.fillna("Unknown").astype(str).unique())
    codes = pd.Categorical(values.fillna("Unknown").astype(str), categories=categories).codes
    colours=[]
    for item in categories:
        digest=hashlib.sha1(item.encode()).hexdigest(); colours.append("#"+digest[:6])
    return codes, ListedColormap(colours)


def _oncoprint_panel(fig, spec, cancer: str, letter: str, interactions: pd.DataFrame, assay_meta: pd.DataFrame) -> None:
    sub=GridSpecFromSubplotSpec(3,2,subplot_spec=spec,height_ratios=[.65,.75,4.0],width_ratios=[8.5,1.7],hspace=.035,wspace=.08)
    ax_burden=fig.add_subplot(sub[0,0]); ax_tracks=fig.add_subplot(sub[1,0]); ax_mat=fig.add_subplot(sub[2,0]); ax_prev=fig.add_subplot(sub[2,1])
    stem=ONCO_STEMS[cancer]; frame=_read(SOURCE_ACTIVE/f"{stem}_oncoprint.csv"); prev=_read(SOURCE_ACTIVE/f"{stem}_prevalence.csv")
    frame=frame.merge(assay_meta[["sampleId","studyId","genePanelId"]],on=["sampleId","studyId"],how="left")
    genes=prev.gene.tolist(); values=np.zeros((len(genes),len(frame)),dtype=np.uint8)
    for r,gene in enumerate(genes): values[r]=frame[gene].map(ONCO_STATE).fillna(0).to_numpy(np.uint8)
    ax_burden.bar(np.arange(len(frame)),frame.displayedAlteredGeneCount,width=1,color=COLORS["navy"],rasterized=True); ax_burden.set_xlim(-.5,len(frame)-.5); ax_burden.set_xticks([]); ax_burden.set_ylabel("Altered\ngenes",fontsize=4.4); title(ax_burden,f"{cancer}: {len(frame):,} tumours"); panel_label(ax_burden,letter,x=-.08,y=1.03)
    track_rows=[]; cmaps=[]
    for column in ["assayType","genePanelId","studyId","sampleTypeGroup"]:
        codes,cmap=_categorical_track(frame[column]); track_rows.append(codes); cmaps.append(cmap)
    # Render the four categorical rows independently to retain their own colour maps.
    ax_tracks.set_xlim(-.5,len(frame)-.5); ax_tracks.set_ylim(3.5,-.5)
    for i,(codes,cmap) in enumerate(zip(track_rows,cmaps)): ax_tracks.imshow(codes[None,:],extent=(-.5,len(frame)-.5,i+.45,i-.45),aspect="auto",interpolation="nearest",cmap=cmap,rasterized=True)
    ax_tracks.set_yticks(np.arange(4),["Assay","Panel","Study","Specimen"],fontsize=4.1); ax_tracks.set_xticks([]); ax_tracks.spines[:].set_visible(False)
    ax_mat.imshow(values,aspect="auto",interpolation="nearest",cmap=ListedColormap(ONCO_COLORS),vmin=0,vmax=len(ONCO_COLORS)-1,rasterized=True); ax_mat.set_yticks(np.arange(len(genes)),genes,fontsize=4.6); ax_mat.set_xticks([])
    ax_prev.barh(np.arange(len(prev)),prev.prevalencePct,color=COLORS["blue"]); ax_prev.invert_yaxis(); ax_prev.set_yticks([]); ax_prev.set_xlabel("%",fontsize=4.5); ax_prev.tick_params(axis="x",labelsize=4)
    export(frame[["sampleId","studyId","assayType","genePanelId","sampleTypeGroup","displayedAlteredGeneCount"]+genes],f"alternative_figure4_{cancer.lower()}_oncoprint_tracks.csv")


def figure4() -> None:
    interactions=_read(TABLES/"cooccurrence_curated_adjusted_sensitivity.csv")
    assay_meta=pd.read_parquet(PROCESSED/"sample_assay.parquet")
    fig=plt.figure(figsize=figsize(140)); outer=GridSpec(2,2,figure=fig,hspace=.20,wspace=.18)
    for spec,(cancer,letter) in zip(outer,[('LUAD','a'),('LUSC','b'),('COADREAD','c'),('UCEC','d')]): _oncoprint_panel(fig,spec,cancer,letter,interactions,assay_meta)
    handles=[Patch(color=colour,label=label) for label,colour in zip(ONCO_STATE,ONCO_COLORS)]
    fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.5,.003),frameon=False,fontsize=5)
    fig.subplots_adjust(left=.075,right=.985,top=.96,bottom=.10); save(fig,MAIN/"alternative_figure4_oncoprints_with_assay_tracks")


def figure5() -> None:
    data=_read(TABLES/"cooccurrence_curated_adjusted_sensitivity.csv")
    ref=_read(SOURCE_ACTIVE/"figure5_panel_a_reference_specifications.csv")
    hetero=_read(TABLES/"pairwise_study_heterogeneity_primary.csv")
    study=_read(TABLES/"pairwise_study_specific_primary.csv")
    fig,axes=plt.subplots(2,4,figsize=figsize(178)); axes=axes.ravel()

    # a: selected effects under all three specifications.
    ref=ref.copy(); ref["label"]=ref.cancer.astype(str)+" · "+ref.pair.astype(str)
    use=ref.head(12).sort_values("noBurden_full_or")
    y=np.arange(len(use))[::-1]
    for col,lo,hi,label,colour,offset in [("noBurden_full_or","noBurden_full_ciLow","noBurden_full_ciHigh","Primary",COLORS["blue"],.22),("leaveTwoOut_full_or","leaveTwoOut_full_ciLow","leaveTwoOut_full_ciHigh","Leave-two-out",COLORS["orange"],0),("totalBurden_full_or","totalBurden_full_ciLow","totalBurden_full_ciHigh","Total burden",COLORS["grey"],-.22)]:
        axes[0].errorbar(use[col],y+offset,xerr=[use[col]-use[lo],use[hi]-use[col]],fmt='o',ms=2.5,lw=.7,color=colour,label=label)
    axes[0].axvline(1,ls="--",color=COLORS["black"]); axes[0].set_xscale("log",base=2); axes[0].set_yticks(y,use.label,fontsize=4.1); axes[0].set_xlabel("Odds ratio"); title(axes[0],"Reference contexts across specifications"); panel_label(axes[0],'a',x=-.30); rounded_legend(axes[0],fontsize=4.2,loc="lower right")

    joint=data.noBurden_full_or.gt(0)&data.leaveTwoOut_full_or.gt(0)
    x=_finite_log2(data.loc[joint,"noBurden_full_or"]); yv=_finite_log2(data.loc[joint,"leaveTwoOut_full_or"]); stable=data.loc[joint,"signStableNoBurdenLeaveTwoOut"].fillna(False).to_numpy(bool); colours=np.where(stable,COLORS["blue"],COLORS["vermillion"]); _identity(axes[1],x,yv,colour=colours,size=3,alpha=.22); rho=spearmanr(x,yv).statistic; axes[1].text(.04,.95,f"ρ={rho:.2f}; direction stable {100*stable.mean():.1f}%",transform=axes[1].transAxes,va='top',fontsize=4.6); axes[1].axhline(0,color=COLORS["light"],lw=.5); axes[1].axvline(0,color=COLORS["light"],lw=.5); axes[1].set_xlabel("Primary log2 OR"); axes[1].set_ylabel("Leave-two-out log2 OR"); title(axes[1],"No burden versus leave-two-out"); panel_label(axes[1],'b',x=-.18)

    jt=data.totalBurden_full_or.gt(0)&data.leaveTwoOut_full_or.gt(0); xt=_finite_log2(data.loc[jt,"totalBurden_full_or"]); yt=_finite_log2(data.loc[jt,"leaveTwoOut_full_or"]); changed=np.sign(xt)!=np.sign(yt); _identity(axes[2],xt,yt,colour=np.where(changed,COLORS["vermillion"],COLORS["blue"]),size=3,alpha=.22); axes[2].text(.04,.95,f"ρ={spearmanr(xt,yt).statistic:.2f}; cross OR=1 {changed.sum():,}",transform=axes[2].transAxes,va='top',fontsize=4.6); axes[2].axhline(0,color=COLORS["light"],lw=.5); axes[2].axvline(0,color=COLORS["light"],lw=.5); axes[2].set_xlabel("Total-burden log2 OR"); axes[2].set_ylabel("Leave-two-out log2 OR"); title(axes[2],"Total burden versus leave-two-out"); panel_label(axes[2],'c',x=-.18)

    estimable=joint; primary_sig=data.noBurden_full_fdr.lt(.05); lto_sig=data.leaveTwoOut_full_fdr.lt(.05); signstable=data.signStableNoBurdenLeaveTwoOut.fillna(False); effectstable=data.effectStableNoBurdenLeaveTwoOut.fillna(False)
    classes=np.select([~estimable,estimable&~signstable,estimable&lto_sig&~primary_sig,estimable&effectstable&primary_sig&lto_sig],["Non-estimable","Direction changed","New under leave-two-out","Stable significant"],default="Stable direction; not dual-significant")
    counts=pd.Series(classes).value_counts().reindex(["Stable significant","Stable direction; not dual-significant","Direction changed","New under leave-two-out","Non-estimable"]).fillna(0)
    axes[3].barh(np.arange(len(counts)),counts,color=[COLORS["green"],COLORS["blue"],COLORS["vermillion"],COLORS["orange"],COLORS["grey"]]); axes[3].set_yticks(np.arange(len(counts)),counts.index,fontsize=4.4); axes[3].invert_yaxis(); axes[3].set_xlabel("Cancer–pair associations"); title(axes[3],"Stability classification"); panel_label(axes[3],'d',x=-.19)

    funnel=_read(SOURCE_ACTIVE/"figure5_panel_c_robustness_funnel.csv")
    funnel_labels=funnel.criterion.str.replace(r'^\+\s*','',regex=True); axes[4].plot(funnel.nPairs,np.arange(len(funnel)),marker='o',color=COLORS["blue"]); axes[4].set_xscale('log'); axes[4].set_yticks(np.arange(len(funnel)),funnel_labels,fontsize=4.2); axes[4].invert_yaxis(); axes[4].set_xlabel("Associations"); title(axes[4],"Nested robustness sequence"); panel_label(axes[4],'e',x=-.26)

    assay=data[data.noBurden_wes_or.gt(0)&data.noBurden_panel_or.gt(0)]; xa=_finite_log2(assay.noBurden_wes_or); ya=_finite_log2(assay.noBurden_panel_or); concord=assay.noBurdenCrossAssayConcordant.fillna(False).to_numpy(bool); _identity(axes[5],xa,ya,colour=np.where(concord,COLORS["green"],COLORS["grey"]),size=3,alpha=.22); axes[5].set_xlabel("WES/WGS log2 OR"); axes[5].set_ylabel("Targeted-panel log2 OR"); title(axes[5],"Primary cross-assay concordance"); panel_label(axes[5],'f',x=-.18)

    contexts=[('LUAD','EGFR-KRAS'),('LUAD','KEAP1-STK11'),('COADREAD','BRAF-KRAS'),('MPN','CALR-JAK2')]
    study_show=study[study[["cancer","pair"]].apply(tuple,axis=1).isin(contexts)&study.studySpecificOr.gt(0)].copy(); study_show=study_show.sort_values("nJointlyAssayCovered",ascending=False).groupby(["cancer","pair"]).head(6); study_show["label"]=study_show.studyId.str.slice(0,16)+" · "+study_show.cancer+" "+study_show.pair
    _forest(axes[6],study_show.sort_values(["cancer","pair","studySpecificOr"]),"studySpecificOr","studySpecificCiLow","studySpecificCiHigh","label",colours=[COLORS["blue"]]*len(study_show)); axes[6].set_xlabel("Study-specific OR (95% CI)"); axes[6].tick_params(axis='y',labelsize=3.5); title(axes[6],"Study-level heterogeneity in canonical contexts"); panel_label(axes[6],'g',x=-.38)

    informative=data.noBurden_full_nInformativeStrata.dropna(); axes[7].hist(informative,bins=np.geomspace(1,max(2,informative.max()),24),color=COLORS["blue"],alpha=.75); axes[7].set_xscale('log'); axes[7].set_yscale('log'); axes[7].set_xlabel("Informative strata"); axes[7].set_ylabel("Associations"); title(axes[7],"Information supporting primary estimates"); panel_label(axes[7],'h',x=-.18)
    stability=pd.DataFrame({"classification":classes}); export(stability,"alternative_figure5_panel_d_stability_classification.csv"); export(study_show,"alternative_figure5_panel_g_study_specific_contexts.csv")
    fig.subplots_adjust(left=.125,right=.985,top=.96,bottom=.07,hspace=.48,wspace=.48); save(fig,MAIN/"alternative_figure5_pairwise_robustness")


def _pathway_overlap() -> pd.DataFrame:
    membership=_read(PROCESSED/"sanchez_vega_pathway_membership.csv"); membership=membership[membership.usedInMutationOnlyAnalysis].dropna(subset=["entrezGeneId"]); membership.entrezGeneId=membership.entrezGeneId.astype(int)
    samples=pd.read_parquet(PROCESSED/"analysis_samples_curated.parquet"); samples=samples.loc[samples.analysisEligible,["sampleId","studyId"]]
    assay=pd.read_parquet(PROCESSED/"sample_assay.parquet"); wes=assay.merge(samples,on=["sampleId","studyId"]).query("assayType == 'WES/WGS'")[["sampleId","studyId"]]
    mut=pd.read_parquet(PROCESSED/"mutations_curated.parquet",columns=["sampleId","studyId","entrezGeneId"]).drop_duplicates(); events=mut.merge(wes,on=["sampleId","studyId"]).merge(membership[["entrezGeneId","pathway"]],on="entrezGeneId").drop_duplicates(["sampleId","studyId","pathway"])
    pathways=membership.pathway.drop_duplicates().tolist(); sets={p:set(zip(events.loc[events.pathway.eq(p),"studyId"],events.loc[events.pathway.eq(p),"sampleId"])) for p in pathways}; out=np.zeros((len(pathways),len(pathways)))
    for i,a in enumerate(pathways):
        for j,b in enumerate(pathways): out[i,j]=len(sets[a]&sets[b])/max(1,len(sets[a]|sets[b]))
    return pd.DataFrame(out,index=pathways,columns=pathways)


def figure6() -> None:
    heat=_read(SOURCE_ACTIVE/"figure6_pathway_heatmap.csv"); counts=_read(SOURCE_ACTIVE/"figure6_panel_a_cohort_counts.csv"); rep=_read(TABLES/"pathway_gene_representation.csv"); overlap=_pathway_overlap()
    pathways=rep.pathway.tolist(); cancers=counts.cancer.tolist(); matrix=heat.pivot(index="cancer",columns="pathway",values="wesMutationPct").reindex(index=cancers,columns=pathways); coverage=heat.groupby("pathway").medianTargetedTemplateCoveragePct.median().reindex(pathways)
    fig=plt.figure(figsize=figsize(180)); gs=GridSpec(2,3,figure=fig,height_ratios=[1.35,1],width_ratios=[.8,2.8,1.05],hspace=.34,wspace=.30)
    ax_counts=fig.add_subplot(gs[0,0]); ax_heat=fig.add_subplot(gs[0,1]); ax_margin=fig.add_subplot(gs[0,2]); ax_rep=fig.add_subplot(gs[1,0]); ax_cov=fig.add_subplot(gs[1,1]); ax_overlap=fig.add_subplot(gs[1,2])
    y=np.arange(len(cancers)); ax_counts.barh(y,counts.nTargetedPanel,color=COLORS["purple"],alpha=.65,label="Targeted"); ax_counts.barh(y,counts.nDocumentedWesWgs,color=COLORS["blue"],alpha=.85,label="WES/WGS"); ax_counts.set_yticks(y,cancers,fontsize=4.2); ax_counts.invert_yaxis(); ax_counts.set_xscale('log'); ax_counts.set_xlabel("Tumours"); rounded_legend(ax_counts,fontsize=4.2,loc='lower right')
    im=ax_heat.imshow(matrix.to_numpy(float),aspect='auto',cmap='YlGnBu',vmin=0,vmax=np.nanpercentile(matrix,99)); ax_heat.set_yticks(np.arange(len(cancers)),cancers,fontsize=4.2); ax_heat.set_xticks(np.arange(len(pathways)),pathways,rotation=50,ha='right',fontsize=4.4)
    for r in range(len(cancers)):
        for c in range(len(pathways)):
            v=matrix.iloc[r,c]
            if np.isfinite(v): ax_heat.text(c,r,f"{v:.0f}",ha='center',va='center',fontsize=2.4,color='white' if v>.55*np.nanpercentile(matrix,99) else COLORS["black"])
    ax_heat.set_title("Mutation prevalence across cancer hallmark pathways",fontproperties=ARIAL_BOLD,fontsize=8)
    pan=_read(SOURCE_ACTIVE/"figure6_panel_c_pan_cancer_pathway_marginals.csv").set_index('pathway').reindex(pathways); ax_margin.barh(np.arange(len(pathways)),pan.panCancerMutationPct,color=COLORS["green"]); ax_margin.set_yticks(np.arange(len(pathways)),pathways,fontsize=4.2); ax_margin.invert_yaxis(); ax_margin.set_xlabel("Pan-cancer (%)")
    ax_rep.barh(np.arange(len(rep)),rep.representationPct,color=COLORS["orange"]); ax_rep.set_yticks(np.arange(len(rep)),rep.pathway,fontsize=4.2); ax_rep.invert_yaxis(); ax_rep.set_xlabel("Represented genes (%)"); ax_rep.set_xlim(0,105)
    cov_frame=heat[["cancer","pathway","medianTargetedTemplateCoveragePct"]].dropna(); data=[cov_frame.loc[cov_frame.pathway.eq(p),"medianTargetedTemplateCoveragePct"] for p in pathways]; parts=ax_cov.violinplot(data,showmedians=True,showextrema=False); [body.set_facecolor(COLORS["purple"]) or body.set_alpha(.55) for body in parts['bodies']]; ax_cov.set_xticks(np.arange(1,len(pathways)+1),pathways,rotation=45,ha='right',fontsize=4.3); ax_cov.set_ylabel("Median pathway genes on targeted panel (%)"); ax_cov.set_ylim(0,105)
    ax_overlap.imshow(overlap.to_numpy(float),cmap='Blues',vmin=0,vmax=1); ax_overlap.set_xticks(np.arange(len(pathways)),pathways,rotation=55,ha='right',fontsize=3.7); ax_overlap.set_yticks(np.arange(len(pathways)),pathways,fontsize=3.7); ax_overlap.set_title("WES/WGS tumour overlap\n(Jaccard index)",fontproperties=ARIAL_BOLD,fontsize=7)
    export(rep,"alternative_figure6_pathway_representation.csv"); export(cov_frame,"alternative_figure6_targeted_pathway_completeness.csv"); export(overlap.reset_index(names='pathway'),"alternative_figure6_pathway_overlap.csv")
    fig.subplots_adjust(left=.08,right=.985,top=.96,bottom=.12); save(fig,MAIN/"alternative_figure6_integrated_pathway_landscape_no_panel_letters")


def figure7() -> None:
    evidence=_read(SOURCE_ACTIVE/"figure7_panel_a_functional_evidence_matrix.csv")
    prism=_read(SOURCE_ACTIVE/"figure7_panel_b_prism_forest.csv")
    distributions=_read(SOURCE_ACTIVE/"figure7_panel_c_crispr_distributions.csv")
    volcano=_read(SOURCE_ACTIVE/"figure7_panel_d_prism_volcano.csv")
    three=_read(TABLES/"functional_three_group_comparator_sensitivity.csv")
    loo=_read(TABLES/"functional_leave_one_lineage_out_summary.csv")
    synthesis=_read(SOURCE_ACTIVE/"figure7_panel_e_cross_layer_synthesis.csv")
    fig,axes=plt.subplots(2,4,figsize=figsize(182)); axes=axes.ravel()

    crispr=evidence.sort_values("adjustedEffect").head(16).copy(); crispr["label"]=crispr.gene+" (n="+crispr.nMutAdjusted.astype(int).astype(str)+")"; _forest(axes[0],crispr,"adjustedEffect","adjustedCiLow","adjustedCiHigh","label",colours=[COLORS["blue"]]*len(crispr),ref=0,log=False); axes[0].set_xlabel("Lineage-adjusted gene effect"); title(axes[0],"CRISPR dependency associations"); panel_label(axes[0],'a',x=-.24)

    prism=prism.sort_values("adjustedSensitisation").copy(); _forest(axes[1],prism,"adjustedSensitisation","adjustedSensitisationCiLow","adjustedSensitisationCiHigh","displayLabel",colours=[COLORS["vermillion"] if q<.05 else COLORS["grey"] for q in prism.adjustedFdr],ref=0,log=False); axes[1].set_xlabel("Adjusted sensitisation"); axes[1].tick_params(axis='y',labelsize=3.8); title(axes[1],"Selected genotype–drug associations"); panel_label(axes[1],'b',x=-.29)

    mat=evidence.set_index('gene')[["freqPct","pctTierMatched","mutantSelectiveDependency","nSensitisingCompounds"]].copy(); mat.columns=["Tumour\nprevalence","CMC tier\n1–3","CRISPR\ndependency","Sensitising\ncompounds"]; scaled=(mat-mat.min())/(mat.max()-mat.min()).replace(0,1); axes[2].imshow(scaled,aspect='auto',cmap='YlGnBu',vmin=0,vmax=1); axes[2].set_yticks(np.arange(len(mat)),mat.index,fontsize=4.2); axes[2].set_xticks(np.arange(4),mat.columns,fontsize=4.1);
    for r in range(len(mat)):
        for c in range(4): axes[2].text(c,r,f"{mat.iloc[r,c]:.1f}" if c<3 else f"{mat.iloc[r,c]:.0f}",ha='center',va='center',fontsize=3.2,color='white' if scaled.iloc[r,c]>.58 else COLORS["black"])
    title(axes[2],"Tumour-to-functional evidence matrix"); panel_label(axes[2],'c',x=-.20)

    cat=volcano.volcanoCategory.astype(str); colours=np.where(cat.str.contains('sensiti',case=False),COLORS["vermillion"],np.where(cat.str.contains('resist|higher',case=False),COLORS["blue"],COLORS["light"])); axes[3].scatter(volcano.adjustedSensitisation,volcano.volcanoDisplayNegLog10Fdr,s=3,c=colours,alpha=.35,edgecolors='none',rasterized=True); axes[3].axvline(0,color=COLORS["black"],lw=.6); axes[3].axhline(-np.log10(.05),ls='--',color=COLORS["grey"],lw=.6); axes[3].set_xlabel("Adjusted sensitisation"); axes[3].set_ylabel("−log10 FDR"); title(axes[3],"Complete PRISM screen"); panel_label(axes[3],'d',x=-.18)
    for row in volcano[volcano.isHighlighted.fillna(False)].head(8).itertuples(): axes[3].annotate(row.volcanoLabel,(row.adjustedSensitisation,row.volcanoDisplayNegLog10Fdr),xytext=(2,1),textcoords='offset points',fontsize=3.5)

    three_cr=three[three.analysisLayer.str.startswith('CRISPR')].copy(); wanted=[g for g in ['KRAS','BRAF','PIK3CA','NRAS','CTNNB1','ARID1A'] if g in set(three_cr.gene)]; three_cr=three_cr[three_cr.gene.isin(wanted)].set_index('gene').reindex(wanted).reset_index(); y=np.arange(len(three_cr)); axes[4].errorbar(three_cr.hotspotVsUnalteredEffect,y+.14,xerr=[three_cr.hotspotVsUnalteredEffect-three_cr.hotspotVsUnalteredCiLow,three_cr.hotspotVsUnalteredCiHigh-three_cr.hotspotVsUnalteredEffect],fmt='o',color=COLORS["blue"],label='Canonical hotspot'); axes[4].errorbar(three_cr.otherVsUnalteredEffect,y-.14,xerr=[three_cr.otherVsUnalteredEffect-three_cr.otherVsUnalteredCiLow,three_cr.otherVsUnalteredCiHigh-three_cr.otherVsUnalteredEffect],fmt='s',color=COLORS["orange"],label='Other alteration'); axes[4].axvline(0,ls='--',color=COLORS["black"]); axes[4].set_yticks(y,three_cr.gene); axes[4].invert_yaxis(); axes[4].set_xlabel("Effect versus no retained alteration"); title(axes[4],"Three-state mutation comparison"); panel_label(axes[4],'e',x=-.18); rounded_legend(axes[4],fontsize=4.2,loc='lower left')

    loo_show=loo.sort_values('medianEffect').groupby('analysisLayer').head(10).copy(); loo_show["label"]=loo_show.context.astype(str); y=np.arange(len(loo_show))[::-1]; axes[5].hlines(y,loo_show.minimumEffect,loo_show.maximumEffect,color=np.where(loo_show.allEffectsSameDirection,COLORS["green"],COLORS["vermillion"]),lw=1.2); axes[5].scatter(loo_show.medianEffect,y,s=10,color=COLORS["black"]); axes[5].axvline(0,ls='--',color=COLORS["grey"]); axes[5].set_yticks(y,loo_show.label,fontsize=3.8); axes[5].set_xlabel("Effect range after omitting one lineage"); title(axes[5],"Leave-one-lineage-out stability"); panel_label(axes[5],'f',x=-.26)

    selected_genes=['KRAS','BRAF','PIK3CA','NRAS','CTNNB1','TP53']; dist=distributions[distributions.gene.isin(selected_genes)]; groups=[]; labels=[]; positions=[]; colours_box=[]; pos=0
    for gene in selected_genes:
        for state,colour in [('Hotspot-negative',COLORS["light"]),('Hotspot-mutant',COLORS["blue"])]:
            vals=dist[(dist.gene.eq(gene))&dist.genotypeGroup.eq(state)].crisprGeneEffect.dropna().to_numpy();
            if len(vals): groups.append(vals); labels.append(gene if state=='Hotspot-negative' else ''); positions.append(pos); colours_box.append(colour); pos+=1
        pos+=.5
    bp=axes[6].boxplot(groups,positions=positions,widths=.65,showfliers=False,patch_artist=True,medianprops={'color':COLORS['black'],'lw':.7});
    for box,colour in zip(bp['boxes'],colours_box): box.set_facecolor(colour)
    mid=[]; offset=0
    for _ in selected_genes: mid.append(offset+.5); offset+=2.5
    axes[6].set_xticks(mid,selected_genes,rotation=45,ha='right'); axes[6].set_ylabel("CRISPR gene effect"); title(axes[6],"Model-level hotspot distributions"); panel_label(axes[6],'g',x=-.18)

    axes[7].scatter(synthesis.mutantSelectiveDependency,synthesis.bestPrismSensitisation,s=np.clip(synthesis.pointArea,8,55),c=np.where(synthesis.crisprFdrSupported& synthesis.prismFdrSupported,COLORS["green"],COLORS["grey"]),alpha=.75,edgecolors='white',linewidth=.3); axes[7].set_xlabel("Mutant-selective CRISPR dependency"); axes[7].set_ylabel("Best adjusted PRISM sensitisation"); title(axes[7],"Cross-layer functional synthesis"); panel_label(axes[7],'h',x=-.18)
    for row in synthesis[synthesis.labelOnPlot].itertuples(): axes[7].annotate(row.gene,(row.mutantSelectiveDependency,row.bestPrismSensitisation),xytext=(2,2),textcoords='offset points',fontsize=4)
    export(three,"alternative_figure7_three_state_comparisons.csv"); export(loo,"alternative_figure7_leave_one_lineage_out.csv")
    fig.subplots_adjust(left=.075,right=.985,top=.96,bottom=.075,hspace=.48,wspace=.48); save(fig,MAIN/"alternative_figure7_functional_robustness")


def _network_axis(ax, contexts: pd.DataFrame, nodes: pd.DataFrame) -> None:
    graph=nx.Graph();
    for row in contexts.itertuples(): graph.add_edge(row.geneA,row.geneB,weight=max(.5,min(4,-np.log10(max(row.noBurden_full_fdr,1e-40))/12)),direction=row.primaryDirection)
    pos=nx.spring_layout(graph,seed=17,k=.8)
    node_prev=nodes.set_index('gene').freqPct.to_dict() if 'freqPct' in nodes else {}
    nx.draw_networkx_nodes(graph,pos,ax=ax,node_size=[45+7*node_prev.get(n,2) for n in graph],node_color=[ROLE_COLORS.get(nodes.set_index('gene').roleInCancer.to_dict().get(n,'Other'),COLORS['grey']) for n in graph],edgecolors='white',linewidths=.7)
    exclusive=[(u,v) for u,v,d in graph.edges(data=True) if str(d['direction']).startswith('mutually')]; co=[(u,v) for u,v,d in graph.edges(data=True) if not str(d['direction']).startswith('mutually')]
    nx.draw_networkx_edges(graph,pos,ax=ax,edgelist=exclusive,edge_color=COLORS['blue'],width=[graph.edges[e]['weight'] for e in exclusive],alpha=.65); nx.draw_networkx_edges(graph,pos,ax=ax,edgelist=co,edge_color=COLORS['vermillion'],width=[graph.edges[e]['weight'] for e in co],alpha=.65)
    nx.draw_networkx_labels(graph,pos,ax=ax,font_size=4.8,font_family='Arial'); ax.axis('off')


def figure8() -> None:
    contexts=_read(SOURCE_ACTIVE/"figure8_main_edge_contexts.csv"); nodes=_read(SOURCE_ACTIVE/"figure8_main_nodes.csv"); module=_read(SOURCE_ACTIVE/"figure8_module_by_cancer_complete.csv"); composition=_read(SOURCE_ACTIVE/"figure8_panel_c_cancer_context_composition.csv"); null=_read(SOURCE_ACTIVE/"figureS3_interactome_null_distribution.csv"); cross=_read(TABLES/"cross_layer_evidence.csv"); all_pairs=_read(TABLES/"cooccurrence_curated_adjusted_sensitivity.csv"); study=_read(TABLES/"pairwise_study_specific_primary.csv")
    fig=plt.figure(figsize=figsize(192)); gs=GridSpec(3,4,figure=fig,height_ratios=[1.2,1,1],width_ratios=[1.2,1.2,1,1],hspace=.48,wspace=.45)
    ax_a=fig.add_subplot(gs[:2,:2]); ax_b=fig.add_subplot(gs[0,2:]); ax_c=fig.add_subplot(gs[1,2:]); ax_d=fig.add_subplot(gs[2,0]); ax_e=fig.add_subplot(gs[2,1]); ax_f=fig.add_subplot(gs[2,2]); ax_g=fig.add_subplot(gs[2,3])
    _network_axis(ax_a,contexts,nodes); title(ax_a,"Stable cancer-context mutation network"); panel_label(ax_a,'a',x=-.03)
    mod=module[module.nCuratedContexts.gt(0)].pivot(index='edgeModule',columns='cancer',values='meanLog2CmhOr'); selected_c=module.groupby('cancer').nCuratedContexts.sum().nlargest(14).index; mod=mod.reindex(columns=selected_c); vmax=max(1,np.nanmax(np.abs(mod.to_numpy(float)))); ax_b.imshow(mod,aspect='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax); ax_b.set_yticks(np.arange(len(mod)),mod.index,fontsize=4.4); ax_b.set_xticks(np.arange(len(mod.columns)),mod.columns,rotation=55,ha='right',fontsize=4.1); title(ax_b,"Biological group by cancer"); panel_label(ax_b,'b',x=-.12)
    comp=composition.pivot(index='cancer',columns='direction',values='nContexts').fillna(0); comp=comp.loc[comp.sum(axis=1).sort_values().index]; left=np.zeros(len(comp));
    for col,colour in [('mutually exclusive',COLORS['blue']),('co-occurring',COLORS['vermillion'])]: vals=comp.get(col,pd.Series(0,index=comp.index)).to_numpy(); ax_c.barh(np.arange(len(comp)),vals,left=left,color=colour,label=col); left+=vals
    ax_c.set_yticks(np.arange(len(comp)),comp.index,fontsize=4.2); ax_c.set_xlabel("Displayed contexts"); title(ax_c,"Cancer-context composition"); panel_label(ax_c,'c',x=-.12); rounded_legend(ax_c,fontsize=4.2,loc='lower right')
    main_null=null[null.network.eq('main')]; ax_d.hist(main_null.nDirect,bins=np.arange(main_null.nDirect.min()-.5,main_null.nDirect.max()+1.5),color=COLORS['light'],density=True); ax_d.axvline(11,color=COLORS['vermillion'],lw=1.5,label='Observed: 11'); ax_d.set_xlabel("Direct interactome connections"); ax_d.set_ylabel("Permutation density"); title(ax_d,"Degree-matched interactome null"); panel_label(ax_d,'d',x=-.18); rounded_legend(ax_d,fontsize=4.2)
    cross_main=cross[cross.inMainNetwork].copy(); functional=cross_main.functionalAssociation.astype(str).str.lower().isin(['true','1','yes']); matrix=pd.DataFrame(index=(cross_main.cancer+' · '+cross_main.canonicalPair).to_numpy(),data={"Primary q<0.05":cross_main.noBurden_full_fdr.lt(.05).to_numpy(),"WES/panel":cross_main.noBurdenCrossAssayConcordant.to_numpy(),"Leave-two-out":cross_main.leaveTwoOutCrossAssayConcordant.to_numpy(),"Direct PPI":cross_main.interactomeDirect.to_numpy(),"CRISPR/PRISM":functional.to_numpy(),"Survival":cross_main.survivalAnalysisAvailable.to_numpy()}); matrix=matrix.iloc[:37]; ax_e.imshow(matrix.to_numpy(bool),aspect='auto',cmap=ListedColormap(['#F0F1F2',COLORS['green']]),vmin=0,vmax=1); ax_e.set_xticks(np.arange(len(matrix.columns)),matrix.columns,rotation=55,ha='right',fontsize=3.7); ax_e.set_yticks(np.arange(len(matrix)),matrix.index,fontsize=2.5); title(ax_e,"Cross-layer evidence matrix"); panel_label(ax_e,'e',x=-.22)
    sig=all_pairs[all_pairs.noBurden_full_fdr.lt(.05)].copy(); sig['canonicalPair']=sig.apply(lambda r:'–'.join(sorted([r.geneA,r.geneB])),axis=1); dirs=sig.groupby('canonicalPair').primaryDirection.nunique(); switching=dirs[dirs.gt(1)].index; switch=sig[sig.canonicalPair.isin(switching)].groupby(['canonicalPair','cancer']).noBurden_full_or.first().unstack(); switch=switch.loc[switch.notna().sum(axis=1).nlargest(12).index]; switch=np.log2(switch); vmax=max(1,np.nanmax(np.abs(switch.to_numpy()))); ax_f.imshow(switch,aspect='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax); ax_f.set_yticks(np.arange(len(switch)),switch.index,fontsize=3.5); ax_f.set_xticks(np.arange(len(switch.columns)),switch.columns,rotation=55,ha='right',fontsize=3.5); title(ax_f,"Cancer-specific direction switching"); panel_label(ax_f,'f',x=-.22)
    main_keys=set(contexts[['cancer','pair']].apply(tuple,axis=1)); ss=study[study[['cancer','pair']].apply(tuple,axis=1).isin(main_keys)&study.studySpecificOr.gt(0)].copy(); primary=contexts.set_index(['cancer','pair']).noBurden_full_or; ss['primaryOr']=[primary.get((c,p),np.nan) for c,p in zip(ss.cancer,ss.pair)]; ss['sameDirection']=(ss.studySpecificOr.lt(1)==ss.primaryOr.lt(1)); consistency=ss.groupby(['cancer','pair']).agg(nInformativeStudies=('sameDirection','size'),studyDirectionConsistencyPct=('sameDirection','mean')).reset_index(); consistency.studyDirectionConsistencyPct*=100; show=consistency.sort_values(['studyDirectionConsistencyPct','nInformativeStudies']).head(16); ax_g.barh(np.arange(len(show)),show.studyDirectionConsistencyPct,color=np.where(show.studyDirectionConsistencyPct.ge(80),COLORS['green'],COLORS['orange'])); ax_g.set_yticks(np.arange(len(show)),show.cancer+' · '+show.pair,fontsize=3.4); ax_g.set_xlim(0,105); ax_g.set_xlabel("Informative studies in primary direction (%)"); title(ax_g,"Study-consistency score"); panel_label(ax_g,'g',x=-.26)
    export(matrix.reset_index(names='context'),"alternative_figure8_cross_layer_matrix.csv"); export(switch.reset_index(),"alternative_figure8_direction_switching.csv"); export(consistency,"alternative_figure8_study_consistency.csv")
    fig.subplots_adjust(left=.07,right=.985,top=.96,bottom=.09); save(fig,MAIN/"alternative_figure8_network_and_cross_layer_evidence")


def _draw_km(ax, path: Path, title_text: str) -> None:
    data=_read(path); colours={"A−/B−":COLORS['grey'],"A only":COLORS['blue'],"B only":COLORS['orange'],"A+B":COLORS['vermillion']}
    for group,part in data.groupby('group'):
        ax.step(part.months,part.survival,where='post',label=group,color=colours.get(group,COLORS['black']),lw=1.2); ax.fill_between(part.months,part.ciLow,part.ciHigh,step='post',color=colours.get(group,COLORS['black']),alpha=.12)
    ax.set_xlim(left=0); ax.set_ylim(0,1.02); ax.set_xlabel("Overall survival (months)"); ax.set_ylabel("Survival probability"); title(ax,title_text); rounded_legend(ax,fontsize=4.2,loc='upper right')


def figure9() -> None:
    joint=_read(TABLES/"survival_joint_state_and_interaction_summary.csv"); piece=_read(TABLES/"survival_piecewise_hazard_ratios.csv"); rmst=_read(TABLES/"survival_rmst_differences.csv"); time=_read(TABLES/"survival_time_varying_hazard_ratios.csv"); meta=_read(TABLES/"survival_study_meta_analysis.csv"); primary=_read(TABLES/"survival_primary_tumour_sensitivity.csv"); models=_read(TABLES/"survival_curated_pair_models.csv")
    principal=['KEAP1–STK11 (LUAD)','KRAS–TP53 (PAAD)','PIK3CA–TP53 (BRCA)','STK11–TP53 (LUAD)','KEAP1–STK11 (pan-cancer)','KRAS–TP53 (pan-cancer)','STK11–TP53 (pan-cancer)','PIK3CA–TP53 (pan-cancer)']
    fig=plt.figure(figsize=figsize(215)); gs=GridSpec(3,4,figure=fig,height_ratios=[1,1.05,1],hspace=.50,wspace=.50)
    axes=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[0,2]),fig.add_subplot(gs[0,3]),fig.add_subplot(gs[1,0:2]),fig.add_subplot(gs[1,2:4]),fig.add_subplot(gs[2,0]),fig.add_subplot(gs[2,1]),fig.add_subplot(gs[2,2]),fig.add_subplot(gs[2,3])]
    show=joint[joint.context.isin(principal)].set_index('context').reindex(principal).reset_index(); y=np.arange(len(show))[::-1]; axes[0].errorbar(show.jointStateHazardRatio,y+.15,xerr=[show.jointStateHazardRatio-show.jointStateCiLow,show.jointStateCiHigh-show.jointStateHazardRatio],fmt='o',color=COLORS['vermillion'],label='Joint state'); axes[0].errorbar(show.multiplicativeInteractionHazardRatio,y-.15,xerr=[show.multiplicativeInteractionHazardRatio-show.multiplicativeInteractionCiLow,show.multiplicativeInteractionCiHigh-show.multiplicativeInteractionHazardRatio],fmt='s',color=COLORS['blue'],label='Interaction'); axes[0].axvline(1,ls='--',color=COLORS['black']); axes[0].set_xscale('log',base=2); axes[0].set_yticks(y,show.context,fontsize=3.7); axes[0].set_xlabel("Hazard ratio"); title(axes[0],"Joint state versus formal interaction"); panel_label(axes[0],'a',x=-.30); rounded_legend(axes[0],fontsize=4,loc='lower right')
    pshow=piece[piece.context.isin(principal)].pivot(index='context',columns='interval',values='hazardRatio').reindex(principal); pshow=pshow.reindex(columns=['0–12 months','12–36 months','>36 months']); vmax=4; axes[1].imshow(pshow,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=.25,vcenter=1,vmax=vmax)); axes[1].set_yticks(np.arange(len(pshow)),pshow.index,fontsize=3.7); axes[1].set_xticks(np.arange(3),['0–12','12–36','>36'],fontsize=4.5);
    for r in range(len(pshow)):
        for c in range(3):
            v=pshow.iloc[r,c]
            if np.isfinite(v): axes[1].text(c,r,f"{v:.2f}",ha='center',va='center',fontsize=3.6,color='white' if v>2.2 or v<.55 else COLORS['black'])
    title(axes[1],"Piecewise A+B hazard ratios"); panel_label(axes[1],'b',x=-.27)
    rshow=rmst[rmst.context.isin(principal)].copy(); colours=np.where(rshow.horizonMonths.eq(36),COLORS['blue'],COLORS['purple']); labels=rshow.context+' · '+rshow.horizonMonths.astype(int).astype(str)+' mo'; _forest(axes[2],rshow.sort_values(['context','horizonMonths']),"rmstDifferenceMonths","ciLow","ciHigh",labels.name if False else 'context',colours=colours,ref=0,log=False); axes[2].set_yticklabels(labels.iloc[::-1],fontsize=3.4); axes[2].set_xlabel("RMST difference, A+B minus A−/B− (months)"); title(axes[2],"Restricted mean survival time"); panel_label(axes[2],'c',x=-.26)
    ph=models[(models.model.eq('four-group primary'))&(models.term.eq('Both'))&(models.varianceEstimator.eq('model-based'))].sort_values('phTestP'); ph=ph.head(16).copy(); ph['neglog']=-np.log10(ph.phTestP.clip(lower=1e-300)); axes[3].barh(np.arange(len(ph)),ph.neglog,color=np.where(ph.phTestP.lt(.05),COLORS['orange'],COLORS['grey'])); axes[3].set_yticks(np.arange(len(ph)),ph.context,fontsize=3.5); axes[3].invert_yaxis(); axes[3].axvline(-np.log10(.05),ls='--',color=COLORS['black']); axes[3].set_xlabel("−log10 PH-test P"); title(axes[3],"Proportional-hazards diagnostics"); panel_label(axes[3],'d',x=-.25)
    _draw_km(axes[4],SOURCE_ACTIVE/"figure9_panel_d_km.csv","LUAD: KEAP1–STK11"); panel_label(axes[4],'e',x=-.10)
    _draw_km(axes[5],SOURCE_ACTIVE/"figure9_panel_e_km.csv","PAAD: KRAS–TP53"); panel_label(axes[5],'f',x=-.10)
    time_show=time[time.context.isin(['KEAP1–STK11 (LUAD)','KRAS–TP53 (PAAD)'])];
    for context,part in time_show.groupby('context'):
        colour=COLORS['vermillion'] if 'KEAP1' in context else COLORS['orange']; axes[6].plot(part.eventTimeMonths,part.hazardRatio,color=colour,label=context); axes[6].fill_between(part.eventTimeMonths,part.ciLow,part.ciHigh,color=colour,alpha=.13)
    axes[6].axhline(1,ls='--',color=COLORS['black']); axes[6].set_yscale('log',base=2); axes[6].set_xlabel("Months"); axes[6].set_ylabel("Time-varying HR"); title(axes[6],"Time-varying principal effects"); panel_label(axes[6],'g',x=-.18); rounded_legend(axes[6],fontsize=3.7)
    interaction=joint[joint.context.isin(principal)].copy(); _forest(axes[7],interaction,"multiplicativeInteractionHazardRatio","multiplicativeInteractionCiLow","multiplicativeInteractionCiHigh","context",colours=[COLORS['blue']]*len(interaction)); axes[7].set_xlabel("A×B interaction HR"); title(axes[7],"Formal interaction effects"); panel_label(axes[7],'h',x=-.24); axes[7].tick_params(axis='y',labelsize=3.4)
    mshow=meta[meta.context.isin(principal)].copy(); mshow=mshow.dropna(subset=['randomHazardRatio']); _forest(axes[8],mshow,"randomHazardRatio","randomCiLow","randomCiHigh","context",colours=[COLORS['purple']]*len(mshow)); axes[8].set_xlabel("Random-effects study HR"); title(axes[8],"Study-level meta-analysis"); panel_label(axes[8],'i',x=-.24); axes[8].tick_params(axis='y',labelsize=3.4)
    pprimary=models[(models.model.eq('four-group primary'))&(models.term.eq('Both'))&(models.varianceEstimator.eq('model-based'))][['context','hazardRatio','ciLow','ciHigh']]; sens=primary.merge(pprimary,on='context',suffixes=('_primaryTumour','_all')).query("context in @principal"); axes[9].scatter(sens.hazardRatio_all,sens.hazardRatio_primaryTumour,c=COLORS['green'],s=16); lim=[min(.5,sens[['hazardRatio_all','hazardRatio_primaryTumour']].min().min()),max(4,sens[['hazardRatio_all','hazardRatio_primaryTumour']].max().max())]; axes[9].plot(lim,lim,ls='--',color=COLORS['grey']); axes[9].set_xscale('log',base=2); axes[9].set_yscale('log',base=2); axes[9].set_xlabel("All eligible tumours HR"); axes[9].set_ylabel("Primary-tumour-only HR"); title(axes[9],"Primary-tumour sensitivity"); panel_label(axes[9],'j',x=-.18)
    export(pshow.reset_index(),"alternative_figure9_piecewise_hr.csv"); export(rshow,"alternative_figure9_rmst.csv"); export(mshow,"alternative_figure9_study_meta_analysis.csv"); export(sens,"alternative_figure9_primary_tumour_sensitivity.csv")
    fig.subplots_adjust(left=.075,right=.985,top=.96,bottom=.07); save(fig,MAIN/"alternative_figure9_time_resolved_survival")


def main() -> None:
    apply_style()
    for builder in (figure1,figure2,figure3,figure4,figure5,figure6,figure7,figure8,figure9):
        print(f"Building {builder.__name__}",flush=True); builder()


if __name__ == '__main__':
    main()
