"""Regenerate and promote the author-approved alternative figure layouts.

This plotting-only stage leaves all analytical tables, manuscript files and figure
legends unchanged.  It regenerates the approved layouts from the frozen source tables
and swaps their PDF, SVG and 600-dpi PNG exports into the active figure locations.

Promotions
----------
* alternative Figure 1 -> active Figure 1 cohort and assay coverage
* alternative Figure 2 -> active Figure 2 recurrence and mutation evidence
* alternative Figure 4 -> active Figure 4 assay-aware oncoprints
* alternative Supplementary Figure S7 functional layout -> active Supplementary
  Figure S6 functional diagnostics (the existing S7 oncoprints remain untouched)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ALTERNATIVE_CODE = ROOT / "layouts"
ALTERNATIVE_MAIN = ROOT / "results" / "alternate_figures" / "main"
ALTERNATIVE_SUPPLEMENTARY = ROOT / "results" / "alternate_figures" / "supplementary"
ACTIVE_MAIN = ROOT / "results" / "figures"
ACTIVE_SUPPLEMENTARY = ACTIVE_MAIN / "supplementary"
FORMATS = (".pdf", ".svg", ".png")


def _load_plotters():
    if str(ALTERNATIVE_CODE) not in sys.path:
        sys.path.insert(0, str(ALTERNATIVE_CODE))
    from alternative_style import apply_style
    import build_alternative_main_figures as main_figures
    import build_requested_alternative_revisions as supplementary_figures

    return apply_style, main_figures, supplementary_figures


def _copy_triplet(source_stem: Path, destination_stem: Path) -> None:
    destination_stem.parent.mkdir(parents=True, exist_ok=True)
    missing = [str(source_stem.with_suffix(suffix)) for suffix in FORMATS
               if not source_stem.with_suffix(suffix).exists()]
    if missing:
        raise FileNotFoundError(
            "Approved figure promotion is incomplete; missing exports: " + ", ".join(missing)
        )
    for suffix in FORMATS:
        source = source_stem.with_suffix(suffix)
        destination = destination_stem.with_suffix(suffix)
        temporary = destination.with_name(destination.name + ".promoting")
        shutil.copy2(source, temporary)
        temporary.replace(destination)


def main() -> None:
    apply_style, main_figures, supplementary_figures = _load_plotters()
    apply_style()

    # Regenerate the approved alternatives from the current frozen analytical
    # outputs before promoting them; never rely on a stale review image.
    main_figures.figure1()
    main_figures.figure2()
    main_figures.figure4()
    supplementary_figures.supplementary_s7_functional_augmented()

    promotions = {
        ALTERNATIVE_MAIN / "alternative_figure1_cohort_and_coverage":
            ACTIVE_MAIN / "figure1_cohort_callability",
        ALTERNATIVE_MAIN / "alternative_figure2_recurrence_and_evidence":
            ACTIVE_MAIN / "figure2_driver_evidence",
        ALTERNATIVE_MAIN / "alternative_figure4_oncoprints_with_assay_tracks":
            ACTIVE_MAIN / "figure4_four_oncoprints",
        ALTERNATIVE_SUPPLEMENTARY / "alternative_figureS7_manuscript_functional_plus_robustness_panels":
            ACTIVE_SUPPLEMENTARY / "figureS6_functional_diagnostics",
    }
    for source, destination in promotions.items():
        _copy_triplet(source, destination)
        print(f"Promoted {source.name} -> {destination.name} (.pdf, .svg, .png)")


if __name__ == "__main__":
    main()
