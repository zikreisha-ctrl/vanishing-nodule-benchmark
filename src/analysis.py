"""Paper-ready summaries from results/tables/*.csv."""
from __future__ import annotations
import argparse, os
from typing import List
import pandas as pd
import yaml

from . import metrics as M

TYPE_ORDER = ["solid", "ggn"]
TYPE_LABELS = {
    "solid": "Solid (0 HU, +850 HU contrast)",
    "ggn": "Ground-Glass Nodule (-650 HU, +200 HU contrast)",
}


def _ensure_nodule_type(df: pd.DataFrame) -> pd.DataFrame:
    if "nodule_type" not in df.columns:
        df = df.copy()
        df["nodule_type"] = "solid"
    return df


def _ordered_types(df: pd.DataFrame) -> List[str]:
    present = list(df["nodule_type"].unique())
    ordered = [t for t in TYPE_ORDER if t in present]
    ordered += sorted(t for t in present if t not in ordered)
    return ordered


def multi_threshold_table(raw: pd.DataFrame, cutoffs: List[float]) -> pd.DataFrame:
    raw = _ensure_nodule_type(raw)
    rows = []
    for (ntype, size_mm, dname), g in raw.groupby(["nodule_type", "nodule_size_mm", "denoiser"]):
        doses = g["dose_mas"].tolist()
        rets = g["contrast_retention_pct"].tolist()
        min_r = float(min(rets))
        max_r = float(max(rets))
        for c in cutoffs:
            vt, status = M.classify_vanishing_threshold(doses, rets, cutoff=c)
            rows.append(dict(
                nodule_type=str(ntype),
                nodule_size_mm=float(size_mm),
                denoiser=str(dname),
                cutoff_pct=float(c),
                vanishing_dose_mas=vt,
                status=status,
                min_retention_pct=min_r,
                max_retention_pct=max_r,
            ))
    return pd.DataFrame(rows)


def _format_cell(val, status) -> str:
    if not pd.isna(val):
        return f"{val:.1f}"
    return str(status) if status else "n/a"


def _format_latex_cell(val, status) -> str:
    txt = _format_cell(val, status)
    if txt.startswith(">") or txt.startswith("<"):
        return f"${txt}$"
    return txt


def _pivot_formatted(sens: pd.DataFrame, ntype: str, cutoff: float):
    sub = sens[(sens["nodule_type"] == ntype) & (sens["cutoff_pct"] == cutoff)]
    vals = sub.pivot(index="nodule_size_mm", columns="denoiser",
                     values="vanishing_dose_mas").sort_index()
    stats = sub.pivot(index="nodule_size_mm", columns="denoiser",
                      values="status").sort_index()
    cols = sorted(vals.columns)
    return vals, stats, cols


def table_markdown(sens: pd.DataFrame, cutoff: float, ntype: str | None = None) -> str:
    sens = _ensure_nodule_type(sens)
    types = [ntype] if ntype is not None else _ordered_types(sens)
    sections = []
    for t in types:
        vals, stats, cols = _pivot_formatted(sens, t, cutoff)
        label = TYPE_LABELS.get(t, t)
        lines = [
            f"### {label}",
            "",
            "| Nodule size | " + " | ".join(cols) + " |",
            "|---|" + "|".join(["---:"] * len(cols)) + "|",
        ]
        for sz in vals.index:
            cells = [_format_cell(vals.loc[sz, c], stats.loc[sz, c]) for c in cols]
            lines.append(f"| {sz:.0f} mm | " + " | ".join(cells) + " |")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def table_latex(sens: pd.DataFrame, cutoff: float) -> str:
    sens = _ensure_nodule_type(sens)
    types = _ordered_types(sens)
    cols = sorted(sens["denoiser"].unique())
    lines = [
        r"\begin{tabular}{ll" + "r" * len(cols) + "}",
        r"\hline",
        r"Nodule type & Size & " + " & ".join(cols) + r" \\",
        r"\hline",
    ]
    for idx_t, t in enumerate(types):
        vals, stats, _ = _pivot_formatted(sens, t, cutoff)
        for sz in vals.index:
            cells = [_format_latex_cell(vals.loc[sz, c], stats.loc[sz, c]) for c in cols]
            lines.append(f"{t.upper()} & {sz:.0f} mm & " + " & ".join(cells) + r" \\")
        if idx_t < len(types) - 1:
            lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)


def global_vs_local_markdown(raw: pd.DataFrame, dose_mas: float) -> str:
    """Compare global PSNR/SSIM against local Contrast Retention (%) and CNR at a given dose."""
    raw = _ensure_nodule_type(raw)
    sub = raw[raw["dose_mas"] == dose_mas].copy()
    if sub.empty:
        return "_No rows at requested dose._"
    sub["type_order"] = sub["nodule_type"].map({t: i for i, t in enumerate(TYPE_ORDER)}).fillna(99)
    sub = sub.sort_values(["type_order", "nodule_size_mm", "denoiser"])
    cols = [
        "nodule_type", "nodule_size_mm", "denoiser",
        "contrast_retention_pct", "cnr", "psnr_db", "ssim",
    ]
    rename = {
        "nodule_type": "Type",
        "nodule_size_mm": "Size (mm)",
        "denoiser": "Denoiser",
        "contrast_retention_pct": "Retention (%)",
        "cnr": "CNR",
        "psnr_db": "PSNR (dB)",
        "ssim": "SSIM",
    }
    return sub[cols].rename(columns=rename).to_markdown(index=False, floatfmt=".2f")


def sensitivity_markdown(sens: pd.DataFrame) -> str:
    sens = _ensure_nodule_type(sens).copy()
    sens["type_order"] = sens["nodule_type"].map({t: i for i, t in enumerate(TYPE_ORDER)}).fillna(99)
    sens = sens.sort_values(["type_order", "nodule_size_mm", "denoiser", "cutoff_pct"])
    sens["vanishing_dose_mas"] = sens["vanishing_dose_mas"].apply(
        lambda v: "—" if pd.isna(v) else f"{float(v):.2f}"
    )
    cols = [
        "nodule_type", "nodule_size_mm", "denoiser", "cutoff_pct",
        "vanishing_dose_mas", "status", "min_retention_pct", "max_retention_pct",
    ]
    return sens[cols].to_markdown(index=False, floatfmt=".2f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--results", default="results")
    ap.add_argument("--cutoffs", default="30,50,70")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    primary = float(cfg["metrics"]["vanishing_contrast_threshold"])
    cutoffs = [float(c) for c in args.cutoffs.split(",")]

    tbl_dir = os.path.join(args.results, "tables")
    raw = _ensure_nodule_type(pd.read_csv(os.path.join(tbl_dir, "raw_metrics.csv")))

    sens = multi_threshold_table(raw, cutoffs)
    sens.to_csv(os.path.join(tbl_dir, "sensitivity_thresholds.csv"), index=False)

    doses = sorted(raw["dose_mas"].unique())
    min_dose = float(doses[0])
    low_dose = float(20.0 if 20.0 in doses else doses[min(1, len(doses) - 1)])

    md_path = os.path.join(tbl_dir, "summary_for_paper.md")
    with open(md_path, "w") as f:
        f.write("# Vanishing Nodule Threshold — Summary\n\n")
        f.write(f"Primary Contrast Retention cutoff: **{primary:.0f} %**  \n")
        f.write(
            "*(Note: `n/a` = contrast retention stayed ≥ cutoff across all tested doses; "
            f"`>{max(doses):.0f}` = stayed < cutoff even at {max(doses):.0f} mAs.)*\n\n"
        )
        f.write("## Table 2. Vanishing dose (mAs) per nodule type × size × denoiser\n\n")
        f.write(table_markdown(sens, primary) + "\n\n")
        f.write(f"## Global vs. Local Metrics at Ultra-Low Dose ({min_dose:.0f} mAs)\n\n")
        f.write(global_vs_local_markdown(raw, min_dose) + "\n\n")
        if low_dose != min_dose:
            f.write(f"## Global vs. Local Metrics at Low Dose ({low_dose:.0f} mAs)\n\n")
            f.write(global_vs_local_markdown(raw, low_dose) + "\n\n")
        f.write("## Sensitivity to threshold choice\n\n")
        f.write(sensitivity_markdown(sens) + "\n\n")

    tex_path = os.path.join(tbl_dir, "summary_for_paper.tex")
    with open(tex_path, "w") as f:
        f.write("% Auto-generated by src/analysis.py — DO NOT EDIT MANUALLY\n")
        f.write(f"% Primary cutoff = {primary:.0f} %\n")
        f.write(table_latex(sens, primary) + "\n")

    print("[analysis] wrote sensitivity_thresholds.csv")
    print(f"[analysis] wrote {md_path}")
    print(f"[analysis] wrote {tex_path}\n")
    print(table_markdown(sens, primary))


if __name__ == "__main__":
    main()
