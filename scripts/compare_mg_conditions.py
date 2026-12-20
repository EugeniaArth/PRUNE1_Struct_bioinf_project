#!/usr/bin/env python3
"""Analyze one AF3 PRUNE1 condition or compare the complete four-condition set.

Single-condition mode (writes <condition-dir>/analysis/):
  python3 compare_mg_conditions.py --mg-dir data/.../mg_only
  python3 compare_mg_conditions.py --apo-dir data/.../apo
  python3 compare_mg_conditions.py --mg-aqp-dir data/.../mg_aqp
  python3 compare_mg_conditions.py --mutant-mg-aqp-dir data/.../mutant_mg_aqp

Four-condition comparison mode (writes a combined table, JSON, and figure):
  python3 compare_mg_conditions.py \\
    --apo-dir data/.../apo --mg-dir data/.../mg_only \\
    --mg-aqp-dir data/.../mg_aqp --mutant-mg-aqp-dir data/.../mutant_mg_aqp

Each input directory contains model_0.cif ... model_4.cif and summary_0.json ...
summary_4.json. Mutant residues 175-306 map to WT 228-359; mutant 307-400
maps to WT 360-453. The script does not access external services.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import MMCIFParser

WT_REGIONS = {
    "DHH": (20, 172, 20, 172),
    "DHHA2": (215, 359, 215, 359),
    "C_tail": (360, 453, 360, 453),
}
MUTANT_REGIONS = {
    "DHH": (20, 172, 20, 172),
    "DHHA2_surviving": (175, 306, 228, 359),
    "C_tail": (307, 400, 360, 453),
}
CONDITION_FLAGS = {
    "apo": "apo_dir", "mg_only": "mg_dir", "mg_aqp": "mg_aqp_dir",
    "mutant_mg_aqp": "mutant_mg_aqp_dir",
}
LABELS = {
    "apo": "WT apo", "mg_only": "WT + Mg²⁺", "mg_aqp": "WT + Mg²⁺ + AQP",
    "mutant_mg_aqp": "Δexon5 + Mg²⁺ + AQP",
}
COLORS = {"apo": "#6b7280", "mg_only": "#156082", "mg_aqp": "#E97132", "mutant_mg_aqp": "#7B2CBF"}


def load_model(path):
    return MMCIFParser(QUIET=True).get_structure(path.stem, str(path))[0]


def protein_chain(structure):
    chains = [c for c in structure if sum(r.id[0] == " " for r in c) > 100]
    if not chains:
        raise ValueError("No protein polymer chain (>100 residues) found")
    return max(chains, key=lambda c: sum(r.id[0] == " " for r in c))


def get_ca(chain):
    return {r.id[1]: r["CA"].coord.astype(float)
            for r in chain if r.id[0] == " " and "CA" in r}


def fit_dhh(moving, fixed):
    ids = [r for r in range(20, 173) if r in moving and r in fixed]
    if len(ids) < 3:
        raise ValueError("Fewer than three common DHH Cα atoms for superposition")
    p = np.array([moving[r] for r in ids]); q = np.array([fixed[r] for r in ids])
    cp, cq = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p-cp).T @ (q-cq))
    correction = np.eye(3); correction[2, 2] = np.linalg.det(u @ vt)
    rot = u @ correction @ vt
    trans = cq - cp @ rot
    aligned = {k: v @ rot + trans for k, v in moving.items()}
    fit_rmsd = float(np.sqrt(np.mean(np.sum((np.array([aligned[r] for r in ids])-q)**2, axis=1))))
    return aligned, fit_rmsd


def region_comparisons(aligned, chain, reference_ca, regions):
    out = {}
    for label, (in_lo, in_hi, ref_lo, ref_hi) in regions.items():
        pairs = [(a, b) for a, b in zip(range(in_lo, in_hi+1), range(ref_lo, ref_hi+1))
                 if a in aligned and b in reference_ca and a in chain and "CA" in chain[a]]
        aa, bb = [a for a, b in pairs], [b for a, b in pairs]
        xyz = np.array([aligned[a] for a in aa]); target = np.array([reference_ca[b] for b in bb])
        rmsd = float(np.sqrt(np.mean(np.sum((xyz-target)**2, axis=1))))
        conf = float(np.mean([chain[a]["CA"].bfactor for a in aa]))
        out[label] = {"n_CA": len(pairs), "rmsd_A": round(rmsd, 3),
                      "mean_CA_confidence": round(conf, 2),
                      "input_residues": f"{in_lo}-{in_hi}", "WT_equivalent": f"{ref_lo}-{ref_hi}"}
    return out


def contacts_for_model(structure, chain, model_idx, condition):
    protein = [a for a in chain.get_atoms() if a.element.upper() not in ("H", "D")]
    ligand = [a for c in structure for r in c if r.resname.upper() == "AQP" for a in r]
    ions = [(c.id, a) for c in structure for r in c if r.resname.upper() == "MG" for a in r]
    is_mutant = condition == "mutant_mg_aqp"
    def wt_num(n): return n if (not is_mutant or n <= 174) else n + 53
    result = {"condition": condition, "model": model_idx, "mg_sites": [],
              "aqp_protein_atom_pairs_le_4A": 0, "aqp_contact_residues_input": [],
              "aqp_contact_residues_WT_equivalent": [],
              "aqp_mean_CIF_confidence_field": round(float(np.mean([a.bfactor for a in ligand])), 2) if ligand else None}
    for chain_id, mg in ions:
        atom_dist = [(float(np.linalg.norm(a.coord-mg.coord)), a) for a in protein]
        donor_dist = [(d, a) for d, a in atom_dist if a.element.upper() in ("O", "N", "S") and d <= 3.3]
        aqp_dist = [(float(np.linalg.norm(a.coord-mg.coord)), a) for a in ligand
                    if a.element.upper() in ("O", "N", "S") and np.linalg.norm(a.coord-mg.coord) <= 3.2]
        nearest, nearest_atom = min(atom_dist, key=lambda x: x[0]) if atom_dist else (None, None)
        result["mg_sites"].append({
            "ion_chain": chain_id, "CIF_confidence_field": round(float(mg.bfactor), 2),
            "closest_protein_atom": None if nearest_atom is None else {
                "residue_input": nearest_atom.get_parent().resname+str(nearest_atom.get_parent().id[1]),
                "residue_WT_equivalent": nearest_atom.get_parent().resname+str(wt_num(nearest_atom.get_parent().id[1])),
                "atom": nearest_atom.name, "element": nearest_atom.element.upper(), "distance_A": round(nearest, 3)},
            "protein_donors_le_3_3A": [{"residue_input": a.get_parent().resname+str(a.get_parent().id[1]),
                "residue_WT_equivalent": a.get_parent().resname+str(wt_num(a.get_parent().id[1])),
                "atom": a.name, "element": a.element.upper(), "distance_A": round(d, 3)}
                for d, a in sorted(donor_dist, key=lambda x: x[0])],
            "AQP_donors_le_3_2A": [{"atom": a.name, "element": a.element.upper(), "distance_A": round(d, 3)}
                for d, a in sorted(aqp_dist, key=lambda x: x[0])]})
    pairs = 0; residue_set = set()
    for la in ligand:
        for pa in protein:
            if np.linalg.norm(la.coord-pa.coord) <= 4.0:
                pairs += 1; r = pa.get_parent(); residue_set.add((r.resname, r.id[1]))
    ordered = sorted(residue_set, key=lambda x: x[1])
    result["aqp_protein_atom_pairs_le_4A"] = pairs
    result["aqp_contact_residues_input"] = [f"{n}{i}" for n, i in ordered]
    result["aqp_contact_residues_WT_equivalent"] = [f"{n}{wt_num(i)}" for n, i in ordered]
    result["mg_count"] = len(ions); result["aqp_atom_count"] = len(ligand)
    return result


def load_condition(condition, folder):
    """Analyze a condition ensemble and return per-model data and contacts."""
    mutant = condition == "mutant_mg_aqp"
    regions = MUTANT_REGIONS if mutant else WT_REGIONS
    model_rows, contact_rows, summaries = [], [], []
    for i in range(5):
        structure = load_model(folder / f"model_{i}.cif")
        chain = protein_chain(structure); ca = get_ca(chain)
        conf = {}
        for label, (lo, hi, _, _) in regions.items():
            conf[label] = round(float(np.mean([chain[r]["CA"].bfactor for r in range(lo, hi+1)
                if r in chain and "CA" in chain[r]])), 2)
        summ = json.load(open(folder / f"summary_{i}.json"))
        row = {"condition": condition, "model": i, "protein_length_aa": len(ca),
               "pTM": summ.get("ptm"), "ipTM": summ.get("iptm"),
               "ranking_score": summ.get("ranking_score"),
               "mean_CA_confidence_DHH": conf["DHH"],
               "mean_CA_confidence_DHHA2": conf.get("DHHA2_surviving", conf.get("DHHA2")),
               "mean_CA_confidence_C_tail": conf["C_tail"],
               "residue_mapping": "mutant175-306=WT228-359; mutant307-400=WT360-453" if mutant else "same numbering as WT"}
        model_rows.append(row)
        contact_rows.append(contacts_for_model(structure, chain, i, condition))
        summaries.append(summ)
    return {"condition": condition, "folder": str(folder), "models": model_rows,
            "contacts": contact_rows, "region_ranges": regions,
            "mean_pTM": round(float(np.mean([r["pTM"] for r in model_rows])), 3),
            "pTM_range": [round(float(min(r["pTM"] for r in model_rows)), 3),
                          round(float(max(r["pTM"] for r in model_rows)), 3)]}


def write_condition_report(data, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / "condition_analysis.json"
    json_path.write_text(json.dumps(data, indent=2))
    rows = data["models"]; cols = list(rows[0])
    tsv_path = outdir / "model_metrics.tsv"
    with tsv_path.open("w") as f:
        f.write("\t".join(cols)+"\n")
        for r in rows: f.write("\t".join(str(r[k]) for k in cols)+"\n")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].scatter([r["model"] for r in rows], [r["pTM"] for r in rows], color=COLORS[data["condition"]])
    axes[0].axhline(data["mean_pTM"], color=COLORS[data["condition"]], lw=2)
    axes[0].set(title=f"{LABELS[data['condition']]}: pTM", xlabel="Model", ylabel="pTM")
    axes[0].set_xticks(range(5)); axes[0].grid(alpha=.2)
    keys=["mean_CA_confidence_DHH","mean_CA_confidence_DHHA2","mean_CA_confidence_C_tail"]
    vals=[np.mean([r[k] for r in rows]) for k in keys]
    axes[1].bar(["DHH","DHHA2*","C-tail"],vals,color=["#156082","#B3261E","#9aa3ad"])
    axes[1].set(title="Mean per-residue confidence",ylabel="CIF confidence field")
    fig.tight_layout(); png_path=outdir/"condition_overview.png"
    fig.savefig(png_path,dpi=180,bbox_inches="tight"); plt.close(fig)
    print(f"{data['condition']}: wrote {json_path}, {tsv_path}, {png_path}")


def comparison_mode(dirs, outdir):
    apo_chain=protein_chain(load_model(dirs["apo"] / "model_0.cif"))
    apo_ca=get_ca(apo_chain)
    wt_aqp_chain=protein_chain(load_model(dirs["mg_aqp"] / "model_0.cif"))
    wt_aqp_ca=get_ca(wt_aqp_chain)
    records=[]; contacts=[]
    for condition, folder in dirs.items():
        mutant=condition=="mutant_mg_aqp"
        regions=MUTANT_REGIONS if mutant else WT_REGIONS
        for i in range(5):
            structure=load_model(folder/f"model_{i}.cif"); chain=protein_chain(structure); coords=get_ca(chain)
            aligned,fit_rmsd=fit_dhh(coords,apo_ca)
            region_apo=region_comparisons(aligned,chain,apo_ca,regions)
            region_matched=None
            if mutant:
                aligned_matched,matched_fit=fit_dhh(coords,wt_aqp_ca)
                region_matched=region_comparisons(aligned_matched,chain,wt_aqp_ca,regions)
            summ=json.load(open(folder/f"summary_{i}.json"))
            dhha="DHHA2_surviving" if mutant else "DHHA2"
            records.append({"condition":condition,"model":i,"protein_length_aa":len(coords),
                "pTM":summ.get("ptm"),"ipTM":summ.get("iptm"),"ranking_score":summ.get("ranking_score"),
                "DHH_fit_RMSD_A":round(fit_rmsd,3),
                "DHH_RMSD_vs_apo_A":region_apo["DHH"]["rmsd_A"],
                "DHHA2_or_surviving_RMSD_vs_apo_A":region_apo[dhha]["rmsd_A"],
                "C_tail_RMSD_vs_apo_A":region_apo["C_tail"]["rmsd_A"],
                "DHH_RMSD_vs_WT_Mg_AQP_A":region_matched["DHH"]["rmsd_A"] if region_matched else None,
                "DHHA2_RMSD_vs_WT_Mg_AQP_A":region_matched["DHHA2_surviving"]["rmsd_A"] if region_matched else None,
                "C_tail_RMSD_vs_WT_Mg_AQP_A":region_matched["C_tail"]["rmsd_A"] if region_matched else None,
                "mean_CA_confidence_DHH":region_apo["DHH"]["mean_CA_confidence"],
                "mean_CA_confidence_DHHA2_or_surviving":region_apo[dhha]["mean_CA_confidence"],
                "mean_CA_confidence_C_tail":region_apo["C_tail"]["mean_CA_confidence"],
                "residue_mapping":"mutant175-306=WT228-359; mutant307-400=WT360-453" if mutant else "same numbering as WT"})
            contacts.append(contacts_for_model(structure,chain,i,condition))
    recurrence={}
    for cond in ("mg_aqp","mutant_mg_aqp"):
        counts=Counter()
        for c in contacts:
            if c["condition"]==cond: counts.update(c["aqp_contact_residues_WT_equivalent"])
        recurrence[cond]=[{"residue_WT_equivalent":r,"n_models":n} for r,n in counts.most_common()]
    stats={}
    for cond in dirs:
        rr=[r for r in records if r["condition"]==cond]
        stats[cond]={"n_models":len(rr),"protein_length_aa":rr[0]["protein_length_aa"],
            "mean_pTM":round(float(np.mean([r["pTM"] for r in rr])),3),
            "pTM_range":[round(float(min(r["pTM"] for r in rr)),3),round(float(max(r["pTM"] for r in rr)),3)],
            "mean_DHH_confidence":round(float(np.mean([r["mean_CA_confidence_DHH"] for r in rr])),1),
            "mean_DHHA2_confidence":round(float(np.mean([r["mean_CA_confidence_DHHA2_or_surviving"] for r in rr])),1),
            "mean_Ctail_confidence":round(float(np.mean([r["mean_CA_confidence_C_tail"] for r in rr])),1),
            "mean_DHH_RMSD_vs_apo_A":round(float(np.mean([r["DHH_RMSD_vs_apo_A"] for r in rr])),2),
            "mean_DHHA2_RMSD_vs_apo_A":round(float(np.mean([r["DHHA2_or_surviving_RMSD_vs_apo_A"] for r in rr])),2),
            "mean_Ctail_RMSD_vs_apo_A":round(float(np.mean([r["C_tail_RMSD_vs_apo_A"] for r in rr])),2)}
    rr=[r for r in records if r["condition"]=="mutant_mg_aqp"]
    stats["mutant_mg_aqp"]["mean_RMSD_vs_matched_WT_Mg_AQP_model0_A"]={
        "DHH":round(float(np.mean([r["DHH_RMSD_vs_WT_Mg_AQP_A"] for r in rr])),2),
        "DHHA2_surviving":round(float(np.mean([r["DHHA2_RMSD_vs_WT_Mg_AQP_A"] for r in rr])),2),
        "C_tail":round(float(np.mean([r["C_tail_RMSD_vs_WT_Mg_AQP_A"] for r in rr])),2)}
    result={"condition_summaries":stats,"per_model_metrics":records,"contacts_per_model":contacts,
        "AQP_contact_residue_recurrence_WT_equivalent_numbering":recurrence,
        "method":"Models were fitted to WT apo model 0 on DHH Cα residues 20-172. The mutant was additionally compared to WT Mg+AQP model 0 on the same DHH core. Mutant residues 175-306 map to WT 228-359; mutant 307-400 maps to WT 360-453.",
        "limitations":["AF3 seeds are automatic and the five-model ensembles are unpaired.",
        "Large mutant DHHA2/C-tail RMSDs are uncertain predictions, not proof of an experimentally induced change.",
        "The C-terminal tail is low-confidence/disordered; its RMSD is especially difficult to interpret.",
        "The mutant Mg+AQP model has substantially lower pTM and DHH confidence than WT conditions.",
        "Metal/substrate coordination and predicted AQP contacts require experimental validation."]}
    return records, result


def plot_condition(data,outdir):
    rows=data["models"]; color=COLORS[data["condition"]]
    fig,axes=plt.subplots(1,2,figsize=(9,3.8))
    axes[0].scatter([r["model"] for r in rows],[r["pTM"] for r in rows],color=color)
    axes[0].axhline(data["mean_pTM"],color=color,lw=2)
    axes[0].set(title=f"{LABELS[data['condition']]}: pTM",xlabel="Model",ylabel="pTM")
    axes[0].set_xticks(range(5));axes[0].grid(alpha=.2)
    keys=["mean_CA_confidence_DHH","mean_CA_confidence_DHHA2","mean_CA_confidence_C_tail"]
    axes[1].bar(["DHH","DHHA2*","C-tail"],[np.mean([r[k] for r in rows]) for k in keys],color=["#156082","#B3261E","#9aa3ad"])
    axes[1].set(title="Mean per-residue confidence",ylabel="CIF confidence field")
    fig.tight_layout();png=outdir/"condition_overview.png";fig.savefig(png,dpi=180,bbox_inches="tight");plt.close(fig)
    return png


def comparison_plot(records,outdir):
    colors=COLORS; labels=LABELS; order=["apo","mg_only","mg_aqp","mutant_mg_aqp"]
    fig,axs=plt.subplots(1,2,figsize=(15,5.5))
    for x,cond in enumerate(order):
        vals=[r["pTM"] for r in records if r["condition"]==cond]
        axs[0].scatter([x]*len(vals),vals,color=colors[cond],s=42,zorder=3)
        axs[0].plot([x-.18,x+.18],[np.mean(vals)]*2,color=colors[cond],lw=3)
    axs[0].set_xticks(range(4),[labels[c] for c in order],rotation=20,ha="right")
    axs[0].set_ylabel("AF3 pTM");axs[0].set_title("Model-confidence output (five models per input)");axs[0].grid(axis="y",alpha=.25)
    markers={"DHH":"o","DHHA2/surviving":"s","C-tail":"^"}
    for x,cond in enumerate(order[1:],start=1):
        for j,(domain,marker) in enumerate(markers.items()):
            key=({"DHH":"DHH_RMSD_vs_WT_Mg_AQP_A","DHHA2/surviving":"DHHA2_RMSD_vs_WT_Mg_AQP_A","C-tail":"C_tail_RMSD_vs_WT_Mg_AQP_A"}[domain]
                 if cond=="mutant_mg_aqp" else
                 {"DHH":"DHH_RMSD_vs_apo_A","DHHA2/surviving":"DHHA2_or_surviving_RMSD_vs_apo_A","C-tail":"C_tail_RMSD_vs_apo_A"}[domain])
            vals=[r[key] for r in records if r["condition"]==cond and r[key] is not None]
            axs[1].scatter([x+(j-1)*.15]*len(vals),vals,color=colors[cond],marker=marker,alpha=.78,s=38)
    axs[1].set_xticks(range(1,4),[labels[c] for c in order[1:]],rotation=20,ha="right")
    axs[1].set_ylabel("Cα RMSD vs reference (Å) after DHH alignment")
    axs[1].set_title("WT Mg conditions vs apo; mutant vs WT Mg+AQP (matched input)")
    axs[1].text(.02,.98,"DHH: circles  |  DHHA2: squares  |  C-tail: triangles",transform=axs[1].transAxes,va="top",fontsize=8)
    axs[1].grid(axis="y",alpha=.25)
    fig.suptitle("PRUNE1 AF3 ensemble comparison (automatic seeds; unpaired models)")
    fig.tight_layout();png=outdir/"condition_comparison.png";fig.savefig(png,dpi=200,bbox_inches="tight");plt.close(fig)
    return png


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for condition,arg_name in CONDITION_FLAGS.items():
        ap.add_argument("--"+arg_name.replace("_","-"),dest=condition,default=None)
    ap.add_argument("--outdir",default=None)
    args=ap.parse_args()
    provided={condition:Path(getattr(args,condition)).resolve() for condition in CONDITION_FLAGS
              if getattr(args,condition) is not None}
    if not provided:
        ap.error("Provide one condition directory for a single-condition report, or all four directories for the comparison.")
    if len(provided) not in (1,4):
        ap.error("For comparison mode provide all four conditions; otherwise provide exactly one condition.")

    # Single-condition mode: one input flag, outputs local to that condition folder.
    if len(provided)==1:
        condition,folder=next(iter(provided.items()))
        out=Path(args.outdir).resolve() if args.outdir else folder/"analysis"
        out.mkdir(parents=True,exist_ok=True)
        data=load_condition(condition,folder)
        plot=plot_condition(data,out)
        rows=data["models"];cols=list(rows[0])
        (out/"condition_analysis.json").write_text(json.dumps(data,indent=2))
        with (out/"model_metrics.tsv").open('w') as f:
            f.write("\t".join(cols)+"\n")
            for r in rows:f.write("\t".join(str(r[k]) for k in cols)+"\n")
        print(f"{condition}: wrote {out/'condition_analysis.json'}, {out/'model_metrics.tsv'}, {plot}")
        return

    # Four-condition mode: produce the ensemble comparison; separate reports are run by passing each one alone.
    if set(provided)!=set(CONDITION_FLAGS):
        ap.error("Comparison mode requires --apo-dir, --mg-dir, --mg-aqp-dir, and --mutant-mg-aqp-dir.")
    out=Path(args.outdir).resolve() if args.outdir else provided['apo'].parent/"analysis_with_mutant_matched"
    out.mkdir(parents=True,exist_ok=True)
    records,result=comparison_mode(provided,out)
    tsv=out/"condition_comparison.tsv";cols=list(records[0])
    with tsv.open('w') as f:
        f.write("\t".join(cols)+"\n")
        for r in records:f.write("\t".join(str(r[k]) for k in cols)+"\n")
    jsonpath=out/"condition_comparison.json";jsonpath.write_text(json.dumps(result,indent=2))
    png=comparison_plot(records,out)
    print("Four-condition comparison: wrote",tsv,jsonpath,png)
    for condition,summary in result['condition_summaries'].items():print(condition,summary)

if __name__=='__main__':main()
