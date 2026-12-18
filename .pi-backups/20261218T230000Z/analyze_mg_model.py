#!/usr/bin/env python3
"""Summarize Mg2+ coordination in an AlphaFold 3 mmCIF ensemble.

Reports per-model contacts between each Mg ion and protein donor atoms, AF3
confidence summaries, and (optionally) a DHH-core alignment to a reference
monomer. The alignment is cross-model context, not a controlled apo/holo test.

Example:
  python3 analyze_mg_model.py \
    --models-dir ../data/structures/PRUNE1_WT_Mg2_AF3

Requires Biopython, NumPy, and Matplotlib.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import MMCIFParser, PDBParser


def parse_summary(path):
    with open(path) as f:
        return json.load(f)


def ca_coords(chain):
    return {r.id[1]: r["CA"].coord.astype(float)
            for r in chain if "CA" in r and r.id[0] == " "}


def kabsch_fit(moving, fixed):
    """Row-vector rigid fit moving onto fixed. Return rotation, translation, RMSD."""
    cm = moving.mean(axis=0)
    cf = fixed.mean(axis=0)
    x = moving - cm
    y = fixed - cf
    u, _, vt = np.linalg.svd(x.T @ y)
    fix = np.eye(3)
    fix[2, 2] = np.linalg.det(u @ vt)
    rot = u @ fix @ vt
    trans = cf - cm @ rot
    fitted = moving @ rot + trans
    rmsd = float(np.sqrt(np.mean(np.sum((fitted - fixed) ** 2, axis=1))))
    return rot, trans, rmsd


def alignment_context(model_path, reference_path):
    if not reference_path or not Path(reference_path).exists():
        return None
    af3 = MMCIFParser(QUIET=True).get_structure("af3", str(model_path))[0]["A"]
    ref = PDBParser(QUIET=True).get_structure("ref", str(reference_path))[0]["A"]
    ac, rc = ca_coords(af3), ca_coords(ref)
    fit_res = list(range(20, 173))
    common = [r for r in fit_res if r in ac and r in rc]
    if len(common) < 3:
        return None
    rot, trans, fit_rmsd = kabsch_fit(np.array([ac[r] for r in common]),
                                      np.array([rc[r] for r in common]))
    regions = {"DHH_20_172": (20, 172), "DHHA2_215_359": (215, 359),
               "C_terminal_360_453": (360, 453)}
    result = {"fit_region": "DHH residues 20-172", "fit_n_ca": len(common),
              "fit_rmsd_A": round(fit_rmsd, 3), "regions_after_DHH_fit": {}}
    for label, (lo, hi) in regions.items():
        rr = [r for r in range(lo, hi + 1) if r in ac and r in rc]
        xyz = np.array([ac[r] @ rot + trans for r in rr])
        target = np.array([rc[r] for r in rr])
        rmsd = float(np.sqrt(np.mean(np.sum((xyz - target) ** 2, axis=1))))
        result["regions_after_DHH_fit"][label] = {"n_ca": len(rr), "rmsd_A": round(rmsd, 3)}
    result["interpretation_limit"] = (
        "AF3 Mg-containing prediction versus AF2 monomer; differences cannot be "
        "attributed to Mg because prediction method and setup also differ.")
    return result


def model_contacts(cif_path, model_index):
    structure = MMCIFParser(QUIET=True).get_structure(f"m{model_index}", str(cif_path))[0]
    protein_chains = []
    ion_atoms = []
    for chain in structure:
        polymer_res = [r for r in chain if r.id[0] == " " and r.resname not in ("HOH",)]
        if len(polymer_res) >= 30:
            protein_chains.append((chain, polymer_res))
        for residue in chain:
            if residue.resname.upper() in ("MG", "MAG"):
                for atom in residue:
                    ion_atoms.append((chain.id, atom))
    if not protein_chains:
        raise ValueError(f"No protein chain found in {cif_path}")
    protein_chain, protein_residues = max(protein_chains, key=lambda x: len(x[1]))
    protein_atoms = [a for r in protein_residues for a in r
                     if a.element.upper() not in ("H", "D")]

    output = []
    for ion_chain, ion in ion_atoms:
        ds = np.array([np.linalg.norm(a.coord - ion.coord) for a in protein_atoms])
        order = np.argsort(ds)
        nearest_all = protein_atoms[int(order[0])] if len(order) else None
        donor_indices = [i for i, a in enumerate(protein_atoms)
                         if a.element.upper() in ("O", "N", "S")]
        donor_order = sorted(donor_indices, key=lambda i: ds[i])
        near_donors = [i for i in donor_order if ds[i] <= 3.2]
        donor_contacts = []
        for idx in near_donors:
            atom = protein_atoms[idx]
            residue = atom.get_parent()
            donor_contacts.append({
                "residue": residue.id[1], "resname": residue.resname,
                "atom": atom.name, "element": atom.element.upper(),
                "distance_A": round(float(ds[idx]), 3),
                "cif_confidence_field": round(float(atom.bfactor), 2),
            })
        output.append({
            "model": model_index,
            "ion_chain": ion_chain,
            "ion": "MG2+",
            "ion_xyz_A": [round(float(v), 3) for v in ion.coord],
            "ion_cif_confidence_field": round(float(ion.bfactor), 2),
            "protein_chain": protein_chain.id,
            "closest_protein_atom": None if nearest_all is None else {
                "residue": nearest_all.get_parent().id[1],
                "resname": nearest_all.get_parent().resname,
                "atom": nearest_all.name,
                "element": nearest_all.element.upper(),
                "distance_A": round(float(ds[order[0]]), 3),
            },
            "protein_O_N_S_donors_within_2_8A": sum(ds[i] <= 2.8 for i in donor_indices),
            "protein_O_N_S_donors_within_3_2A": len(near_donors),
            "donors_within_3_2A": donor_contacts,
        })
    return output, protein_chain, protein_residues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", required=True, help="Folder containing AF3 model CIFs and summaries")
    parser.add_argument("--reference-pdb", default=None, help="Optional WT reference PDB (e.g. AF2 monomer)")
    parser.add_argument("--outdir", default=None, help="Output folder (default: <models-dir>/analysis)")
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    outdir = Path(args.outdir).resolve() if args.outdir else models_dir / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)
    cif_files = sorted(models_dir.glob("*_model_*.cif"))
    if not cif_files:
        parser.error(f"No *_model_*.cif files found in {models_dir}")

    all_contacts = []
    model_scores = []
    active_site_plddt = []
    for cif in cif_files:
        suffix = cif.stem.rsplit("_", 1)[-1]
        idx = int(suffix)
        contacts, protein_chain, protein_residues = model_contacts(cif, idx)
        all_contacts.extend(contacts)
        summary_path = models_dir / f"{cif.stem.rsplit('_model_',1)[0]}_summary_confidences_{idx}.json"
        summary = parse_summary(summary_path) if summary_path.exists() else {}
        model_scores.append({
            "model": idx,
            "ptm": summary.get("ptm"), "iptm": summary.get("iptm"),
            "ranking_score": summary.get("ranking_score"),
            "chain_ids": summary.get("chain_ids"),
            "chain_pair_iptm": summary.get("chain_pair_iptm"),
            "chain_pair_pae_min": summary.get("chain_pair_pae_min"),
            "has_clash": summary.get("has_clash"),
        })
        for rnum in (28, 30, 106, 107, 108, 126, 127, 128, 148, 179):
            if rnum in protein_chain and "CA" in protein_chain[rnum]:
                active_site_plddt.append({"model": idx, "residue": rnum,
                                          "resname": protein_chain[rnum].resname,
                                          "ca_confidence_field": round(float(protein_chain[rnum]["CA"].bfactor), 2)})

    # Tabular contact output: one row per ion per model; atom-level donors are compactly listed.
    tsv_path = outdir / "mg_coordination_by_model.tsv"
    with tsv_path.open("w") as f:
        f.write("model\tion_chain\tion_confidence_field\tclosest_atom\tclosest_distance_A\tdonors_le_2.8A\tdonors_le_3.2A\tdonor_contacts_within_3.2A\n")
        for c in all_contacts:
            near = c["closest_protein_atom"] or {}
            donors = ";".join(f"{d['resname']}{d['residue']}:{d['atom']}={d['distance_A']:.2f}A" for d in c["donors_within_3_2A"])
            closest = "?" if not near else f"{near['resname']}{near['residue']}:{near['atom']}({near['element']})"
            dclosest = "NA" if not near else f"{near['distance_A']:.3f}"
            f.write(f"{c['model']}\t{c['ion_chain']}\t{c['ion_cif_confidence_field']:.2f}\t{closest}\t{dclosest}\t{c['protein_O_N_S_donors_within_2_8A']}\t{c['protein_O_N_S_donors_within_3_2A']}\t{donors}\n")

    # Optional cross-database structural context.
    reference = args.reference_pdb
    if reference is None:
        candidate = models_dir.parent / "AF-Q86TP1-F1-model_v6.pdb"
        if candidate.exists():
            reference = str(candidate)
    alignment = alignment_context(cif_files[0], reference) if reference else None

    # Ensemble-level qualitative summaries by ion chain.
    ions = sorted(set(c["ion_chain"] for c in all_contacts))
    ion_summary = {}
    for ion_chain in ions:
        rows = [c for c in all_contacts if c["ion_chain"] == ion_chain]
        donor_signatures = []
        for c in rows:
            donor_signatures.append({f"{d['resname']}{d['residue']}:{d['atom']}" for d in c["donors_within_3_2A"]})
        common = set.intersection(*donor_signatures) if donor_signatures else set()
        ion_summary[ion_chain] = {
            "models": len(rows),
            "mean_ion_cif_confidence_field": round(float(np.mean([r["ion_cif_confidence_field"] for r in rows])), 2),
            "models_with_at_least_three_O_N_S_donors_le_2_8A": int(sum(r["protein_O_N_S_donors_within_2_8A"] >= 3 for r in rows)),
            "donor_atoms_within_3_2A_common_to_all_models": sorted(common),
            "per_model_donor_contacts": [{"model": r["model"], "donors": r["donors_within_3_2A"],
                                          "closest_atom": r["closest_protein_atom"]} for r in rows],
        }

    result = {
        "analysis": "AF3 predicted PRUNE1 + 2 Mg2+ ions",
        "source_job_request": "fold_2026_12_18_09_56_job_request.json",
        "input_sequence_length_aa": 453,
        "template_use_requested": True,
        "model_scores": model_scores,
        "mg_sites": ion_summary,
        "active_site_residue_ca_confidence_fields": active_site_plddt,
        "reference_alignment": alignment,
        "interpretation_limits": [
            "This is a prediction with added Mg2+ ions, not an experimental structure or a matched apo/holo experiment.",
            "A causal Mg-induced conformational change cannot be established without an otherwise identical AF3 run lacking Mg2+ or experimental validation.",
            "Water molecules and substrate are absent, so complete Mg coordination geometry cannot be assessed.",
            "The CIF B-factor column is treated as an AF3 per-atom confidence field, not as an experimental thermal B-factor.",
            "The second ion site should be judged from ensemble consistency and donor geometry, not from the ion count supplied to the server alone."
        ],
    }
    json_path = outdir / "mg_model_analysis.json"
    json_path.write_text(json.dumps(result, indent=2))

    # Plot nearest donor distance across ensemble for each assigned ion chain.
    fig, axes = plt.subplots(1, max(1, len(ions)), figsize=(5.2 * max(1, len(ions)), 4), squeeze=False)
    for ax, ion_chain in zip(axes[0], ions):
        rows = sorted([c for c in all_contacts if c["ion_chain"] == ion_chain], key=lambda x: x["model"])
        models = [r["model"] for r in rows]
        nearest = [min((d["distance_A"] for d in r["donors_within_3_2A"]), default=np.nan) for r in rows]
        ax.plot(models, nearest, marker="o", color="#156082", linewidth=2)
        ax.axhspan(1.9, 2.6, color="#15803D", alpha=0.12)
        ax.axhline(3.0, color="#B3261E", linestyle="--", linewidth=1)
        ax.text(0.03, 0.96, "Shading: ~1.9–2.6 Å; dashed: 3.0 Å",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        ax.set_title(f"Mg ion chain {ion_chain}")
        ax.set_xlabel("AF3 model index")
        ax.set_ylabel("nearest protein O/N/S distance (Å)")
        ax.set_xticks(models)
        ax.grid(alpha=.25)
    fig.suptitle("PRUNE1–Mg²⁺ predicted contact consistency across AF3 models")
    fig.tight_layout()
    plot_path = outdir / "mg_coordination_ensemble.png"
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {json_path}")
    print(f"Wrote {tsv_path}")
    print(f"Wrote {plot_path}")
    for chain, summary in ion_summary.items():
        print(f"Mg chain {chain}: common donors={summary['donor_atoms_within_3_2A_common_to_all_models']}; "
              f"models with >=3 donors <=2.8 A={summary['models_with_at_least_three_O_N_S_donors_le_2_8A']}/{summary['models']}")


if __name__ == "__main__":
    main()
