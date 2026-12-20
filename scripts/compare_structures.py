#!/usr/bin/env python3
"""compare_structures.py — compare wild-type vs mutant protein structures.

Aligns two structures, computes RMSD, domain orientations, pLDDT profiles.

Usage:
    python3 scripts/compare_structures.py \\
        --wt data/structures/AF-Q86TP1-F1-model_v6.pdb \\
        --mut data/structures/PRUNE1_Deltaexon5_model_0.cif \\
        --mut-summary data/structures/PRUNE1_Deltaexon5_summary_0.json \\
        --wt-uniprot Q86TP1 --outdir data
"""

import argparse
import json
import os
import sys

import numpy as np
import requests


def get(url, **params):
    for _ in range(4):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
        except:
            pass
    return None


def parse_pdb_atoms(path):
    """Parse CA atoms from PDB or CIF file. Returns (resid, resname, coords)."""
    resid, resname, coords = [], [], []
    is_cif = path.endswith(".cif")
    if is_cif:
        for line in open(path):
            if line.startswith("ATOM") and line[17:20].strip() == "CA":
                # CIF: columns fixed width
                try:
                    r = int(line[22:26].strip()) if not is_cif else int(line[22:27].strip())
                except:
                    continue
                try:
                    r = int(line[22:27].strip())
                except:
                    continue
                name = line[17:20].strip()
                x = float(line[31:40].strip())
                y = float(line[41:50].strip())
                z = float(line[51:60].strip())
                resid.append(r)
                resname.append(name)
                coords.append([x, y, z])
    else:
        for line in open(path):
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    r = int(line[22:26].strip())
                except:
                    continue
                name = line[17:20].strip()
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
                resid.append(r)
                resname.append(name)
                coords.append([x, y, z])
    return np.array(resid), resname, np.array(coords)


def parse_cif_atoms(path):
    """Parse CA atoms from AlphaFold3 mmCIF format (space-separated tokens).

    AF3 mmCIF atom line:
      ATOM  serial  atom_name  alt  residue  chain  entity  seq_id  ins_code  x  y  z  occupancy  bfactor  ...
    """
    # AF3 mmCIF: ATOM serial type_symbol label_atom_id alt comp_id asym_id entity_id seq_id ins_code x y z ...
    resid, resname, coords = [], [], []
    for line in open(path):
        if line.startswith("ATOM"):
            parts = line.strip().split()
            if len(parts) < 13:
                continue
            atom_name = parts[3]        # label_atom_id = 4th field (0-indexed: 3)
            if atom_name != "CA":
                continue
            try:
                r = int(parts[8])        # label_seq_id = 9th field
            except (ValueError, IndexError):
                continue
            try:
                x = float(parts[10])
                y = float(parts[11])
                z = float(parts[12])
            except (ValueError, IndexError):
                continue
            resid.append(r)
            resname.append(parts[5])     # label_comp_id = 6th field
            coords.append([x, y, z])
    return np.array(resid), resname, np.array(coords)


def kabsch(P, Q):
    """Rigidly fit row-vector coordinates P onto Q; return aligned P, RMSD, R, t."""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    p_center = P.mean(axis=0)
    q_center = Q.mean(axis=0)
    P0 = P - p_center
    Q0 = Q - q_center
    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(U @ Vt)
    R = U @ correction @ Vt
    t = q_center - p_center @ R
    aligned = P @ R + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))
    return aligned, rmsd, R, t


def read_structure_ca_confidence(path):
    """Read per-residue confidence from AF model CA B-factor fields."""
    scores = {}
    if path.endswith(".pdb"):
        for line in open(path):
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    scores[int(line[22:26].strip())] = float(line[60:66].strip())
                except ValueError:
                    continue
    elif path.endswith(".cif"):
        for line in open(path):
            if line.startswith("ATOM"):
                fields = line.split()
                if len(fields) > 14 and fields[3] == "CA":
                    try:
                        scores[int(fields[8])] = float(fields[14])
                    except ValueError:
                        continue
    return scores or None


def fetch_plddt_from_api(uniprot):
    """Fetch pLDDT from AlphaFold API."""
    meta = get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}")
    if not meta or len(meta) == 0:
        return None
    conf_url = meta[0].get("confidenceUrl")
    if not conf_url:
        return None
    r = requests.get(conf_url, timeout=90)
    if r.status_code != 200:
        return None
    d = r.json()
    if isinstance(d, list) and "residueNumber" in d[0]:
        return {e["residueNumber"]: e["confidenceScore"] for e in d}
    if "residueNumber" in d and "confidenceScore" in d:
        return dict(zip(d["residueNumber"], d["confidenceScore"]))
    return None


ONE_LETTER = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C',
    'GLU':'E','GLN':'Q','GLY':'G','HIS':'H','ILE':'I',
    'LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P',
    'SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
}


def main():
    parser = argparse.ArgumentParser(description="Compare WT vs mutant structures")
    parser.add_argument("--wt", required=True, help="WT structure (PDB or CIF)")
    parser.add_argument("--mut", required=True, help="Mutant structure (PDB or CIF)")
    parser.add_argument("--wt-confidence", default=None, help="WT pLDDT JSON (optional)")
    parser.add_argument("--wt-uniprot", default=None, help="WT UniProt (for pLDDT fetch fallback)")
    parser.add_argument("--mut-confidence", default=None, help="Optional mutant per-residue confidence JSON; otherwise read AF-model CA values")
    parser.add_argument("--mut-summary", default=None, help="Mutant AF3 summary confidence JSON (pTM/ipTM)")
    project_data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    parser.add_argument("--outdir", default=project_data)
    args = parser.parse_args()

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    print("# compare_structures.py")
    print(f"# WT:   {args.wt}")
    print(f"# Mut:  {args.mut}\n")

    # 1. Parse structures
    def load_structure(path):
        if path.endswith(".cif"):
            return parse_cif_atoms(path)
        else:
            return parse_pdb_atoms(path)

    wt_res, wt_names, wt_xyz = load_structure(args.wt)
    mut_res, mut_names, mut_xyz = load_structure(args.mut)

    # Map to one-letter codes
    wt_seq = [ONE_LETTER.get(n, 'X') for n in wt_names]
    mut_seq = [ONE_LETTER.get(n, 'X') for n in mut_names]

    print("== Structure overview")
    print(f"WT:     {len(wt_res)} residues ({wt_res[0]}–{wt_res[-1]})")
    print(f"Mutant: {len(mut_res)} residues ({mut_res[0]}–{mut_res[-1]})")
    print()

    # 2. Map mutant residues to WT using the codon-aware Δexon5 consequence.
    # The splice product retains WT 1-174; mutant 175-400 corresponds to WT 228-453.
    mut_to_wt = {r: (r if r <= 174 else r + 53) for r in mut_res}
    wt_idx_map = {r: i for i, r in enumerate(wt_res)}
    wt_aa = {r: ONE_LETTER.get(name, "X") for r, name in zip(wt_res, wt_names)}
    mut_aa = {r: ONE_LETTER.get(name, "X") for r, name in zip(mut_res, mut_names)}
    sequence_mismatches = [(mr, mut_to_wt[mr], mut_aa[mr], wt_aa.get(mut_to_wt[mr]))
                           for mr in mut_res if mut_to_wt[mr] in wt_aa
                           and mut_aa[mr] != wt_aa[mut_to_wt[mr]]]

    # Fit on the shared DHH core only, then apply the same rigid transform to the full mutant.
    fit_pairs = [(i, mr, mut_to_wt[mr]) for i, mr in enumerate(mut_res)
                 if 20 <= mr <= 172 and mut_to_wt[mr] in wt_idx_map]
    fit_mut = np.array([mut_xyz[i] for i, _, _ in fit_pairs])
    fit_wt = np.array([wt_xyz[wt_idx_map[wr]] for _, _, wr in fit_pairs])
    _, fit_rmsd, rot_matrix, translation = kabsch(fit_mut, fit_wt)
    mut_aligned_all = mut_xyz @ rot_matrix + translation

    # All common Cα pairs after DHH alignment; do not fit the entire protein because
    # domain-orientation changes are part of what is being assessed.
    all_pairs = [(i, wt_idx_map[mut_to_wt[mr]]) for i, mr in enumerate(mut_res)
                 if mut_to_wt[mr] in wt_idx_map]
    all_rmsd = float(np.sqrt(np.mean([np.sum((mut_aligned_all[i]-wt_xyz[j])**2)
                                      for i, j in all_pairs])))
    print("== Structural alignment")
    print(f"Fit region: DHH residues 20-172 ({len(fit_pairs)} Cα pairs)")
    print(f"DHH fit RMSD: {fit_rmsd:.2f} Å")
    print(f"All mapped Cα RMSD after DHH fit: {all_rmsd:.2f} Å over {len(all_pairs)} pairs")
    print()

    # Mutant ranges and their WT-equivalent ranges. Residues 175-227 are deleted.
    domains = [
        ("DHH domain", 20, 172, 20, 172),
        ("Retained linker residues", 173, 174, 173, 174),
        ("DHHA2 surviving", 175, 306, 228, 359),
        ("C-terminal tail", 307, 400, 360, 453),
    ]
    domain_rmsd = {}
    print("== Domain-specific Cα RMSD after DHH fit")
    print(f"{'Region':28s} {'Mutant range':15s} {'WT-equivalent':15s} {'RMSD (Å)':10s}")
    print("-" * 75)
    for name, mlo, mhi, wlo, whi in domains:
        pairs = [(i, wt_idx_map[mut_to_wt[mr]]) for i, mr in enumerate(mut_res)
                 if mlo <= mr <= mhi and mut_to_wt[mr] in wt_idx_map]
        if len(pairs) < 3:
            print(f"{name:28s} {f'{mlo}-{mhi}':15s} {f'{wlo}-{whi}':15s} {'n/a':10s}")
            continue
        value = float(np.sqrt(np.mean([np.sum((mut_aligned_all[i]-wt_xyz[j])**2)
                                       for i, j in pairs])))
        domain_rmsd[name] = {"mutant_range": [mlo, mhi], "WT_range": [wlo, whi],
                             "n_CA_pairs": len(pairs), "RMSD_A": round(value, 3)}
        print(f"{name:28s} {f'{mlo}-{mhi}':15s} {f'{wlo}-{whi}':15s} {value:.2f}")
    print()

    # 4. pLDDT comparison
    print("== pLDDT comparison")

    # Load WT pLDDT
    wt_plddt = None
    if args.wt_confidence and os.path.exists(args.wt_confidence):
        with open(args.wt_confidence) as f:
            d = json.load(f)
        if "confidenceScore" in d:
            wt_plddt = dict(zip(d.get("residueNumber", []), d["confidenceScore"]))
    elif args.wt_uniprot:
        wt_plddt = fetch_plddt_from_api(args.wt_uniprot)
    if not wt_plddt:
        wt_plddt = read_structure_ca_confidence(args.wt)

    # Load mutant pLDDT
    mut_plddt = None
    if args.mut_confidence and os.path.exists(args.mut_confidence):
        with open(args.mut_confidence) as f:
            d = json.load(f)
        if "confidenceScore" in d and "residueNumber" in d:
            mut_plddt = dict(zip(d["residueNumber"], d["confidenceScore"]))
    if not mut_plddt:
        mut_plddt = read_structure_ca_confidence(args.mut)

    if wt_plddt and mut_plddt:
        print("== pLDDT by sequence-mapped region")
        for name, mlo, mhi, wlo, whi in domains:
            pairs = [(m, w) for m, w in zip(range(mlo, mhi+1), range(wlo, whi+1))
                     if m in mut_plddt and w in wt_plddt]
            if pairs:
                ws = [wt_plddt[w] for m, w in pairs]
                ms = [mut_plddt[m] for m, w in pairs]
                print(f"  {name}: WT {wlo}-{whi} mean {np.mean(ws):.1f}; "
                      f"mutant {mlo}-{mhi} mean {np.mean(ms):.1f}")
        print("  Junction mapping: mutant residue 174 maps to WT Gly174; mutant 175 begins the WT-228-aligned segment.")
        print()
    else:
        print("  (pLDDT data not available for both structures)\n")

    # pTM/ipTM come from the summary-confidence file, not the per-residue confidence JSON.
    if args.mut_summary and os.path.exists(args.mut_summary):
        with open(args.mut_summary) as f:
            summary = json.load(f)
        print("== Mutant model quality")
        print(f"  pTM:      {summary.get('ptm', '?')}")
        print(f"  ipTM:     {summary.get('iptm', '?')}")
        print(f"  ranking:  {summary.get('ranking_score', '?')}")
        print()

    # 6. Summary and results
    print("== Summary")
    print(f"  DHH-core fit RMSD: {fit_rmsd:.2f} Å over {len(fit_pairs)} Cα pairs")
    print(f"  All mapped residues after DHH fit: {all_rmsd:.2f} Å over {len(all_pairs)} pairs")
    print(f"  Sequence mismatches under the declared residue map: {len(sequence_mismatches)}")
    print("  Structural differences are predictions; interpret together with model confidence.")
    print()

    result = {
        "wt": args.wt, "mut": args.mut,
        "wt_residues": len(wt_res), "mut_residues": len(mut_res),
        "mapping": "mutant 1-174 = WT 1-174; mutant 175-400 = WT 228-453",
        "fit_region": "WT/mutant DHH Cα residues 20-172",
        "fit_n_ca": len(fit_pairs),
        "DHH_fit_rmsd_A": round(fit_rmsd, 3),
        "all_mapped_rmsd_after_DHH_fit_A": round(all_rmsd, 3),
        "domain_rmsd_after_DHH_fit": domain_rmsd,
        "sequence_mismatches": sequence_mismatches,
        "interpretation_limit": "WT AF2 and mutant AF3 predictions differ in modeling pipeline; structural differences are not experimental evidence of a mutation-induced change.",
    }
    out_path = os.path.join(outdir, "wt_vs_mutant_comparison.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"# Data saved to {out_path}")


if __name__ == "__main__":
    main()