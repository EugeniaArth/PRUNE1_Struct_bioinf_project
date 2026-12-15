#!/usr/bin/env python3
"""compare_structures.py — compare wild-type vs mutant protein structures.

Aligns two structures, computes RMSD, domain orientations, pLDDT profiles.

Usage:
    python3 compare_structures.py \\
        --wt data/structures/AF-Q86TP1-F1-model_v6.pdb \\
        --mut data/structures/PRUNE1_Deltaexon5_model_0.cif \\
        --wt-confidence data/structures/PRUNE1_Deltaexon5_confidence_0.json \\
        --wt-uniprot Q86TP1 --outdir .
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
    """Kabsch alignment: rotate P onto Q. Returns rotated P, RMSD, R matrix."""
    P = P - P.mean(axis=0)
    Q = Q - Q.mean(axis=0)
    C = P.T @ Q
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    V[:, -1] *= d
    R = V @ Wt
    P_rot = P @ R.T
    rmsd = np.sqrt(np.mean(np.sum((P_rot - Q) ** 2, axis=1)))
    return P_rot, rmsd, R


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
    parser.add_argument("--mut-confidence", default=None, help="Mutant confidence JSON")
    parser.add_argument("--outdir", default=".")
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

    # 2. Find matching residues for alignment
    # WT residues 1-173 and 227-453 should align with mutant residues 1-173 and 174-400
    # Mutant numbering: residues 1-173 = WT 1-173, mutant 174-400 = WT 227-453
    mut_to_wt = {}
    for i, r in enumerate(mut_res):
        if r <= 173:
            mut_to_wt[r] = r  # same in WT
        else:
            # mutant residue 174 = WT 227
            mut_to_wt[r] = r + (226 - 173)  # shift by 53

    # Build aligned coordinate pairs
    wt_idx_map = {r: i for i, r in enumerate(wt_res)}
    align_mut_idx = []
    align_wt_coords = []
    for i, mr in enumerate(mut_res):
        wr = mut_to_wt.get(mr)
        if wr is not None and wr in wt_idx_map:
            align_mut_idx.append(i)
            align_wt_coords.append(wt_xyz[wt_idx_map[wr]])

    align_mut_coords = mut_xyz[align_mut_idx]
    align_wt_coords = np.array(align_wt_coords)

    print("== Structural alignment (Kabsch)")
    print(f"Aligned residues: {len(align_mut_idx)} (common CA atoms)")

    # Align mutant onto WT
    mut_aligned, rmsd, rot_matrix = kabsch(align_mut_coords, align_wt_coords)
    print(f"Overall RMSD:     {rmsd:.2f} Å")
    print()

    # 3. Domain-specific RMSD
    domains = [
        ("DHH domain", 1, 172),
        ("Linker region", 173, 213),
        ("DHHA2 domain", 227, 359),
        ("C-terminal tail", 360, 400),
    ]

    print("== Domain-specific RMSD (mutant vs WT after alignment)")
    print(f"{'Domain':25s} {'Residues':15s} {'RMSD (Å)':10s}")
    print("-" * 55)

    for dname, ds, de in domains:
        wt_indices = []
        mut_indices = []
        for i, mr in enumerate(mut_res):
            wr = mut_to_wt.get(mr)
            if wr is not None and wr in wt_idx_map and ds <= mr <= de:
                wt_indices.append(wt_idx_map[wr])
                mut_indices.append(i)

        if len(wt_indices) < 3:
            print(f"{dname:25s} {'—':15s} {'n/a':10s}")
            continue

        wt_pts = wt_xyz[wt_indices]
        mut_pts = mut_aligned[[list(align_mut_idx).index(i) for i in mut_indices if i in align_mut_idx]]
        # Actually simpler: use the aligned coords
        mut_pts_aligned = np.array([mut_aligned[list(align_mut_idx).index(i)] 
                                     for i in mut_indices if i in align_mut_idx])
        if len(mut_pts_aligned) != len(wt_pts):
            # fallback: align directly
            mut_pts_raw = mut_xyz[mut_indices]
            mut_pts_aligned = mut_pts_raw - mut_pts_raw.mean(axis=0) + wt_pts.mean(axis=0)
        drmsd = np.sqrt(np.mean(np.sum((mut_pts_aligned - wt_pts) ** 2, axis=1)))
        print(f"{dname:25s} {f'{ds}–{de}':15s} {drmsd:.2f}")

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

    # Load mutant pLDDT
    mut_plddt = None
    if args.mut_confidence and os.path.exists(args.mut_confidence):
        with open(args.mut_confidence) as f:
            d = json.load(f)
        if "confidenceScore" in d:
            mut_plddt = dict(zip(d.get("residueNumber", []), d["confidenceScore"]))

    if wt_plddt and mut_plddt:
        # Compare per-domain
        for dname, ds, de in domains:
            wt_scores = [wt_plddt.get(r, None) for r in range(ds, min(de, 453))]
            mut_scores = [mut_plddt.get(r, None) for r in range(ds, min(de, 400))]
            wt_scores = [s for s in wt_scores if s is not None]
            mut_scores = [s for s in mut_scores if s is not None]
            if wt_scores and mut_scores:
                print(f"  {dname:25s}  WT mean pLDDT: {np.mean(wt_scores):6.1f}  "
                      f"Mut mean pLDDT: {np.mean(mut_scores):.1f}")
        print()

        # Junction region
        print("  Junction region (mutant residues ~172–176):")
        for r in range(170, min(180, 400)):
            w = wt_plddt.get(r, None)
            m = mut_plddt.get(r, None)
            if w and m:
                print(f"    Residue {r}: WT pLDDT {w:.1f} → Mut pLDDT {m:.1f}  "
                      f"(Δ = {m - w:+.1f})")
    else:
        print("  (pLDDT data not available for both structures)\n")

    # 5. pTM (mutant only)
    if args.mut_confidence and os.path.exists(args.mut_confidence):
        with open(args.mut_confidence) as f:
            conf = json.load(f)
        print("== Mutant model quality")
        print(f"  pTM:      {conf.get('ptm', '?')}")
        print(f"  ipTM:     {conf.get('iptm', '?')}")
        print(f"  ranking:  {conf.get('ranking_score', '?')}")
        print()

    # 6. Quick summary
    print("== Summary")
    print(f"  WT → Δexon5 RMSD: {rmsd:.2f} Å over {len(align_mut_idx)} CA atoms")
    if rmsd < 1.0:
        print("  → Structures are nearly identical (small RMSD)")
    elif rmsd < 3.0:
        print("  → Moderate structural change (expected for domain deletion)")
    else:
        print("  → Large structural rearrangement")
    print()

    # Save data
    result = {
        "wt": args.wt, "mut": args.mut,
        "wt_residues": len(wt_res), "mut_residues": len(mut_res),
        "aligned_atoms": len(align_mut_idx),
        "overall_rmsd": round(rmsd, 2),
        "domain_rmsd": {},
    }
    out_path = os.path.join(outdir, "wt_vs_mutant_comparison.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"# Data saved to {out_path}")


if __name__ == "__main__":
    main()