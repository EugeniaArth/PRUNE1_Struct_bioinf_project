#!/usr/bin/env python3
"""Compare AF3 PRUNE1 apo, Mg2+-only, and Mg2+-plus-AQP predictions.

Each input directory must contain model_0.cif ... model_4.cif,
summary_0.json ... summary_4.json, and job_request.json.

Example:
  python3 compare_mg_conditions.py \
    --apo-dir ../data/structures/PRUNE1_Mg_AQP_Comparison/apo \
    --mg-dir ../data/structures/PRUNE1_Mg_AQP_Comparison/mg_only \
    --mg-aqp-dir ../data/structures/PRUNE1_Mg_AQP_Comparison/mg_aqp

Outputs are written to <apo-dir>/../analysis/.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

DOMAINS = {"DHH_20_172": (20, 172), "DHHA2_215_359": (215, 359),
           "C_tail_360_453": (360, 453)}


def load_model(path):
    return MMCIFParser(QUIET=True).get_structure(path.stem, str(path))[0]


def get_ca(chain):
    return {r.id[1]: r["CA"].coord.astype(float)
            for r in chain if r.id[0] == " " and "CA" in r}


def fit_dhh_to_apo(moving, fixed):
    ids = [r for r in range(20, 173) if r in moving and r in fixed]
    p = np.array([moving[r] for r in ids]); q = np.array([fixed[r] for r in ids])
    cp, cq = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p-cp).T @ (q-cq))
    correction = np.eye(3); correction[2, 2] = np.linalg.det(u @ vt)
    rot = u @ correction @ vt
    trans = cq - cp @ rot
    aligned = {k: v @ rot + trans for k, v in moving.items()}
    fit_rmsd = float(np.sqrt(np.mean(np.sum((np.array([aligned[r] for r in ids])-q)**2, axis=1))))
    return aligned, fit_rmsd


def contacts_for_model(path):
    structure = load_model(path)
    protein_chain = max((c for c in structure if sum(r.id[0] == " " for r in c) > 100),
                        key=lambda c: sum(r.id[0] == " " for r in c))
    protein = [a for a in protein_chain.get_atoms() if a.element.upper() not in ("H", "D")]
    ligand_atoms = [(c.id, a) for c in structure for r in c if r.resname == "AQP" for a in r]
    mg_atoms = [(c.id, a) for c in structure for r in c if r.resname.upper() == "MG" for a in r]
    result = {"protein_chain": protein_chain, "protein_atoms": protein,
              "ligand_atoms": ligand_atoms, "mg_atoms": mg_atoms,
              "protein_chain_id": protein_chain.id}
    return result


def contact_details(data, model_idx):
    protein = data["protein_atoms"]
    lig = data["ligand_atoms"]
    mgs = data["mg_atoms"]
    result = {"model": model_idx, "mg_sites": [], "aqp_protein_residues_le_4A": [],
              "aqp_protein_atom_pairs_le_4A": 0}

    for ion_chain, mg in mgs:
        donor_dist = []
        all_dist = []
        for a in protein:
            d = float(np.linalg.norm(a.coord-mg.coord))
            all_dist.append((d, a))
            if a.element.upper() in ("O", "N", "S") and d <= 3.3:
                donor_dist.append((d, a))
        aqp_dist = []
        for lig_chain, la in lig:
            d = float(np.linalg.norm(la.coord-mg.coord))
            if la.element.upper() in ("O", "N", "S") and d <= 3.2:
                aqp_dist.append((d, la))
        nearest = min(all_dist, key=lambda x: x[0]) if all_dist else (None, None)
        result["mg_sites"].append({
            "ion_chain": ion_chain,
            "cif_confidence_field": round(float(mg.bfactor), 2),
            "closest_protein": None if nearest[1] is None else {
                "residue": nearest[1].get_parent().resname+str(nearest[1].get_parent().id[1]),
                "atom": nearest[1].name, "element": nearest[1].element,
                "distance_A": round(nearest[0], 3)},
            "protein_donors_le_3_3A": [
                {"residue": a.get_parent().resname+str(a.get_parent().id[1]),
                 "atom": a.name, "element": a.element, "distance_A": round(d, 3)}
                for d,a in sorted(donor_dist,key=lambda x:x[0])],
            "AQP_donors_le_3_2A": [
                {"atom": a.name, "element": a.element, "distance_A": round(d, 3)}
                for d,a in sorted(aqp_dist,key=lambda x:x[0])],
        })

    pair_count = 0; residues = set()
    for _, la in lig:
        for pa in protein:
            if np.linalg.norm(la.coord-pa.coord) <= 4.0:
                pair_count += 1
                r=pa.get_parent(); residues.add((r.resname,r.id[1]))
    result["aqp_protein_atom_pairs_le_4A"] = pair_count
    result["aqp_protein_residues_le_4A"] = [f"{n}{i}" for n,i in sorted(residues,key=lambda x:x[1])]
    result["aqp_mean_cif_confidence_field"] = (round(float(np.mean([a.bfactor for _,a in lig])),2) if lig else None)
    result["aqp_atom_count"] = len(lig)
    result["mg_count"] = len(mgs)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apo-dir',required=True)
    ap.add_argument('--mg-dir',required=True)
    ap.add_argument('--mg-aqp-dir',required=True)
    ap.add_argument('--reference-pdb',default=None,help='WT AF2 PDB for context; defaults to Project/data/structures/AF-Q86TP1-F1-model_v6.pdb')
    ap.add_argument('--outdir',default=None)
    args=ap.parse_args()
    dirs={"apo":Path(args.apo_dir).resolve(),"mg_only":Path(args.mg_dir).resolve(),"mg_aqp":Path(args.mg_aqp_dir).resolve()}
    project=Path(__file__).resolve().parent.parent
    ref=Path(args.reference_pdb).resolve() if args.reference_pdb else project/'data/structures/AF-Q86TP1-F1-model_v6.pdb'
    out=Path(args.outdir).resolve() if args.outdir else dirs['apo'].parent/'analysis'
    out.mkdir(parents=True,exist_ok=True)

    parser=MMCIFParser(QUIET=True)
    apo0=parser.get_structure('apo0',str(dirs['apo']/'model_0.cif'))[0]['A']
    apo_ca=get_ca(apo0)
    records=[]; contacts={}; all_scores=[]; rmsd_rows=[]
    for condition,directory in dirs.items():
        for i in range(5):
            cif=directory/f'model_{i}.cif'
            summary=json.load(open(directory/f'summary_{i}.json'))
            structure=load_model(cif)
            chain=max((c for c in structure if sum(r.id[0]==' ' for r in c)>100),
                      key=lambda c:sum(r.id[0]==' ' for r in c))
            coords=get_ca(chain)
            plddt={label:float(np.mean([chain[r]['CA'].bfactor for r in range(lo,hi+1) if r in chain and 'CA' in chain[r]])) for label,(lo,hi) in DOMAINS.items()}
            row={"condition":condition,"model":i,"ptm":summary.get('ptm'),"iptm":summary.get('iptm'),"ranking_score":summary.get('ranking_score'),"clash_flag":summary.get('has_clash'),"mean_CA_confidence_DHH":round(plddt['DHH_20_172'],2),"mean_CA_confidence_DHHA2":round(plddt['DHHA2_215_359'],2),"mean_CA_confidence_C_tail":round(plddt['C_tail_360_453'],2)}
            records.append(row)
            c=contact_details(contacts_for_model(cif),i); c['condition']=condition; contacts[(condition,i)]=c
            aligned,fitr=fit_dhh_to_apo(coords,apo_ca)
            for label,(lo,hi) in DOMAINS.items():
                ids=[r for r in range(lo,hi+1) if r in aligned and r in apo_ca]
                value=float(np.sqrt(np.mean(np.sum((np.array([aligned[r] for r in ids])-np.array([apo_ca[r] for r in ids]))**2,axis=1))))
                rmsd_rows.append({"condition":condition,"model":i,"fit_region":"DHH 20-172","fit_rmsd_A":round(fitr,3),"region":label,"n_CA":len(ids),"rmsd_vs_apo_model0_A":round(value,3)})

    # Save metrics tables
    metrics_path=out/'condition_metrics.tsv'
    cols=list(records[0])
    with metrics_path.open('w') as f:
        f.write('\t'.join(cols)+'\n')
        for r in records: f.write('\t'.join(str(r[c]) for c in cols)+'\n')
    rmsd_path=out/'domain_rmsd_vs_apo.tsv'
    cols=list(rmsd_rows[0])
    with rmsd_path.open('w') as f:
        f.write('\t'.join(cols)+'\n')
        for r in rmsd_rows: f.write('\t'.join(str(r[c]) for c in cols)+'\n')
    contact_path=out/'ligand_and_mg_contacts.json'
    contact_path.write_text(json.dumps({f'{c}_model{i}':v for (c,i),v in contacts.items()},indent=2))

    # Frequency of AQP-contacted residues across its five models
    freq=Counter()
    for i in range(5):
        freq.update(contacts[('mg_aqp',i)]['aqp_protein_residues_le_4A'])
    recurrent=[{"residue":res,"models_contacted":n} for res,n in freq.most_common()]
    conditions_summary={}
    for cond in dirs:
        rr=[r for r in records if r['condition']==cond]
        conditions_summary[cond]={
            "n_models":len(rr),
            "mean_pTM":round(float(np.mean([r['ptm'] for r in rr])),3),
            "pTM_range":[round(float(min(r['ptm'] for r in rr)),3),round(float(max(r['ptm'] for r in rr)),3)],
            "mean_DHH_CA_confidence":round(float(np.mean([r['mean_CA_confidence_DHH'] for r in rr])),1),
            "mean_DHHA2_CA_confidence":round(float(np.mean([r['mean_CA_confidence_DHHA2'] for r in rr])),1),
            "mean_C_tail_CA_confidence":round(float(np.mean([r['mean_CA_confidence_C_tail'] for r in rr])),1),
        }
    result={"conditions":conditions_summary,"AQP_protein_contact_residue_frequency_le_4A":recurrent,
            "limits":["AF3 jobs use automatically selected seeds; ensemble comparisons are unpaired.",
            "Different input conditions are predictions, not experimental apo/holo structures.",
            "Large RMSD in DHHA2/C-tail can reflect sampling and lower local confidence as well as ligand-associated rearrangement; it is not proof of a ligand-induced conformational change.",
            "Mg and AQP contact geometries are predicted and should be experimentally validated."]}
    summary_path=out/'comparison_summary.json'; summary_path.write_text(json.dumps(result,indent=2))

    # Plot pTM ensembles and apo-aligned domain RMSDs.
    colors={'apo':'#6b7280','mg_only':'#156082','mg_aqp':'#E97132'}
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    for x,cond in enumerate(dirs):
        vals=[r['ptm'] for r in records if r['condition']==cond]
        axs[0].scatter([x]*len(vals),vals,color=colors[cond],s=45,zorder=3)
        axs[0].plot([x-.16,x+.16],[np.mean(vals)]*2,color=colors[cond],lw=3)
    axs[0].set_xticks(range(3),['apo','Mg²⁺','Mg²⁺ + AQP']); axs[0].set_ylabel('AF3 pTM'); axs[0].set_title('Model confidence output'); axs[0].grid(axis='y',alpha=.25)
    for x,cond in enumerate(['mg_only','mg_aqp'],start=1):
        for j,region in enumerate(DOMAINS):
            vals=[r['rmsd_vs_apo_model0_A'] for r in rmsd_rows if r['condition']==cond and r['region']==region]
            offset=(j-1)*.18
            axs[1].scatter([x+offset]*len(vals),vals,color=colors[cond],marker=['o','s','^'][j],alpha=.75)
    axs[1].set_xticks([1,2],['Mg²⁺','Mg²⁺ + AQP']); axs[1].set_ylabel('Cα RMSD vs apo model 0 (Å)\nafter DHH alignment'); axs[1].set_title('Domain-level cross-condition comparison'); axs[1].grid(axis='y',alpha=.25)
    axs[1].text(.02,.98,'DHH: circles  |  DHHA2: squares  |  C-tail: triangles',transform=axs[1].transAxes,va='top',fontsize=8)
    fig.suptitle('PRUNE1 AF3 condition comparison (automatically sampled seeds)')
    fig.tight_layout()
    fig_path=out/'condition_comparison.png'; fig.savefig(fig_path,dpi=200,bbox_inches='tight'); plt.close(fig)

    print('Wrote',metrics_path); print('Wrote',rmsd_path); print('Wrote',contact_path); print('Wrote',summary_path); print('Wrote',fig_path)
    print('Recurring AQP contacts in all five models:',[r['residue'] for r in recurrent if r['models_contacted']==5])

if __name__=='__main__': main()
