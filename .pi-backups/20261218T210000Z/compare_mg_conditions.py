#!/usr/bin/env python3
"""Compare AF3 PRUNE1 apo, Mg2+, Mg2+-AQP, and Δexon5 Mg2+-AQP ensembles.

Each input directory contains model_0.cif ... model_4.cif, summary_0.json ...
summary_4.json, and job_request.json. Mutant residues are mapped to WT
coordinates after the in-frame Δexon5 deletion (WT residues 174-226 absent).

Example:
  python3 compare_mg_conditions.py \
    --apo-dir ../data/structures/PRUNE1_Mg_AQP_Comparison/apo \
    --mg-dir ../data/structures/PRUNE1_Mg_AQP_Comparison/mg_only \
    --mg-aqp-dir ../data/structures/PRUNE1_Mg_AQP_Comparison/mg_aqp \
    --mutant-mg-aqp-dir ../data/structures/PRUNE1_Mg_AQP_Comparison/mutant_mg_aqp

Writes one TSV, one JSON, and one PNG into the selected output folder.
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
    "DHHA2_surviving": (174, 306, 227, 359),
    "C_tail": (307, 400, 360, 453),
}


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


def fit_dhh_to_reference(moving, fixed):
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


def region_comparisons(aligned, confidence_chain, reference_ca, regions):
    scores = {}
    for label, (input_lo, input_hi, ref_lo, ref_hi) in regions.items():
        in_ids = list(range(input_lo, input_hi+1))
        ref_ids = list(range(ref_lo, ref_hi+1))
        pairs = [(a,b) for a,b in zip(in_ids,ref_ids)
                 if a in aligned and b in reference_ca and a in confidence_chain and "CA" in confidence_chain[a]]
        aa = [a for a,b in pairs]; bb = [b for a,b in pairs]
        xyz = np.array([aligned[a] for a in aa]); target = np.array([reference_ca[b] for b in bb])
        rmsd = float(np.sqrt(np.mean(np.sum((xyz-target)**2,axis=1))))
        conf = float(np.mean([confidence_chain[a]["CA"].bfactor for a in aa]))
        scores[label] = {"n_CA":len(pairs),"rmsd_A":round(rmsd,3),"mean_CA_confidence":round(conf,2),
                         "input_residue_range":f"{input_lo}-{input_hi}","WT_equivalent_range":f"{ref_lo}-{ref_hi}"}
    return scores


def contact_details(structure, chain, model_idx, condition, is_mutant):
    protein=[a for a in chain.get_atoms() if a.element.upper() not in ("H","D")]
    ligand=[a for c in structure for r in c if r.resname.upper()=="AQP" for a in r]
    ions=[(c.id,a) for c in structure for r in c if r.resname.upper()=="MG" for a in r]
    result={"condition":condition,"model":model_idx,"mg_sites":[],"aqp_protein_atom_pairs_le_4A":0,
            "aqp_contact_residues_input_numbering":[],"aqp_contact_residues_WT_equivalent":[],
            "aqp_mean_cif_confidence_field":round(float(np.mean([a.bfactor for a in ligand])),2) if ligand else None,
            "aqp_atom_count":len(ligand),"mg_count":len(ions)}
    def wt_residue(n):
        return n if (not is_mutant or n<=173) else n+53
    for chain_id,mg in ions:
        all_dist=[(float(np.linalg.norm(a.coord-mg.coord)),a) for a in protein]
        donors=[(d,a) for d,a in all_dist if a.element.upper() in ("O","N","S") and d<=3.3]
        aqp_donors=[]
        for a in ligand:
            d=float(np.linalg.norm(a.coord-mg.coord))
            if a.element.upper() in ("O","N","S") and d<=3.2:
                aqp_donors.append({"atom":a.name,"element":a.element.upper(),"distance_A":round(d,3)})
        nearest,a0=min(all_dist,key=lambda x:x[0]) if all_dist else (None,None)
        result["mg_sites"].append({"ion_chain":chain_id,"cif_confidence_field":round(float(mg.bfactor),2),
            "closest_protein":None if a0 is None else {"residue":a0.get_parent().resname+str(a0.get_parent().id[1]),
                "atom":a0.name,"element":a0.element.upper(),"distance_A":round(nearest,3)},
            "protein_donors_le_3_3A":[{"residue":a.get_parent().resname+str(a.get_parent().id[1]),
                "atom":a.name,"element":a.element.upper(),"distance_A":round(d,3)} for d,a in sorted(donors,key=lambda x:x[0])],
            "AQP_donors_le_3_2A":aqp_donors})
    pairs=0; residues=set()
    for la in ligand:
        for pa in protein:
            if np.linalg.norm(la.coord-pa.coord)<=4.0:
                pairs+=1; rr=pa.get_parent(); residues.add((rr.resname,rr.id[1]))
    ordered=sorted(residues,key=lambda x:x[1])
    result["aqp_protein_atom_pairs_le_4A"]=pairs
    result["aqp_contact_residues_input_numbering"]=[f"{n}{i}" for n,i in ordered]
    result["aqp_contact_residues_WT_equivalent"]=[f"{n}{wt_residue(i)}" for n,i in ordered]
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apo-dir',required=True); ap.add_argument('--mg-dir',required=True)
    ap.add_argument('--mg-aqp-dir',required=True); ap.add_argument('--mutant-mg-aqp-dir',required=True)
    ap.add_argument('--outdir',default=None)
    args=ap.parse_args()
    dirs={"apo":Path(args.apo_dir).resolve(),"mg_only":Path(args.mg_dir).resolve(),
          "mg_aqp":Path(args.mg_aqp_dir).resolve(),"mutant_mg_aqp":Path(args.mutant_mg_aqp_dir).resolve()}
    mutant={k:k=="mutant_mg_aqp" for k in dirs}
    output=Path(args.outdir).resolve() if args.outdir else dirs['apo'].parent/'analysis_with_mutant_matched'
    output.mkdir(parents=True,exist_ok=True)

    apo_structure=load_model(dirs['apo']/'model_0.cif')
    apo_chain=protein_chain(apo_structure); apo_ca=get_ca(apo_chain)
    wt_aqp_structure=load_model(dirs['mg_aqp']/'model_0.cif')
    wt_aqp_chain=protein_chain(wt_aqp_structure); wt_aqp_ca=get_ca(wt_aqp_chain)
    records=[]; contacts=[]
    for condition,folder in dirs.items():
        regions=MUTANT_REGIONS if mutant[condition] else WT_REGIONS
        for i in range(5):
            structure=load_model(folder/f'model_{i}.cif'); chain=protein_chain(structure)
            coords=get_ca(chain); aligned,fit_rmsd=fit_dhh_to_reference(coords,apo_ca)
            region_data=region_comparisons(aligned,chain,apo_ca,regions)
            matched_region_data=None
            if mutant[condition]:
                mutant_aligned,matched_fit=fit_dhh_to_reference(coords,wt_aqp_ca)
                matched_region_data=region_comparisons(mutant_aligned,chain,wt_aqp_ca,regions)
            summary=json.load(open(folder/f'summary_{i}.json'))
            dhha_label='DHHA2_surviving' if mutant[condition] else 'DHHA2'
            records.append({"condition":condition,"model":i,"protein_length_aa":len(coords),
                "pTM":summary.get('ptm'),"ipTM":summary.get('iptm'),"ranking_score":summary.get('ranking_score'),
                "DHH_fit_RMSD_A":round(fit_rmsd,3),
                "DHH_RMSD_vs_apo_A":region_data['DHH']['rmsd_A'],
                "DHHA2_or_surviving_RMSD_vs_apo_A":region_data[dhha_label]['rmsd_A'],
                "C_tail_RMSD_vs_apo_A":region_data['C_tail']['rmsd_A'],
                "DHH_RMSD_vs_WT_Mg_AQP_A":matched_region_data['DHH']['rmsd_A'] if matched_region_data else None,
                "DHHA2_RMSD_vs_WT_Mg_AQP_A":matched_region_data['DHHA2_surviving']['rmsd_A'] if matched_region_data else None,
                "C_tail_RMSD_vs_WT_Mg_AQP_A":matched_region_data['C_tail']['rmsd_A'] if matched_region_data else None,
                "mean_CA_confidence_DHH":region_data['DHH']['mean_CA_confidence'],
                "mean_CA_confidence_DHHA2_or_surviving":region_data[dhha_label]['mean_CA_confidence'],
                "mean_CA_confidence_C_tail":region_data['C_tail']['mean_CA_confidence'],
                "residue_mapping":("mutant174-306=WT227-359; mutant307-400=WT360-453" if mutant[condition] else "same numbering as WT")})
            contacts.append(contact_details(structure,chain,i,condition,mutant[condition]))

    recurrence={}
    for condition in ('mg_aqp','mutant_mg_aqp'):
        counts=Counter()
        for c in contacts:
            if c['condition']==condition: counts.update(c['aqp_contact_residues_WT_equivalent'])
        recurrence[condition]=[{"residue_WT_equivalent":r,"n_models":n} for r,n in counts.most_common()]
    stats={}
    for condition in dirs:
        rr=[r for r in records if r['condition']==condition]
        stats[condition]={"n_models":len(rr),"protein_length_aa":rr[0]['protein_length_aa'],
            "mean_pTM":round(float(np.mean([r['pTM'] for r in rr])),3),
            "pTM_range":[round(float(min(r['pTM'] for r in rr)),3),round(float(max(r['pTM'] for r in rr)),3)],
            "mean_DHH_confidence":round(float(np.mean([r['mean_CA_confidence_DHH'] for r in rr])),1),
            "mean_DHHA2_confidence":round(float(np.mean([r['mean_CA_confidence_DHHA2_or_surviving'] for r in rr])),1),
            "mean_Ctail_confidence":round(float(np.mean([r['mean_CA_confidence_C_tail'] for r in rr])),1),
            "mean_DHH_RMSD_vs_apo_A":round(float(np.mean([r['DHH_RMSD_vs_apo_A'] for r in rr])),2),
            "mean_DHHA2_RMSD_vs_apo_A":round(float(np.mean([r['DHHA2_or_surviving_RMSD_vs_apo_A'] for r in rr])),2),
            "mean_Ctail_RMSD_vs_apo_A":round(float(np.mean([r['C_tail_RMSD_vs_apo_A'] for r in rr])),2)}
        if condition == 'mutant_mg_aqp':
            stats[condition]['mean_RMSD_vs_matched_WT_Mg_AQP_model0_A']={
                'DHH':round(float(np.mean([r['DHH_RMSD_vs_WT_Mg_AQP_A'] for r in rr])),2),
                'DHHA2_surviving':round(float(np.mean([r['DHHA2_RMSD_vs_WT_Mg_AQP_A'] for r in rr])),2),
                'C_tail':round(float(np.mean([r['C_tail_RMSD_vs_WT_Mg_AQP_A'] for r in rr])),2)}
    result={
        "condition_summaries":stats,
        "per_model_metrics":records,
        "contacts_per_model":contacts,
        "AQP_contact_residue_recurrence_WT_equivalent_numbering":recurrence,
        "method":"Each AF3 model was Kabsch-fitted to apo model 0 on DHH Cα residues 20-172. For Δexon5, surviving mutant residues 174-306 map to WT 227-359 and 307-400 map to WT 360-453.",
        "matched_mutant_reference":"Mutant Mg+AQP models were additionally fitted to WT Mg+AQP model 0 on DHH residues 20-172 to compare the same ligand condition across sequences.",
        "limitations":[
            "AF3 seeds are automatic and the five-model ensembles are unpaired.",
            "Large mutant DHHA2/C-tail RMSDs are predictions, not proof of an experimentally induced change.",
            "The C-terminal tail is low-confidence/disordered; tail RMSDs should be interpreted cautiously.",
            "The mutant Mg+AQP model has substantially lower pTM than the WT conditions, limiting confidence in its global arrangement.",
            "Metal/substrate coordination and the proposed AQP contact surface require experimental validation."
        ]
    }

    # One combined TSV: per-condition/per-model scores, local confidence and mapped regional RMSD.
    tsv=output/'condition_comparison.tsv'; cols=list(records[0])
    with tsv.open('w') as f:
        f.write('\t'.join(cols)+'\n')
        for row in records: f.write('\t'.join(str(row[k]) for k in cols)+'\n')
    jsonpath=output/'condition_comparison.json'; jsonpath.write_text(json.dumps(result,indent=2))

    colors={'apo':'#6b7280','mg_only':'#156082','mg_aqp':'#E97132','mutant_mg_aqp':'#7B2CBF'}
    labels={'apo':'WT apo','mg_only':'WT + Mg²⁺','mg_aqp':'WT + Mg²⁺ + AQP','mutant_mg_aqp':'Δexon5 + Mg²⁺ + AQP'}
    order=list(dirs)
    fig,axs=plt.subplots(1,2,figsize=(15,5.5))
    for x,cond in enumerate(order):
        vals=[r['pTM'] for r in records if r['condition']==cond]
        axs[0].scatter([x]*len(vals),vals,color=colors[cond],s=42,zorder=3)
        axs[0].plot([x-.18,x+.18],[np.mean(vals)]*2,color=colors[cond],lw=3)
    axs[0].set_xticks(range(4),[labels[c] for c in order],rotation=20,ha='right')
    axs[0].set_ylabel('AF3 pTM'); axs[0].set_title('Model-confidence output (five models per input)'); axs[0].grid(axis='y',alpha=.25)
    markers={'DHH':'o','DHHA2/surviving':'s','C-tail':'^'}
    for x,cond in enumerate(order[1:],start=1):
        for j,(domain,marker) in enumerate(markers.items()):
            if cond == 'mutant_mg_aqp':
                key={'DHH':'DHH_RMSD_vs_WT_Mg_AQP_A','DHHA2/surviving':'DHHA2_RMSD_vs_WT_Mg_AQP_A','C-tail':'C_tail_RMSD_vs_WT_Mg_AQP_A'}[domain]
            else:
                key={'DHH':'DHH_RMSD_vs_apo_A','DHHA2/surviving':'DHHA2_or_surviving_RMSD_vs_apo_A','C-tail':'C_tail_RMSD_vs_apo_A'}[domain]
            vals=[r[key] for r in records if r['condition']==cond and r[key] is not None]
            axs[1].scatter([x+(j-1)*.15]*len(vals),vals,color=colors[cond],marker=marker,alpha=.78,s=38)
    axs[1].set_xticks(range(1,4),[labels[c] for c in order[1:]],rotation=20,ha='right')
    axs[1].set_ylabel('Cα RMSD vs reference (Å) after DHH alignment')
    axs[1].set_title('WT Mg conditions vs apo; mutant vs WT Mg+AQP (matched input)')
    axs[1].text(.02,.98,'DHH: circles  |  DHHA2: squares  |  C-tail: triangles',transform=axs[1].transAxes,va='top',fontsize=8)
    axs[1].grid(axis='y',alpha=.25)
    fig.suptitle('PRUNE1 AF3 ensemble comparison (automatic seeds; unpaired models)')
    fig.tight_layout()
    png=output/'condition_comparison.png'; fig.savefig(png,dpi=200,bbox_inches='tight'); plt.close(fig)
    print('Wrote',tsv); print('Wrote',jsonpath); print('Wrote',png)
    for c,v in stats.items(): print(c,v)

if __name__=='__main__': main()
