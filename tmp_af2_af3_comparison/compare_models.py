#!/usr/bin/env python3
"""Temporary AF2–AF3 PRUNE1 WT structure comparison.

AF3 models are aligned to AF2 on the DHH domain (residues 20–172).
This is a cross-version structural comparison, not an apo/holo causal test.
Outputs stay in this temporary folder.
"""
from pathlib import Path
import json
import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
AF2_PATH = PROJECT / "data/structures/AF-Q86TP1-F1-model_v6.pdb"
CONDITIONS = {
    "apo": PROJECT / "data/structures/PRUNE1_Mg_AQP_Comparison/apo",
    "mg_only": PROJECT / "data/structures/PRUNE1_Mg_AQP_Comparison/mg_only",
    "mg_aqp": PROJECT / "data/structures/PRUNE1_Mg_AQP_Comparison/mg_aqp",
}
REGIONS = {
    "DHH_20_172": (20, 172),
    "DHHA2_215_359": (215, 359),
    "C_tail_360_453": (360, 453),
}


def chain_and_ca(path, cif=False):
    parser = MMCIFParser(QUIET=True) if cif else PDBParser(QUIET=True)
    model = parser.get_structure(path.stem, str(path))[0]
    chain = model["A"]
    ca = {r.id[1]: r["CA"].coord.astype(float) for r in chain
          if r.id[0] == " " and "CA" in r}
    confidence = {r.id[1]: float(r["CA"].bfactor) for r in chain
                  if r.id[0] == " " and "CA" in r}
    return ca, confidence


def fit_kabsch(moving, fixed):
    cm, cf = moving.mean(axis=0), fixed.mean(axis=0)
    x, y = moving-cm, fixed-cf
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    rot = u @ correction @ vt
    trans = cf - cm @ rot
    fitted = moving @ rot + trans
    rmsd = np.sqrt(np.mean(np.sum((fitted-fixed)**2, axis=1)))
    return rot, trans, float(rmsd)


def main():
    af2_ca, af2_conf = chain_and_ca(AF2_PATH)
    rows=[]
    model_summaries=[]
    for condition, folder in CONDITIONS.items():
        for i in range(5):
            path=folder/f"model_{i}.cif"
            af3_ca, af3_conf=chain_and_ca(path,cif=True)
            fit_ids=[r for r in range(20,173) if r in af2_ca and r in af3_ca]
            moving=np.array([af3_ca[r] for r in fit_ids])
            fixed=np.array([af2_ca[r] for r in fit_ids])
            rot,trans,fit_rmsd=fit_kabsch(moving,fixed)
            aligned={r:xyz@rot+trans for r,xyz in af3_ca.items()}
            summary=json.load(open(folder/f"summary_{i}.json"))
            region_result={}
            for label,(lo,hi) in REGIONS.items():
                ids=[r for r in range(lo,hi+1) if r in aligned and r in af2_ca]
                af3xyz=np.array([aligned[r] for r in ids])
                af2xyz=np.array([af2_ca[r] for r in ids])
                rmsd=float(np.sqrt(np.mean(np.sum((af3xyz-af2xyz)**2,axis=1))))
                af3_conf_mean=float(np.mean([af3_conf[r] for r in ids]))
                af2_conf_mean=float(np.mean([af2_conf[r] for r in ids]))
                region_result[label]={"n_CA":len(ids),"rmsd_A":round(rmsd,3),
                                      "AF2_mean_CA_confidence":round(af2_conf_mean,2),
                                      "AF3_mean_CA_confidence":round(af3_conf_mean,2)}
                rows.append({"condition":condition,"model":i,"fit_region":"DHH 20-172",
                             "fit_RMSD_A":round(fit_rmsd,3),"region":label,"n_CA":len(ids),
                             "RMSD_A":round(rmsd,3),"AF2_mean_CA_confidence":round(af2_conf_mean,2),
                             "AF3_mean_CA_confidence":round(af3_conf_mean,2),"pTM":summary.get("ptm")})
            model_summaries.append({"condition":condition,"model":i,"pTM":summary.get("ptm"),
                                    "iptm":summary.get("iptm"),"DHH_fit_RMSD_A":round(fit_rmsd,3),
                                    "regions":region_result})
    out_tsv=HERE/"af2_af3_domain_comparison.tsv"
    fields=list(rows[0])
    with out_tsv.open('w') as f:
        f.write('\t'.join(fields)+'\n')
        for row in rows: f.write('\t'.join(str(row[k]) for k in fields)+'\n')
    out_json=HERE/"af2_af3_domain_comparison.json"
    out_json.write_text(json.dumps({
        "reference":"AF-Q86TP1-F1-model_v6.pdb (AF2 WT)",
        "alignment":"AF3 chains fitted to AF2 using Cα atoms in residues 20–172 (DHH)",
        "domains":REGIONS,
        "models":model_summaries,
        "interpretation_limit":"AF2 versus AF3 is a cross-version comparison. Differences are not attributable specifically to Mg²⁺ or AQP; compare the AF3 conditions to the AF3 apo control for that question. C-terminal values are especially sensitive to disorder and model uncertainty."
    },indent=2))
    print('Wrote',out_tsv)
    print('Wrote',out_json)
    print('AF2 reference DHH domain fitted; per-condition/per-model RMSDs are in the TSV.')

if __name__=='__main__': main()
