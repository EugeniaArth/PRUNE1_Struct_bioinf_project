#!/usr/bin/env python3
"""Extract model-coordinate contacts from an AlphaFold 3 mmCIF ensemble.

The CIF model is the primary coordinate source for distances. AF3 summary JSONs
supply model scores; the job request records the submitted ion/ligand composition.
Works with normalized names (model_0.cif, summary_0.json) and original AF3 names.

Example, WT + Mg2+ + AQP:
  python3 analyze_af3_contacts.py --models-dir data/structures/PRUNE1_Mg_AQP_Comparison/mg_aqp

Example, Δexon5 mutant (map mutant positions after 174 to WT numbering):
  python3 analyze_af3_contacts.py --models-dir data/structures/PRUNE1_Mg_AQP_Comparison/mutant_mg_aqp \\
      --residue-offset-after 174 --residue-offset 53

Outputs, by default, go to <models-dir>/analysis/contacts/:
  predicted_contacts.json  nested contact records + input/model metadata
  predicted_contacts.tsv   one row per Mg–protein, Mg–ligand, or ligand–protein contact
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser


def model_index(path):
    m = re.search(r"(?:^|_)model_(\d+)\.cif$", path.name)
    if not m:
        raise ValueError(f"Cannot determine model index from {path.name}")
    return int(m.group(1))


def matching_summary(models_dir, model_path, idx):
    normalized = models_dir / f"summary_{idx}.json"
    if normalized.exists():
        return normalized
    m = re.match(r"(.+)_model_\d+\.cif$", model_path.name)
    if m:
        original = models_dir / f"{m.group(1)}_summary_confidences_{idx}.json"
        if original.exists():
            return original
    return None


def load_structure(path):
    return MMCIFParser(QUIET=True).get_structure(path.stem, str(path))[0]


def protein_chain(structure):
    candidates=[]
    for chain in structure:
        residues=[r for r in chain if r.id[0] == " " and r.resname != "HOH"]
        if len(residues) >= 30:
            candidates.append((chain,residues))
    if not candidates:
        raise ValueError("No polymer/protein chain found in the model")
    return max(candidates,key=lambda pair:len(pair[1]))


def atom_record(atom, distance, residue_offset_after=None, residue_offset=0):
    res=atom.get_parent(); n=int(res.id[1])
    mapped=n+residue_offset if residue_offset_after is not None and n>residue_offset_after else n
    return {"residue":res.resname,"residue_number_input":n,"residue_number_reference":mapped,
            "atom":atom.name,"element":atom.element.upper(),"distance_A":round(float(distance),3),
            "CIF_confidence_field":round(float(atom.bfactor),2)}


def analyze_one(path, summary_path, args, job_composition):
    idx=model_index(path)
    structure=load_structure(path)
    chain,residues=protein_chain(structure)
    protein_atoms=[a for r in residues for a in r if a.element.upper() not in ("H","D")]
    ligand_atoms=[(c.id,a) for c in structure for r in c if r.resname.upper()==args.ligand_resname.upper() for a in r]
    mg_atoms=[(c.id,a) for c in structure for r in c if r.resname.upper() in ("MG","MAG") for a in r]
    contacts=[]
    for chain_id,mg in mg_atoms:
        distances=[(float(np.linalg.norm(a.coord-mg.coord)),a) for a in protein_atoms]
        for d,a in distances:
            if a.element.upper() in ("O","N","S") and d<=args.mg_protein_cutoff:
                contacts.append({"model":idx,"interaction":"Mg-protein","ion_chain":chain_id,
                    "ion":"MG","ion_CIF_confidence_field":round(float(mg.bfactor),2),
                    **atom_record(a,d,args.residue_offset_after,args.residue_offset)})
        for ligand_chain,la in ligand_atoms:
            d=float(np.linalg.norm(la.coord-mg.coord))
            if la.element.upper() in ("O","N","S") and d<=args.mg_ligand_cutoff:
                contacts.append({"model":idx,"interaction":"Mg-ligand","ion_chain":chain_id,
                    "ion":"MG","ion_CIF_confidence_field":round(float(mg.bfactor),2),
                    "ligand":args.ligand_resname,"ligand_chain":ligand_chain,
                    "ligand_atom":la.name,"ligand_element":la.element.upper(),
                    "distance_A":round(d,3),"ligand_CIF_confidence_field":round(float(la.bfactor),2)})
    ligand_protein_pairs=[]
    for ligand_chain,la in ligand_atoms:
        for pa in protein_atoms:
            d=float(np.linalg.norm(la.coord-pa.coord))
            if d<=args.ligand_protein_cutoff:
                rec={"model":idx,"interaction":"ligand-protein","ligand":args.ligand_resname,
                     "ligand_chain":ligand_chain,"ligand_atom":la.name,"ligand_element":la.element.upper(),
                     "distance_A":round(d,3),"ligand_CIF_confidence_field":round(float(la.bfactor),2),
                     **atom_record(pa,d,args.residue_offset_after,args.residue_offset)}
                contacts.append(rec); ligand_protein_pairs.append(rec)

    summary={}
    if summary_path:
        with summary_path.open() as f: summary=json.load(f)
    per_model={"model":idx,"model_file":path.name,"summary_file":summary_path.name if summary_path else None,
        "protein_chain":chain.id,"protein_length_aa":len(residues),"mg_count":len(mg_atoms),
        "ligand_count":len(ligand_atoms),"pTM":summary.get("ptm"),"ipTM":summary.get("iptm"),
        "ranking_score":summary.get("ranking_score"),"contacts":contacts,
        "ligand_protein_contact_residues":sorted({f"{r['residue']}{r['residue_number_reference']}" for r in ligand_protein_pairs})}
    return per_model,contacts


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir",required=True,help="AF3 output folder with CIF models")
    ap.add_argument("--outdir",default=None,help="Output folder; default <models-dir>/analysis/contacts")
    ap.add_argument("--ligand-resname",default="AQP",help="Ligand residue name to inspect; default AQP")
    ap.add_argument("--mg-protein-cutoff",type=float,default=3.3)
    ap.add_argument("--mg-ligand-cutoff",type=float,default=3.2)
    ap.add_argument("--ligand-protein-cutoff",type=float,default=4.0)
    ap.add_argument("--residue-offset-after",type=int,default=None,
                    help="For variant numbering, add --residue-offset to residues above this input position")
    ap.add_argument("--residue-offset",type=int,default=0)
    args=ap.parse_args()
    models_dir=Path(args.models_dir).resolve()
    outdir=Path(args.outdir).resolve() if args.outdir else models_dir/"analysis"/"contacts"
    outdir.mkdir(parents=True,exist_ok=True)
    cif_files=sorted(models_dir.glob("model_*.cif"),key=model_index)
    if not cif_files: cif_files=sorted(models_dir.glob("*_model_*.cif"),key=model_index)
    if not cif_files: ap.error(f"No AF3 model CIFs found in {models_dir}")

    request_path=models_dir/"job_request.json"
    if not request_path.exists():
        candidates=sorted(models_dir.glob("*_job_request.json")); request_path=candidates[0] if candidates else None
    job_composition=None
    if request_path:
        req=json.load(open(request_path))
        job_composition={"job_name":req[0].get("name"),"protein_lengths_aa":[],"ions":[],"ligands":[]}
        for entry in req[0].get("sequences",[]):
            if "proteinChain" in entry:
                pc=entry["proteinChain"];job_composition["protein_lengths_aa"].append(len(pc.get("sequence","")))
            if "ion" in entry:job_composition["ions"].append(entry["ion"])
            if "ligand" in entry:job_composition["ligands"].append(entry["ligand"])

    model_results=[];flat_contacts=[]
    for path in cif_files:
        summary_path=matching_summary(models_dir,path,model_index(path))
        model_data,contacts=analyze_one(path,summary_path,args,job_composition)
        model_results.append(model_data);flat_contacts.extend(contacts)
    data={"input_directory":str(models_dir),"job_request_file":str(request_path) if request_path else None,
          "job_composition":job_composition,
          "distance_method":"Euclidean distances calculated from AF3 mmCIF atom coordinates.",
          "cutoffs_A":{"Mg-protein O/N/S":args.mg_protein_cutoff,
                       "Mg-ligand O/N/S":args.mg_ligand_cutoff,
                       "ligand-protein heavy atoms":args.ligand_protein_cutoff},
          "model_results":model_results}
    json_path=outdir/"predicted_contacts.json"
    json_path.write_text(json.dumps(data,indent=2))
    columns=["model","interaction","ion_chain","ion","ion_CIF_confidence_field",
             "ligand","ligand_chain","ligand_atom","ligand_element","ligand_CIF_confidence_field",
             "residue","residue_number_input","residue_number_reference","atom","element",
             "distance_A","CIF_confidence_field"]
    tsv_path=outdir/"predicted_contacts.tsv"
    with tsv_path.open("w") as f:
        f.write("\t".join(columns)+"\n")
        for row in flat_contacts:
            f.write("\t".join(str(row.get(k,"")) for k in columns)+"\n")
    print("Wrote",json_path)
    print("Wrote",tsv_path)
    print("Models analyzed:",len(model_results),"; contact rows:",len(flat_contacts))

if __name__=="__main__":main()
