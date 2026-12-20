#!/usr/bin/env python3
"""protein_localisation.py — map variant-affected residues onto protein domains.

Input:  gene symbol + UniProt accession + variant HGVS + JSON from classify_variant.py
Output: tab-separated tables with:
        - domain annotations (fetched from InterPro)
        - residue-level pLDDT (from AlphaFold confidence JSON)
        - overlap of affected region with domains / linkers / active sites

Usage:
    python3 scripts/protein_localisation.py \\
        --gene PRUNE1 --uniprot Q86TP1 \\
        --variant c.521-2A>G \\
        --classify-json data/variant_c.521_2A_gt_G.json \\
        --cdna-fasta data/PRUNE1_cdna.fasta \\
        --outdir data
"""

import argparse
import datetime
import difflib
import json
import os
import re
import sys
from pathlib import Path

import requests
from Bio.Seq import Seq

ACCESS = datetime.date.today().isoformat()
S = requests.Session()
S.headers.update({"Accept": "application/json"})


def get(url, **params):
    for _ in range(4):
        try:
            r = S.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
    return None


def read_fasta_sequence(path):
    """Read a single FASTA sequence, ignoring its header and line wrapping."""
    with open(path, encoding="utf-8") as handle:
        return "".join(line.strip() for line in handle if line.strip() and not line.startswith(">"))


def fetch_cdna_sequence(transcript_id):
    """Fetch transcript cDNA from Ensembl REST as a fallback input."""
    url=f"https://rest.ensembl.org/sequence/id/{transcript_id}"
    try:
        response=S.get(url,params={"type":"cdna"},headers={"Accept":"text/plain"},timeout=90)
        if response.status_code==200:
            return "".join(line.strip() for line in response.text.splitlines() if line.strip() and not line.startswith(">"))
    except requests.RequestException:
        pass
    return None


def exact_inframe_skip_mapping(classify_data, consequence, cdna_sequence):
    """Translate the skipped-CDS product and align it to the reference protein.

    This handles exon boundaries that split codons, which cannot be mapped to
    protein coordinates by dividing c. coordinates by three alone.
    """
    geo=classify_data["transcript_geometry"]
    cds_start=int(geo["cds_start"])
    cds_end=int(geo["cds_end"])
    cds=cdna_sequence[cds_start-1:cds_end]
    if len(cds)!=int(geo["cds_len"]):
        raise ValueError(f"cDNA/CDS length mismatch: extracted {len(cds)}, expected {geo['cds_len']}")
    ref_protein=str(Seq(cds).translate(to_stop=True))
    # Parse c.<start>–c.<end> from the HGVS coding interval.
    numbers=[int(n) for n in re.findall(r"\d+",consequence["skipped_region_c"])]
    if len(numbers)<2:
        raise ValueError(f"Cannot parse coding interval: {consequence['skipped_region_c']}")
    c_start,c_end=numbers[0],numbers[-1]
    mutant_cds=cds[:c_start-1]+cds[c_end:]
    mutant_protein=str(Seq(mutant_cds).translate(to_stop=True))
    prefix=0
    while prefix<min(len(ref_protein),len(mutant_protein)) and ref_protein[prefix]==mutant_protein[prefix]:
        prefix+=1
    suffix=0
    max_suffix=min(len(ref_protein)-prefix,len(mutant_protein)-prefix)
    while suffix<max_suffix and ref_protein[len(ref_protein)-1-suffix]==mutant_protein[len(mutant_protein)-1-suffix]:
        suffix+=1
    ref_changed=ref_protein[prefix:len(ref_protein)-suffix if suffix else len(ref_protein)]
    mut_changed=mutant_protein[prefix:len(mutant_protein)-suffix if suffix else len(mutant_protein)]
    return {
        "reference_protein_length_aa":len(ref_protein),
        "predicted_splice_product_length_aa":len(mutant_protein),
        "reference_changed_start":prefix+1 if ref_changed else None,
        "reference_changed_end":len(ref_protein)-suffix if ref_changed else None,
        "reference_changed_sequence":ref_changed,
        "mutant_junction_sequence":mut_changed,
        "deleted_residue_count":len(ref_changed) if not mut_changed else None,
        "mapping_method":"translate exon-skipped CDS, then identify the differing reference segment",
    }


# ──────────────────────────────────────────────── Fetch domain annotations
def fetch_domains(uniprot):
    """Fetch InterPro domain annotations for a UniProt accession.

    Returns a list of dicts: {accession, name, type, start, end}.
    """
    url = f"https://www.ebi.ac.uk/interpro/api/entry/all/protein/uniprot/{uniprot}/"
    data = get(url, page_size=100)
    if not data:
        return []

    domains = []
    for result in data.get("results", []):
        meta = result.get("metadata", {})
        acc = meta.get("accession", "?")
        name = meta.get("name", "?")
        domain_type = meta.get("type", "?")
        integrated = meta.get("integrated")

        for prot in result.get("proteins", []):
            for loc in prot.get("entry_protein_locations", []):
                for frag in loc.get("fragments", []):
                    start = frag.get("start")
                    end = frag.get("end")
                    if start and end:
                        domains.append({
                            "accession": acc,
                            "name": name,
                            "type": domain_type,
                            "integrated": integrated,
                            "start": start,
                            "end": end,
                            "source": "InterPro",
                        })
    return domains


# ────────────────────────────────────────────── Load AlphaFold confidence
def fetch_alphafold_plddt(uniprot):
    """Fetch AlphaFold confidence JSON from the EBI API.

    Returns {residue: score} dict, or None if unavailable.
    """
    url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
    try:
        meta = S.get(url, timeout=90).json()
        if meta and len(meta) > 0:
            conf_url = meta[0].get("confidenceUrl")
            if conf_url:
                r = S.get(conf_url, timeout=90)
                if r.status_code == 200:
                    return parse_plddt(r.json())
    except Exception:
        pass
    # Fallback: try direct file URL
    direct = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-confidence_v6.json"
    try:
        r = S.get(direct, timeout=90)
        if r.status_code == 200:
            return parse_plddt(r.json())
    except Exception:
        pass
    return None


def parse_plddt(d):
    """Parse pLDDT from AlphaFold JSON into {residue: score}."""
    if isinstance(d, list) and len(d) > 0 and "residueNumber" in d[0]:
        return {e["residueNumber"]: e["confidenceScore"] for e in d}
    if "residueNumber" in d and "confidenceScore" in d:
        return dict(zip(d["residueNumber"], d["confidenceScore"]))
    if "plddt" in d:
        return {i + 1: v for i, v in enumerate(d["plddt"])}
    return None


def load_plddt(path, uniprot=None):
    """Load AlphaFold confidence JSON from local path or fetch from API."""
    if path and os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        result = parse_plddt(d)
        if result:
            return result
    if uniprot:
        result = fetch_alphafold_plddt(uniprot)
        if result:
            return result
    return {}


# ────────────────────────────────────────────────── Classify environment
def classify_residue_environment(res_start, res_end, domains, protein_len):
    """Classify a residue range: which domains, linkers, termini it falls in.

    Uses only InterPro domain-type entries (IPR*) for domain boundary detection;
    whole-protein family annotations are excluded to avoid masking linkers.

    Returns a list of overlapping regions.
    """
    regions = []

    # Collect domain boundaries: prefer IPR entries with type "domain"
    domain_spans = []
    for d in domains:
        if d["accession"].startswith("IPR") and d["type"] == "domain":
            domain_spans.append((d["start"], d["end"], d["name"], d["accession"]))

    # If no IPR domains found, fall back to any domain/family entry
    if not domain_spans:
        for d in domains:
            if d["type"] in ("domain", "family"):
                # Skip whole-length annotations (>80% of protein)
                span_len = d["end"] - d["start"] + 1
                if span_len < protein_len * 0.8:
                    domain_spans.append((d["start"], d["end"], d["name"], d["accession"]))

    # Sort by start
    domain_spans.sort()

    # Compute non-overlapping gaps between domains/termini using 1-based residue coordinates.
    linker_spans = []
    prev_end = 0
    for index, (ds, de, dn, da) in enumerate(domain_spans):
        gap_start = prev_end + 1
        if ds > gap_start:
            gap_label = "n_terminal" if index == 0 else "linker"
            linker_spans.append((gap_start, ds - 1, f"{gap_label}_{gap_start}-{ds-1}"))
        prev_end = max(prev_end, de)
    if prev_end < protein_len:
        linker_spans.append((prev_end + 1, protein_len, f"c_terminal_{prev_end+1}-{protein_len}"))

    # Check overlap
    overlap_start = max(1, res_start)
    overlap_end = min(protein_len, res_end)

    # Check domain overlap
    for ds, de, dn, da in domain_spans:
        if overlap_start <= de and overlap_end >= ds:
            o_start = max(overlap_start, ds)
            o_end = min(overlap_end, de)
            regions.append({
                "region_type": "domain",
                "name": dn,
                "accession": da,
                "overlap_start": o_start,
                "overlap_end": o_end,
                "overlap_len": o_end - o_start + 1,
                "description": f"residues {o_start}-{o_end} fall in {dn} ({da})",
            })

    # Check linker overlap
    for ls, le, ln in linker_spans:
        if overlap_start <= le and overlap_end >= ls:
            o_start = max(overlap_start, ls)
            o_end = min(overlap_end, le)
            regions.append({
                "region_type": "linker",
                "name": ln,
                "accession": None,
                "overlap_start": o_start,
                "overlap_end": o_end,
                "overlap_len": o_end - o_start + 1,
                "description": f"residues {o_start}-{o_end} in inter-domain linker",
            })

    return regions


# ──────────────────────────────────────── Compute affected residues from exons
def compute_affected_residues(classify_data, cdna_sequence=None):
    """Map splice products by translating the edited CDS, not by dividing c. positions.

    Exon boundaries may split codons. For in-frame exon skipping, the reference
    and splice-product proteins are compared to identify the reference residue
    segment removed or changed.
    """
    result = []
    splice = classify_data.get("splice_analysis")
    if splice:
        for consequence in splice.get("splicing_consequences", []):
            if consequence.get("reading_frame_maintained") and consequence.get("type") == "single_exon_skip":
                if not cdna_sequence:
                    raise ValueError("Exact protein residue mapping for an in-frame splice product requires cDNA. Supply --cdna-fasta or allow Ensembl retrieval.")
                mapping = exact_inframe_skip_mapping(classify_data, consequence, cdna_sequence)
                start = mapping["reference_changed_start"]
                end = mapping["reference_changed_end"]
                deleted_n = mapping["deleted_residue_count"]
                if start is None or end is None:
                    continue
                kind = "deleted_region" if deleted_n is not None else "splice_junction_altered_region"
                result.append({
                    "consequence": f"Δexon{consequence.get('skipped_exon', '?')}",
                    "affected_type": kind,
                    "residue_start": start,
                    "residue_end": end,
                    "length_aa": end-start+1,
                    "deleted_sequence": mapping["reference_changed_sequence"],
                    "splice_product_sequence_in_changed_region": mapping["mutant_junction_sequence"],
                    "reference_protein_length": mapping["reference_protein_length_aa"],
                    "splice_product_length": mapping["predicted_splice_product_length_aa"],
                    "mapping_method": mapping["mapping_method"],
                    "description": (f"deleted WT residues {start}-{end} ({deleted_n} aa); "
                                   f"predicted splice-product length {mapping['predicted_splice_product_length_aa']} aa"),
                })

    coding = classify_data.get("coding_analysis") or {}
    if coding.get("variant_class") in ("missense", "nonsense"):
        residue = coding.get("residue")
        if residue:
            result.append({
                "consequence": coding.get("hgvs_p", "?"),
                "affected_type": "point_mutation",
                "residue_start": residue,
                "residue_end": residue,
                "length_aa": 1,
                "description": f"residue {residue} ({coding.get('variant_class', '?')})",
            })
    return result


# ───────────────────────────────────────────────────── Main
def main():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Map variant-affected residues onto protein domains.")
    parser.add_argument("--gene", default="PRUNE1")
    parser.add_argument("--uniprot", default="Q86TP1")
    parser.add_argument("--variant", default="c.521-2A>G")
    parser.add_argument("--classify-json", default=None,
                        help="JSON output from classify_variant.py (default: matching JSON in project data/)")
    parser.add_argument("--cdna-fasta", default=None,
                        help="Transcript cDNA FASTA for codon-aware splice-product mapping; fetched from Ensembl if omitted")
    parser.add_argument("--plddt-json", default=None,
                        help="AlphaFold confidence JSON (optional; fetched from API if not given)")
    parser.add_argument("--outdir", default=None,
                        help="Output directory (default: project data/)")
    args = parser.parse_args()

    safe_name = args.variant.replace(">", "_gt_").replace("-", "_").replace("*", "X")
    if args.classify_json is None:
        candidate = project_root / "data" / f"variant_{safe_name}.json"
        if not candidate.exists():
            parser.error(f"No default classify JSON at {candidate}; supply --classify-json")
        args.classify_json = str(candidate)
    if args.cdna_fasta is None:
        candidate = project_root / "data" / f"{args.gene}_cdna.fasta"
        if candidate.exists():
            args.cdna_fasta = str(candidate)
    outdir = args.outdir or str(project_root / "data")
    os.makedirs(outdir, exist_ok=True)

    print(f"# protein_localisation.py — {args.gene} {args.variant}")
    print(f"# UniProt: {args.uniprot}")
    print(f"# Accessed: {ACCESS}")
    print()

    # 1. Load classify data
    with open(args.classify_json) as f:
        classify_data = json.load(f)
    geo = classify_data.get("transcript_geometry", {})

    # 2. Fetch domains
    print("== Domain annotations (InterPro)")
    domains = fetch_domains(args.uniprot)
    if not domains:
        print("  ! Could not fetch domains from InterPro; check UniProt ID")
    else:
        # Deduplicate: prefer InterPro canonical (IPR*) over member DB (PF*, SM*, PTHR*)
        seen_ranges = {}
        uniq = []
        for d in domains:
            key = (d["start"], d["end"])
            if d["type"] not in ("domain", "family"):
                continue
            is_ipr = d["accession"].startswith("IPR")
            existing = seen_ranges.get(key)
            if existing is None:
                seen_ranges[key] = d
                uniq.append(d)
            elif is_ipr and not existing["accession"].startswith("IPR"):
                # Replace with IPR version
                seen_ranges[key] = d
                for i, u in enumerate(uniq):
                    if (u["start"], u["end"]) == key:
                        uniq[i] = d
                        break

        print("\t".join(["Accession", "Name", "Type", "Start", "End"]))
        for d in uniq:
            print("\t".join([d["accession"], d["name"], d["type"],
                             str(d["start"]), str(d["end"])]))
        domains = uniq
    print()

    # 3. Load pLDDT
    plddt = {}
    if args.plddt_json and os.path.exists(args.plddt_json):
        plddt = load_plddt(args.plddt_json, uniprot=args.uniprot)
    elif args.uniprot:
        # Try fetching from AlphaFold API
        plddt = load_plddt(None, uniprot=args.uniprot)
        print(f"== pLDDT confidence: {len(plddt)} residues loaded")
        if plddt:
            print("\t".join(["Residue", "pLDDT"]))
            for r in sorted(plddt)[:5]:
                print(f"\t{r}\t{plddt[r]}")
            print("\t...")
        print()

    # 4. Fetch cDNA if needed and map in-frame splice products by translation
    cdna_sequence = None
    cdna_source = None
    splice_data = classify_data.get("splice_analysis") or {}
    needs_splice_translation = any(c.get("reading_frame_maintained") and c.get("type") == "single_exon_skip"
                                   for c in splice_data.get("splicing_consequences", []))
    if needs_splice_translation:
        if args.cdna_fasta:
            cdna_sequence = read_fasta_sequence(args.cdna_fasta)
            cdna_source = args.cdna_fasta
        else:
            cdna_sequence = fetch_cdna_sequence(geo.get("transcript_id", ""))
            cdna_source = f"Ensembl REST cDNA: {geo.get('transcript_id')}" if cdna_sequence else None
        if not cdna_sequence:
            raise SystemExit("Could not obtain transcript cDNA for exact protein residue mapping; provide --cdna-fasta.")
        print(f"cDNA source for splice translation: {cdna_source}")

    # 5. Compute affected residues using the translated splice product
    affected = compute_affected_residues(classify_data, cdna_sequence)
    if not affected:
        print("  ! Could not determine affected residue range from variant")
        # Fallback: try to use coding analysis
        print()

    print("== Affected protein region(s)")
    print("\t".join(["Consequence", "Type", "Start (res)", "End (res)", "Length (aa)", "Description"]))
    for a in affected:
        print("\t".join([a["consequence"], a["affected_type"],
                         str(a["residue_start"]), str(a["residue_end"]),
                         str(a["length_aa"]), a["description"]]))
    print()

    # 5. Classify residue environment
    print("== Domain / linker overlap")
    protein_len = geo.get("protein_len", max(plddt.keys()) if plddt else 0)
    for a in affected:
        env = classify_residue_environment(a["residue_start"], a["residue_end"],
                                            domains, protein_len)
        print(f"--- {a['consequence']} ({a['description']}) ---")
        if env:
            print("\t".join(["Region type", "Name", "Overlap start", "Overlap end",
                             "Overlap (aa)", "Description"]))
            for e in env:
                print("\t".join([
                    e["region_type"],
                    e["name"],
                    str(e["overlap_start"]),
                    str(e["overlap_end"]),
                    str(e["overlap_len"]),
                    e["description"],
                ]))
        else:
            print("  No domain/linker overlap found")
        print()

    # 6. pLDDT at key residues
    if plddt:
        print("== pLDDT at affected residues")
        for a in affected:
            print(f"--- {a['consequence']} ---")
            print("\t".join(["Residue", "pLDDT"]))
            for r in range(a["residue_start"], a["residue_end"] + 1):
                if r in plddt:
                    print(f"\t{r}\t{plddt[r]:.1f}")
            # Also show flanking residues
            flank_start = max(1, a["residue_start"] - 3)
            flank_end = min(protein_len, a["residue_end"] + 3)
            print(f"  Flanking: residues {flank_start}-{a['residue_start']-1}, "
                  f"{a['residue_end']+1}-{flank_end}")
        print()

    # 7. Summary
    print("== Summary")
    for a in affected:
        env = classify_residue_environment(a["residue_start"], a["residue_end"],
                                            domains, protein_len)
        dom_parts = [e for e in env if e["region_type"] == "domain"]
        link_parts = [e for e in env if e["region_type"] == "linker"]
        print(f"  Affected region: residues {a['residue_start']}-{a['residue_end']} "
              f"({a['length_aa']} aa)")
        if dom_parts:
            for d in dom_parts:
                print(f"    Domain: {d['name']} ({d['accession']}), "
                      f"residues {d['overlap_start']}-{d['overlap_end']}")
        if link_parts:
            for lk in link_parts:
                print(f"    Linker: {lk['name']}, "
                      f"residues {lk['overlap_start']}-{lk['overlap_end']}")
        if not dom_parts and not link_parts:
            print(f"    No domain/linker overlap (outside annotated regions)")
        # pLDDT stats
        if plddt:
            scores = [plddt[r] for r in range(a["residue_start"], a["residue_end"]+1)
                      if r in plddt]
            if scores:
                print(f"    pLDDT across region: mean {sum(scores)/len(scores):.1f}, "
                      f"min {min(scores):.1f}, max {max(scores):.1f}")
        print()

    # 8. Save JSON
    result = {
        "accessed": ACCESS,
        "gene": args.gene,
        "uniprot": args.uniprot,
        "variant": args.variant,
        "cdna_source": cdna_source,
        "domains": domains,
        "affected_regions": affected,
        "protein_length": protein_len,
    }
    safe_name = args.variant.replace(">", "_gt_").replace("-", "_").replace("*", "X")
    out_path = os.path.join(outdir, f"localisation_{args.gene}_{safe_name}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"# Data saved to {out_path}")


if __name__ == "__main__":
    main()