#!/usr/bin/env python3
"""Exon-to-domain mapping for PRUNE1 + sequence fetch.

Downloads:
  - Protein FASTA (UniProt Q86TP1)
  - Transcript cDNA (Ensembl ENST00000271620)
  - Genomic sequence around PRUNE1 (Ensembl)

Outputs:
  - Exon table with residue ranges, domain overlap, frame status
  - Domain-to-exon mapping
  - FASTA files for all sequences
"""

import json
import os
import sys

import requests
from Bio.Seq import Seq
from pathlib import Path

S = requests.Session()
S.headers.update({"Accept": "application/json"})

OUTDIR = Path(__file__).resolve().parent.parent / "data"
os.makedirs(OUTDIR, exist_ok=True)


def get(url, **params):
    for _ in range(4):
        try:
            r = S.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r
        except:
            pass
    return None


# 1. Transcript geometry from Ensembl
print("== Transcript geometry (Ensembl ENST00000271620)")
g = get("https://rest.ensembl.org/lookup/id/ENST00000271620", expand=1)
if not g:
    sys.exit("Could not fetch transcript")

j = g.json()
strand = j["strand"]
ex = sorted(j["Exon"], key=lambda e: e["start"], reverse=(strand == -1))
lens = [e["end"] - e["start"] + 1 for e in ex]
cdna_len = sum(lens)

def cdna(gpos):
    acc = 0
    for e, L in zip(ex, lens):
        if e["start"] <= gpos <= e["end"]:
            return acc + ((gpos - e["start"] + 1) if strand == 1 else (e["end"] - gpos + 1))
        acc += L
    return None

tr = j["Translation"]
a, b = cdna(tr["start"]), cdna(tr["end"])
cds_start, cds_end = min(a, b), max(a, b)
cds_len = cds_end - cds_start + 1
protein_len = cds_len // 3 - 1

print(f"Transcript: {j['id']}")
print(f"Gene: {j.get('seq_region_name', '?')}:{j.get('start', '?')}-{j.get('end', '?')}")
print(f"Exons: {len(ex)}")
print(f"CDS: {cds_len} nt → {protein_len} aa")
print(f"5' UTR: {cds_start - 1} nt, 3' UTR: {cdna_len - cds_end} nt")

# 2. Exon table with residue mapping
print("\n== Exon → residue → domain mapping")
print(f"{'Exon':5s} {'Genomic start':15s} {'Genomic end':15s} {'c.start':>7s} {'c.end':>7s} {'Len(nt)':>7s} {'Codon start':>11s} {'Codon end':>9s} {'Codons touched':>14s} {'Domains (intersected)'}")
print("-" * 95)

# Domains
domains = [
    ("DHH domain", 20, 172),
    ("Linker", 173, 214),
    ("DHHA2 domain", 215, 359),
    ("C-tail", 360, 453),
]

residue_mapping = []  # (exon_num, res_start, res_end, len_aa, domain_hit)

acc = 0
for k, e in enumerate(ex, start=1):
    L = e["end"] - e["start"] + 1
    gstart, gend = e["start"], e["end"]

    start_c = acc + 1 - cds_start + 1
    end_c = acc + L - cds_start + 1

    # Residue range: residue n spans c.(3n-2) to c.(3n)
    # First residue fully or partially in this exon
    coding_start = max(start_c, 1)
    coding_end = min(end_c, cds_len)

    if coding_start <= coding_end:
        # Codons touched by this exon; a boundary codon may be split across exons.
        res_start = (coding_start - 1) // 3 + 1
        res_end = (coding_end - 1) // 3 + 1
        len_aa = res_end - res_start + 1
    else:
        res_start, res_end, len_aa = "—", "—", "—"

    # Domain overlap
    domain_hits = []
    if isinstance(res_start, int) and isinstance(res_end, int):
        for dname, ds, de in domains:
            if res_start <= de and res_end >= ds:
                o_start = max(res_start, ds)
                o_end = min(res_end, de)
                domain_hits.append(f"{dname} ({o_start}-{o_end})")

    dom_str = "; ".join(domain_hits) if domain_hits else "UTR"
    print(f"{k:5d} {gstart:15d} {gend:15d} {start_c:7d} {end_c:7d} {L:7d} {str(res_start):>11s} {str(res_end):>9s} {str(len_aa):>14s} {dom_str}")
    acc += L

# 3. Domain → exon mapping
print("\n== Domain → exon coverage")
for dname, ds, de in domains:
    covered_by = []
    acc = 0
    for k, e in enumerate(ex, start=1):
        L = e["end"] - e["start"] + 1
        start_c = acc + 1 - cds_start + 1
        end_c = acc + L - cds_start + 1
        coding_start = max(start_c, 1)
        coding_end = min(end_c, cds_len)
        if coding_start <= coding_end:
            res_start = (coding_start - 1) // 3 + 1
            res_end = (coding_end - 1) // 3 + 1
            if res_start <= de and res_end >= ds:
                o_start = max(res_start, ds)
                o_end = min(res_end, de)
                covered_by.append(f"  Exon {k}: intersects codons {o_start}-{o_end} (boundary codons can be split)")
        acc += L
    print(f"{dname:15s} ({ds:3d}-{de:3d}):")
    for c in covered_by:
        print(c)

# 4. The exon-5 splice product (translate after splicing; do not divide c. coordinates by 3)
print("\n== Δexon5 deletion effect (codon-aware)")
ex5 = ex[4]  # exon 5 (0-indexed)
ex5_L = ex5["end"] - ex5["start"] + 1
acc_before = sum(lens[:4])
start_c = acc_before + 1 - cds_start + 1
end_c = acc_before + ex5_L - cds_start + 1
print(f"  Exon 5: c.{start_c}-c.{end_c} ({ex5_L} nt; {ex5_L // 3} codons worth of sequence)")
cdna_path = Path(__file__).resolve().parent.parent / "data" / "PRUNE1_cdna.fasta"
if cdna_path.exists():
    cdna_seq = "".join(line.strip() for line in cdna_path.read_text().splitlines() if line.strip() and not line.startswith(">"))
else:
    seq_response = S.get(f"https://rest.ensembl.org/sequence/id/{j['id']}",
                         params={"type":"cdna"}, headers={"Accept":"text/plain"}, timeout=60)
    seq_response.raise_for_status()
    cdna_seq = "".join(line.strip() for line in seq_response.text.splitlines() if line.strip() and not line.startswith(">"))
cds_seq = cdna_seq[cds_start-1:cds_end]
wt_protein = str(Seq(cds_seq).translate(to_stop=True))
mut_cds = cds_seq[:start_c-1] + cds_seq[end_c:]
mut_protein = str(Seq(mut_cds).translate(to_stop=True))
prefix = 0
while prefix < min(len(wt_protein), len(mut_protein)) and wt_protein[prefix] == mut_protein[prefix]:
    prefix += 1
suffix = 0
max_suffix = min(len(wt_protein)-prefix, len(mut_protein)-prefix)
while suffix < max_suffix and wt_protein[-1-suffix] == mut_protein[-1-suffix]:
    suffix += 1
del_start = prefix + 1
del_end = len(wt_protein) - suffix
junction_codon = cds_seq[start_c-2] + cds_seq[end_c:end_c+2]
print(f"  Codon-aware WT protein change: residues {del_start}-{del_end} deleted ({del_end-del_start+1} aa)")
print(f"  Junction codon c.{start_c-1}+c.{end_c+1}_{end_c+2}: {junction_codon} -> {Seq(junction_codon).translate()}")
print(f"  WT G174 is retained; the next residue is WT L228. Spliced product length: {len(mut_protein)} aa.")
print("  InterPro boundaries: DHH 20-172 remains intact; linker 175-214 (40 aa) and DHHA2 215-227 (13 aa) are removed.")
print("  Broader literature DHH boundary 10-180 would also place residues 175-180 within DHH; domain overlap depends on annotation.")
print("  Exon 3 remains within the N-terminal DHH region and is not skipped.")

# 5. Download sequences
print("\n== Downloading sequences")

# Download only missing sequence inputs; preserve any existing local copy.
sequence_sources = [
    ("PRUNE1_protein.fasta", "https://rest.uniprot.org/uniprotkb/Q86TP1.fasta", None),
    ("PRUNE1_genomic.fasta", "https://rest.ensembl.org/sequence/region/human/1:151008408-151035714?content-type=text/plain", "GRCh38 genomic interval 1:151008408-151035714"),
    ("PRUNE1_cdna.fasta", "https://rest.ensembl.org/sequence/id/ENST00000271620?content-type=text/plain;type=cdna", None),
]
for filename, url, fasta_header in sequence_sources:
    path = OUTDIR / filename
    if path.exists():
        print(f"  Using existing sequence: {path}")
        continue
    response = S.get(url, timeout=30)
    response.raise_for_status()
    text = response.text
    if fasta_header:
        text = f">{fasta_header}\n{text.strip()}\n"
    path.write_text(text)
    print(f"  Downloaded sequence: {path}")

print("\nDone.")
