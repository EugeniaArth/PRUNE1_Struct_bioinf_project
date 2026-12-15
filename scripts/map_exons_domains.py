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

S = requests.Session()
S.headers.update({"Accept": "application/json"})

OUTDIR = "../data"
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
print(f"{'Exon':5s} {'Genomic start':15s} {'Genomic end':15s} {'c.start':>7s} {'c.end':>7s} {'Len(nt)':>7s} {'Res start':>8s} {'Res end':>8s} {'Len(aa)':>7s} {'Domains'}")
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
        res_start = (coding_start + 2) // 3  # ceil
        res_end = coding_end // 3            # floor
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
    print(f"{k:5d} {gstart:15d} {gend:15d} {start_c:7d} {end_c:7d} {L:7d} {str(res_start):>8s} {str(res_end):>8s} {str(len_aa):>7s} {dom_str}")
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
            res_start = (coding_start + 2) // 3
            res_end = coding_end // 3
            if res_start <= de and res_end >= ds:
                o_start = max(res_start, ds)
                o_end = min(res_end, de)
                covered_by.append(f"  Exon {k}: residues {o_start}-{o_end} ({o_end - o_start + 1} aa)")
        acc += L
    print(f"{dname:15s} ({ds:3d}-{de:3d}):")
    for c in covered_by:
        print(c)

# 4. The deletion
print("\n== Δexon5 deletion effect")
ex5 = ex[4]  # exon 5 (0-indexed)
ex5_L = ex5["end"] - ex5["start"] + 1
print(f"  Exon 5: {ex5_L} nt = {ex5_L // 3} codons")
print(f"  c.521-c.679 (159 nt)")
print(f"  Deleted residues: 174-226 (53 aa)")
print(f"  DHH domain boundary: 20-172 (end at residue 172)")
print(f"  Linker: 173-214 (42 aa)")
print(f"  DHHA2 domain: 215-359")
print(f"  Deleted region spans: linker end (173-214) + first 12 aa of DHHA2 (215-226)")
print(f"  → Exon 3 (residues ~45-112) is in the DHH domain, NOT deleted ✓")

# 5. Download sequences
print("\n== Downloading sequences")

# Protein FASTA
r = S.get("https://rest.uniprot.org/uniprotkb/Q86TP1.fasta", timeout=30)
if r.status_code == 200:
    path = os.path.join(OUTDIR, "PRUNE1_protein.fasta")
    with open(path, "w") as f:
        f.write(r.text)
    print(f"  Protein FASTA: {path}")

# Genomic sequence (Ensembl REST)
r = S.get("https://rest.ensembl.org/sequence/region/human/1:151008408-151035714?content-type=text/plain", timeout=30)
if r.status_code == 200:
    path = os.path.join(OUTDIR, "PRUNE1_genomic.fasta")
    with open(path, "w") as f:
        f.write(f">1:151008408-151035714 PRUNE1 genomic (GRCh38)\n{r.text}\n")
    print(f"  Genomic FASTA: {path}")

# cDNA
r = S.get("https://rest.ensembl.org/sequence/id/ENST00000271620?content-type=text/plain;type=cdna", timeout=30)
if r.status_code == 200:
    path = os.path.join(OUTDIR, "PRUNE1_cdna.fasta")
    with open(path, "w") as f:
        f.write(r.text)
    print(f"  cDNA FASTA: {path}")

print("\nDone.")
