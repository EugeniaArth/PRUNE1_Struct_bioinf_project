# PRUNE1 visualisation — three separate figures
# Run from the Project/ directory:
#   pymol scripts/prune1_visualisation.pml
#
# Input/output paths below are relative to Project/.
# Figures are saved to figures/:
#   1. prune1_wt_domains.png      — WT: DHH+DHHA2+linker
#   2. prune1_wt_deletion.png     — WT: deleted region highlighted
#   3. prune1_mutant_full.png     — Mutant: same colour scheme as WT

set bg_rgb, white
set antialias, 2
set ray_opaque_background, 1

load data/structures/AF-Q86TP1-F1-model_v6.pdb, wt
load data/structures/PRUNE1_Deltaexon5_model_0.pdb, mut

# Align once
align mut and resi 1-172, wt and resi 1-172

# ========== Figure 1: WT with domains and linker ==========
disable mut
as cartoon, wt
color grey80, wt
color blue, wt and resi 20-172          # DHH domain
color red, wt and resi 215-359          # DHHA2 domain
color yellow, wt and resi 173-214       # linker
color grey60, wt and resi 1-19          # N-tail
color grey60, wt and resi 360-453       # C-tail
orient wt
zoom wt
ray 1200, 800
png figures/prune1_wt_domains.png

# ========== Figure 2: WT with deleted region highlighted ==========
as cartoon, wt
color grey80, wt
color blue, wt and resi 20-172
color red, wt and resi 215-359
color orange, wt and resi 175-227       # deleted 53 amino acids
show sticks, wt and resi 175-227
color grey60, wt and resi 1-19
color grey60, wt and resi 360-453
orient wt
zoom wt
ray 1200, 800
png figures/prune1_wt_deletion.png

# ========== Figure 3: Mutant, same colour scheme as WT ==========
disable wt
enable mut
as cartoon, mut
color grey80, mut
color blue, mut and resi 1-172           # DHH domain (intact)
color yellow, mut and resi 173-174       # retained linker remnant
color red, mut and resi 175-306          # DHHA2 surviving part (WT 228-359)
color grey60, mut and resi 307-400       # C-tail (WT 360-453, shifted -53)
orient mut
zoom mut
ray 1200, 800
png figures/prune1_mutant_full.png

enable all
print "Saved:"
print "  figures/prune1_wt_domains.png"
print "  figures/prune1_wt_deletion.png"
print "  figures/prune1_mutant_full.png"
