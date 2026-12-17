"""Extract the chi2/ndof and p-values of the boosted *_TT_* plots of plot_2bMorphedvs4b.py into a CSV.
Usage: python extract_chi2_from_svg.py <plot output dir> > chi2_comparison.csv
The curves are identified by the colour of their chi2 text:
  gray        -> preW, no reweighting                                   (noRW)
  red         -> reweighting + ttbar MC, w/o ttbar subtraction (dashed)  (RW)
  dark orange -> stacked prediction: with --subtract-morphed-ttbar it is the ttbar-subtracted one (RW_ttsub),
                 without the flag it is the only reweighted prediction, i.e. the unsubtracted one (RW)
"""
import re, glob, os, sys, csv
base = sys.argv[1]
pat = re.compile(r'<!-- \$\\chi\^2\$/ndof= ([\d.naninf]+),\s+p-value= ([\d.naninf]+) -->.*?style="fill: (#[0-9a-f]+)"', re.S)
GRAY, RED, ORANGE = "#808080", "#ff0000", "#ff8c00"
rows = []
for region in ["CR", "SR", "TTBar"]:
    for f in sorted(glob.glob(f"{base}/{region}_TT__columns/*.svg")):
        d = {"region": region, "var": os.path.basename(f)[:-4]}
        found = {c: (float(chi), float(p)) for chi, p, c in pat.findall(open(f).read())}
        # without --subtract-morphed-ttbar there is no dashed red curve and the stack is the unsubtracted prediction
        col = {GRAY: "noRW", RED: "RW", ORANGE: "RW_ttsub" if RED in found else "RW"}
        for c, (chi, p) in found.items():
            name = col.get(c, c)
            d[name + "_chi2"], d[name + "_p"] = chi, p
        rows.append(d)
keys = ["region", "var", "noRW_chi2", "noRW_p", "RW_chi2", "RW_p", "RW_ttsub_chi2", "RW_ttsub_p"]
w = csv.DictWriter(sys.stdout, keys); w.writeheader(); [w.writerow(r) for r in rows]
