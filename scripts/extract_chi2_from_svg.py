import re, glob, os, sys, csv
base = sys.argv[1]
pat = re.compile(r'<!-- \$\\chi\^2\$/ndof= ([\d.naninf]+),\s+p-value= ([\d.naninf]+) -->.*?style="fill: (#[0-9a-f]+)"', re.S)
COL = {"#808080": "noRW", "#ff0000": "RW", "#ff8c00": "RW_ttsub"}
rows = []
for region in ["CR", "SR", "TTBar"]:
    for f in sorted(glob.glob(f"{base}/{region}_TT__columns/*.svg")):
        var = os.path.basename(f)[:-4]
        txt = open(f).read()
        d = {"region": region, "var": var}
        for chi, p, c in pat.findall(txt):
            d[COL.get(c, c) + "_chi2"] = float(chi); d[COL.get(c, c) + "_p"] = float(p)
        # postW alone (no ttbar MC stacked) from the non-TT plot
        g = f"{base}/{region}__columns/{var}.svg" if region == "TTBar" else f"{base}/{region}_columns/{var}.svg"
        if os.path.exists(g):
            for chi, p, c in pat.findall(open(g).read()):
                if c != "#808080":
                    d["RW_noTTMC_chi2"] = float(chi); d["RW_noTTMC_p"] = float(p)
        rows.append(d)
keys = ["region","var","noRW_chi2","noRW_p","RW_chi2","RW_p","RW_ttsub_chi2","RW_ttsub_p","RW_noTTMC_chi2","RW_noTTMC_p"]
w = csv.DictWriter(sys.stdout, keys); w.writeheader(); [w.writerow(r) for r in rows]
