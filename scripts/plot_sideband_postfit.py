#!/usr/bin/env python3
"""
Pre-fit vs post-fit (background-only) plots for all sideband bins.

Input: output of CombineHarvester's PostFitShapesFromWorkspace
       (directories <channel>_prefit / <channel>_postfit).
Every bin of every channel becomes one x-bin of a summary plot, so this works
for single-bin (counting) channels as well as for a binned fit variable.

Produces in --outdir:
  sideband_prefit.pdf/.png    pre-fit stack, data, data/pre-fit ratio
  sideband_postfit.pdf/.png   post-fit stack, pre-fit total (dashed), data,
                              data/post-fit (black) and data/pre-fit (red) ratios
  sideband_yields.csv         per-bin yields and ratios (also printed)

Usage:
  python plot_sideband_postfit.py postfit_shapes.root -o plots_sideband \
      [--channels qcd_cat1 ttsb_cat1 ...] [--fitdiag fitDiagnostics.SBonly.root] [--logy]
"""
import argparse
import csv
import ctypes
import os
import re
import shutil

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)
ROOT.TGaxis.SetMaxDigits(4)
ROOT.TH1.AddDirectory(False)

TOTALS = {"TotalBkg", "TotalSig", "TotalProcs", "data_obs"}
COLORS = [ROOT.kAzure - 9, ROOT.kOrange - 3, ROOT.kGreen - 6, ROOT.kViolet - 9,
          ROOT.kRed - 9, ROOT.kCyan - 8, ROOT.kYellow - 7, ROOT.kGray]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", default="postfit_shapes.root")
    p.add_argument("-o", "--outdir", default="plots_sideband")
    p.add_argument("--channels", nargs="*",
                   help="channels to include, in this order (default: all found). "
                        "Use this to keep signal-region channels out of the plots.")
    p.add_argument("--signal-regex", default="HH",
                   help="processes matching this regex are treated as signal and not stacked")
    p.add_argument("--fitdiag", help="fitDiagnostics file: print fitted rateParams / large pulls from fit_b")
    p.add_argument("--inclusive", nargs="*", metavar="CH",
                   help="integrate these channels into a single bin each (no args: all channels). "
                        "NB: the integrated bkg. uncertainty is the quadrature sum of the per-bin "
                        "uncertainties, i.e. bin-to-bin correlations are ignored.")
    p.add_argument("--label", default="Sidebands", help="region label drawn on the plots")
    p.add_argument("--logy", action="store_true")
    p.add_argument("--datacard", help="Datacard to fill with updated rates. Backup is being saved before.")
    return p.parse_args()


def th1(f, path):
    o = f.Get(path)
    return o if o and o.InheritsFrom("TH1") else None


def bin_value(src, b):
    """Content and error of bin b; b=None means the integral over all bins."""
    if b is None:
        err = ctypes.c_double(0.0)
        val = src.IntegralAndError(1, src.GetNbinsX(), err)
        return val, err.value
    return src.GetBinContent(b), src.GetBinError(b)


def collect_bins_and_procs(f, channels, sig_re, inclusive):
    bins, procs = [], []
    for ch in channels:
        ref = th1(f, f"{ch}_prefit/TotalBkg")
        if ref is None:
            raise RuntimeError(f"{ch}_prefit/TotalBkg not found in input file")
        nb = ref.GetNbinsX()
        if ch in inclusive and nb > 1:
            bins.append((f"{ch} (incl.)", ch, None))
        for b in ([] if ch in inclusive and nb > 1 else range(1, nb + 1)):
            if nb == 1:
                lab = ch
            else:
                lab = f"{ch} [{ref.GetXaxis().GetBinLowEdge(b):g},{ref.GetXaxis().GetBinUpEdge(b):g}]"
            bins.append((lab, ch, b))
        for state in ("prefit", "postfit"):
            d = f.Get(f"{ch}_{state}")
            for k in d.GetListOfKeys():
                n = k.GetName()
                if n in TOTALS or sig_re.search(n) or n in procs:
                    continue
                procs.append(n)
    return bins, procs


def flatten(f, bins, state, name, tag):
    h = ROOT.TH1D(f"{tag}_{state}_{name}", "", len(bins), 0, len(bins))
    for i, (lab, ch, b) in enumerate(bins, 1):
        src = th1(f, f"{ch}_{state}/{name}")
        if src:
            v, e = bin_value(src, b)
            h.SetBinContent(i, v)
            h.SetBinError(i, e)
        h.GetXaxis().SetBinLabel(i, lab)
    return h


def flatten_data(f, bins):
    h = ROOT.TH1D("data_flat", "", len(bins), 0, len(bins))
    for i, (lab, ch, b) in enumerate(bins, 1):
        src = th1(f, f"{ch}_postfit/data_obs") or th1(f, f"{ch}_prefit/data_obs")
        if src:
            h.SetBinContent(i, bin_value(src, b)[0])
        h.GetXaxis().SetBinLabel(i, lab)
    h.SetBinErrorOption(ROOT.TH1.kPoisson)
    return h


def ratio_graph(data, bkg, xshift=0.0):
    g = ROOT.TGraphAsymmErrors()
    for i in range(1, data.GetNbinsX() + 1):
        b = bkg.GetBinContent(i)
        if b <= 0:
            continue
        n = g.GetN()
        g.SetPoint(n, data.GetBinCenter(i) + xshift, data.GetBinContent(i) / b)
        g.SetPointError(n, 0, 0, data.GetBinErrorLow(i) / b, data.GetBinErrorUp(i) / b)
    return g


def unit_band(h):
    band = h.Clone(h.GetName() + "_band")
    for i in range(1, h.GetNbinsX() + 1):
        v = h.GetBinContent(i)
        band.SetBinContent(i, 1.0)
        band.SetBinError(i, h.GetBinError(i) / v if v > 0 else 0.0)
    return band


def make_plot(f, bins, procs, state, data, pre_tot, args):
    keep = []  # keep python references alive until the canvas is saved
    N = len(bins)

    stack = ROOT.THStack(f"stack_{state}", "")
    hs = []
    for i, p in enumerate(procs):
        h = flatten(f, bins, state, p, "proc")
        if h.Integral() <= 0:
            continue
        h.SetFillColor(COLORS[i % len(COLORS)])
        h.SetLineColor(ROOT.kBlack)
        h.SetLineWidth(1)
        hs.append((p, h))
    for p, h in sorted(hs, key=lambda x: x[1].Integral()):
        stack.Add(h)
    tot = flatten(f, bins, state, "TotalBkg", "tot")
    keep += [stack, tot] + [h for _, h in hs]

    c = ROOT.TCanvas(f"c_{state}", "", 1000, 900)
    top = ROOT.TPad("top", "", 0, 0.35, 1, 1)
    top.SetBottomMargin(0.02)
    top.SetLeftMargin(0.12)
    top.SetRightMargin(0.03)
    bot = ROOT.TPad("bot", "", 0, 0, 1, 0.35)
    bot.SetTopMargin(0.02)
    bot.SetBottomMargin(0.42)
    bot.SetLeftMargin(0.12)
    bot.SetRightMargin(0.03)
    top.Draw()
    bot.Draw()
    keep += [top, bot]

    # ---- top pad
    top.cd()
    if args.logy:
        top.SetLogy()
    ymax = max(max(tot.GetBinContent(i) + tot.GetBinError(i), data.GetBinContent(i) + data.GetBinErrorUp(i))
               for i in range(1, N + 1))
    stack.Draw("hist")
    if args.logy:
        pos = [tot.GetBinContent(i) for i in range(1, N + 1) if tot.GetBinContent(i) > 0]
        stack.SetMinimum(0.1 * min(pos) if pos else 0.1)
        stack.SetMaximum(ymax * 50)
    else:
        stack.SetMinimum(0)
        stack.SetMaximum(ymax * 1.5)
    stack.GetXaxis().SetLabelSize(0)
    stack.GetYaxis().SetTitle("Events")
    stack.GetYaxis().SetTitleSize(0.05)
    stack.GetYaxis().SetTitleOffset(0.9)
    stack.GetYaxis().SetLabelSize(0.045)

    unc = tot.Clone(f"unc_{state}")
    unc.SetFillStyle(3354)
    unc.SetFillColor(ROOT.kBlack)
    unc.SetLineWidth(0)
    unc.SetMarkerSize(0)
    unc.Draw("e2 same")
    keep.append(unc)

    leg = ROOT.TLegend(0.55, 0.62, 0.96, 0.9)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetNColumns(2)
    leg.AddEntry(data, "Data", "pe")
    for p, h in reversed(sorted(hs, key=lambda x: x[1].Integral())):
        leg.AddEntry(h, p, "f")
    leg.AddEntry(unc, f"Bkg. unc. ({state})", "f")

    if state == "postfit":
        pre_line = pre_tot.Clone("pre_line")
        pre_line.SetLineColor(ROOT.kRed + 1)
        pre_line.SetLineStyle(2)
        pre_line.SetLineWidth(2)
        pre_line.SetFillStyle(0)
        pre_line.Draw("hist same")
        leg.AddEntry(pre_line, "Pre-fit total bkg.", "l")
        keep.append(pre_line)

    data.SetMarkerStyle(20)
    data.SetLineColor(ROOT.kBlack)
    data.Draw("e1p same")
    leg.Draw()
    keep.append(leg)

    lab = ROOT.TLatex()
    lab.SetNDC()
    lab.SetTextSize(0.05)
    lab.DrawLatex(0.22, 0.92, args.label + ", " +("pre-fit" if state == "prefit" else "post-fit (B-only)"))
    keep.append(lab)

    # ---- ratio pad
    bot.cd()
    band = unit_band(tot)
    band.SetFillColor(ROOT.kGray + 1)
    band.SetFillStyle(1001)
    band.SetLineWidth(0)
    band.SetMarkerSize(0)
    keep.append(band)

    graphs = []
    if state == "postfit":
        g_post = ratio_graph(data, tot, -0.12)
        g_post.SetMarkerStyle(20)
        g_pre = ratio_graph(data, pre_tot, +0.12)
        g_pre.SetMarkerStyle(24)
        g_pre.SetMarkerColor(ROOT.kRed + 1)
        g_pre.SetLineColor(ROOT.kRed + 1)
        graphs = [g_post, g_pre]
    else:
        g = ratio_graph(data, tot)
        g.SetMarkerStyle(20)
        graphs = [g]
    keep += graphs

    lo, hi = 1.0, 1.0
    for g in graphs:
        for i in range(g.GetN()):
            y = g.GetPointY(i)
            lo = min(lo, y - g.GetErrorYlow(i))
            hi = max(hi, y + g.GetErrorYhigh(i))
    for i in range(1, N + 1):
        lo = min(lo, 1 - band.GetBinError(i))
        hi = max(hi, 1 + band.GetBinError(i))
    lo = max(0.0, min(0.5, lo - 0.05))
    hi = min(3.0, max(1.5, hi + 0.05))

    band.GetYaxis().SetRangeUser(lo, hi)
    band.GetYaxis().SetTitle("Data / Bkg.")
    band.GetYaxis().SetNdivisions(505)
    band.GetYaxis().SetTitleSize(0.08)
    band.GetYaxis().SetTitleOffset(0.55)
    band.GetYaxis().SetLabelSize(0.075)
    band.GetXaxis().SetLabelSize(0.09)
    band.GetXaxis().LabelsOption("v")
    band.Draw("e2")

    line = ROOT.TLine(0, 1, N, 1)
    line.SetLineStyle(2)
    line.Draw()
    keep.append(line)
    for g in graphs:
        g.Draw("p same")

    if state == "postfit":
        rleg = ROOT.TLegend(0.12, 0.82, 0.6, 0.96)
        rleg.SetBorderSize(0)
        rleg.SetFillStyle(0)
        rleg.SetNColumns(2)
        rleg.AddEntry(graphs[0], "Data / post-fit", "pe")
        rleg.AddEntry(graphs[1], "Data / pre-fit", "pe")
        rleg.Draw()
        keep.append(rleg)

    for ext in ("pdf", "png"):
        c.SaveAs(os.path.join(args.outdir, f"sideband_{state}.{ext}"))
    return tot


def print_table(bins, data, pre, post, outdir):
    rows = []
    hdr = f"{'bin':<34}{'data':>8}{'pre-fit':>18}{'post-fit':>18}{'data/pre':>10}{'data/post':>11}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for i, (lab, ch, b) in enumerate(bins, 1):
        d, p, pe, q, qe = (data.GetBinContent(i), pre.GetBinContent(i), pre.GetBinError(i),
                           post.GetBinContent(i), post.GetBinError(i))
        rp = d / p if p > 0 else float("nan")
        rq = d / q if q > 0 else float("nan")
        print(f"{lab:<34}{d:>8.0f}{p:>10.1f} ± {pe:<6.1f}{q:>10.1f} ± {qe:<6.1f}{rp:>10.3f}{rq:>11.3f}")
        rows.append([lab, d, p, pe, q, qe, rp, rq])
    with open(os.path.join(outdir, "sideband_yields.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bin", "data", "prefit", "prefit_err", "postfit", "postfit_err", "data_over_pre", "data_over_post"])
        w.writerows(rows)


def get_fit_rate_params(path):
    fd = ROOT.TFile.Open(path)
    fr = fd.Get("fit_b") if fd else None
    if not fr:
        print(f"\n[warn] no fit_b in {path}")
        return {}, None
    rates = {}
    for p in fr.floatParsFinal():
        n = p.GetName()
        if n.startswith("rate"):
            rates[n] = (p.getVal(), p.getError())
    return rates, fr


def print_fit_params(fr, rates):
    if not fr:
        return
    print(f"\nfit_b: status {fr.status()}, covQual {fr.covQual()}")
    print("\nFree normalisations (rateParams etc., not Gaussian-constrained):")
    for n, (val, err) in rates.items():
        pull = (val - 1) / err if err > 0 else float("nan")
        print(f"  {n:<40} {val:8.3f} +/- {err:.3f}   ({pull:+.1f} sigma from 1)")
    print("\nConstrained nuisances pulled by more than 1 sigma (excl. MC-stat):")
    any_pull = False
    for p in fr.floatParsFinal():
        n = p.GetName()
        if n.startswith("rate") or n.startswith("prop_bin"):
            continue
        if abs(p.getVal()) > 1:
            print(f"  {n:<40} {p.getVal():+8.3f} +/- {p.getError():.3f}")
            any_pull = True
    if not any_pull:
        print("  none")

def update_datacard(datacard_path, rates):
    if not os.path.isfile(datacard_path):
        raise SystemExit(f"Datacard not found: {datacard_path}")
    bkp_path = datacard_path + ".bkp"
    if not os.path.exists(bkp_path):
        shutil.copy2(datacard_path, bkp_path)
        print(f"\nBacked up original datacard to {bkp_path}")
    else:
        print(f"\nBackup already exists. Will load from {bkp_path} (original format) and no new backup is made")

    with open(bkp_path, "r") as fh:
        lines = fh.readlines()

    rate_re = re.compile(r"^(\S+\s+rateParam\s+\S+\s+\S+\s+)(\S+)(\s+.*)$")
    updated_lines = []
    replaced_count = 0
    
    for line in lines:
        m = rate_re.match(line)
        if m:
            param_name = line.split()[0]
            if param_name in rates:
                postfit_val = rates[param_name][0]
                line = f"{m.group(1)}{postfit_val:.6g}{m.group(3)}\n"
                replaced_count += 1
        updated_lines.append(line)
    
    with open(datacard_path, "w") as fh:
        fh.writelines(updated_lines)

    print(f"Updated {replaced_count} rateParams in {datacard_path}")


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    f = ROOT.TFile.Open(args.input)
    if not f or f.IsZombie():
        raise SystemExit(f"cannot open {args.input}")

    found = sorted(k.GetName()[:-len("_prefit")] for k in f.GetListOfKeys()
                   if k.GetName().endswith("_prefit"))
    channels = args.channels or found
    print("Channels:", " ".join(channels))

    inclusive = set(channels if args.inclusive == [] else (args.inclusive or []))
    bins, procs = collect_bins_and_procs(f, channels, re.compile(args.signal_regex), inclusive)
    print("Background processes:", " ".join(procs))

    data = flatten_data(f, bins)
    pre = make_plot(f, bins, procs, "prefit", data, None, args)
    post = make_plot(f, bins, procs, "postfit", data, pre, args)
    print_table(bins, data, pre, post, args.outdir)

    if args.fitdiag:
        rates, fr = get_fit_rate_params(args.fitdiag)
        print_fit_params(fr, rates)
        if args.datacard:
            update_datacard(args.datacard, rates)
    print(f"\nPlots and CSV written to {args.outdir}/")


if __name__ == "__main__":
    main()
