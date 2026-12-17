import argparse
import copy
import json
import logging
import os
import numpy as np
import re
import sys
import yaml
from collections import defaultdict
from pathlib import Path

import hist
import uproot
from coffea.util import load
from pocket_coffea.utils.stat import (
    Datacard,
    DataProcess,
    DataProcesses,
    MCProcess,
    MCProcesses,
    Systematics,
    SystematicUncertainty,
)
from pocket_coffea.utils.stat.shape_manipulation import (
    add_envelope_variation,
    add_quadrature_variation,
)
from pocket_coffea.utils.histogram import rebin_hist

# the repository root, for utils_configs (the script is also run without PYTHONPATH=.)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(format='%(asctime)s,%(msecs)03d %(name)s %(levelname)s %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger()


parser = argparse.ArgumentParser(description="Build datacards from pocket-coffea outputs")
parser.add_argument(
    "-i",
    "--input-data",
    type=str,
    nargs="+",
    required=True,
    help="Input directory for data with coffea files or coffea files themselves (needs a '/' in the end, if not a single file)",
)
parser.add_argument(
    "-r2",
    "--run2",
    action="store_true",
    help="If running with Run2 method",
    default=False,
)
parser.add_argument(
    "-sn",
    "--separate-normalisation",
    action="store_true",
    help="If true, normalise signal region and control region separately. Otherwise, normalise everything to control region.",
    default=False,
)
parser.add_argument(
    "-o", "--output", type=str, help="Output directory", default="./datacards"
)
parser.add_argument(
    "-b",
    "--boosted",
    action="store_true",
    help="If a boosted analysis is being performed",
    default=False,
)
parser.add_argument(
    "-sb",
    "--single-bin",
    action="store_true",
    help="rebins fit histogram to only have a single bin",
    default=False,
)
parser.add_argument(
    "-nb",
    "--nbins",
    type=int,
    help="rebins fit histogram to this number of bins (must divide the original number of bins). Default: keep original binning",
    default=None,
)
parser.add_argument(
    "-mu",
    "--max-bkg-unc",
    type=float,
    help="Minimum-statistics rebinning: merge adjacent bins (per category, right to left) until the relative statistical "
         "uncertainty of the total background in every bin is at most this value (e.g. 0.3). Applied after --nbins and --flat-signal.",
    default=None,
)
parser.add_argument(
    "-my",
    "--min-bkg-yield",
    type=float,
    help="Minimum-statistics rebinning: additionally require at least this total background yield per bin (e.g. 1.0)",
    default=None,
)
parser.add_argument(
    "-fsig",
    "--flat-signal",
    type=int,
    help="Flat-signal rebinning of the signal-region templates: per category, the largest number of bins N <= this value "
         "for which bins of equal SM signal yield (qqHH in the *vbf* categories, ggHH otherwise; most equal-signal partition) all pass the background "
         "requirement of -mu/-my (always: background > 0). Applied after --nbins (use a fine input binning, i.e. no or a "
         "large --nbins) and before the minimum-statistics rebinning",
    default=None,
)
parser.add_argument(
    "-fr",
    "--fit-range",
    type=float,
    nargs=2,
    metavar=("LOW", "HIGH"),
    help="Cut the fit variable histogram to the range [LOW, HIGH] (e.g. 60 200). Events outside are dropped. "
         "Applied before --nbins and the minimum-statistics rebinning.",
    default=None,
)
parser.add_argument(
    "-qu",
    "--qcd-norm-unc",
    type=float,
    help="Additional flat normalisation uncertainty (lnN, e.g. 0.1 for 10%%) on the data-driven background, "
         "uncorrelated between categories (e.g. for the non-closure of the background estimate)",
    default=None,
)
parser.add_argument(
    "-fs",
    "--fit-sidebands",
    action="store_true",
    help="Boosted only: also build one-bin datacards for every category in the QCD sideband "
         "(boosted_signal_sideband_region_C_<cat>, QCD from A_<cat>_postW) and in the ttbar sideband "
         "(boosted_signal_ttbar_region_E_<cat>, QCD from F_<cat>_postW). Needs a coffea output produced with "
         "boosted_fit_sidebands=True. Implies --rate-params.",
    default=False,
)
parser.add_argument(
    "-rp",
    "--rate-params",
    action="store_true",
    help="Boosted only: free rateParams per category for QCD (rate_QCD_<cat>) and ttbar (rate_ttbar_<cat>), shared "
         "between the signal region and the sidebands of the same category. The pure normalisation lnNs of these "
         "processes (QCD norm, ttbar cross section, lumi on ttbar) are then dropped, as the rateParams absorb them.",
    default=False,
)
parser.add_argument(
    "-ndnn",
    "--no-dnn-cuts",
    action="store_true",
    help="Subregions not defined by the ggf dnn score (cat09vbf, cat95, cat80, cat65), fit in the DNN scores. "
         "This is the default now, the flag is kept for backward compatibility.",
    default=True,
)
parser.add_argument(
    "-dnn",
    "--dnn-cuts",
    action="store_false",
    dest="no_dnn_cuts",
    help="Old subregions defined by the ggf dnn score (catvbf, cat1, cat2, cat3), fit in SubLeadingHiggsMass",
)
parser.add_argument(
    "-sg",
    "--single-ggf",
    action="store_true",
    default=False,
    help="DNN fit with a single ggF category (workflow option boosted_single_ggf_cat): catdnnvbf, fit in "
         "sig_bkg_dnn_score_VBFvsBKG above the VBF cut, and catdnnggf, fit in sig_bkg_dnn_score_ggFvsBKG. "
         "Takes precedence over --no-dnn-cuts / --dnn-cuts",
)
parser.add_argument(
    "-tr",
    "--transformed",
    action="store_true",
    default=False,
    help="With --single-ggf: fit the variable-width histograms sig_bkg_dnn_score_*vsBKG_transformed, with -ndnn the "
         "per-category ones sig_bkg_dnn_score_*vsBKG_transformed_<cat> (optimised binning, workflow option "
         "boosted_dnn_fit_binning) instead of the fine ones",
)
parser.add_argument(
    "--vbf-cut",
    type=float,
    default=None,
    help="With --single-ggf / -ndnn and the fine histograms: lower end of the catdnnvbf / cat09vbf fit range. Default: the VBF cut of the input "
         "(config.json: boosted_vbf_score_cut, else the vbf_cut of boosted_dnn_fit_binning, else 0.9)",
)
parser.add_argument(
    "--qcd-ttsb",
    choices=["lnN", "shared"],
    default="shared",
    help="QCD normalisation in the ttbar sideband: 'shared' (default) = the same QCD rateParam as in the signal "
         "region and QCD sideband of the category, 'lnN' = no rateParam, but an own lnN of --qcd-ttsb-unc around "
         "the ABCD prediction",
)
parser.add_argument(
    "--qcd-ttsb-unc",
    type=float,
    default=0.3,
    help="lnN uncertainty on the QCD prediction in the ttbar sideband (with --qcd-ttsb lnN)",
)
parser.add_argument(
    "-mt",
    "--merge-ttbar",
    choices=["none", "all", "cat12", "ggfvsvbf"],
    default="none",
    help="Grouping of the ttbar rateParams (with --rate-params): 'none' (default) = one rate_ttbar_<cat> per "
         "category, 'all' = a single rate_ttbar for all categories, 'cat12' = cat1 and cat2 share rate_ttbar_cat12, "
         "the others stay per category",
)
parser.add_argument(
    "-mq",
    "--merge-qcd",
    choices=["none", "all", "cat12", "ggfvsvbf"],
    default="none",
    help="Grouping of the QCD rateParams (with --rate-params), as --merge-ttbar: 'none' (default) = one rate_QCD_<cat> per "
         "category, 'all' = a single rate_QCD for all categories, 'cat12' = cat1 and cat2 share rate_QCD_cat12",
)
parser.add_argument(
    "-rr",
    "--rate-param-range",
    type=float,
    nargs=2,
    metavar=("LOW", "HIGH"),
    default=(0, 5),
    help="Range of the rateParams (default: 0 5). Consider a wider range with --no-qcd-norm.",
)
parser.add_argument(
    "-mts",
    "--merge-ttsb",
    choices=["all", "none", "ggfvsvbf"],
    default="none",
    help="With --fit-sidebands: a single one-bin ttbar sideband card (HH4b_ttsb_merged, E/F summed over all "
         "categories) instead of one per category. Meant to be used with --merge-ttbar all (one rate_ttbar). "
         "Per-category rateParams (e.g. rate_QCD_<cat>) enter the merged card as a formula rateParam, "
         "sum_c f_c * rate_<cat>, with f_c the yield fraction of category c in the merged sideband.",
)
parser.add_argument(
    "--ttsb-ttbar-score-cut",
    type=float,
    default=None,
    metavar="CUT",
    help="With --fit-sidebands: split every ttbar sideband card (per category or merged) into two one-bin cards by the ttbar node "
         "of the sig/bkg DNN (--ttsb-score-variable): <name>_lowtt (score < CUT, QCD-like: there the QCD morphed from F closes on "
         "data - ttbar) and <name>_hightt (score >= CUT, ttbar-dominated: constrains rate_ttbar). Both use the same rateParams as "
         "the unsplit card (merged card: formulas with the category fractions of each bin). E.g. 0.5",
)
parser.add_argument(
    "--ttsb-score-variable",
    default="sig_bkg_dnn_score_TTbar",
    help="Histogram used to split the ttbar sideband with --ttsb-ttbar-score-cut (default: sig_bkg_dnn_score_TTbar)",
)
parser.add_argument(
    "--ttsb-hightt-qcd-unc",
    type=float,
    default=None,
    help="With --ttsb-ttbar-score-cut: extra lnN (e.g. 0.5 for 50%%) on the QCD (and QCD_ttsub) of the ttbar-dominated bin "
         "<name>_hightt only, uncorrelated between the cards, as the QCD prediction there is the least reliable. Default: none",
)
parser.add_argument(
    "--require-template-weight",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Stop unless the input was produced with bkg_morphing_weight_mode 'template' (config.json next to the coffea file): "
         "the data-driven background is then filled with the template weight of the morphing model only, and the training "
         "weight (clipped, >= 0) is not used. Default: on with --fit-sidebands, off otherwise",
)
parser.add_argument(
    "--clip-negative-bins",
    action="store_true",
    default=False,
    help="Set the negative bins of the data-driven background (they come from the negative template weights) to 0, bin by bin of every "
         "dataset (era) histogram, before the datacards are written. NOT the same as clipping the summed template: it biases the "
         "yield upwards, use it only to test the effect. Default: only report the negative bins and stop if the integral is <= 0",
)
parser.add_argument(
    "--split-negative-bins",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="With --rate-params: keep the negative bins of the data-driven background in the fit (only the total prediction has to be "
         "positive). Combine zeroes the negative bins of every process, so their magnitude is written as a second process "
         "<name>_negative, which enters with minus the same rateParam. --no-split-negative-bins: the bins are clipped to 0",
)
parser.add_argument(
    "--subtract-morphed-ttbar",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Subtract the morphed ttbar MC from the data-driven background: QCD = k * (sum_data w - sum_ttbar w * w_MC) in the "
         "source region (B / A / F _postW), and in the normalisation k = (data_C - ttbar_C) / (sum_data w - sum_ttbar w * w_MC)(A_postW). "
         "Needs an input produced with the workflow option bkg_morphing_ttbar_postW=True (the ttbar MC in *_postW carries the "
         "morphing weight; checked in config.json). Use it when the ttbar fraction of the source region differs from the one the "
         "morphing was trained on (e.g. F, at the top peak)",
)
parser.add_argument(
    "--link-morphed-ttbar",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="With --subtract-morphed-ttbar and rateParams (default on): instead of subtracting the morphed ttbar at its nominal "
         "normalisation, write it as its own process QCD_ttsub (template k * sum_ttbar w * w_MC of the source region, with the "
         "ttbar shape systematics) that enters with the rateParam -rate_QCD * rate_ttbar of the category. The QCD template is then "
         "k * sum_data w, so that QCD = rate_QCD * k * (sum_data w - rate_ttbar * sum_ttbar w * w_MC): the ttbar subtracted from the "
         "source region follows the fitted ttbar normalisation. With --qcd-ttsb lnN the ttbar sideband uses -rate_ttbar (and the "
         "QCD lnN). --no-link-morphed-ttbar: the old fixed subtraction inside the QCD template",
)
parser.add_argument(
    "--thu-hh",
    action="store_true",
    default=False,
    help="Drop the QCDscale_ggHH and mtop_ggHH lnN: use when the workspace is built with the HH model option "
         "doklDependentUnc=True, whose THU_HH nuisance covers both",
)
parser.add_argument(
    "--sidebands",
    choices=["cmass", "cmasscat", "cscore"],
    default=None,
    help="Boosted only: add shape channels in the sidebands and free rates (implies --rate-params), all cards in <output>/combined. "
         "Always: region E, inclusive, TTbar/(TTbar+QCD) (QCD from F_postW; rate_ttbar shared with the SR, own rate_QCD_E). "
         "Plus region C (QCD from A_postW; own rate_ttbar_C, QCD rate shared with the SR): 'cmass' = inclusive, subleading mass "
         "(rate_QCD); 'cmasscat' = per category, subleading mass (rate_QCD_<cat>); 'cscore' = inclusive, TTbar/(TTbar+QCD) "
         "(rate_QCD). The score needs the input made by add_boosted_score_hist.py",
)

args = parser.parse_args()
if args.transformed and not (args.single_ggf or args.no_dnn_cuts):
    parser.error("--transformed needs --single-ggf or -ndnn")
if args.single_ggf and not args.boosted:
    parser.error("--single-ggf is only implemented for the boosted analysis (--boosted)")
if args.require_template_weight is None:
    args.require_template_weight = args.fit_sidebands or args.sidebands is not None
if args.sidebands:
    if args.fit_sidebands or args.merge_ttbar != "none" or args.merge_qcd != "none":
        parser.error("--sidebands defines its own channels and rate names: not with --fit-sidebands / --merge-ttbar / --merge-qcd")
    args.rate_params = True
if args.fit_sidebands:
    args.rate_params = True
if (args.fit_sidebands or args.rate_params) and not args.boosted:
    parser.error("--fit-sidebands / --rate-params are only implemented for the boosted analysis (--boosted)")
if (args.merge_qcd != "none" or args.merge_ttbar != "none") and not args.rate_params:
    parser.error("--merge-qcd / --merge-ttbar need --rate-params (or --fit-sidebands)")
if args.merge_ttsb != "none" and not args.fit_sidebands:
    parser.error("--merge-ttsb needs --fit-sidebands")
if args.ttsb_ttbar_score_cut is not None:
    if not args.fit_sidebands:
        parser.error("--ttsb-ttbar-score-cut needs --fit-sidebands")
    if not 0 < args.ttsb_ttbar_score_cut < 1:
        parser.error(f"--ttsb-ttbar-score-cut must be in (0, 1), got {args.ttsb_ttbar_score_cut}")
if args.ttsb_hightt_qcd_unc is not None and args.ttsb_ttbar_score_cut is None:
    parser.error("--ttsb-hightt-qcd-unc needs --ttsb-ttbar-score-cut")
if args.merge_ttsb != "none" and args.merge_ttbar != "all":
    logging.warning("--merge-ttsb without --merge-ttbar all: the merged ttbar sideband only constrains a "
                    "yield-weighted sum of the per-category ttbar rateParams")
if args.fit_range is not None and args.fit_range[0] >= args.fit_range[1]:
    parser.error(f"--fit-range: LOW must be smaller than HIGH, got {args.fit_range}")
if args.subtract_morphed_ttbar and args.clip_negative_bins:
    parser.error("--subtract-morphed-ttbar subtracts the morphed ttbar from a single data (era) histogram: "
                 "not with --clip-negative-bins, which clips every era histogram separately")
if args.single_bin:
    args.nbins = 1
# --flat-signal: the binning is flat in the SM VBF signal in the categories with "vbf" in their name, in the SM ggF signal otherwise
FLAT_SIGNAL_PROCESS_GGF = "ggHH_kl_1_kt_1_13p6TeV_hbbhbb"
FLAT_SIGNAL_PROCESS_VBF = "qqHH_CV_1_C2V_1_kl_1_13p6TeV_hbbhbb"

# BLINDED_REGION_PREFIX = "boosted_signal_region_D"
# Signal processes (names of sig_bkg_dict) of the SM point, used for the placeholder data_obs of blinded cards
# SM_SIGNAL_PROCESSES = ["ggHH_kl_1_kt_1_13p6TeV_hbbhbb", "qqHH_CV_1_C2V_1_kl_1_13p6TeV_hbbhbb"]

LUMI_YAML = Path(__file__).parent.parent / "configs" / "HH4b_common" / "params" / "lumi_systematics.yaml"
with open(LUMI_YAML) as f:
    lumi_cfg = yaml.safe_load(f)
lumi_sys_values = lumi_cfg["lumi_systematics"]

# Values taken from previous datacard:
# https://gitlab.cern.ch/cms-analysis/hig/HIG-24-010/datacards/-/blob/master/AN-23-184/merged_channel/vbf/combined.txt?ref_type=heads
# Recommendations in case of update:
# https://twiki.cern.ch/twiki/bin/view/LHCPhysics/LHCHWGHHRecommendations
# Asymmetric lnN values are written to the datacard as value[0]/value[1], which combine reads as
# kappa(-1 sigma)/kappa(+1 sigma): give them in the order (down, up).
BR_HBB = (0.975, 1.025)  # <-- not found
PDF_HIGGS_QQHH = 1.027  # 1.027<-- not found
PDF_HIGGS_GGHH = 1.021  # 1.0192
ALPHAS_GGHH = 1.021  # 1.0149
ALPHAS_QQHH = 1.021  # <-- not found
SCALE_GGHH = (0.951, 1.021)  # (0.9515, 1.0207)
MTOP_GGHH = (0.82, 1.04)  # (0.84, 1.05)
SCALE_QQHH = (0.9997, 1.0005)  # TODO: check value, LHCHWG HH recommendations (VBF HH: +0.03% / -0.04%)
# ttbar inclusive cross section (TOP PAG NNLO+NNLL reference), only needed as long as ttbar has no rateParam
SCALE_TTBAR = (0.964, 1.024)  # TODO: check value
PDF_GG = 1.03  # TODO: check value (PDF + alpha_s) <-- Do I need one for VBF too?

# Theory acceptance uncertainties, built from the lhe_scale / lhe_pdf weight variations
# (normalised to the inclusive cross section, so they do not overlap with the lnN above)
LHE_SCALE_VARIATIONS = [f"lhe_scale_{var}{shift}" for var in ("muR", "muF", "muRmuF") for shift in ("Up", "Down")]
LHE_PDF_EIGENVECTORS = [f"lhe_pdf_eigenvector{i}Up" for i in range(1, 101)]

input_dir = os.path.dirname(f"{args.input_data[0]}/")

if args.subtract_morphed_ttbar:
    # Without the option, the ttbar MC in *_postW has its plain MC weight: subtracting it would be wrong, silently
    # input_dir is the coffea file itself with -i <dir>/output_all.coffea
    config_json = os.path.join(input_dir if os.path.isdir(input_dir) else (os.path.dirname(input_dir) or "."), "config.json")
    try:
        with open(config_json) as f:
            ttbar_postW = json.load(f)["workflow"]["workflow_options"].get("bkg_morphing_ttbar_postW", False)
    except (OSError, KeyError) as e:
        raise RuntimeError(f"--subtract-morphed-ttbar: cannot read the workflow options from {config_json} ({e!r})")
    if not ttbar_postW:
        raise RuntimeError("--subtract-morphed-ttbar needs an input produced with the workflow option "
                           "bkg_morphing_ttbar_postW=True (morphing weight on the ttbar MC in *_postW)")

if not os.path.exists(args.output):
    os.makedirs(args.output)


# Define signal, background, and data datasets
# == Layout: {"signal"/"data"/"background": {process_name: [dataset names as in the coffea file]}}
# Data datasets listed under "background" are taken from bkg_region_name and reweighted (data-driven background);
# they are listed with their plain names, the "_background" suffix is added internally.
if not args.boosted:
    sig_bkg_dict = {
            "signal": {
                "ggHH_kl_1_kt_1_13p6TeV_hbbhbb": ["GluGlutoHHto4B_spanet_kl-1p00_kt-1p00_c2-0p00_2022_postEE"],
                "ggHH_kl_2p45_kt_1_13p6TeV_hbbhbb": ["GluGlutoHHto4B_spanet_kl-2p45_kt-1p00_c2-0p00_2022_postEE"],
                "ggHH_kl_5_kt_1_13p6TeV_hbbhbb": ["GluGlutoHHto4B_spanet_kl-5p00_kt-1p00_c2-0p00_2022_postEE"],
                },
            "data": {
                # This needs to have this name, and only be one category
                "data_obs": ["DATA_JetMET_JMENano_E_2022_postEE_EraE", "DATA_JetMET_JMENano_F_2022_postEE_EraF", "DATA_JetMET_JMENano_G_2022_postEE_EraG"]
                },
            "background": {
                "bbbb_background": ["DATA_JetMET_JMENano_E_2022_postEE_EraE", "DATA_JetMET_JMENano_F_2022_postEE_EraF", "DATA_JetMET_JMENano_G_2022_postEE_EraG"]
                }
            }
else:
    sig_bkg_dict = {
            "signal": {
                # ggF samples must match the ggf basis of hh_model_13p6TeV:model_default (kl = 1, 2.45, 5)
                "ggHH_kl_1_kt_1_13p6TeV_hbbhbb":    ["GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8_2024"],
                "ggHH_kl_2p45_kt_1_13p6TeV_hbbhbb": ["GluGluHHto4B_Par-c2-0p00-kl-2p45-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8_2024"],
                "ggHH_kl_5_kt_1_13p6TeV_hbbhbb":    ["GluGluHHto4B_Par-c2-0p00-kl-5p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8_2024"],
                "qqHH_CV_1_C2V_1_kl_1_13p6TeV_hbbhbb":             ["VBFHHto4B_Par-CV-1-C2V-1-C3-1_TuneCP5_13p6TeV_madgraph-pythia8_2024"],
                "qqHH_CV_1_C2V_0_kl_1_13p6TeV_hbbhbb":              ["VBFHHto4B_Par-CV-1-C2V-0-C3-1_TuneCP5_13p6TeV_madgraph-pythia8_2024"],
                "qqHH_CV_m0p758_C2V_1p44_kl_m19p3_13p6TeV_hbbhbb":  ["VBFHHto4B_Par-CV-m0p758-C2V-1p44-C3-m19p3_TuneCP5_13p6TeV_madgraph-pythia8_2024"],
                "qqHH_CV_1p74_C2V_1p37_kl_14p4_13p6TeV_hbbhbb":     ["VBFHHto4B_Par-CV-1p74-C2V-1p37-C3-14p4_TuneCP5_13p6TeV_madgraph-pythia8_2024"],
                "qqHH_CV_m0p962_C2V_0p959_kl_m1p43_13p6TeV_hbbhbb": ["VBFHHto4B_Par-CV-m0p962-C2V-0p959-C3-m1p43_TuneCP5_13p6TeV_madgraph-pythia8_2024"],
                "qqHH_CV_m1p60_C2V_2p72_kl_m1p36_13p6TeV_hbbhbb":   ["VBFHHto4B_Par-CV-m1p60-C2V-2p72-C3-m1p36_TuneCP5_13p6TeV_madgraph-pythia8_2024"],
            },
            "data": {
                # This needs toTTto2L2Nu_2024 have this name, and only be one category
                "data_obs": ["DATA_JetMET0_HH4bBoosted_2024_EraC", "DATA_JetMET0_HH4bBoosted_2024_EraD", "DATA_JetMET0_HH4bBoosted_2024_EraE", "DATA_JetMET0_HH4bBoosted_2024_EraF", "DATA_JetMET0_HH4bBoosted_2024_EraG", "DATA_JetMET0_HH4bBoosted_2024_EraH", "DATA_JetMET0_HH4bBoosted_2024_EraI", "DATA_JetMET1_HH4bBoosted_2024_EraC", "DATA_JetMET1_HH4bBoosted_2024_EraD", "DATA_JetMET1_HH4bBoosted_2024_EraE", "DATA_JetMET1_HH4bBoosted_2024_EraF", "DATA_JetMET1_HH4bBoosted_2024_EraG", "DATA_JetMET1_HH4bBoosted_2024_EraH", "DATA_JetMET1_HH4bBoosted_2024_EraI"]
            },
            "background": {
                "QCD_background": ["DATA_JetMET0_HH4bBoosted_2024_EraC", "DATA_JetMET0_HH4bBoosted_2024_EraD", "DATA_JetMET0_HH4bBoosted_2024_EraE", "DATA_JetMET0_HH4bBoosted_2024_EraF", "DATA_JetMET0_HH4bBoosted_2024_EraG", "DATA_JetMET0_HH4bBoosted_2024_EraH", "DATA_JetMET0_HH4bBoosted_2024_EraI", "DATA_JetMET1_HH4bBoosted_2024_EraC", "DATA_JetMET1_HH4bBoosted_2024_EraD", "DATA_JetMET1_HH4bBoosted_2024_EraE", "DATA_JetMET1_HH4bBoosted_2024_EraF", "DATA_JetMET1_HH4bBoosted_2024_EraG", "DATA_JetMET1_HH4bBoosted_2024_EraH", "DATA_JetMET1_HH4bBoosted_2024_EraI"],
                "TTto2L2Nu": ["TTto2L2Nu_2024"],
                "TTto4Q": ["TTto4Q_2024"],
                "TTtoLNu2Q": ["TTtoLNu2Q_2024"],
                }
            }

SCORE_VARIABLE = "TTbarQCDDiscriminant"

# --subtract-morphed-ttbar with --link-morphed-ttbar: the morphed ttbar of the source region (*_postW) is its own process,
# built from copies of the ttbar MC datasets ("<dataset>_morphed", sample "<sample>_morphed", made in create_new_region),
# entering with the rateParam -rate_QCD * rate_ttbar. Kept out of sig_bkg_dict, so that it is never taken as an MC background
# (normalisation factor, ttbar rateParam, lnN of the ttbar).
LINK_MORPHED_TTBAR = bool(args.boosted and args.subtract_morphed_ttbar and args.link_morphed_ttbar and args.rate_params)
if args.subtract_morphed_ttbar and args.link_morphed_ttbar and not LINK_MORPHED_TTBAR:
    logging.warning("--link-morphed-ttbar needs rateParams (--rate-params / --fit-sidebands / --sidebands): "
                    "fixed subtraction of the morphed ttbar at its nominal normalisation instead")
MORPHED_SUFFIX = "_morphed"
TTSUB_PROCESS = "QCD_ttsub"
ttsub_dict = {
    TTSUB_PROCESS: [f"{d}{MORPHED_SUFFIX}" for datasets in sig_bkg_dict["background"].values() for d in datasets if "DATA" not in d]
} if LINK_MORPHED_TTBAR else {}

# Define the new region name
# region_info: {datacard region: {"kind": "SR" / "QCDsb" / "TTsb", "category": category}}
region_info = {}
def input_vbf_score_cut():
    """VBF score cut of catdnnvbf of the input (see --vbf-cut)."""
    if args.vbf_cut is not None:
        return args.vbf_cut
    try:
        with open(os.path.join(input_dir, "config.json")) as f:
            options = json.load(f)["workflow"]["workflow_options"]
    except (OSError, KeyError) as e:
        logging.warning(f"Could not read the workflow options from config.json ({e!r}), VBF cut 0.9")
        return 0.9
    if options.get("boosted_vbf_score_cut") is not None:
        return float(options["boosted_vbf_score_cut"])
    binning = options.get("boosted_dnn_fit_binning")
    if isinstance(binning, str):
        with open(binning) as f:
            binning = json.load(f)
    if isinstance(binning, dict) and binning.get("vbf_cut") is not None:
        return float(binning["vbf_cut"])
    return 0.9


if args.boosted:
    if args.single_ggf:
        region_name_list = ["catdnnvbf", "catdnnggf"]
        dnn_fit_suffix = "_transformed" if args.transformed else ""
        # the transformed VBF histogram starts at the cut, the fine one is cut to (VBF cut, 1]
        vbf_fit_range = None if args.transformed else (input_vbf_score_cut(), 1.0)
        logging.info(f"Single ggF category: {region_name_list}, fit range of catdnnvbf {vbf_fit_range}")
    elif args.no_dnn_cuts:
        region_name_list = ["cat09vbf", "cat95", "cat80", "cat65"]
        # --transformed: the variable-width histograms of each category, sig_bkg_dnn_score_*vsBKG_transformed_<cat>
        # (workflow option boosted_dnn_fit_binning); they start at the VBF cut, so no fit range is needed
        dnn_fit_suffix = "_transformed" if args.transformed else ""
        # cat09vbf, fine histograms: VBF score > boosted_vbf_score_cut of the run (0.9 for older runs), fit in (cut, 1]
        vbf_fit_range = None if args.transformed else (input_vbf_score_cut(), 1.0)
        logging.info(f"cat09vbf fit range {vbf_fit_range}")
    else:
        region_name_list = ["catvbf", "cat1", "cat2", "cat3"]
    sig_region_name = []
    bkg_region_name = []
    for reg in region_name_list:
        sig_region_name.append(f"boosted_signal_region_D_{reg}")
        bkg_region_name.append(f"boosted_control_region_B_{reg}_postW")
    region_definitions = {}
    ttsb_to_merge = []  # --merge-ttsb: (category, fit variable)

    def add_ttsb_region(name, definition, info):
        """A ttbar sideband card, or with --ttsb-ttbar-score-cut two cards (<name>_lowtt / <name>_hightt), each the yield of the
        ttbar sideband in one range of the ttbar score (fit_range of the one-bin card)."""
        if args.ttsb_ttbar_score_cut is None:
            region_definitions[name] = definition
            region_info[name] = info
            return
        cut = args.ttsb_ttbar_score_cut
        for suffix, score_range in (("lowtt", (0.0, cut)), ("hightt", (cut, 1.0))):
            region_definitions[f"{name}_{suffix}"] = {**definition, "fit_variable": args.ttsb_score_variable}
            region_info[f"{name}_{suffix}"] = {**info, "fit_range": score_range, "ttsb_bin": suffix}
    # The global normalisation of the QCD template is always taken from C / A_postW (inclusive)
    norm_regions = {
        "sig_control_region_name": "boosted_signal_sideband_region_C",
        "bkg_control_region_name": "boosted_control_sideband_region_A_postW",
    }
    for name, sig, bkg in zip(region_name_list, sig_region_name, bkg_region_name):
        if args.single_ggf:
            fit_var = ("sig_bkg_dnn_score_VBFvsBKG" if "vbf" in name else "sig_bkg_dnn_score_ggFvsBKG") + dnn_fit_suffix
        elif args.no_dnn_cuts:
            fit_var = "sig_bkg_dnn_score_VBFvsBKG" if "vbf" in name else "sig_bkg_dnn_score_ggFvsBKG"
            if args.transformed:
                fit_var += f"{dnn_fit_suffix}_{name}"
        else:
            fit_var = "SubLeadingHiggsMass"
        region_definitions[f"HH4b_merged_{name}"] = {
                "fit_variable": fit_var,
                "sig_region_name": sig,
                "bkg_region_name": bkg,
                **norm_regions,
                }
        region_info[f"HH4b_merged_{name}"] = {
                "kind": "SR", "category": name,
                "fit_range": (vbf_fit_range if "vbf" in name else args.fit_range) if args.single_ggf
                             else vbf_fit_range if (args.no_dnn_cuts and "vbf" in name) else args.fit_range,
                }
        if args.fit_sidebands:
            # One-bin sideband cards (rebinned to a single bin below)
            region_definitions[f"HH4b_qcdsb_{name}"] = {
                    "fit_variable": fit_var,
                    "sig_region_name": f"boosted_signal_sideband_region_C_{name}",
                    "bkg_region_name": f"boosted_control_sideband_region_A_{name}_postW",
                    **norm_regions,
                    }
            region_info[f"HH4b_qcdsb_{name}"] = {"kind": "QCDsb", "category": name}
            if args.merge_ttsb == "all" or (args.merge_ttsb == "ggfvsvbf" and "vbf" not in name):
                ttsb_to_merge.append((name, fit_var))
            else:
                add_ttsb_region(f"HH4b_ttsb_{name}", {
                        "fit_variable": fit_var,
                        "sig_region_name": f"boosted_signal_ttbar_region_E_{name}",
                        "bkg_region_name": f"boosted_control_ttbar_region_F_{name}_postW",
                        **norm_regions,
                        }, {"kind": "TTsb", "category": name})
    # Merged ttbar sideband: E / F_postW summed over all categories, a single one-bin card. As only the yield
    # enters (flow folded), the variable the histograms are taken from does not matter: with different fit
    # variables per category (--no-dnn-cuts) the most common one is used, so the card is written to its directory.
    if ttsb_to_merge:
        fit_vars = [fit_var for _, fit_var in ttsb_to_merge]
        fit_var = max(fit_vars, key=fit_vars.count)
        merged_cat = "merged" if ttsb_to_merge == "all" else "merged_ggf"
        components = [(name, f"boosted_signal_ttbar_region_E_{name}", f"boosted_control_ttbar_region_F_{name}_postW")
                      for name, _ in ttsb_to_merge]
        add_ttsb_region(f"HH4b_ttsb_{merged_cat}", {
                "fit_variable": fit_var,
                "sig_region_name": [c[1] for c in components],
                "bkg_region_name": [c[2] for c in components],
                **norm_regions,
                }, {"kind": "TTsb", "category": merged_cat, "components": components})

    if args.sidebands:
        sideband_channels = [("Esb", "incl", SCORE_VARIABLE, "boosted_signal_ttbar_region_E", "boosted_control_ttbar_region_F_postW")]
        if args.sidebands == "cmasscat":
            sideband_channels += [("Csb", name, "SubLeadingHiggsMass", f"boosted_signal_sideband_region_C_{name}",
                                   f"boosted_control_sideband_region_A_{name}_postW") for name in region_name_list]
        else:
            sideband_channels.append(("Csb", "incl", "SubLeadingHiggsMass" if args.sidebands == "cmass" else SCORE_VARIABLE,
                                      "boosted_signal_sideband_region_C", "boosted_control_sideband_region_A_postW"))
        for kind, name, fit_variable, sig, bkg in sideband_channels:
            region_definitions[f"HH4b_{kind}_{name}"] = {
                    "fit_variable": fit_variable, "sig_region_name": sig, "bkg_region_name": bkg, **norm_regions}
            # --fit-range is meant for the fit variable of the signal regions: only applied if the sideband fits the same one
            same_variable = fit_variable == "SubLeadingHiggsMass" and not args.no_dnn_cuts and not args.single_ggf
            region_info[f"HH4b_{kind}_{name}"] = {"kind": kind, "category": name, "fit_range": args.fit_range if same_variable else None}

else:
    region_definitions = {
            "ggHH": {
                "fit_variable": "sig_bkg_dnn_score",
                "sig_region_name": "4b_signal_region",
                "bkg_region_name": "2b_signal_region_postW",
                "sig_control_region_name": "4b_control_region",
                "bkg_control_region_name": "2b_control_region_postW",
                }
            }
    region_info = {"ggHH": {"kind": "SR", "category": "ggHH"}}


def get_year(pocketcoffea_year, year_type=0):
    """Get year string for datacard from PocketCoffea version.

    :param year_type: There are three different ways, how year is used.
                      - separated by pre/post eras (year_type=0)
                      - actual year (year_type=1)
                      - separated by parking/no-parking (year_type=2)
    """
    # Different categories for how to separated years/datataking periods
    dict_year_type = [
            {"2022_preEE": "2022", "2022_postEE": "2022EE", "2023_preBPix": "2023", "2023_postBPix": "2023BPIX", "2024": "2024"},
            {"2022_preEE": "2022", "2022_postEE": "2022", "2023_preBPix": "2023", "2023_postBPix": "2023", "2024": "2024"},
            {"2022_preEE": "2022", "2022_postEE": "2022", "2023_preBPix": "2023", "2023_postBPix": "2023ParkingHH", "2024": "2024"}  # <-- Probably wrong. But used for background datadriven
            ]
    try:
        return dict_year_type[year_type][pocketcoffea_year]
    except:
        raise ValueError(f"Wrong values for either input year: {pocketcoffea_year} or year_type: {year_type}")


# Jet types (prefix of the PocketCoffea jet variations, e.g. "AK8PFPuppi_JES_Total") reported as
# the AK4 / AK8 jet uncertainties. Variations of any other jet type (e.g. the merged "AK4Jet"
# collections) are not used in the datacards, so that two different variations never get the
# same datacard name.
JET_TYPE_TAGS = {"AK4PFPuppi": "AK4", "AK4PFchs": "AK4", "AK8PFPuppi": "AK8"}


def is_unused_jet_variation(pocketcoffea_name):
    """True for JES/JER variations of a jet type not listed in JET_TYPE_TAGS"""
    jet_type, _, jet_variation = pocketcoffea_name.partition("_")
    return jet_type.startswith("AK") and jet_variation in ("JES_Total", "JER") and jet_type not in JET_TYPE_TAGS


def get_uncertainty_name(pocketcoffea_name, year):
    """Get conventional datacard name for systematic uncertainties"""
    year_tag = get_year(year, year_type=0)
    # Jet variations: "<jet type>_JES_Total" / "<jet type>_JER"
    jet_type, _, jet_variation = pocketcoffea_name.partition("_")
    if jet_type.startswith("AK") and jet_variation in ("JES_Total", "JER"):
        jet_tag = JET_TYPE_TAGS[jet_type]
        # In the boosted analysis AK4 and AK8 jets are varied separately (not seen in the
        # datacards of HIG-24-010); the resolved analysis keeps the plain names for AK4 jets
        jet_prefix = "" if (not args.boosted and jet_tag == "AK4") else f"{jet_tag}_"
        if jet_variation == "JES_Total":
            return f"CMS_scale_j_{jet_prefix}{year_tag}"
        return f"CMS_res_j_{jet_prefix}{year_tag}"

    energy = "13p6TeV" if str(year).startswith("202") else "13TeV"
    unc_map = {
        "pileup": f"CMS_pileup_{year_tag}",
        "sf_partonshower_isr": "ps_isr",
        "sf_partonshower_fsr": "ps_fsr",
        # TXbb tagging scale factor (added to the histograms by add_boosted_txbb_syst.py), one nuisance for all working points
        "sf_txbb_fixed_multiple_wp": f"CMS_eff_bb_txbb_{year_tag}",
        "lumi": f"lumi_{energy}_{get_year(year, year_type=1)}",
        }
    if pocketcoffea_name in unc_map.keys():
        return unc_map[pocketcoffea_name]
    # Variations connected to b-tag SF
    elif "btag" in pocketcoffea_name:
        variation = pocketcoffea_name.split("_")[-1]
        if "heavy" in pocketcoffea_name:
            return f"CMS_btag_fixedWP_bc_{variation}_{year}"
        elif "light" in pocketcoffea_name:
            return f"CMS_btag_fixedWP_light_{variation}_{year}"
        else:
            raise ValueError(f"Unclear flavour type for b-tag correction {pocketcoffea_name}. Should contain 'light' or 'heavy' in name")
    else:
        raise ValueError(f"Did not found name mapping for {pocketcoffea_name}")

def add_variation_axis(histogram):
    """Return a histogram with an extra variation axis ('nominal'), preserving values+variances."""
    # build new axes
    axes = list(histogram.axes)
    var_axis = hist.axis.StrCategory(["nominal"], name="variation", label="Variation")

    cat_idx = next((i for i, ax in enumerate(axes) if getattr(ax, "name", None) == "cat"), None)
    if cat_idx is None:
        raise ValueError(f"Histogram has no 'cat' axis: {histogram.axes}")
    var_idx = cat_idx + 1
    new_axes = axes[:var_idx] + [var_axis] + axes[var_idx:]

    # create new histogram
    try:
        new_hist = hist.Hist(*new_axes, storage=hist.storage.Weight())
    except:
        breakpoint()

    # --- copy content (the variation axis only has 'nominal' at index 0) ---
    sl_new = [slice(None)] * new_hist.ndim
    sl_new[var_idx] = 0
    new_hist.view(flow=True)[tuple(sl_new)] = histogram.view(flow=True)

    return new_hist


def fold_flow(histogram, axis=-1):
    """Return a copy of the histogram with under-/overflow of `axis` added to the first/last bin.

    The Datacard only reads the in-range bins, so without folding events outside the axis range
    (e.g. a score of exactly 1.0 for Regular(0, 1)) would silently be dropped.
    """
    new_hist = histogram.copy()
    traits = new_hist.axes[axis].traits
    view = new_hist.view(flow=True)
    view_ax = np.moveaxis(view, axis, -1)  # still a view into new_hist
    for field in ("value", "variance"):
        if traits.underflow:
            view_ax[field][..., 1] += view_ax[field][..., 0]
            view_ax[field][..., 0] = 0
        if traits.overflow:
            view_ax[field][..., -2] += view_ax[field][..., -1]
            view_ax[field][..., -1] = 0
    return new_hist


def cut_range(histogram, low, high):
    """Return the histogram restricted to [low, high] on the variable axis (last axis).

    Slicing in hist moves the removed content into the flow bins, so these are zeroed afterwards
    to really drop the events outside the range. If `low`/`high` are not on a bin edge, the bin
    containing them is kept.
    """
    axis = histogram.axes[-1]
    new_hist = histogram[{axis.name: slice(hist.loc(low), hist.loc(high))}]
    edges = new_hist.axes[-1].edges
    if not (np.isclose(edges[0], low) and np.isclose(edges[-1], high)):
        logger.warning(f"Fit range [{low}, {high}] does not match the bin edges of {axis.name}, using [{edges[0]}, {edges[-1]}]")
    traits = new_hist.axes[-1].traits
    view_ax = np.moveaxis(new_hist.view(flow=True), -1, 0)
    for field in ("value", "variance"):
        if traits.underflow:
            view_ax[field][0] = 0
        if traits.overflow:
            view_ax[field][-1] = 0
    return new_hist


def compute_min_stat_edges(histograms, category, bkg_datasets, meta_dict, max_rel_unc=None, min_yield=None, negative_datasets=()):
    """Bin edges for which every bin of the total background fulfills the minimum statistics requirement.

    Adjacent bins of the variable axis (last axis) are merged from right to left (the high-score side matters most)
    until the summed nominal background has a yield > 0, >= `min_yield` and a relative stat. uncertainty <= `max_rel_unc`.
    A remaining low-side tail not fulfilling the requirement is merged into the first bin.

    :param histograms: histograms of a single variable, layout {sample: {dataset: hist}}
    :param bkg_datasets: background datasets (as in the histograms) entering the total background
    :param negative_datasets: datasets subtracted from the total background (QCD_ttsub of --link-morphed-ttbar)
    """
    values, variances, edges = summed_nominal(histograms, category, bkg_datasets, meta_dict, "background",
                                              negative_datasets=negative_datasets)

    new_edges = [edges[-1]]
    acc_val, acc_var = 0.0, 0.0
    for i in reversed(range(len(values))):
        acc_val += values[i]
        acc_var += variances[i]
        if bkg_bin_passes(acc_val, acc_var, max_rel_unc, min_yield):
            new_edges.append(edges[i])
            acc_val, acc_var = 0.0, 0.0
    if not np.isclose(new_edges[-1], edges[0]):
        if len(new_edges) > 1:
            new_edges[-1] = edges[0]
        else:
            new_edges.append(edges[0])
    new_edges = np.array(new_edges[::-1])

    # Report the resulting background statistics per bin
    bin_val = merge_bins(values, edges, new_edges)
    bin_unc = np.sqrt(merge_bins(variances, edges, new_edges))
    logger.info(f"Min-stat rebinning for {category}: {len(edges) - 1} -> {len(new_edges) - 1} bins, edges {new_edges.tolist()}")
    logger.info(f"  bkg yield per bin: {np.round(bin_val, 2).tolist()}")
    logger.info(f"  bkg rel. unc. per bin: {np.round(bin_unc / np.where(bin_val > 0, bin_val, np.nan), 3).tolist()}")
    return new_edges


def summed_nominal(histograms, category, datasets, meta_dict, what, negative_datasets=()):
    """Nominal values, variances (in-range bins) and edges of the variable axis, summed over `datasets` in `category`
    (`negative_datasets` with a minus sign, their variance added)"""
    values, variances, edges = 0.0, 0.0, None
    for dataset in list(datasets) + list(negative_datasets):
        sign = -1.0 if dataset in negative_datasets else 1.0
        sample = meta_dict[dataset]["sample"]
        if dataset not in histograms.get(sample, {}):
            continue
        histogram = histograms[sample][dataset]
        selection = {"cat": category}
        if "variation" in histogram.axes.name:
            selection["variation"] = "nominal"
        # Flow bins were already folded in create_new_region
        view = histogram[selection].view(flow=False)
        values = values + sign * view["value"]
        variances = variances + view["variance"]
        edges = histogram.axes[-1].edges
    if edges is None:
        raise ValueError(f"No {what} histograms found for category {category}")
    return np.asarray(values, dtype=float), np.asarray(variances, dtype=float), edges


def bkg_bin_passes(val, var, max_rel_unc=None, min_yield=None):
    """Minimum statistics requirement on the total background of one bin"""
    if val <= 0:
        return False
    if min_yield is not None and val < min_yield:
        return False
    if max_rel_unc is not None and np.sqrt(var) / val > max_rel_unc:
        return False
    return True


def merge_bins(values, edges, new_edges):
    """Sum the per-bin `values` on `edges` into the bins of `new_edges` (a subset of `edges`)"""
    idx = np.searchsorted(edges, new_edges[:-1] + 0.5 * np.min(np.diff(edges))) - 1
    return np.add.reduceat(values, idx)


def flat_signal_partitions(signal, edges, n_max):
    """Most equal-signal partitions of `signal` into exactly N bins, for every N in [1, n_max]: {N: edges}.

    The new edges are a subset of `edges`. For each N, the partition minimises sum_b (s_b - total / N)^2 over all
    ways to merge the input bins into N bins with positive signal each (dynamic programming; for fixed N this is
    the same as minimising sum_b s_b^2, so one pass gives every N). The input binning limits how flat it can get:
    an N that cannot be built (fewer input bins with signal than N) is missing from the result.
    """
    signal = np.asarray(signal, dtype=float)
    m = len(signal)
    cum = np.concatenate([[0.0], np.cumsum(signal)])
    # seg[i, j]: cost of one new bin made of the input bins i .. j - 1 (only for i < j and positive signal)
    seg_signal = cum[None, :] - cum[:, None]
    seg = np.where(np.triu(np.ones((m + 1, m + 1), dtype=bool), 1) & (seg_signal > 0), seg_signal**2, np.inf)
    del seg_signal
    cost = np.full(m + 1, np.inf)
    cost[0] = 0.0
    back, partitions = [], {}
    for n in range(1, n_max + 1):
        # cost[j]: best cost of the first j input bins in n bins; back[n - 1][j]: start of the last of these bins
        total_cost = cost[:, None] + seg
        start = np.argmin(total_cost, axis=0)
        cost = total_cost[start, np.arange(m + 1)]
        back.append(start)
        if np.isfinite(cost[m]):
            idx = [m]
            for k in range(n - 1, -1, -1):
                idx.append(back[k][idx[-1]])
            partitions[n] = np.asarray(edges)[idx[::-1]]
    return partitions


def compute_flat_signal_edges(histograms, category, sig_datasets, bkg_datasets, meta_dict, n_max,
                              max_rel_unc=None, min_yield=None, negative_datasets=()):
    """Flat-signal bin edges: the largest N in [1, n_max] whose most equal-signal partition (flat_signal_partitions)
    passes the background requirement in every bin. If not even a single bin passes, that single bin is returned
    with a warning."""
    signal, _, edges = summed_nominal(histograms, category, sig_datasets, meta_dict, "signal")
    bkg_val, bkg_var, bkg_edges = summed_nominal(histograms, category, bkg_datasets, meta_dict, "background",
                                                 negative_datasets=negative_datasets)
    if not np.allclose(edges, bkg_edges):
        raise ValueError(f"{category}: signal and background histograms have different binnings")
    total = signal.sum()
    if total <= 0:
        raise ValueError(f"Flat-signal rebinning for {category}: total SM signal {total} <= 0")

    partitions = flat_signal_partitions(signal, edges, n_max)
    chosen = None
    for n in sorted(partitions, reverse=True):
        new_edges = partitions[n]
        bin_val, bin_var = merge_bins(bkg_val, edges, new_edges), merge_bins(bkg_var, edges, new_edges)
        if all(bkg_bin_passes(v, s, max_rel_unc, min_yield) for v, s in zip(bin_val, bin_var)):
            chosen = n
            break
    if chosen is None:
        logger.warning(f"Flat-signal rebinning for {category}: even a single bin fails the background requirement")
        # new_edges and the bin sums are those of the last tried N = 1

    sig_frac = merge_bins(signal, edges, new_edges) / total
    logger.info(f"Flat-signal rebinning for {category}: {len(edges) - 1} -> {len(new_edges) - 1} bins "
                f"(max {n_max}, chosen N {chosen}), edges {np.round(new_edges, 5).tolist()}")
    logger.info(f"  SM signal fraction per bin: {np.round(sig_frac, 3).tolist()}")
    logger.info(f"  bkg yield per bin: {np.round(bin_val, 2).tolist()}")
    logger.info(f"  bkg rel. unc. per bin: {np.round(np.sqrt(bin_var) / np.where(bin_val > 0, bin_val, np.nan), 3).tolist()}")
    return new_edges


def process_yield(histograms, datasets, category, variation, meta_dict):
    """Total yield of a process (summed over its datasets) in `category` for a single variation"""
    total = 0.0
    for dataset in datasets:
        histogram = histograms[meta_dict[dataset]["sample"]][dataset]
        # Flow bins were already folded in create_new_region and are not read by the Datacard
        total += histogram[{"cat": category, "variation": variation}].values(flow=False).sum()
    return total


def as_list(labels):
    """A single region label or a list of them (regions summed, e.g. for the merged ttbar sideband) as a list"""
    return [labels] if isinstance(labels, str) else list(labels)


def summed_yield(histogram, labels):
    """Nominal yield and variance (flow included) of a histogram, summed over the categories `labels`"""
    value = variance = 0.0
    for label in as_list(labels):
        selection = {"cat": label}
        if "variation" in histogram.axes.name:
            selection["variation"] = "nominal"
        total = histogram[selection].sum(flow=True)
        value += total.value
        variance += total.variance
    return value, variance


def sum_nested(entries):
    """Sum a list of numbers or (nested) dicts of numbers key by key (sumw / cutflow of several regions)"""
    if isinstance(entries[0], dict):
        keys = dict.fromkeys(k for entry in entries for k in entry)
        return {k: sum_nested([entry[k] for entry in entries if k in entry]) for k in keys}
    return sum(entries[1:], copy.deepcopy(entries[0]))


def compute_norm_factor(histograms, num_label, denom_label, mc_bkg_datasets=(), subtract_denom_mc=False):
    """Global normalisation factor (sum(data, num_label) - sum(MC bkg, num_label)) / sum(data, denom_label).

    The reweighted data in denom_label only estimates the data-driven (QCD) part, so the MC backgrounds
    (e.g. ttbar) are subtracted in num_label: data-driven estimate + MC backgrounds = data in num_label.

    :param histograms: histograms of a single variable, layout {sample: {dataset: hist}}
    :param mc_bkg_datasets: MC background datasets subtracted from the data in num_label
    :param subtract_denom_mc: also subtract the MC backgrounds in denom_label (--subtract-morphed-ttbar: there the MC in
        the *_postW region carries the morphing weight, so it is the morphed ttbar contained in the morphed data)

    Returns the factor and its relative statistical uncertainty (from the data in both regions
    and the MC background statistics, added in quadrature).
    """
    sum_num = var_num = 0.0
    sum_mc = var_mc = 0.0
    sum_denom = var_denom = 0.0
    sum_mc_denom = var_mc_denom = 0.0
    for datasets in histograms.values():
        for dataset, histogram in datasets.items():
            if dataset in mc_bkg_datasets:
                value, variance = summed_yield(histogram, num_label)
                sum_mc += value
                var_mc += variance
                if subtract_denom_mc:
                    value, variance = summed_yield(histogram, denom_label)
                    sum_mc_denom += value
                    var_mc_denom += variance
                continue
            if "DATA" not in dataset or dataset.endswith("_background"):
                continue
            value, variance = summed_yield(histogram, num_label)
            sum_num += value
            var_num += variance
            value, variance = summed_yield(histogram, denom_label)
            sum_denom += value
            var_denom += variance
    if sum_denom == 0:
        raise ValueError(f"No data events in normalisation region {denom_label!r}")
    if sum_num - sum_mc <= 0:
        raise ValueError(f"Non-positive data - MC bkg in normalisation region {num_label!r}: {sum_num} - {sum_mc}")
    denom = sum_denom - sum_mc_denom
    if denom <= 0:
        raise ValueError(f"Non-positive data - morphed MC bkg in normalisation region {denom_label!r}: {sum_denom} - {sum_mc_denom}")
    factor = (sum_num - sum_mc) / denom
    rel_unc = np.sqrt((var_num + var_mc) / (sum_num - sum_mc)**2 + (var_denom + var_mc_denom) / denom**2)
    logger.info(f"Normalisation factor ({num_label} - MC bkg) / ({denom_label}"
                + (" - morphed MC bkg" if subtract_denom_mc else "")
                + f") = ({sum_num} - {sum_mc}) / ({sum_denom} - {sum_mc_denom}) = {factor:.5f} +- {rel_unc:.2%} (stat.)")
    return factor, rel_unc


def duplicate_category(histo, src_label, new_label, axis=0, scale=None):
    """Copy the histogram for a category from one region into a new one.

    Essentially all the required datasets/regions for the analysis are to be copied into the newly created region.
    If `scale` is given, the copied category is scaled by it and a 'nominal' variation axis is added
    (needed, because the scaled data is treated as an MC process in the datacard).
    """
    cat_axis = histo.axes[axis]
    if not isinstance(cat_axis, hist.axis.StrCategory):
        raise TypeError(f"Axis {axis} is not a StrCategory axis")

    src_labels = as_list(src_label)
    for label in src_labels:
        if label not in cat_axis:
            raise ValueError(f"Source label {label!r} not found in category axis")

    # build a new histoogram with the extended categories
    new_cats = list(cat_axis) + [new_label]
    new_axes = list(histo.axes)
    new_axes[axis] = hist.axis.StrCategory(new_cats, name=cat_axis.name, label=cat_axis.label)

    new_histo = hist.Hist(*new_axes, storage=hist.storage.Weight())

    # ---- copy over each old category one by one ----
    for cat in cat_axis:
        idx_old = histo.axes[axis].index(cat)
        idx_new = new_histo.axes[axis].index(cat)

        sl_old = [slice(None)] * histo.ndim
        sl_new = [slice(None)] * new_histo.ndim
        sl_old[axis] = idx_old
        sl_new[axis] = idx_new

        vals = histo.view(flow=True)[tuple(sl_old)]
        new_histo.view(flow=True)[tuple(sl_new)] = vals

    # ---- duplicate requested category (sum of the source categories, if several) ----
    idx_dst = new_histo.axes[axis].index(new_label)
    sl_dst = [slice(None)] * histo.ndim
    sl_dst[axis] = idx_dst

    # Copy, so that scaling does not modify the input histogram in place
    vals = None
    for label in src_labels:
        sl_src = [slice(None)] * histo.ndim
        sl_src[axis] = histo.axes[axis].index(label)
        src_vals = histo.view(flow=True)[tuple(sl_src)]
        if vals is None:
            vals = src_vals.copy()
        elif vals.dtype.names is None:
            vals += src_vals
        else:
            for field in vals.dtype.names:
                vals[field] += src_vals[field]
    if scale is None:
        new_histo.view(flow=True)[tuple(sl_dst)] = vals
    else:
        vals["value"] *= scale
        vals["variance"] *= scale**2

        new_histo.view(flow=True)[tuple(sl_dst)] = vals
        if "variation" not in new_histo.axes.name:
            new_histo = add_variation_axis(new_histo)

    return fold_flow(new_histo)


def add_theory_acceptance_variations(histograms, processes_by_production, meta_dict):
    """Add the QCD scale envelope and the PDF quadrature sum as shape variations
    `CMS_bbbb_hadronic_QCDScaleacc_{production}` / `CMS_bbbb_hadronic_PDFacc_{production}`.

    Must be called on the histograms in their final binning (envelope and quadrature sum are
    not additive over bins). Productions whose histograms lack the lhe_scale / lhe_pdf variations
    (i.e. processed without these weights) are skipped with a warning.
    Returns the new histograms and a dict {variation name: processes} for the shape systematics.
    """
    theory_shapes = {}
    for production, processes in processes_by_production.items():
        datasets = [d for p in processes for d in sig_bkg_dict["signal"][p]]
        if not datasets:
            continue
        samples = sorted({meta_dict[d]["sample"] for d in datasets})
        for variation_name, source_variations, combine in (
            (f"QCDscale_{production}_ACCEPT", LHE_SCALE_VARIATIONS, add_envelope_variation),
            (f"pdf_Higgs_{production}_ACCEPT", LHE_PDF_EIGENVECTORS, add_quadrature_variation),
        ):
            missing = [d for d in datasets
                       if not set(source_variations) <= set(histograms[meta_dict[d]["sample"]][d].axes["variation"])]
            if missing:
                logger.warning(f"No LHE variations for {missing}: {variation_name} not added")
                continue
            histograms = combine(histograms, variation_name, samples, source_variations, datasets=datasets)
            theory_shapes[variation_name] = processes
    return histograms, theory_shapes


def check_background_negative_bins(variable_hists, cat_name, clip=False):
    """Report the negative bins of the data-driven background of the category `cat_name` (the data of the `*_background` datasets, summed
    over the datasets), which come from the negative weights of the template weight. Raises if the integral is not positive. With `clip`
    the negative bins of every dataset histogram are set to 0 (value only: the variance is kept)."""
    total = None
    for sample, datasets in variable_hists.items():
        if not sample.endswith("_background"):
            continue
        for dataset, histogram in datasets.items():
            names = list(histogram.axes.name)
            index = [slice(None)] * histogram.ndim
            index[names.index("cat")] = histogram.axes["cat"].index(cat_name)
            if "variation" in names:
                index[names.index("variation")] = histogram.axes["variation"].index("nominal")
            values = histogram.view(flow=True)[tuple(index)]["value"]
            if clip:
                values[values < 0] = 0.0
            total = values.copy() if total is None else total + values
    if total is None:
        return
    bins = total[1:-1]  # without the underflow and overflow bins (they are folded into the first and last bin by fold_flow)
    negative = bins < 0
    logger.info(
        f"Data-driven background {cat_name}: integral {total.sum():.4g}, {int(negative.sum())}/{bins.size} negative bins"
        + (f", most negative {bins.min():.4g} (sum of the negative bins {bins[negative].sum():.4g})" if negative.any() else "")
        + (" [per-dataset negative bins clipped to 0]" if clip else "")
    )
    if total.sum() <= 0:
        message = f"The data-driven background of {cat_name} has a non-positive integral ({total.sum():.4g})"
        # After --subtract-morphed-ttbar this can be the result (no QCD left, e.g. in the ttbar sideband): with
        # --split-negative-bins the negative part enters the card as <name>_negative, only the total has to be positive
        if args.subtract_morphed_ttbar and args.split_negative_bins and args.rate_params:
            logger.warning(f"{message}, after the subtraction of the morphed ttbar: kept (negative part as <name>_negative)")
        else:
            raise ValueError(message)


def subtract_morphed_mc(variable_hists, cat_name, bkg_regions, mc_datasets, target_dataset, scale):
    """Subtract the morphed MC backgrounds (ttbar in the *_postW regions `bkg_regions`, which carries the morphing
    weight with bkg_morphing_ttbar_postW), scaled by the normalisation factor `scale`, from the data-driven background
    of the category `cat_name` (--subtract-morphed-ttbar):

        QCD(cat_name) = scale * (sum_data w - sum_MC w * w_MC)(bkg_regions)

    The data-driven background is a sum over the data (era) datasets: the whole subtraction goes into the histogram of
    `target_dataset` (only the sum enters the datacard). Nominal only (the data-driven background has no variations);
    the MC statistical variance is added. Returns the subtracted yield and the data-driven yield before the subtraction.
    """
    target = next((datasets[target_dataset] for datasets in variable_hists.values() if target_dataset in datasets), None)
    if target is None:
        raise KeyError(f"Data-driven background dataset {target_dataset} not found")
    total = None
    for datasets in variable_hists.values():
        for dataset, histogram in datasets.items():
            if dataset not in mc_datasets:
                continue
            for label in bkg_regions:
                selection = {"cat": label}
                if "variation" in histogram.axes.name:
                    selection["variation"] = "nominal"
                values = fold_flow(histogram[selection]).view(flow=True)
                if total is None:
                    total = values.copy()
                else:
                    for field in ("value", "variance"):
                        total[field] += values[field]
    if total is None:
        logger.warning(f"{cat_name}: no MC background found to subtract from the data-driven background")
        return 0.0, None
    index = [slice(None)] * target.ndim
    names = list(target.axes.name)
    index[names.index("cat")] = target.axes["cat"].index(cat_name)
    index[names.index("variation")] = target.axes["variation"].index("nominal")
    view = target.view(flow=True)[tuple(index)]  # basic indexing: a view into the target histogram
    if view.shape != total.shape:
        raise ValueError(f"{cat_name}: shape of the morphed MC {total.shape} does not match the data-driven background {view.shape}")
    before = sum(
        datasets[d][{"cat": cat_name, "variation": "nominal"}].sum(flow=True).value
        for datasets in variable_hists.values() for d in datasets if d.endswith("_background")
    )
    view["value"] -= scale * total["value"]
    view["variance"] += scale**2 * total["variance"]
    return scale * total["value"].sum(), before


def create_new_region(coffea_file, cat_name, sig_region_name, bkg_region_name, fit_variable, sig_control_region_name, bkg_control_region_name):
    """Create a new region in the coffea file, that contains all the regions we need for the analysis.

    `sig_region_name` / `bkg_region_name` can also be lists of regions, which are then summed
    (e.g. the merged ttbar sideband).
    """
    sig_regions, bkg_regions = as_list(sig_region_name), as_list(bkg_region_name)

    for key in ["sumw", "sumw2"]:
        # Only works, if all MC are in the signal region (will hopefully stay this way...)
        coffea_file[key][cat_name] = sum_nested([coffea_file[key][r] for r in sig_regions])
    # == adding cutflow ==
    presel_samples = [k for k in coffea_file["cutflow"]["presel"].keys()
                      if not k.endswith("_background") and not k.endswith(MORPHED_SUFFIX)]
    for key in presel_samples:
        coffea_file["cutflow"]["presel"][f"{key}_background"] = copy.deepcopy(coffea_file["cutflow"]["presel"][key])
        if LINK_MORPHED_TTBAR and f"{key}{MORPHED_SUFFIX}" in ttsub_dict[TTSUB_PROCESS]:
            coffea_file["cutflow"]["presel"][f"{key}{MORPHED_SUFFIX}"] = copy.deepcopy(coffea_file["cutflow"]["presel"][key])
    # sum_nested copies, as otherwise the "_background" entries below would also be added to the signal region cutflow
    coffea_file["cutflow"][cat_name] = sum_nested([coffea_file["cutflow"][r] for r in sig_regions])
    bkg_cutflow = sum_nested([coffea_file["cutflow"][r] for r in bkg_regions])
    for key in bkg_cutflow.keys():
        if "DATA" in key:
            coffea_file["cutflow"][cat_name][f"{key}_background"] = {}
            for subkey, subvalue in bkg_cutflow[key].items():
                coffea_file["cutflow"][cat_name][f"{key}_background"][f"{subkey}_background"] = subvalue
    # == variables ==
    # One global factor (from the fit variable, flow included) for all eras and variables
    mc_bkg_datasets = [d for datasets in sig_bkg_dict["background"].values() for d in datasets if "DATA" not in d]
    if args.separate_normalisation:
        norm_factor, norm_rel_unc = compute_norm_factor(coffea_file["variables"][fit_variable], sig_region_name, bkg_region_name, mc_bkg_datasets,
                                                        subtract_denom_mc=args.subtract_morphed_ttbar)
    else:
        norm_factor, norm_rel_unc = compute_norm_factor(coffea_file["variables"][fit_variable], sig_control_region_name, bkg_control_region_name, mc_bkg_datasets,
                                                        subtract_denom_mc=args.subtract_morphed_ttbar)
    # --subtract-morphed-ttbar: the morphed ttbar is subtracted from the background of the first data dataset
    data_driven_datasets = [d if d.endswith("_background") else f"{d}_background"
                            for datasets in sig_bkg_dict["background"].values() for d in datasets if "DATA" in d]
    for column in coffea_file["variables"].keys():
        sample_list = [s for s in coffea_file["variables"][column]
                       if not s.endswith("_background") and not s.endswith(MORPHED_SUFFIX)]
        for sample in sample_list:
            for dataset in list(coffea_file["variables"][column][sample]):
                histogram = coffea_file["variables"][column][sample][dataset]
                # Copy the histgam of Data and MC from the signal region.
                coffea_file["variables"][column][sample][dataset] = duplicate_category(histogram, sig_region_name, cat_name, axis=0)  # If Data, also copy from the background region
                if LINK_MORPHED_TTBAR and dataset in mc_bkg_datasets:
                    # --link-morphed-ttbar: the morphed ttbar of the source region, scaled by the normalisation factor, all
                    # variations (template of QCD_ttsub). Extend the copy from earlier passes if it exists.
                    morphed_sample, morphed_dataset = f"{sample}{MORPHED_SUFFIX}", f"{dataset}{MORPHED_SUFFIX}"
                    base = coffea_file["variables"][column].get(morphed_sample, {}).get(morphed_dataset, histogram)
                    coffea_file["variables"][column].setdefault(morphed_sample, {})[morphed_dataset] = duplicate_category(
                        base, bkg_region_name, cat_name, axis=0, scale=norm_factor)
                if "DATA" in dataset:
                    bkg_sample, bkg_dataset = f"{sample}_background", f"{dataset}_background"
                    # Extend the background histogram from earlier passes if it exists, else start from the data histogram
                    base = coffea_file["variables"][column].get(bkg_sample, {}).get(bkg_dataset, histogram)
                    coffea_file["variables"][column].setdefault(bkg_sample, {})[bkg_dataset] = duplicate_category(
                        base, bkg_region_name, cat_name, axis=0, scale=norm_factor)
        if LINK_MORPHED_TTBAR and column == fit_variable:
            morphed = sum(summed_yield(datasets[d], cat_name)[0]
                          for datasets in coffea_file["variables"][column].values() for d in ttsub_dict[TTSUB_PROCESS] if d in datasets)
            qcd = sum(datasets[d][{"cat": cat_name, "variation": "nominal"}].sum(flow=True).value
                      for datasets in coffea_file["variables"][column].values() for d in datasets if d.endswith("_background"))
            logger.info(f"{cat_name}: data-driven background {qcd:.2f}, morphed ttbar {morphed:.2f} as {TTSUB_PROCESS} "
                        f"(-rate_QCD * rate_ttbar), prefit QCD {qcd - morphed:.2f}")
        if args.subtract_morphed_ttbar and not LINK_MORPHED_TTBAR:
            subtracted, before = subtract_morphed_mc(coffea_file["variables"][column], cat_name, bkg_regions, mc_bkg_datasets,
                                                     data_driven_datasets[0], norm_factor)
            if column == fit_variable and before is not None:
                logger.info(f"{cat_name}: data-driven background {before:.2f} - morphed ttbar {subtracted:.2f} "
                            f"= {before - subtracted:.2f} ({subtracted / before:.1%} subtracted)")
    check_background_negative_bins(coffea_file["variables"][fit_variable], cat_name, clip=args.clip_negative_bins)
    # == datasets_metadata : by_datataking_period ==
    for period, entries in coffea_file["datasets_metadata"]["by_datataking_period"].items():
        for sample, dataset in list(entries.items()):
            if "DATA" in sample and not sample.endswith("_background"):
                entries[f"{sample}_background"] = {f"{d}_background" for d in dataset}
            if LINK_MORPHED_TTBAR and any(d in mc_bkg_datasets for d in dataset):
                entries[f"{sample}{MORPHED_SUFFIX}"] = {f"{d}{MORPHED_SUFFIX}" for d in dataset if d in mc_bkg_datasets}
    # == datasets_metadata : by_dataset ==
    orig_dset_list = list(coffea_file["datasets_metadata"]["by_dataset"].keys())
    for dataset in orig_dset_list:
        if "DATA" in dataset and not dataset.endswith("_background"):
            temp_dset = coffea_file["datasets_metadata"]["by_dataset"][dataset].copy()
            temp_dset["sample"] = f"{temp_dset['sample']}_background"
            temp_dset["primaryDataset"] = f"{temp_dset['primaryDataset']}_background"
            coffea_file["datasets_metadata"]["by_dataset"][f"{dataset}_background"] = temp_dset
        if LINK_MORPHED_TTBAR and dataset in mc_bkg_datasets:
            temp_dset = coffea_file["datasets_metadata"]["by_dataset"][dataset].copy()
            temp_dset["sample"] = f"{temp_dset['sample']}{MORPHED_SUFFIX}"
            coffea_file["datasets_metadata"]["by_dataset"][f"{dataset}{MORPHED_SUFFIX}"] = temp_dset
    return coffea_file, norm_rel_unc



# def blind_signal_region_data(coffea_file):
#     """Zero the data of all signal-region categories (histograms, cutflow, sumw) in place, so that it cannot reach
#     any card, shape file or log. Saved columns are dropped altogether."""
#     def zeroed(entry):
#         if isinstance(entry, dict):
#             return {key: zeroed(value) for key, value in entry.items()}
#         return type(entry)(0)
# 
#     n_hists = 0
#     for samples in coffea_file["variables"].values():
#         for datasets in samples.values():
#             for dataset, histogram in datasets.items():
#                 if "DATA" not in dataset:
#                     continue
#                 cat_idx = list(histogram.axes.name).index("cat")
#                 for cat in histogram.axes["cat"]:
#                     if not cat.startswith(BLINDED_REGION_PREFIX):
#                         continue
#                     index = [slice(None)] * histogram.ndim
#                     index[cat_idx] = histogram.axes["cat"].index(cat)
#                     view = histogram.view(flow=True)
#                     view["value"][tuple(index)] = 0.0
#                     view["variance"][tuple(index)] = 0.0
#                     n_hists += 1
#     for key in ("cutflow", "sumw", "sumw2"):
#         for cat, datasets in coffea_file[key].items():
#             if cat.startswith(BLINDED_REGION_PREFIX):
#                 for dataset in datasets:
#                     if "DATA" in dataset:
#                         datasets[dataset] = zeroed(datasets[dataset])
#     coffea_file["columns"] = {}
#     if n_hists == 0:
#         raise ValueError(f"Blinding: no data histogram with a {BLINDED_REGION_PREFIX}* category found")
#     logger.info(f"BLINDED: zeroed the data of the {BLINDED_REGION_PREFIX}* categories in {n_hists} histograms")


# def fill_placeholder_data(histograms, category, meta_dict):
#     """Return a copy of `histograms` ({sample: {dataset: hist}}) in which the data of `category` is the sum of the
#     backgrounds and the SM signal, as written in the card (negative bins clipped per process, as the Datacard does, except for the
#     data-driven background whose negative bins are kept by split_negative_bins).
#     This is NOT a fit-consistent Asimov dataset (no model scalings): fit with -t -1 / --run blind."""
#     expected = 0.0
#     processes = {p: sig_bkg_dict["signal"][p] for p in SM_SIGNAL_PROCESSES}
#     processes.update(sig_bkg_dict["background"])
#     for datasets in processes.values():
#         keeps_negative = args.rate_params and args.split_negative_bins and "DATA" in datasets[0]
#         total = 0.0
#         for dataset in datasets:
#             histogram = histograms[meta_dict[dataset]["sample"]][dataset]
#             selection = {"cat": category}
#             if "variation" in histogram.axes.name:
#                 selection["variation"] = "nominal"
#             total = total + histogram[selection].view(flow=False)["value"]
#         expected = expected + (total if keeps_negative else np.clip(total, 0.0, None))
#     expected = np.clip(expected, 0.0, None)
# 
#     new_histograms = {sample: dict(datasets) for sample, datasets in histograms.items()}
#     for number, dataset in enumerate(sig_bkg_dict["data"]["data_obs"]):
#         sample = meta_dict[dataset]["sample"]
#         histogram = new_histograms[sample][dataset].copy()
#         view = histogram.view(flow=True)
#         index = histogram.axes["cat"].index(category)
#         view["value"][index] = 0.0
#         view["variance"][index] = 0.0
#         if number == 0:
#             in_range = slice(1, 1 + len(expected)) if histogram.axes[-1].traits.underflow else slice(0, len(expected))
#             view["value"][index, in_range] = expected
#             view["variance"][index, in_range] = expected
#         new_histograms[sample][dataset] = histogram
#     logger.info(f"BLINDED: data_obs of {category} is the placeholder ttbar + QCD + SM signal, integral {np.sum(expected):.3f}")
#     return new_histograms


def sideband_rate_names(kind, category):
    """(ttbar rateParam, QCD rateParam) of a channel with --sidebands: ttbar is shared by SR and E, QCD by SR and C."""
    qcd_sr = f"rate_QCD_{category}" if args.sidebands == "cmasscat" else "rate_QCD"
    return {"SR": ("rate_ttbar", qcd_sr), "Esb": ("rate_ttbar", "rate_QCD_E"), "Csb": ("rate_ttbar_C", qcd_sr)}[kind]


# combineCards.py sorts the rateParams by process, which can put a formula (e.g. ttsub_*) before the parameters it uses
# (e.g. rate_ttbar). combine accepts this, but CombineHarvester (PostFitShapesFromWorkspace) reads the lines in order and
# segfaults. This filter moves the formula rateParams behind the plain ones (before the autoMCStats lines).
ORDER_RATE_PARAMS = (
    "awk '"
    'function flush(i) {for (i = 1; i <= n; i++) print formula[i]; n = 0} '
    '$2 == "rateParam" && $5 ~ /@/ {formula[++n] = $0; next} '
    '$2 == "autoMCStats" {flush()} '
    '{print} '
    'END {flush()}'
    "'"
)


def add_rate_params(card_path, rate_params, low=0, high=5):
    """Append rateParam lines to a datacard written by the PocketCoffea Datacard.

    The PocketCoffea `has_rateParam` option writes one global rateParam per process (bin "*"), while here the
    rateParams are per category and shared only between the signal region and the sidebands of that category.
    The bin and process names are read back from the card, so that the year suffix of the process names does
    not matter. Parameters with the same name in different cards are merged by combineCards.py.

    :param rate_params: list of (parameter name, list of process names as in sig_bkg_dict) or
                        (parameter name, list of process names, (formula, list of parameters)) for a formula
                        rateParam, e.g. ("rate_x", ["QCD"], ("(0.3*@0+0.7*@1)", ["rate_a", "rate_b"])).
                        The parameters of a formula must be defined by a plain rateParam in another card.
    """
    with open(card_path) as f:
        lines = f.read().splitlines()
    tokens = [line.split() for line in lines]
    bin_name = next(t[1] for t in tokens if len(t) > 1 and t[0] == "bin")
    process_rows = [t[1:] for t in tokens if t and t[0] == "process"]
    card_processes = next(row for row in process_rows if not all(re.fullmatch(r"-?\d+", x) for x in row))
    new_lines = []
    for param, processes, *formula in rate_params:
        matched = sorted({p for p in card_processes if any(p == q or p.startswith(f"{q}_") for q in processes)})
        if not matched:
            logger.warning(f"rateParam {param}: none of {processes} found in {card_path}")
        for process in matched:
            if formula:
                expression, params = formula[0]
                # Unique name per process, as the formula is built once per name
                name = param if len(matched) == 1 else f"{param}_{process}"
                new_lines.append(f"{name} rateParam {bin_name} {process} {expression} {','.join(params)}")
            else:
                new_lines.append(f"{param} rateParam {bin_name} {process} 1 [{low},{high}]")
    with open(card_path, "a") as f:
        f.write("\n" + "\n".join(new_lines) + "\n")
    logger.info(f"Added rateParams to {card_path}:\n  " + "\n  ".join(new_lines))


def grouped_rate_param_name(process, category, grouping):
    """Name of the rateParam of `process` ("ttbar" or "QCD") in a category, grouped as --merge-ttbar / --merge-qcd:
    'none' = rate_<process>_<cat>, 'all' = rate_<process>, 'cat12' = cat1 and cat2 share rate_<process>_cat12."""
    if grouping == "all":
        return f"rate_{process}"
    if grouping == "cat12" and category in ("cat1", "cat2"):
        return f"rate_{process}_cat12"
    if grouping == "ggfvsvbf" and "vbf" in category:
        return f"rate_{process}_vbf"
    if grouping == "ggfvsvbf" and "vbf" not in category:
        return f"rate_{process}_ggf"

    return f"rate_{process}_{category}"


def ttbar_rate_param_name(category):
    return grouped_rate_param_name("ttbar", category, args.merge_ttbar)


def qcd_rate_param_name(category):
    return grouped_rate_param_name("QCD", category, args.merge_qcd)


def merged_rate_params(merged_name, processes, components, histograms, meta_dict, subtract_datasets=()):
    """rateParams of a region summed over several categories (merged ttbar sideband).

    :param processes: {process name: datasets} of one group of processes (ttbar or QCD)
    :param components: list of (rateParam name of the category, region label holding the process in that category)
    :param subtract_datasets: datasets whose yield in the region label is subtracted from the one of the process (the morphed
        ttbar of the fixed --subtract-morphed-ttbar, so that the weights are the fractions of the subtracted QCD)

    If all categories share the same rateParam it is used directly. Otherwise each process gets a formula
    rateParam sum_c f_c * rate_c, with f_c the nominal yield fraction of the process from category c. As the
    merged region has a single bin, this reproduces exactly the sum of the per-category scaled yields.
    """
    names = {name for name, _ in components}
    if len(names) == 1:
        return [(names.pop(), list(processes))]
    rate_params = []
    for process, datasets in processes.items():
        yields = defaultdict(float)
        for name, label in components:
            for dataset in datasets:
                yields[name] += summed_yield(histograms[meta_dict[dataset]["sample"]][dataset], label)[0]
            for dataset in subtract_datasets:
                yields[name] -= summed_yield(histograms[meta_dict[dataset]["sample"]][dataset], label)[0]
        total = sum(yields.values())
        if total <= 0:
            raise ValueError(f"Non-positive yield {total} of {process} in {merged_name}, cannot build its formula rateParam")
        params = sorted(yields)
        expression = "(" + "+".join(f"{yields[p] / total:.6g}*@{i}" for i, p in enumerate(params)) + ")"
        logger.info(f"{merged_name}: {process} scaled by {expression} with {params}")
        rate_params.append((f"{merged_name}_{process}", [process], (expression, params)))
    return rate_params


def ttsub_rate_param(region, qcd_rate, ttbar_rate):
    """rateParam of QCD_ttsub (--link-morphed-ttbar) in a single-category card: -rate_QCD * rate_ttbar, or -rate_ttbar without a
    QCD rateParam (qcd_rate None, --qcd-ttsb lnN: the QCD lnN is then also on QCD_ttsub)."""
    if qcd_rate is None:
        return (f"ttsub_{region}", [TTSUB_PROCESS], ("(-1.0*@0)", [ttbar_rate]))
    return (f"ttsub_{region}", [TTSUB_PROCESS], ("(-1.0*@0*@1)", [qcd_rate, ttbar_rate]))


def merged_ttsub_rate_param(region, components, histograms, meta_dict):
    """rateParam of QCD_ttsub (--link-morphed-ttbar) in the merged ttbar sideband: -sum_c g_c * rate_QCD_c * rate_ttbar_c, with g_c
    the fraction of the morphed ttbar (F_<cat>_postW) of category c. As the merged region has a single bin, this is exactly the sum of
    the per-category -rate_QCD_c * rate_ttbar_c * (k * morphed ttbar_c).

    :param components: list of (QCD rateParam name or None (--qcd-ttsb lnN), ttbar rateParam name, source region label) per category
    """
    yields = defaultdict(float)
    for qcd_rate, ttbar_rate, label in components:
        for dataset in ttsub_dict[TTSUB_PROCESS]:
            yields[(qcd_rate, ttbar_rate)] += summed_yield(histograms[meta_dict[dataset]["sample"]][dataset], label)[0]
    total = sum(yields.values())
    if total <= 0:
        raise ValueError(f"Non-positive morphed ttbar yield {total} in {region}, cannot build the rateParam of {TTSUB_PROCESS}")
    params = sorted({p for pair in yields for p in pair if p is not None})
    terms = []
    for (qcd_rate, ttbar_rate), value in sorted(yields.items(), key=lambda item: str(item[0])):
        factors = [f"@{params.index(p)}" for p in (qcd_rate, ttbar_rate) if p is not None]
        terms.append(f"{value / total:.6g}*" + "*".join(factors))
    expression = "(-1.0*(" + "+".join(terms) + "))"
    logger.info(f"{region}: {TTSUB_PROCESS} scaled by {expression} with {params}")
    return (f"ttsub_{region}", [TTSUB_PROCESS], (expression, params))


def negative_rate_param(process, rate_params):
    """(formula, parameters) of the rateParam of `process`_negative: -1 x the rateParam of `process` in `rate_params` (format of add_rate_params)."""
    for param, processes, *formula in rate_params:
        if process in processes:
            if formula:
                expression, params = formula[0]
                return f"(-1.0*{expression})", params
            return "(-1.0*@0)", [param]
    raise ValueError(f"No rateParam of {process} in {rate_params}")


def split_negative_bins(card_path, shapes_path, datacard, processes, rate_params, region):
    """Keep the negative bins of the data-driven background in the likelihood (call after add_rate_params).

    Combine sets the negative bins of every process template to 0, but only the total prediction has to be positive. The Datacard
    has already written <process> with these bins at 0; their magnitude (with their MC-stat. variance) is added as the process
    <process>_negative, whose rate parameter is -1 x the one of <process> (found in `rate_params`, the list given to add_rate_params)."""
    for process in processes:
        values = datacard.histogram[process, "nominal", :].values()
        variances = datacard.histogram[process, "nominal", :].variances()
        negative = values < 0
        if not negative.any():
            continue
        # QCD_ttsub (--link-morphed-ttbar) enters with a negative rateParam: subtracted
        total = sum((-1.0 if p.name in ttsub_dict else 1.0) * datacard.histogram[f"{p.name}{datacard.process_suffix(y)}", "nominal", :].values()
                    for p in datacard.mc_processes.values() for y in p.years if not p.is_signal)
        if np.any(total[negative] <= 0):
            raise ValueError(f"{region}: the total background is not positive in a bin where {process} is negative: merge the bins")
        name = f"{process}_negative"

        with uproot.open(shapes_path) as f:
            objects = {key: f[key].to_hist() for key in f.keys(cycle=False)}
        if any(key.startswith(f"{process}_") and key != f"{process}_nominal" for key in objects):
            raise NotImplementedError(f"{region}: shape variations of {process} are not supported by split_negative_bins")
        negative_hist = objects[f"{process}_nominal"].copy()
        negative_hist.view()["value"] = np.where(negative, -values, 0.0)
        negative_hist.view()["variance"] = np.where(negative, variances, 0.0)
        objects[f"{name}_nominal"] = negative_hist
        with uproot.recreate(shapes_path) as f:
            for key, histogram in objects.items():
                f[key] = histogram

        with open(card_path) as f:
            lines = f.read().splitlines()
        first_process = next(i for i, line in enumerate(lines) if line.split()[:1] == ["process"])
        names = lines[first_process].split()[1:]
        parent = names.index(process)
        next_id = max(int(x) for x in lines[first_process + 1].split()[1:]) + 1
        for i, line in enumerate(lines):
            tokens = line.split()
            if tokens[:1] == ["jmax"]:
                lines[i] = line.replace(f"jmax {tokens[1]}", f"jmax {int(tokens[1]) + 1}")
            elif i == first_process - 1:  # bin names of the expectation section
                lines[i] = f"{line}   {tokens[1]}"
            elif i == first_process:
                lines[i] = f"{line}   {name}"
            elif i == first_process + 1:
                lines[i] = f"{line}   {next_id}"
            elif tokens[:1] == ["rate"] and len(tokens) == len(names) + 1:
                lines[i] = f"{line}   {float(-values[negative].sum())!r}"
            elif len(tokens) == len(names) + 2 and tokens[1] in ("lnN", "shape"):
                value = tokens[2 + parent]
                if tokens[1] == "shape" and value != "-":
                    raise NotImplementedError(f"{region}: shape nuisance {tokens[0]} on {process} is not supported")
                lines[i] = f"{line}   {value}"  # the negative part has the same lnN as its parent
        card_bin = lines[first_process - 1].split()[1]  # bin row of the expectation section
        expression, params = negative_rate_param(process, rate_params)
        lines.append(f"{name}_{region} rateParam {card_bin} {name} {expression} {','.join(params)}")
        with open(card_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        logger.info(f"{region}: kept {int(negative.sum())} negative bin(s) of {process} (sum {values[negative].sum():.4g}) as {name}")


if __name__ == "__main__":
    # I want to use the coffea file with all outputs. Therefore, it should be merged beforehand.
    if "output_all.coffea" in input_dir:
        coffea_file = input_dir
    else:
        coffea_list = [file for file in os.listdir(input_dir) if file.endswith(".coffea")]
        if "output_all.coffea" in coffea_list:
            coffea_file = os.path.join(input_dir, "output_all.coffea")
        else:
            raise NameError(f"No combined coffea file found in {coffea_list}")

    # -- Load Coffea file and config.json --
    coffea_file = load(coffea_file)

    # Data-driven backgrounds are listed with the plain data dataset names. Their reweighted copies
    # (created in create_new_region) carry the "_background" suffix, so point to those instead.
    for name, datasets in sig_bkg_dict["background"].items():
        sig_bkg_dict["background"][name] = [f"{d}_background" if "DATA" in d else d for d in datasets]

    missing_regions = sorted({
        region for value in region_definitions.values() for key in ("sig_region_name", "bkg_region_name")
        for region in as_list(value[key])
        if region not in coffea_file["sumw"] and region not in coffea_file["cutflow"]
    })
    if missing_regions:
        raise KeyError(f"Regions {missing_regions} not found in the coffea file"
                       + (" (was it produced with boosted_fit_sidebands=True?)" if args.fit_sidebands else ""))

    card_paths = defaultdict(list)
    for region_name, value in region_definitions.items():
        kind = region_info[region_name]["kind"]
        category = region_info[region_name]["category"]
        coffea_file, norm_rel_unc = create_new_region(coffea_file,
                                        cat_name=region_name,
                                        **value
                                        )

        # -- Histograms --
        histograms_dict = {}
        for key, sob_hist in coffea_file["variables"].items():
            # the fine fit variable also matches its "_transformed" (variable-width) copies (one per category with -ndnn):
            # a transformed fit variable only matches itself, a fine one never a transformed histogram
            if ("_transformed" in value["fit_variable"] and key == value["fit_variable"]) or (
                    "_transformed" not in value["fit_variable"] and value["fit_variable"] in key and "_transformed" not in key):
                # Range of the fit variable, per region (region_info): the signal regions and the shape sidebands with the
                # same fit variable, never the one-bin sidebands (only their yield enters) nor TTbarQCDDiscriminant
                fit_range = region_info[region_name].get("fit_range")
                if fit_range is not None:
                    sob_hist = {
                        sample: {dataset: cut_range(h, *fit_range) for dataset, h in datasets.items()}
                        for sample, datasets in sob_hist.items()
                    }
                if kind in ("QCDsb", "TTsb"):
                    # Sidebands: only the yield enters the fit -> one bin (flow already folded in create_new_region)
                    histograms_dict[key] = {
                        sample: {dataset: h[{h.axes[-1].name: hist.rebin(h.axes[-1].size)}] for dataset, h in datasets.items()}
                        for sample, datasets in sob_hist.items()
                    }
                elif args.nbins is None:
                    histograms_dict[key] = sob_hist
                else:
                    # Rebin the variable axis (last axis) of every histogram into args.nbins bins.
                    # Flow bins were already folded in create_new_region, so no events are lost.
                    def rebin_factor(h):
                        size = h.axes[-1].size
                        if size % args.nbins != 0:
                            raise ValueError(f"Cannot rebin {size} bins of {key} into {args.nbins} bins (not a divisor)")
                        return size // args.nbins
                    histograms_dict[key] = {
                        sample: {
                            dataset: h[{h.axes[-1].name: hist.rebin(rebin_factor(h))}]
                            for dataset, h in datasets.items()
                        }
                        for sample, datasets in sob_hist.items()
                    }
            # TODO: Make sure, that the correct signal histograms are chosen
            # if "sig_bkg" in key:
            #     histograms_dict[key] = sob_hist
            #     # "SoB": coffea_file["variables"]["sig_bkg_dnn_score"],
        # -- Create Processes
        meta_dict = coffea_file['datasets_metadata']['by_dataset']

        for datasets in sig_bkg_dict["signal"].values():
            for dataset in datasets:
                if dataset not in meta_dict.keys():
                    raise Exception(f"Signal dataset {dataset} not found in file")
        for datasets in sig_bkg_dict["data"].values():
            for dataset in datasets:
                if dataset not in meta_dict.keys():
                    raise Exception(f"Data dataset {dataset} not found in file")
        for datasets in list(sig_bkg_dict["background"].values()) + list(ttsub_dict.values()):
            for dataset in datasets:
                if dataset not in meta_dict.keys():
                    raise Exception(f"Background dataset {dataset} not found in file")

        logger.info(f"These are the MC samples: {sig_bkg_dict['signal']}")
        logger.info(f"These are the Data samples: {sig_bkg_dict['data']}")
        logger.info(f"These are the Data background samples: {sig_bkg_dict['background']}")

        # -- Filling metadata into the respective objects --
        mc_process = []
        for name, datasets in sig_bkg_dict["signal"].items():
            mc_process.append(MCProcess(
                    name=name,
                    samples={meta_dict[dataset]["sample"] for dataset in datasets},
                    years={meta_dict[dataset]["year"] for dataset in datasets},
                    is_signal=True,
                    ))
        bg_process = []
        for name, datasets in {**sig_bkg_dict["background"], **ttsub_dict}.items():
            bg_process.append(MCProcess(
                    name=name,
                    samples={meta_dict[dataset]["sample"] for dataset in datasets},
                    years={meta_dict[dataset]["year"] for dataset in datasets},
                    is_signal=False,
                    ))
        mc_processes = MCProcesses(mc_process + bg_process)

        if len(sig_bkg_dict["data"].keys()) > 1 or "data_obs" not in sig_bkg_dict["data"].keys():
            raise Exception("Only one single data process is allowed with fixed name 'data_obs'")
        for name, datasets in sig_bkg_dict["data"].items():
            data_process = DataProcess(
                    name=name,
                    samples={meta_dict[dataset]["sample"] for dataset in datasets},
                    years={meta_dict[dataset]["year"] for dataset in datasets},
                    )
        data_processes = DataProcesses([data_process])

        # -- Systematics --
        # common_systematics = [
        #     "JES_Total_AK4PFPuppi", "JER_AK4PFPuppi"
        # ]

        signal_processes = list(sig_bkg_dict["signal"])
        signal_processes_by_production = {
            "ggHH": [p for p in signal_processes if p.startswith("ggHH")],
            "qqHH": [p for p in signal_processes if p.startswith("qqHH")],
        }
        for hist_cat, sob_hist in histograms_dict.items():
            # The final binning is fixed before the theory variations are built, as the
            # envelope and the quadrature sum are not additive over bins.
            bins_edges = None
            card_group = "combined" if args.sidebands else hist_cat
            mass_shape = kind == "SR" or (kind == "Csb" and value["fit_variable"] == "SubLeadingHiggsMass")
            bkg_datasets = [d for datasets in sig_bkg_dict["background"].values() for d in datasets]
            ttsub_datasets = [d for datasets in ttsub_dict.values() for d in datasets]  # enter the background with a minus sign
            if kind == "SR" and args.flat_signal is not None:
                flat_process = FLAT_SIGNAL_PROCESS_VBF if "vbf" in category else FLAT_SIGNAL_PROCESS_GGF
                logger.info(f"Flat-signal rebinning for {region_name}: flat in {flat_process}")
                sig_datasets = sig_bkg_dict["signal"][flat_process]
                bins_edges = compute_flat_signal_edges(sob_hist, region_name, sig_datasets, bkg_datasets, meta_dict,
                                                       args.flat_signal, max_rel_unc=args.max_bkg_unc,
                                                       min_yield=args.min_bkg_yield, negative_datasets=ttsub_datasets)
                os.makedirs(f"{args.output}/{card_group}", exist_ok=True)
                with open(f"{args.output}/{card_group}/flat_signal_edges_{region_name}.json", "w") as f:
                    json.dump({"edges": bins_edges.tolist(), "flat_signal": args.flat_signal, "process": flat_process}, f, indent=2)
                sob_hist = rebin_hist(bins_edges, sob_hist)
            if mass_shape and (args.max_bkg_unc is not None or args.min_bkg_yield is not None):
                bins_edges = compute_min_stat_edges(sob_hist, region_name, bkg_datasets, meta_dict,
                                                    max_rel_unc=args.max_bkg_unc, min_yield=args.min_bkg_yield,
                                                    negative_datasets=ttsub_datasets)
                os.makedirs(f"{args.output}/{card_group}", exist_ok=True)
                with open(f"{args.output}/{card_group}/bin_edges_{region_name}.json", "w") as f:
                    json.dump({"edges": bins_edges.tolist(), "max_bkg_unc": args.max_bkg_unc,
                               "min_bkg_yield": args.min_bkg_yield}, f, indent=2)
                sob_hist = rebin_hist(bins_edges, sob_hist)
            sob_hist, theory_shapes = add_theory_acceptance_variations(sob_hist, signal_processes_by_production, meta_dict)

            systematics_list = []
            card_year = meta_dict[sig_bkg_dict["data"]["data_obs"][0]]["year"]
            # MC backgrounds (ttbar); the data-driven background has no variations (at the moment)
            bg_mc = {k: v for k, v in sig_bkg_dict["background"].items() if "DATA" not in v[0]}

            # Shape systematics from the histogram variations (JES, JER, pileup, PS, ...):
            # one nuisance per variation, on every MC process (signal and MC background)
            # whose histograms carry it, so that e.g. JES is correlated between signal and ttbar.
            # QCD_ttsub (--link-morphed-ttbar) is ttbar MC: it gets the same nuisances (with its negative rateParam, anticorrelated).
            processes_by_variation = defaultdict(set)
            for process, datasets in {**sig_bkg_dict["signal"], **bg_mc, **ttsub_dict}.items():
                for dataset in datasets:
                    variations_updown = sob_hist[meta_dict[dataset]["sample"]][dataset].axes["variation"]
                    if "nominal" not in variations_updown:
                        raise ValueError(f"Variations of {dataset} do not contain 'nominal': {list(variations_updown)}")
                    for variation in {re.sub(r"(Up|Down)$", "", v) for v in variations_updown}:
                        # The raw LHE variations only enter through the combined theory shapes
                        if variation == "nominal" or variation.startswith("lhe_") or variation in theory_shapes:
                            continue
                        if is_unused_jet_variation(variation):
                            continue
                        processes_by_variation[variation].add(process)
            for variation, processes in sorted(processes_by_variation.items()):
                # combine cannot handle a non-positive Up/Down yield for a process with a positive nominal
                # yield ("Bogus norm", kappa <= 0). This happens for low-stat MC, where all events migrate
                # out of the category under the variation: drop the systematic for that process here.
                all_process_datasets = {**sig_bkg_dict["signal"], **bg_mc, **ttsub_dict}
                for process in sorted(processes):
                    datasets = all_process_datasets[process]
                    nominal = process_yield(sob_hist, datasets, region_name, "nominal", meta_dict)
                    if nominal <= 0:
                        continue
                    shifted = {shift: process_yield(sob_hist, datasets, region_name, f"{variation}{shift}", meta_dict)
                               for shift in ("Up", "Down")}
                    if min(shifted.values()) <= 0:
                        logger.warning(f"Dropping shape variation {variation} for process {process} in {region_name}: "
                                       f"non-positive yield (nominal {nominal:.4g}, Up {shifted['Up']:.4g}, Down {shifted['Down']:.4g})")
                        processes.discard(process)
                if not processes:
                    continue
                logger.info(f"Shape variation {variation} on processes {sorted(processes)}")
                systematics_list.append(SystematicUncertainty(name=variation, datacard_name=get_uncertainty_name(variation, card_year), typ="shape", processes=sorted(processes), years=[card_year], value=1.0))

            # ====== Other systematics / basically theory =======
            # With rateParams the ttbar normalisation is free: lumi only on the signal
            lumi_processes = ([] if args.rate_params else list(bg_mc.keys())) + list(sig_bkg_dict["signal"].keys())
            systematics_list.append(SystematicUncertainty(name="lumi", datacard_name=get_uncertainty_name("lumi", card_year), typ="lnN", processes=lumi_processes, value=lumi_sys_values[card_year], years=[card_year]))
            # Inclusive cross-section uncertainties, each only on the processes it belongs to
            ggHH_processes = signal_processes_by_production["ggHH"]
            qqHH_processes = signal_processes_by_production["qqHH"]
            ttbar_processes = list(bg_mc.keys())
            # The inclusive ttbar cross-section uncertainties are absorbed by the free rate_ttbar_<cat>
            ttbar_xs_processes = [] if args.rate_params else ttbar_processes
            lnN_uncertainties = [
                ("BR_hbb", signal_processes, BR_HBB),
                ("pdf_alphas_ggHH", ggHH_processes, ALPHAS_GGHH),
                ("pdf_alphas_qqHH", qqHH_processes, ALPHAS_QQHH),
                ("QCDscale_ggHH", ggHH_processes, SCALE_GGHH),
                ("mtop_ggHH", ggHH_processes, MTOP_GGHH),
                ("pdf_Higgs_qqHH", qqHH_processes, PDF_HIGGS_QQHH),
                ("pdf_Higgs_ggHH", ggHH_processes, PDF_HIGGS_GGHH),
                ("QCDscale_qqHH", qqHH_processes, SCALE_QQHH),
                ("QCDscale_ttbar", ttbar_xs_processes, SCALE_TTBAR),
                ("pdf_gg", ttbar_xs_processes, PDF_GG),
            ]
            for name, processes, value in lnN_uncertainties:
                if args.thu_hh and name in ("QCDscale_ggHH", "mtop_ggHH"):
                    continue
                if processes:
                    systematics_list.append(SystematicUncertainty(name=name, datacard_name=name, typ="lnN", processes=processes, value=value, years=[card_year]))

            # ====== Data-driven background normalisation =======
            # Statistical uncertainty of the normalisation factor. The factor of the control regions is shared
            # by all categories (correlated), with --separate-normalisation each category has its own factor.
            # The per-bin statistics of the template are covered by autoMCStats.
            data_driven_processes = [k for k, v in sig_bkg_dict["background"].items() if "DATA" in v[0]]
            # lnNs on the QCD prediction: also on QCD_ttsub, which is part of it (QCD = k * (data - rate_ttbar * ttbar)(source))
            qcd_lnN_processes = data_driven_processes + list(ttsub_dict)
            analysis_tag = "boosted" if args.boosted else "resolved"
            qcd_has_rate_param = args.rate_params and not (kind == "TTsb" and args.qcd_ttsb == "lnN")
            if kind == "TTsb" and args.qcd_ttsb == "lnN":
                # QCD under the ttbar peak: ABCD prediction with its own normalisation uncertainty
                ttsb_name = f"CMS_bbbb_{analysis_tag}_QCD_ttsb_norm_{category}"
                systematics_list.append(SystematicUncertainty(name=ttsb_name, datacard_name=ttsb_name, typ="lnN", processes=qcd_lnN_processes, value=1 + args.qcd_ttsb_unc, years=[card_year]))
            if args.ttsb_hightt_qcd_unc is not None and region_info[region_name].get("ttsb_bin") == "hightt":
                hightt_name = f"CMS_bbbb_{analysis_tag}_QCD_hightt_norm_{category}"
                systematics_list.append(SystematicUncertainty(name=hightt_name, datacard_name=hightt_name, typ="lnN", processes=qcd_lnN_processes, value=1 + args.ttsb_hightt_qcd_unc, years=[card_year]))
            if args.qcd_norm_unc is not None and not qcd_has_rate_param:
                norm_name = f"CMS_bbbb_{analysis_tag}_QCD_norm_{region_name}"
                systematics_list.append(SystematicUncertainty(name=norm_name, datacard_name=norm_name, typ="lnN", processes=qcd_lnN_processes, value=1 + args.qcd_norm_unc, years=[card_year]))

            # Theory acceptance uncertainties (shape), built in add_theory_acceptance_variations
            for name, processes in theory_shapes.items():
                systematics_list.append(SystematicUncertainty(name=name, datacard_name=name, typ="shape", processes=processes, years=[card_year], value=1.0))




            systematics = Systematics(systematics_list)

            _label = "run3"
            _datacard_name = f"datacard_combined_{_label}"
            _workspace_name = f"workspace_{_label}.root"

            auto_mc_stats = {
                "threshold": 10,
                "include_signal": 0,
                "hist_mode": 1,
            }

            datacard = Datacard(
                    histograms=sob_hist,
                    bins_edges=bins_edges,
                    datasets_metadata=coffea_file["datasets_metadata"],
                    cutflow=coffea_file["cutflow"],
                    systematics=systematics,
                    # This might have to change. Right now I am binding the year to the data year...
                    years={meta_dict[dataset]["year"] for dataset in sig_bkg_dict["data"]["data_obs"]},
                    mc_processes=mc_processes,
                    mcstat=auto_mc_stats,
                    data_processes=data_processes,
                    category=region_name,
                    single_year=True,
                    )
            card_name = f"{region_name}_{_label}.txt"
            datacard.dump(directory=f"{args.output}/{card_group}", card_name=card_name, shapes_name=f"shapes_{region_name}_{_label}.root")
            card_paths[card_group].append((region_name, card_name))

            if args.rate_params:
                if "components" in region_info[region_name]:
                    # Merged ttbar sideband: ttbar from E_<cat>, QCD from F_<cat>_postW of every category
                    components = region_info[region_name]["components"]
                    # Formula names must be unique per card when the sideband is split in the ttbar score (different fractions)
                    merged_tag = f"{category}_{region_info[region_name]['ttsb_bin']}" if "ttsb_bin" in region_info[region_name] else category
                    rate_params = merged_rate_params(
                        f"rate_ttbar_{merged_tag}", bg_mc,
                        [(ttbar_rate_param_name(cat), sig) for cat, sig, _ in components], sob_hist, meta_dict)
                    if qcd_has_rate_param:
                        # Fixed subtraction: the QCD of a category is data - morphed ttbar in F_<cat>_postW, weights of that
                        fixed_subtraction = args.subtract_morphed_ttbar and not LINK_MORPHED_TTBAR
                        rate_params += merged_rate_params(
                            f"rate_QCD_{merged_tag}", {p: sig_bkg_dict["background"][p] for p in data_driven_processes},
                            [(qcd_rate_param_name(cat), bkg) for cat, _, bkg in components], sob_hist, meta_dict,
                            subtract_datasets=[d for ds in bg_mc.values() for d in ds] if fixed_subtraction else ())
                    if LINK_MORPHED_TTBAR:
                        rate_params.append(merged_ttsub_rate_param(
                            region_name,
                            [(qcd_rate_param_name(cat) if qcd_has_rate_param else None, ttbar_rate_param_name(cat), bkg)
                             for cat, _, bkg in components],
                            sob_hist, meta_dict))
                else:
                    if args.sidebands:
                        ttbar_rate, qcd_rate = sideband_rate_names(kind, category)
                    else:
                        ttbar_rate, qcd_rate = ttbar_rate_param_name(category), qcd_rate_param_name(category)
                    rate_params = [(ttbar_rate, list(bg_mc.keys()))]
                    if qcd_has_rate_param:
                        rate_params.append((qcd_rate, data_driven_processes))
                    if LINK_MORPHED_TTBAR:
                        rate_params.append(ttsub_rate_param(region_name, qcd_rate if qcd_has_rate_param else None, ttbar_rate))
                card_path = f"{args.output}/{card_group}/{card_name}"
                add_rate_params(card_path, rate_params, *args.rate_param_range)
                if args.split_negative_bins and qcd_has_rate_param:
                    split_negative_bins(card_path, f"{args.output}/{card_group}/shapes_{region_name}_{_label}.root",
                                        datacard, data_driven_processes, rate_params, region_name)

    # Command to combine the cards of all regions (signal region + sidebands) into one card per fit variable
    for hist_cat, cards in card_paths.items():
        script = f"{args.output}/{hist_cat}/combine_cards.sh"
        with open(script, "w") as f:
            f.write("#!/bin/bash\n# Combine the datacards of all regions (rateParams with the same name are merged)\n")
            f.write('set -eo pipefail\ncd "$(dirname "$0")"\n')
            f.write("combineCards.py " + " ".join(f"{region}={card}" for region, card in cards) + f" | {ORDER_RATE_PARAMS} > datacard_combined.txt\n")
        logger.info(f"Written {script}")

    # With different fit variables per category (--no-dnn-cuts) the cards are spread over several directories:
    # combine all of them into one card (e.g. the merged ttbar sideband refers to the rateParams of all categories)
    all_regions = [region for cards in card_paths.values() for region, _ in cards]
    if len(card_paths) > 1:
        if len(all_regions) != len(set(all_regions)):
            logger.warning("Same region in several fit variable directories: no combine_cards_all.sh written")
        else:
            script = f"{args.output}/combine_cards_all.sh"
            with open(script, "w") as f:
                f.write("#!/bin/bash\n# Combine the datacards of all regions of all fit variables into one card\n")
                f.write('set -eo pipefail\ncd "$(dirname "$0")"\n')
                f.write("combineCards.py " + " ".join(f"{region}={hist_cat}/{card}" for hist_cat, cards in card_paths.items()
                                                      for region, card in cards) + f" | {ORDER_RATE_PARAMS} > datacard_combined.txt\n")
            logger.info(f"Written {script}")
