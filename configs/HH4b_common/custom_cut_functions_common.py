import awkward as ak
import numpy as np
import copy

from utils_configs.basic_functions import add_fields
from utils_configs.jet_algorithms import get_btag_working_points


def mask_num_jets(events, params, **kwargs):
    jet_collection = "JetGood"
    mask = events[f"n{jet_collection}"] >= params["njet"]
    return ak.where(ak.is_none(mask), False, mask)


def two_fat_jets(events, params, **kwargs):
    jet_collection = "FatJetGood"
    mask = events[f"n{jet_collection}"] >= params["nfatjet"]
    return ak.where(ak.is_none(mask), False, mask)


def lepton_veto(events, params, **kwargs):
    no_electron = events.nElectronGood == 0
    no_muon = events.nMuonGood == 0

    mask = no_electron & no_muon

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_presel_cuts(events, params, **kwargs):
    at_least_four_jets = mask_num_jets(events, params, **kwargs)
    pt_type = params["pt_type"]
    lepton_veto_mask = lepton_veto(events, params, **kwargs)

    mask_4jet_nolep = at_least_four_jets & lepton_veto_mask
    # convert false to None
    mask_4jet_nolep_none = ak.mask(mask_4jet_nolep, mask_4jet_nolep)

    jets_btag_order = (
        copy.copy(events[mask_4jet_nolep_none].JetGood)
        if not params["tight_cuts"]
        else copy.copy(events[mask_4jet_nolep_none].JetGoodHiggs)
    )

    jets_pt_order = jets_btag_order[
        ak.argsort(jets_btag_order[pt_type], axis=1, ascending=False)
    ]

    mask_pt_none = (
        (jets_pt_order[pt_type][:, 0] > params["pt_jet0"])
        & (jets_pt_order[pt_type][:, 1] > params["pt_jet1"])
        & (jets_pt_order[pt_type][:, 2] > params["pt_jet2"])
        & (jets_pt_order[pt_type][:, 3] > params["pt_jet3"])
    )
    # convert none to false
    mask_pt = ak.where(ak.is_none(mask_pt_none), False, mask_pt_none)

    mask_btag = (
        jets_btag_order.btagB[:, 0] + jets_btag_order.btagB[:, 1]
    ) / 2 > params["mean_pnet_jet"]

    mask_btag = ak.where(ak.is_none(mask_btag), False, mask_btag)

    mask = mask_pt & mask_btag

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def get_hh4b_presel_era(year, sample, isMC):
    """Return the name of the resolved preselection to apply to a chunk.

    The preselection depends on the data-taking period and, for the 2023
    preBPix data, on the primary dataset (JetMET or ParkingHH):

    |      | 2022 | 2023 preBPix JetMET | 2023 preBPix ParkingHH | 2023 postBPix | 2024 |
    | ---- | ---- | ------------------- | ---------------------- | ------------- | ---- |
    | MC   | A    | /                   | B                      | B             | C    |
    | DATA | A    | A                   | B                      | B             | C    |

    The primary dataset is read from the sample name: data samples whose name
    contains "ParkingHH" are ParkingHH, all the other data samples are JetMET.
    """
    if year in ["2022_preEE", "2022_postEE"]:
        return "A"
    if year == "2023_preBPix":
        if not isMC and "ParkingHH" not in sample:
            return "A"
        return "B"
    if year == "2023_postBPix":
        return "B"
    if year == "2024":
        return "C"
    raise ValueError(f"No resolved preselection is defined for year {year}.")


def hh4b_presel_era_dependent_cuts(
    events, params, year, sample, isMC, processor_params, **kwargs
):
    """Resolved preselection chosen per chunk from its year and primary dataset.

    `params["presel_by_era"]` holds the cuts of each preselection (see
    `get_hh4b_presel_era`). Each one requires >= 4 jets, no leptons, a
    minimum pt on the 4 leading jets and one of the two b-tag requirements:
      - "mean_btag": the mean score of the 2 highest-score jets is above
        `mean_btag_jet`
      - "nbtag_wp": at least `nbtag` jets pass the `btag_wp` working point
    computed with the b-tag discriminant `btag_tagger`.
    """
    presel = params["presel_by_era"][get_hh4b_presel_era(year, sample, isMC)]
    pt_type = params["pt_type"]
    tagger = presel["btag_tagger"]

    at_least_four_jets = mask_num_jets(events, params, **kwargs)
    lepton_veto_mask = lepton_veto(events, params, **kwargs)

    mask_4jet_nolep = at_least_four_jets & lepton_veto_mask
    # convert false to None
    mask_4jet_nolep_none = ak.mask(mask_4jet_nolep, mask_4jet_nolep)

    jets = (
        copy.copy(events[mask_4jet_nolep_none].JetGood)
        if not params["tight_cuts"]
        else copy.copy(events[mask_4jet_nolep_none].JetGoodHiggs)
    )
    if tagger not in jets.fields:
        raise ValueError(
            f"The b-tag discriminant '{tagger}' of the preselection for year "
            f"{year} is not available in the jets. Available fields: {jets.fields}."
        )

    jets_pt_order = jets[ak.argsort(jets[pt_type], axis=1, ascending=False)]

    mask_pt_none = ak.ones_like(mask_4jet_nolep_none)
    for i, pt_cut in enumerate(presel["pt_jets"]):
        mask_pt_none = mask_pt_none & (jets_pt_order[pt_type][:, i] > pt_cut)
    # convert none to false
    mask_pt = ak.where(ak.is_none(mask_pt_none), False, mask_pt_none)

    if presel["btag_type"] == "mean_btag":
        btag_scores = ak.sort(jets[tagger], axis=1, ascending=False)
        mask_btag = (btag_scores[:, 0] + btag_scores[:, 1]) / 2 > presel[
            "mean_btag_jet"
        ]
    elif presel["btag_type"] == "nbtag_wp":
        threshold = get_btag_working_points(processor_params, year, tagger)[
            presel["btag_wp"]
        ]
        mask_btag = ak.sum(jets[tagger] > threshold, axis=1) >= presel["nbtag"]
    else:
        raise ValueError(f"Unknown preselection b-tag type {presel['btag_type']}.")

    mask_btag = ak.where(ak.is_none(mask_btag), False, mask_btag)

    mask = mask_pt & mask_btag

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_boosted_presel_cuts(events, params, **kwargs):
    # selection is already performed in the object preselection, 
    # here I just need to count the fat jets
    mask_fatjet = events["nFatJetGoodSelected"] >= params["nfatjet"]
    # Following the cuts of the other group:
    # lepton_veto_mask = lepton_veto(events, params, **kwargs)

    mask = mask_fatjet # & lepton_veto_mask

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_boosted_lead_txbb_min(events, params, **kwargs):
    """Preselection: keep the events whose leading selected fat jet has btagBBTXbb strictly above `params["threshold"]`.

    The leading jet is `FatJetGoodSelected[:, 0]` (the one used for `HiggsLeading`). Events without a leading jet (or with a missing TXbb) are
    rejected.
    """
    lead_txbb = ak.firsts(events["FatJetGoodSelected"]["btagBBTXbb"])
    return ak.fill_none(lead_txbb > params["threshold"], False)


def hh4b_boosted_2fatjets(events, params, **kwargs):
    # selection is already performed in the object preselection, 
    # here I just need to count the fat jets
    # mask_fatjet = ak.num(events["FatJetGood"]) >= params["nfatjet"]
    mask_fatjet = events["nFatJetGoodSelected"] >= params["nfatjet"]
    # Following the cuts of the other group:
    # lepton_veto_mask = lepton_veto(events, params, **kwargs)

    mask = mask_fatjet # & lepton_veto_mask

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_boosted_lepton_veto(events, params, **kwargs):
    mask = lepton_veto(events, params, **kwargs)
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_boosted_higgs_window(events, params, **kwargs):
    """Cut on one variable of H1 and/or H2 (FatJetGoodSelected[:, 0] and [:, 1]), used for the cutflow
    alignment with approach 1. Strict cuts (min < x < max), as approach 1.

    params:
        variable: field of FatJetGoodSelected (e.g. "pt", "msoftdrop", "btagBBTXbb", "mass")
        lead_min, lead_max, sublead_min, sublead_max: bounds; a missing or None bound is not applied.
            If no bound of a jet is given, that jet is not required to exist.
    Events with fewer selected jets than required fail.
    """
    fatjets = ak.pad_none(events["FatJetGoodSelected"], 2, axis=1)
    mask = ak.ones_like(events["nFatJetGoodSelected"], dtype=bool)
    for idx, prefix in ((0, "lead"), (1, "sublead")):
        value = fatjets[params["variable"]][:, idx]
        if params.get(f"{prefix}_min") is not None:
            mask = mask & (value > params[f"{prefix}_min"])
        if params.get(f"{prefix}_max") is not None:
            mask = mask & (value < params[f"{prefix}_max"])
    return ak.fill_none(mask, False)

def hh4b_boosted_SR_cuts(events, params, **kwargs):
    # further splits after passing the boosted preselection, here I assume that the two candidate jets are present
    lead_jet, sublead_jet = events["FatJetGoodSelected"][:, 0], events["FatJetGoodSelected"][:, 1]

    # also the second jet has to pass the btag cut to end in the SR
    if "pnet_cut" in params:
        mask_btag = (
            sublead_jet["btagBB"] > params["pnet_cut"]
        )
    elif "bbtagTXbb" in params:
        mask_btag = (
            (lead_jet["btagBBTXbb"] >= params["bbtagTXbb"]) & (sublead_jet["btagBBTXbb"] >= params["bbtagTXbb"]) # | (lead_jet["btagBBPNetLegacy"] >= params["bbtagTXbb"])
        )
    mask_btag = ak.where(ak.is_none(mask_btag), False, mask_btag)

    # this should be done with the regressed mass, GloParT or PNet? at the moment is PNet
    if "mass_min" in params and "mass_max" in params:
        mask_mass = (
            (lead_jet.mass_regr > params["mass_min"]) 
            & (lead_jet.mass_regr < params["mass_max"])
        )
        mask_mass = ak.where(ak.is_none(mask_mass), False, mask_mass)
    else:
        mask_mass = ak.full_like(mask_btag, True)

    mask = mask_btag  # & mask_mass

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_boosted_ttbar_CR_cuts(events, params, **kwargs):
    # further splits after passing the boosted preselection, here I assume that the two candidate jets are present  
    lead_jet, sublead_jet = events["FatJetGoodSelected"][:, 0], events["FatJetGoodSelected"][:, 1]

    # both jets has to be in the 150 < mass < 200 GeV window to be in the ttbar CR 
    mask_mass = (
        (lead_jet.mass_regr > params["mass_min"]) 
        & (lead_jet.mass_regr < params["mass_max"])
        & (sublead_jet.mass_regr > params["mass_min"])
        & (sublead_jet.mass_regr < params["mass_max"])
    )
    mask_mass = ak.where(ak.is_none(mask_mass), False, mask_mass)

    # Pad None values with False
    return ak.where(ak.is_none(mask_mass), False, mask_mass)


def hh4b_boosted_qcd_CR_cuts(events, params, **kwargs):
    # further splits after passing the boosted preselection, here I assume that the two candidate jets are present
    lead_jet, sublead_jet = events["FatJetGoodSelected"][:, 0], events["FatJetGoodSelected"][:, 1]

    # the leading jet has to be in the range 50 < m < 100 GeV or the subleading jet has to fail the btag cut
    mask_mass_lead = (
        (lead_jet.mass_regr > params["mass_min"]) 
        & (lead_jet.mass_regr < params["mass_max"])
    )
    mask_mass_lead = ak.where(ak.is_none(mask_mass_lead), False, mask_mass_lead)

    mask_mass_qcd = (
        (lead_jet.mass_regr < params["mass_max"])
        & (sublead_jet.mass_regr < params["mass_max_sublead"])
    )
    mask_mass_qcd = ak.where(ak.is_none(mask_mass_qcd), False, mask_mass_qcd)

    mask_btag_sublead = (sublead_jet["btagBB"] > params["pnet_cut"])
    mask_btag_sublead = ak.where(ak.is_none(mask_btag_sublead), False, mask_btag_sublead)

    mask = (~(mask_mass_lead) | ~(mask_btag_sublead)) & mask_mass_qcd

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_boosted_qcd_CR_cuts_X(events, params, **kwargs):
    # further splits after passing the boosted preselection, here I assume that the two candidate jets are present
    lead_jet, sublead_jet = events["FatJetGoodSelected"][:, 0], events["FatJetGoodSelected"][:, 1]

    # the leading jet has to be in the range 50 < m < 100 GeV or the subleading jet has to fail the btag cut
    mask_mass_lead = (
        (lead_jet.mass_regr > params["mass_min_lead"]) 
        & (lead_jet.mass_regr < params["mass_max_lead"])
    )
    mask_mass_lead = ak.where(ak.is_none(mask_mass_lead), False, mask_mass_lead)

    mask_mass_sublead = (
        (sublead_jet.mass_regr > params["mass_min_sublead"])
        & (sublead_jet.mass_regr < params["mass_max_sublead"])
    )
    mask_mass_sublead = ak.where(ak.is_none(mask_mass_sublead), False, mask_mass_sublead)

    mask_btag_sublead = (
        (sublead_jet["btagBB"] >= params["pnet_cut_min"])
        & (sublead_jet["btagBB"] < params["pnet_cut_max"])
    )
    mask_btag_sublead = ak.where(ak.is_none(mask_btag_sublead), False, mask_btag_sublead)

    mask = (mask_mass_lead) & (mask_btag_sublead) & (mask_mass_sublead)

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_boosted_vbf_cuts(events, params, **kwargs):
    # candidate VBF jets are already selected in the object preselection and stored in the nDiJetVBFCandidates
    mask_vbf = (events.nDiJetVBFCandidates > 0)

    # Pad None values with False
    return ak.where(ak.is_none(mask_vbf), False, mask_vbf)


def hh4b_boosted_inclusive(events, params, **kwargs):
    cat_mask = hh4b_boosted_category_1(events, params) | hh4b_boosted_category_vbf(events, params) | hh4b_boosted_category_2(events, params) | hh4b_boosted_category_3(events, params)
    return cat_mask


def hh4b_boosted_TXbb(events, params, **kwargs):
    txbb = events["HiggsSubLeading"]["btagBBTXbb"]
    cat_mask = (txbb > params["threshold"])
    if params["signal"]:
        return cat_mask
    else:
        return ~cat_mask


# TXbb working points (VL, L, M, T, XT, as in `generate_btag_workingpoints`) and the upper edge.
# The category suffix `txbbwp<i>` selects the bin (TXBB_WP_EDGES[i], TXBB_WP_EDGES[i + 1]].
TXBB_WP_EDGES = [0.65, 0.8, 0.95, 0.975, 0.99, 1.0]


def txbb_wp_index(edge):
    """Position k of a TXbb cut value among the working points TXBB_WP_EDGES[:-1] (0.65 -> 0, 0.8 -> 1, ...), None if it is not one."""
    for k, wp in enumerate(TXBB_WP_EDGES[:-1]):
        if abs(edge - wp) < 1e-9:
            return k
    return None


def check_txbb_cut(edge, txbb_cdf_max_wp=0, wps_only=False):
    """Check a TXbb cut value at configuration time.

    - `wps_only` (CDF rescaling, `txbb_cdf_wp_cuts`): the CDF-rescaled TXbb only exists as a working-point index, so the cut must be a
      working point (see `--txbb-wps` of scripts/optimise_boosted_categories.py).
    - `txbb_cdf_max_wp`: the working points from this one on are merged into the top bin, so a cut on them cannot be expressed.
    """
    k = txbb_wp_index(edge)
    if k is None:
        if wps_only:
            raise ValueError(f"TXbb cut {edge} is not a working point. With the CDF-rescaled TXbb working points (`txbb_cdf_wp_cuts`) the "
                             f"cuts must be one of {TXBB_WP_EDGES[:-1]} (see `--txbb-wps` of scripts/optimise_boosted_categories.py)")
    elif txbb_cdf_max_wp and k >= txbb_cdf_max_wp:
        raise ValueError(f"TXbb cut {edge} is the working point number {k}, which is merged into the top bin: with txbb_cdf_max_wp="
                         f"{txbb_cdf_max_wp} only the cuts {TXBB_WP_EDGES[:txbb_cdf_max_wp]} can be expressed")
    return k


class _SubleadingTXbb:
    """Cuts on the rescaled TXbb of the subleading Higgs, the same call in all regions and for both rescalings.

    - a cut on a working point TXBB_WP_EDGES[k] uses the rescaled working-point index `n` (`btagBBTXbb_rescaled_wp`, number of the
      working points exceeded): `gt(WP_k)` is `n > k`, `lt(WP_k)` is `n <= k`. It is the nominal index in C, D and the rescaled one
      (CDF or linear) in A, B.
    - a cut between the working points uses the continuous, linearly rescaled TXbb `btagBBTXbb_morph` (equal to the nominal TXbb
      in C, D). Only valid without the CDF rescaling, which is checked when the categories are defined (`check_txbb_cut`).
    Both agree for a cut on a working point (the index counts the working points with the same strict `>`).
    """

    def __init__(self, events, params):
        self.higgs = events["HiggsSubLeading"]
        # With `txbb_cdf_max_wp` the working-point indices above it are merged into it: only cuts on WPs below the cap exist
        self.max_wp = int(params.get("txbb_cdf_max_wp", 0))

    def _index(self, edge):
        k = check_txbb_cut(edge, self.max_wp)
        return None if k is None else (self.higgs["btagBBTXbb_rescaled_wp"], k)

    def gt(self, edge):
        index = self._index(edge)
        if index is None:
            return self.higgs["btagBBTXbb_morph"] > edge
        return index[0] > index[1]

    def lt(self, edge):
        index = self._index(edge)
        if index is None:
            return self.higgs["btagBBTXbb_morph"] < edge
        return index[0] <= index[1]


def hh4b_boosted_TXbb_bin(events, params, **kwargs):
    """Bin (TXBB_WP_EDGES[i], TXBB_WP_EDGES[i + 1]] of the rescaled TXbb, i.e. the working-point index i + 1, in all regions.

    Same strict ">" convention as the working points: a jet is in the bin if it passes the WP `low` but not the WP `high`.
    With `txbb_cdf_max_wp` the top bin is the merged one, (TXBB_WP_EDGES[max_wp - 1], 1.0], i.e. the index max_wp.
    """
    i = txbb_wp_index(params["low"])
    if i is None:
        raise ValueError(f"The lower edge of the TXbb bin ({params['low']}, {params['high']}] is not a working point")
    max_wp = int(params.get("txbb_cdf_max_wp", 0))
    if max_wp and i >= max_wp:
        raise ValueError(f"TXbb bin ({params['low']}, {params['high']}] lies above the merged top bin of txbb_cdf_max_wp={max_wp}")
    merged_top = max_wp and i == max_wp - 1
    expected_high = TXBB_WP_EDGES[-1] if merged_top else TXBB_WP_EDGES[i + 1]
    if abs(params["high"] - expected_high) > 1e-9:
        raise ValueError(f"TXbb bin ({params['low']}, {params['high']}] should end at {expected_high}")
    return events["HiggsSubLeading"]["btagBBTXbb_rescaled_wp"] == i + 1


def hh4b_boosted_lead_ge_sub(events, params, **kwargs):
    """Keep the events whose nominal leading working-point index is not below the rescaled subleading one.

    In C and D the jets are ordered by TXbb, so the leading index is never below the subleading one there. In A and B the quantile
    map pushes the subleading index up while the leading TXbb is left untouched, so the leading index can be lower (always for a leading
    TXbb below the lowest working point, which has no counterpart in C and D). Those events are removed.
    Needs `old_wp_def=False` (both indices start at 0 = below the first working point).
    The subleading index is `btagBBTXbb_rescaled_wp`: CDF-rescaled with `txbb_cdf_wp_cuts`, linearly rescaled otherwise, merged with
    `txbb_cdf_max_wp`.
    """
    lead = events["HiggsLeading"]["btagBBTXbb_5wp"]
    sub = events["HiggsSubLeading"]["btagBBTXbb_rescaled_wp"]
    return ak.fill_none(lead >= sub, False)


def hh4b_boosted_mass(events, params, **kwargs):
    """Mass window (`signal`) or sideband of the leading Higgs mass: the lower sideband, or both sides with `full_sideband`."""
    mass = events["HiggsLeading"]["mass"]
    cat_mask = (mass > params["lower"]) & (mass < params["upper"])
    if params["full_sideband"]:
        cat_mask_outer = (mass > (params["lower"] - params["sideband_size"])) & (mass < (params["upper"] + params["sideband_size"]))
    else:
        cat_mask_outer = (mass > params["lower"] - params["sideband_size"]) & (mass < params["lower"])
    if params["signal"]:
        return cat_mask
    else:
        return ~cat_mask & cat_mask_outer


def hh4b_boosted_mass_ttbar(events, params, **kwargs):
    """ttbar-enriched sideband: both Higgs candidate masses in [upper, upper + sideband_size]."""
    low = params["upper"]
    high = params["upper"] + params["sideband_size"]
    mask = ak.ones_like(events["HiggsLeading"]["mass"], dtype=bool)
    if params["ef_bothhiggs_cut"]:
        for higgs in ("HiggsLeading", "HiggsSubLeading"):
            mass = events[higgs]["mass"]
            mask = mask & (mass > low) & (mass < high)
    else:
        mass = events["HiggsLeading"]["mass"]
        mask = mask & (mass > low) & (mass < high)
    return ak.fill_none(mask, False)


def hh4b_boosted_category_1(events, params, **kwargs):
    txbb = _SubleadingTXbb(events, params)
    bdt_ggf = events[params["score_ggf"]]
    # cat_mask = (txbb > 0.945) & (bdt_ggf > 0.94)
    cat_mask = txbb.gt(params["txbb_c1"]) & (bdt_ggf > params["bdt_ggf_c1"])
    return cat_mask


def hh4b_boosted_category_vbf(events, params, **kwargs):
    txbb = _SubleadingTXbb(events, params)
    bdt_vbf = events[params["score_vbf"]]
    cat_mask = ~hh4b_boosted_category_1(events, params) & txbb.gt(params["txbb_vbf"]) & (bdt_vbf > params["bdt_vbf"])
    return cat_mask


def hh4b_boosted_category_2(events, params, **kwargs):
    txbb = _SubleadingTXbb(events, params)
    bdt_ggf = events[params["score_ggf"]]
    cat_mask_1 = (
            ~hh4b_boosted_category_1(events, params) & 
            ~hh4b_boosted_category_vbf(events, params) &
            txbb.gt(params["txbb_c2a"]) & txbb.lt(params["txbb_c1"]) & (bdt_ggf > params["bdt_ggf_c1"])
            )
    cat_mask_2 = (
            ~hh4b_boosted_category_1(events, params) &
            ~hh4b_boosted_category_vbf(events, params) &
            txbb.gt(params["txbb_c1"]) & (bdt_ggf > params["bdt_ggf_c2b"]) & (bdt_ggf < params["bdt_ggf_c1"])
            )
    cat_mask = cat_mask_1 | cat_mask_2
    return cat_mask


def hh4b_boosted_category_3(events, params, **kwargs):
    txbb = _SubleadingTXbb(events, params)
    bdt_ggf = events[params["score_ggf"]]
    cat_mask = (
            ~hh4b_boosted_category_1(events, params) &
            ~hh4b_boosted_category_vbf(events, params) &
            ~hh4b_boosted_category_2(events, params) &
            txbb.gt(params["txbb_c2a"]) & (bdt_ggf > params["bdt_ggf_bkg"])
            )
    return cat_mask


def hh4b_boosted_category_09vbf(events, params, **kwargs):
    """VBF category of the cat95/80/65/09vbf layout: VBF score > `vbf_score_cut`, mjj > `vbf_mjj_min`, deta > `vbf_deta_min`
    (the same options as catdnnvbf: boosted_vbf_score_cut, boosted_vbf_mjj_min, boosted_vbf_deta_min; None: no cut).
    The name keeps the historical cut 0.9 (with mjj > 400, deta > 3.5), the cut itself comes from the options."""
    cat_mask = events[params["score_vbf"]] > params["vbf_score_cut"]
    if params["vbf_mjj_min"] is not None:
        cat_mask = cat_mask & (events["mjjJetGoodVBFGood"] > params["vbf_mjj_min"])
    if params["vbf_deta_min"] is not None:
        cat_mask = cat_mask & (events["detaJetGoodVBFGood"] > params["vbf_deta_min"])
    return ak.fill_none(cat_mask, False)


def hh4b_boosted_category_dnnvbf(events, params, **kwargs):
    """VBF category of the DNN fit: VBF score above the (optimised) cut `vbf_score_cut`. Only on the DNN score by default;
    optional VBF jet pair cuts `vbf_mjj_min` / `vbf_deta_min` (None: no cut, as cat09vbf with 400 / 3.5)."""
    cat_mask = events[params["score_vbf"]] > params["vbf_score_cut"]
    if params["vbf_mjj_min"] is not None:
        cat_mask = cat_mask & (events["mjjJetGoodVBFGood"] > params["vbf_mjj_min"])
    if params["vbf_deta_min"] is not None:
        cat_mask = cat_mask & (events["detaJetGoodVBFGood"] > params["vbf_deta_min"])
    return ak.fill_none(cat_mask, False)


def hh4b_boosted_category_dnnggf(events, params, **kwargs):
    """Single (inclusive) ggF category of the DNN fit: every event not in catdnnvbf."""
    return ~hh4b_boosted_category_dnnvbf(events, params)


def hh4b_boosted_category_95(events, params, **kwargs):
    """Subleading TXbb above the 0.95 working point, outside cat09vbf (same TXbb convention as the other categories)."""
    txbb = _SubleadingTXbb(events, params)
    return ~hh4b_boosted_category_09vbf(events, params) & txbb.gt(0.95)


def hh4b_boosted_category_80(events, params, **kwargs):
    txbb = _SubleadingTXbb(events, params)
    return ~hh4b_boosted_category_09vbf(events, params) & txbb.lt(0.95) & txbb.gt(0.80)


def hh4b_boosted_category_65(events, params, **kwargs):
    txbb = _SubleadingTXbb(events, params)
    return ~hh4b_boosted_category_09vbf(events, params) & txbb.lt(0.80) & txbb.gt(0.65)


def hh4b_boosted_background(events, params, **kwargs):
    """QCD-enriched category: subleading TXbb below both the ggF (c2a) and the VBF thresholds."""
    txbb = _SubleadingTXbb(events, params)
    cat_mask = (
            txbb.lt(params["txbb_c2a"]) & txbb.lt(params["txbb_vbf"])
            )
    return cat_mask


def hh4b_2b_cuts(events, params, **kwargs):
    at_least_four_jets = mask_num_jets(events, {"njet": 4}, **kwargs)
    # convert false to None
    at_least_four_jets_none = ak.mask(at_least_four_jets, at_least_four_jets)

    jets_btag_order = events.JetGoodHiggs[at_least_four_jets_none]

    mask = (jets_btag_order.btagB[:, 2] < params["third_pnet_jet"]) & (
        jets_btag_order.btagB[:, 3] < params["fourth_pnet_jet"]
    )

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_4b_cuts(events, params, **kwargs):
    at_least_four_jets = mask_num_jets(events, {"njet": 4}, **kwargs)
    # convert false to None
    at_least_four_jets_none = ak.mask(at_least_four_jets, at_least_four_jets)

    jets_btag_order = events.JetGoodHiggs[at_least_four_jets_none]

    mask = (jets_btag_order.btagB[:, 2] > params["third_pnet_jet"]) & (
        jets_btag_order.btagB[:, 3] > params["fourth_pnet_jet"]
    )

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_Rhh_cuts(events, params, **kwargs):
    Rhh = None
    if "Rhh" in events.fields:
        Rhh = events.Rhh
    else:
        higgs_lead_mass = events.HiggsLeading.mass
        higgs_sublead_mass = events.HiggsSubLeading.mass

    if Rhh is None:
        Rhh = np.sqrt(
            (higgs_lead_mass - params["higgs_lead_center"]) ** 2
            + (higgs_sublead_mass - params["higgs_sublead_center"]) ** 2
        )

    mask = (Rhh >= params["radius_min"]) & (Rhh < params["radius_max"])

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def blinding_cuts(events, params, **kwargs):
    """
    Function to apply a cut based on the dnn score.
    The idea is, to look at the data in the low score sideband to compare performance.
    """
    mask = events[params["score_variable"]] < params["score"]

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)


def hh4b_vbf_eta_mjj_cuts(events, params, **kwargs):
    jet_vbf = copy.copy(events[params["jet_vbf_coll"]])
    # do not count the None values
    mask_num_vbf_jets = ak.count(jet_vbf.pt, axis=1) >= 2
    mask_num_vbf_jets_none = ak.mask(mask_num_vbf_jets, mask_num_vbf_jets)

    jet_vbf = add_fields(
        jet_vbf[mask_num_vbf_jets_none], "all"
    )

    vbf_mjj = (jet_vbf[:, 0] + jet_vbf[:, 1]).mass
    vbf_deta = abs(jet_vbf[:, 0].eta - jet_vbf[:, 1].eta)

    mask = (vbf_mjj > params["min_mjj"]) & (vbf_deta > params["min_deta"])

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def sig_bkg_score_cut(events, params, **kwargs):
    mask = events[params["discriminator"]] >= params["threshold"]

    return ak.where(ak.is_none(mask), False, mask)

def hh4b_vbf_discriminator_cuts(events, params, **kwargs):
    if params["pass"]:
        mask_discriminator = events[params["discriminator"]] >= params["threshold"]
    else:
        mask_discriminator = events[params["discriminator"]] < params["threshold"]

    mask = mask_discriminator

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def hh4b_vbf_2_jets(events, params, **kwargs):
    jet_vbf = copy.copy(events[params["jet_vbf_coll"]])
    # do not count the None values
    mask_num_vbf_jets = ak.count(jet_vbf.pt, axis=1) >= 2
    mask = mask_num_vbf_jets

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def dhh_cuts(events, params, **kwargs):

    mask = events.delta_dhh > params["delta_dhh_cut"]

    # Pad None values with False
    return ak.where(ak.is_none(mask), False, mask)

def zz4b_cuts(events, params, **kwargs):
    '''
    Check wether the event from the inclusive ZZ sample has two Z boson decaying to 2 b quarks. This is done by checking the GenPart collection for a Z bosons (pdgId == 23) and then checking if there are 4 b quarks (pdgId == 5) as daughters.
    '''
    # check that the sample is a ZZ sample, which is inclusive
    if not "ZZ" in events.metadata["dataset"]:
        return ak.ones_like(events.event, dtype=bool)
    else:
        genpart = copy.copy(events["GenPart"])
        mother_pdg = genpart.pdgId[genpart.genPartIdxMother]

        is_b_from_Z = (abs(genpart.pdgId) == 5) & (mother_pdg == 23)
        has_4_bs = ak.sum(is_b_from_Z, axis=1) >= 4

        # Pad None values with False
        return ak.where(ak.is_none(has_4_bs), False, has_4_bs)

def xx4b_cuts(events, params, **kwargs):
    '''
    Check wether the event from the inclusive XX sample has two X boson decaying to 2 b quarks. This is done by checking the GenPart collection for a X bosons (pdgId == 23 or 25) and then checking if there are 4 b quarks (pdgId == 5) as daughters.
    '''
    # check that the sample is a XX sample,
    if (("ZZ" not in events.metadata["dataset"]) and ("ZH" not in events.metadata["dataset"]) and ("HH" not in events.metadata["dataset"])) or (events.metadata["isMC"] == "False"):
        return ak.ones_like(events.event, dtype=bool)
    else:
        genpart = copy.copy(events["GenPart"])
        # genPartIdxMother is -1 for the particles without a stored mother:
        # awkward reads it as a negative index and silently wraps around to the
        # last GenPart of the event, so those particles are masked out
        has_mother = genpart.genPartIdxMother >= 0
        mother_pdg = genpart.pdgId[ak.where(has_mother, genpart.genPartIdxMother, 0)]

        is_b_from_X = (
            has_mother
            & (abs(genpart.pdgId) == 5)
            & ((mother_pdg == 23) | (mother_pdg == 25))
        )
        has_4_bs = ak.sum(is_b_from_X, axis=1) >= 4

        # Pad None values with False
        return ak.where(ak.is_none(has_4_bs), False, has_4_bs)
