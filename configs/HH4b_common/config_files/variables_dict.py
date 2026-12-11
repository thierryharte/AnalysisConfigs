from pocket_coffea.parameters.histograms import jet_hists, count_hist
from pocket_coffea.lib.hist_manager import HistConf, Axis

from utils_configs.variables_helpers import jet_hists_dict, create_HistConf

variables_dict_jets = {
    **jet_hists(coll="JetGoodFromHiggsOrdered", pos=0),
    **jet_hists(coll="JetGoodFromHiggsOrdered", pos=1),
    **jet_hists(coll="JetGoodFromHiggsOrdered", pos=2),
    **jet_hists(coll="JetGoodFromHiggsOrdered", pos=3),
    # **count_hist(coll="JetGood", bins=10, start=0, stop=10),
    # **count_hist(coll="JetGoodHiggs", bins=10, start=0, stop=10),
    # **count_hist(coll="ElectronGood", bins=3, start=0, stop=3),
    # **count_hist(coll="MuonGood", bins=3, start=0, stop=3),
    # **count_hist(coll="JetGoodHiggsMatched", bins=10, start=0, stop=10),
    # **count_hist(coll="bQuarkHiggsMatched", bins=10, start=0, stop=10),
    # **count_hist(coll="JetGoodMatched", bins=10, start=0, stop=10),
    # **count_hist(coll="bQuarkMatched", bins=10, start=0, stop=10),
    # **jet_hists(coll="JetGood", pos=0),
    # **jet_hists(coll="JetGood", pos=1),
    # **jet_hists(coll="JetGood", pos=2),
    # **jet_hists(coll="JetGood", pos=3),
    # **jet_hists(coll="JetGoodHiggsPtOrder", pos=0),
    # **jet_hists(coll="JetGoodHiggsPtOrder", pos=1),
    # **jet_hists(coll="JetGoodHiggsPtOrder", pos=2),
    # **jet_hists(coll="JetGoodHiggsPtOrder", pos=3),
    # **parton_hists(coll="bQuarkHiggsMatched", pos=0),
    # **parton_hists(coll="bQuarkHiggsMatched", pos=1),
    # **parton_hists(coll="bQuarkHiggsMatched", pos=2),
    # **parton_hists(coll="bQuarkHiggsMatched", pos=3),
    # **parton_hists(coll="bQuarkHiggsMatched"),
    # **parton_hists(coll="JetGoodHiggsMatched", pos=0),
    # **parton_hists(coll="JetGoodHiggsMatched", pos=1),
    # **parton_hists(coll="JetGoodHiggsMatched", pos=2),
    # **parton_hists(coll="JetGoodHiggsMatched", pos=3),
    # **parton_hists(coll="bQuarkMatched", pos=0),
    # **parton_hists(coll="bQuarkMatched", pos=1),
    # **parton_hists(coll="bQuarkMatched", pos=2),
    # **parton_hists(coll="bQuarkMatched", pos=3),
    # **parton_hists(coll="bQuarkMatched"),
    # **parton_hists(coll="JetGoodMatched", pos=0),
    # **parton_hists(coll="JetGoodMatched", pos=1),
    # **parton_hists(coll="JetGoodMatched", pos=2),
    # **parton_hists(coll="JetGoodMatched", pos=3),
    # **parton_hists(coll="JetGoodMatched"),
}


variables_dict_fatjets = {
    **jet_hists(coll="FatJetGood", pos=0),
    **jet_hists(coll="FatJetGood", pos=1),
    "LeadingHiggsMass": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="mass",
                bins=240,
                start=0,
                stop=240,
                label=r"$M_{H_1}$",
            )
        ],
    ),
    "SubLeadingHiggsMass": HistConf(
        [
            Axis(
                coll=f"HiggsSubLeading",
                field="mass",
                bins=240,
                start=0,
                stop=240,
                label=r"$M_{H_2}$",
            )
        ],
    ),
    "LeadingHiggsTXbb": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="btagBBTXbb",
                bins=100,
                start=0,
                stop=1,
                label=r"$TXbb_{H_1}$",
            )
        ],
    ),
    "SubLeadingHiggsTXbb": HistConf(
        [
            Axis(
                coll=f"HiggsSubLeading",
                field="btagBBTXbb",
                bins=100,
                start=0,
                stop=1,
                label=r"$TXbb_{H_2}$",
            )
        ],
    ),
    "LeadingHiggsTXbbmorph": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="btagBBTXbb_morph",
                bins=100,
                start=0,
                stop=1,
                label=r"$TXbb_{H_1}$ morphed",
            )
        ],
    ),
    "SubLeadingHiggsTXbbmorph": HistConf(
        [
            Axis(
                coll=f"HiggsSubLeading",
                field="btagBBTXbb_morph",
                bins=100,
                start=0,
                stop=1,
                label=r"$TXbb_{H_2}$ morphed",
            )
        ],
    ),
    "SubLeadingHiggsTXbbRescaledWP": HistConf(
        [
            Axis(
                coll=f"HiggsSubLeading",
                field="btagBBTXbb_rescaled_wp",
                bins=6,
                start=-0.5,
                stop=5.5,
                label=r"$TXbb_{H_2}$ rescaled WP",
            )
        ],
    ),
    # nominal working-point index of the leading Higgs (0 = below 0.65, ... 5 = above 0.99): all the bins, never merged
    "LeadingHiggsTXbbWPs": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="btagBBTXbb_5wp",
                bins=6,
                start=-0.5,
                stop=5.5,
                label=r"$TXbb_{H_1}$ nominal WP",
            )
        ],
    ),
    "LeadingHiggsTXbbRescaledWP": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="btagBBTXbb_rescaled_wp",
                bins=6,
                start=-0.5,
                stop=5.5,
                label=r"$TXbb_{H_1}$ rescaled WP",
            )
        ],
    ),
}


variables_dict_boosted_bdt = {
    "BDTggFScore": HistConf(
        [
            Axis(
                coll=f"events",
                field="boosted_bdt_score",
                bins=100,
                start=0,
                stop=1,
                label=r"$BDT_{ggF}$ score",
            )
        ],
    ),
    "BDTVBFScore": HistConf(
        [
            Axis(
                coll=f"events",
                field="boosted_bdt_vbf_score",
                bins=100,
                start=0,
                stop=1,
                label=r"$BDT_{VBF}$ score",
            )
        ],
    ),
}


variables_dict_higgs_mass = {
    "RecoHiggs1Mass": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="mass",
                bins=240,
                start=0,
                stop=240,
                label=r"$M_{H_1}$ SPANet",
            )
        ],
    ),
    "RecoHiggs2Mass": HistConf(
        [
            Axis(
                coll=f"HiggsSubLeading",
                field="mass",
                bins=240,
                start=0,
                stop=240,
                label=r"$M_{H_2}$ SPANet",
            )
        ],
    ),
}


variables_dict_random_pt = {
    "Random_pt_Factor": HistConf(
        [
            Axis(
                coll=f"events",
                field="random_pt_weights",
                bins=50,
                start=0,
                stop=2,
                label=r"$pT$",
            )
        ],
    ),
}

variables_dict_vbf = {
    **count_hist(coll="JetGood", bins=10, start=0, stop=10),
    **jet_hists_dict(coll="JetGood", start=1, end=5),
    **create_HistConf(
        "JetGoodVBFCandidates", "eta", bins=60, start=-5, stop=5, label="JetGoodVBFeta"
    ),
    **create_HistConf(
        "JetGoodVBFCandidates",
        "btagQvG",
        pos=0,
        bins=60,
        start=0,
        stop=1,
        label="JetGoodVBFQvG_0",
    ),
    **create_HistConf(
        "JetGoodVBFCandidates",
        "btagQvG",
        pos=1,
        bins=60,
        start=0,
        stop=1,
        label="JetGoodVBFQvG_1",
    ),
    **create_HistConf(
        "events", "deltaEta", bins=60, start=5, stop=10, label="JetGoodVBFdeltaEta"
    ),
    **create_HistConf(
        "JetVBF_generalSelection",
        "eta",
        bins=60,
        start=-5,
        stop=5,
        label="JetVBFgeneralSelectionEta",
    ),
    **create_HistConf(
        "JetVBF_generalSelection",
        "btagQvG",
        pos=0,
        bins=60,
        start=0,
        stop=1,
        label="JetVBFgeneralSelectionQvG_0",
    ),
    **create_HistConf(
        "JetVBF_generalSelection",
        "btagQvG",
        pos=1,
        bins=60,
        start=0,
        stop=1,
        label="JetVBFgeneralSelectionQvG_1",
    ),
    **create_HistConf(
        "JetVBF_matched",
        "eta",
        bins=60,
        start=-5,
        stop=5,
        label="JetVBF_matched_eta",
    ),
    **create_HistConf(
        "events",
        "etaProduct",
        bins=5,
        start=-2.5,
        stop=2.5,
        label="JetVBF_matched_eta_product",
    ),
    **create_HistConf(
        "JetVBF_matched",
        "pt",
        bins=100,
        start=0,
        stop=1000,
        label="JetVBF_matched_pt",
    ),
    **create_HistConf(
        "JetVBF_matched",
        "btagQvG",
        pos=0,
        bins=60,
        start=0,
        stop=1,
        label="JetVBF_matchedQvG_0",
    ),
    **create_HistConf(
        "JetVBF_matched",
        "btagQvG",
        pos=1,
        bins=60,
        start=0,
        stop=1,
        label="JetVBF_matchedQvG_1",
    ),
    **create_HistConf(
        "quarkVBF_matched",
        "eta",
        bins=60,
        start=-5,
        stop=5,
        label="quarkVBF_matched_Eta",
    ),
    **create_HistConf(
        "quarkVBF_matched",
        "pt",
        bins=100,
        start=0,
        stop=1000,
        label="quarkVBF_matched_pt",
    ),
    **create_HistConf(
        "JetVBF_matched",
        "btagB",
        bins=100,
        start=0,
        stop=1,
        label="JetGoodVBF_matched_btag",
    ),
    **create_HistConf(
        "events", "deltaEta_matched", bins=100, start=0, stop=10, label="deltaEta"
    ),
    **create_HistConf(
        "events", "jj_mass_matched", bins=100, start=0, stop=5000, label="jj_mass"
    ),
    **create_HistConf("HH", "mass", bins=100, start=0, stop=2500, label="HH_mass"),
    # variables from renato
    **create_HistConf(
        "events", "HH_deltaR", bins=50, start=0, stop=8, label="HH_deltaR"
    ),
    **create_HistConf(
        "events", "H1j1_deltaR", bins=50, start=0, stop=8, label="H1j1_deltaR"
    ),
    **create_HistConf(
        "events", "H1j2_deltaR", bins=50, start=0, stop=8, label="H1j2_deltaR"
    ),
    **create_HistConf(
        "events", "H2j1_deltaR", bins=50, start=0, stop=8, label="H2j1_deltaR"
    ),
    **create_HistConf(
        "events", "HH_centrality", bins=50, start=0, stop=1, label="HH_centrality"
    ),
    **create_HistConf("HH", "pt", bins=100, start=0, stop=800, label="HH_pt"),
    **create_HistConf("HH", "eta", bins=60, start=-6, stop=6, label="HH_eta"),
    **create_HistConf("HH", "phi", bins=60, start=-5, stop=5, label="HH_phi"),
    **create_HistConf("HH", "mass", bins=100, start=0, stop=2200, label="HH_mass"),
    **create_HistConf(
        "HiggsLeading", "pt", bins=100, start=0, stop=800, label="HiggsLeading_pt"
    ),
    **create_HistConf(
        "HiggsLeading", "eta", bins=60, start=-5, stop=5, label="HiggsLeading_eta"
    ),
    **create_HistConf(
        "HiggsLeading", "phi", bins=60, start=-5, stop=5, label="HiggsLeading_phi"
    ),
    **create_HistConf(
        "HiggsLeading", "mass", bins=100, start=0, stop=500, label="HiggsLeading_mass"
    ),
    **create_HistConf(
        "HiggsSubLeading", "pt", bins=100, start=0, stop=800, label="HiggsSubLeading_pt"
    ),
    **create_HistConf(
        "HiggsSubLeading", "eta", bins=60, start=-5, stop=5, label="HiggsSubLeading_eta"
    ),
    **create_HistConf(
        "HiggsSubLeading", "phi", bins=60, start=-5, stop=5, label="HiggsSubLeading_phi"
    ),
    **create_HistConf(
        "HiggsSubLeading",
        "mass",
        bins=100,
        start=0,
        stop=500,
        label="HiggsSubLeading_mass",
    ),
    **create_HistConf("Jet", "pt", bins=100, pos=0, start=0, stop=800, label="Jet_pt0"),
    **create_HistConf("Jet", "pt", bins=100, pos=1, start=0, stop=800, label="Jet_pt1"),
    **create_HistConf("Jet", "eta", bins=60, pos=0, start=-5, stop=5, label="Jet_eta0"),
    **create_HistConf("Jet", "eta", bins=60, pos=1, start=-5, stop=5, label="Jet_eta1"),
    **create_HistConf("Jet", "phi", bins=60, pos=0, start=-5, stop=5, label="Jet_phi0"),
    **create_HistConf("Jet", "phi", bins=60, pos=1, start=-5, stop=5, label="Jet_phi1"),
    **create_HistConf(
        "Jet", "mass", bins=100, pos=0, start=0, stop=150, label="Jet_mass0"
    ),
    **create_HistConf(
        "Jet", "mass", bins=100, pos=1, start=0, stop=150, label="Jet_mass1"
    ),
    **create_HistConf(
        "Jet", "btagB", pos=0, bins=100, start=0, stop=1, label="Jet_btagB0"
    ),
    **create_HistConf(
        "Jet", "btagB", pos=1, bins=100, start=0, stop=1, label="Jet_btagB1"
    ),
    **create_HistConf(
        "Jet", "btagQvG", pos=0, bins=100, start=0, stop=1, label="Jet_btagQvG0"
    ),
    **create_HistConf(
        "Jet", "btagQvG", pos=1, bins=100, start=0, stop=1, label="Jet_btagQvG1"
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "pt",
        bins=100,
        pos=0,
        start=0,
        stop=700,
        label="JetGoodFromHiggsOrdered_pt0",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "eta",
        bins=60,
        pos=0,
        start=-5,
        stop=5,
        label="JetGoodFromHiggsOrdered_eta0",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "phi",
        bins=60,
        pos=0,
        start=-5,
        stop=5,
        label="JetGoodFromHiggsOrdered_phi0",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "mass",
        bins=100,
        pos=0,
        start=0,
        stop=80,
        label="JetGoodFromHiggsOrdered_mass0",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "btagB",
        bins=100,
        pos=0,
        start=0,
        stop=1,
        label="JetGoodFromHiggsOrdered_btagB0",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "btagQvG",
        bins=100,
        pos=0,
        start=0,
        stop=1,
        label="JetGoodFromHiggsOrdered_btagQvG0",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "pt",
        bins=100,
        pos=1,
        start=0,
        stop=700,
        label="JetGoodFromHiggsOrdered_pt1",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "eta",
        bins=60,
        pos=1,
        start=-5,
        stop=5,
        label="JetGoodFromHiggsOrdered_eta1",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "phi",
        bins=60,
        pos=1,
        start=-5,
        stop=5,
        label="JetGoodFromHiggsOrdered_phi1",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "mass",
        bins=100,
        pos=1,
        start=0,
        stop=80,
        label="JetGoodFromHiggsOrdered_mass1",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "btagB",
        bins=100,
        pos=1,
        start=0,
        stop=1,
        label="JetGoodFromHiggsOrdered_btagB1",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "btagQvG",
        bins=100,
        pos=1,
        start=0,
        stop=1,
        label="JetGoodFromHiggsOrdered_btagQvG1",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "pt",
        bins=100,
        pos=2,
        start=0,
        stop=700,
        label="JetGoodFromHiggsOrdered_pt2",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "eta",
        bins=60,
        pos=2,
        start=-5,
        stop=5,
        label="JetGoodFromHiggsOrdered_eta2",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "phi",
        bins=60,
        pos=2,
        start=-5,
        stop=5,
        label="JetGoodFromHiggsOrdered_phi2",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "mass",
        bins=100,
        pos=2,
        start=0,
        stop=80,
        label="JetGoodFromHiggsOrdered_mass2",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "btagB",
        bins=100,
        pos=2,
        start=0,
        stop=1,
        label="JetGoodFromHiggsOrdered_btagB2",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "btagQvG",
        bins=100,
        pos=2,
        start=0,
        stop=1,
        label="JetGoodFromHiggsOrdered_btagQvG2",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "pt",
        bins=100,
        pos=3,
        start=0,
        stop=700,
        label="JetGoodFromHiggsOrdered_pt3",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "eta",
        bins=60,
        pos=3,
        start=-5,
        stop=5,
        label="JetGoodFromHiggsOrdered_eta3",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "phi",
        bins=60,
        pos=3,
        start=-5,
        stop=5,
        label="JetGoodFromHiggsOrdered_phi3",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "mass",
        bins=100,
        pos=3,
        start=0,
        stop=80,
        label="JetGoodFromHiggsOrdered_mass3",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "btagB",
        bins=100,
        pos=3,
        start=0,
        stop=1,
        label="JetGoodFromHiggsOrdered_btagB3",
    ),
    **create_HistConf(
        "JetGoodFromHiggsOrdered",
        "btagQvG",
        bins=100,
        pos=3,
        start=0,
        stop=1,
        label="JetGoodFromHiggsOrdered_btagQvG3",
    ),
    **create_HistConf(
        "FatJetGood",
        "pt",
        bins=100,
        pos=0,
        start=0,
        stop=1000,
        label="FatJetGood_pt0",
    ),
    **create_HistConf(
        "FatJetGood",
        "eta",
        bins=60,
        pos=0,
        start=-5,
        stop=5,
        label="FatJetGood_eta0",
    ),
    **create_HistConf(
        "FatJetGood",
        "phi",
        bins=60,
        pos=0,
        start=-5,
        stop=5,
        label="FatJetGood_phi0",
    ),
    **create_HistConf(
        "FatJetGood",
        "mass",
        bins=100,
        pos=0,
        start=50,
        stop=250,
        label="FatJetGood_mass0",
    ),
    **create_HistConf(
        "FatJetGood",
        "msoftdrop",
        bins=100,
        pos=0,
        start=0,
        stop=200,
        label="FatJetGood_msoftdrop0",
    ),
    **create_HistConf(
        "FatJetGood",
        "btagBB",
        bins=100,
        pos=0,
        start=0,
        stop=1,
        label="FatJetGood_btagBB0",
    ),
    **create_HistConf(
        "FatJetGood",
        "btagQvG",
        bins=100,
        pos=0,
        start=0,
        stop=1,
        label="FatJetGood_btagCC0",
    ),
    **create_HistConf(
        "FatJetGood",
        "pt",
        bins=100,
        pos=1,
        start=0,
        stop=1000,
        label="FatJetGood_pt1",
    ),
    **create_HistConf(
        "FatJetGood",
        "eta",
        bins=60,
        pos=1,
        start=-5,
        stop=5,
        label="FatJetGood_eta1",
    ),
    **create_HistConf(
        "FatJetGood",
        "phi",
        bins=60,
        pos=1,
        start=-5,
        stop=5,
        label="FatJetGood_phi1",
    ),
    **create_HistConf(
        "FatJetGood",
        "mass",
        bins=100,
        pos=1,
        start=50,
        stop=250,
        label="FatJetGood_mass1",
    ),
    **create_HistConf(
        "FatJetGood",
        "msoftdrop",
        bins=100,
        pos=1,
        start=0,
        stop=200,
        label="FatJetGood_msoftdrop1",
    ),
    **create_HistConf(
        "FatJetGood",
        "btagBB",
        bins=100,
        pos=1,
        start=0,
        stop=1,
        label="FatJetGood_btagBB1",
    ),
    **create_HistConf(
        "FatJetGood",
        "btagQvG",
        bins=100,
        pos=1,
        start=0,
        stop=1,
        label="FatJetGood_btagCC1",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "pt",
        bins=100,
        pos=0,
        start=0,
        stop=700,
        label="JetVBFLeadingPtNotFromHiggs_pt0",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "eta",
        bins=60,
        pos=0,
        start=-5,
        stop=5,
        label="JetVBFLeadingPtNotFromHiggs_eta0",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "phi",
        bins=60,
        pos=0,
        start=-5,
        stop=5,
        label="JetVBFLeadingPtNotFromHiggs_phi0",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "mass",
        bins=100,
        pos=0,
        start=0,
        stop=75,
        label="JetVBFLeadingPtNotFromHiggs_mass0",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "btagB",
        bins=100,
        pos=0,
        start=0,
        stop=1,
        label="JetVBFLeadingPtNotFromHiggs_btagB0",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "btagQvG",
        bins=100,
        pos=0,
        start=0,
        stop=1,
        label="JetVBFLeadingPtNotFromHiggs_btagQvG0",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "pt",
        bins=100,
        pos=1,
        start=0,
        stop=700,
        label="JetVBFLeadingPtNotFromHiggs_pt1",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "eta",
        bins=60,
        pos=1,
        start=-5,
        stop=5,
        label="JetVBFLeadingPtNotFromHiggs_eta1",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "phi",
        bins=60,
        pos=1,
        start=-5,
        stop=5,
        label="JetVBFLeadingPtNotFromHiggs_phi1",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "mass",
        bins=100,
        pos=1,
        start=0,
        stop=75,
        label="JetVBFLeadingPtNotFromHiggs_mass1",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "btagB",
        bins=100,
        pos=1,
        start=0,
        stop=1,
        label="JetVBFLeadingPtNotFromHiggs_btagB1",
    ),
    **create_HistConf(
        "JetVBFLeadingPtNotFromHiggs",
        "btagQvG",
        bins=100,
        pos=1,
        start=0,
        stop=1,
        label="JetVBFLeadingPtNotFromHiggs_btagQvG1",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "pt",
        bins=100,
        pos=0,
        start=0,
        stop=700,
        label="JetVBFLeadingMjjNotFromHiggs_pt0",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "eta",
        bins=60,
        pos=0,
        start=-5,
        stop=5,
        label="JetVBFLeadingMjjNotFromHiggs_eta0",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "phi",
        bins=60,
        pos=0,
        start=-5,
        stop=5,
        label="JetVBFLeadingMjjNotFromHiggs_phi0",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "mass",
        bins=100,
        pos=0,
        start=0,
        stop=75,
        label="JetVBFLeadingMjjNotFromHiggs_mass0",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "btagB",
        bins=100,
        pos=0,
        start=0,
        stop=1,
        label="JetVBFLeadingMjjNotFromHiggs_btagB0",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "btagQvG",
        bins=100,
        pos=0,
        start=0,
        stop=1,
        label="JetVBFLeadingMjjNotFromHiggs_btagQvG0",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "pt",
        bins=100,
        pos=1,
        start=0,
        stop=700,
        label="JetVBFLeadingMjjNotFromHiggs_pt1",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "eta",
        bins=60,
        pos=1,
        start=-5,
        stop=5,
        label="JetVBFLeadingMjjNotFromHiggs_eta1",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "phi",
        bins=60,
        pos=1,
        start=-5,
        stop=5,
        label="JetVBFLeadingMjjNotFromHiggs_phi1",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "mass",
        bins=100,
        pos=1,
        start=0,
        stop=75,
        label="JetVBFLeadingMjjNotFromHiggs_mass1",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "btagB",
        bins=100,
        pos=1,
        start=0,
        stop=1,
        label="JetVBFLeadingMjjNotFromHiggs_btagB1",
    ),
    **create_HistConf(
        "JetVBFLeadingMjjNotFromHiggs",
        "btagQvG",
        bins=100,
        pos=1,
        start=0,
        stop=1,
        label="JetVBFLeadingMjjNotFromHiggs_btagQvG1",
    ),
    **create_HistConf(
        "events",
        "JetVBFLeadingPtNotFromHiggs_deltaEta",
        bins=11,
        start=0,
        stop=10,
        label="JetVBFLeadingPtNotFromHiggs_deltaEta",
    ),
    **create_HistConf(
        "events",
        "JetVBFLeadingMjjNotFromHiggs_deltaEta",
        bins=11,
        start=0,
        stop=10,
        label="JetVBFLeadingMjjNotFromHiggs_deltaEta",
    ),
    **create_HistConf(
        "events",
        "JetVBFLeadingPtNotFromHiggs_jjMass",
        bins=100,
        start=0,
        stop=2000,
        label="JetVBFLeadingPtNotFromHiggs_jjMass",
    ),
    **create_HistConf(
        "events",
        "JetVBFLeadingMjjNotFromHiggs_jjMass",
        bins=100,
        start=0,
        stop=2000,
        label="JetVBFLeadingMjjNotFromHiggs_jjMass",
    ),
}

variable_dict_bkg_morphing = {
    # SPANet pairing
    "RecoHiggs1Pt": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="pt",
                bins=24,
                start=0,
                stop=600,
                label=r"$pT_{H_1}$",
            )
        ],
    ),
    "RecoHiggs2Pt": HistConf(
        [
            Axis(
                coll=f"HiggsSubLeading",
                field="pt",
                bins=24,
                start=0,
                stop=600,
                label=r"$pT_{H_2}$",
            )
        ],
    ),
    "RecoDiHiggsMass": HistConf(
        [
            Axis(
                coll=f"HH",
                field="mass",
                bins=16,
                start=200,
                stop=1000,
                label=r"$M_{HH}$",
            )
        ]
    ),
    "RecoHiggs1Mass": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="mass",
                bins=16,
                start=80,
                stop=160,
                label=r"$M_{H_1}$",
            )
        ],
    ),
    "RecoHiggs2Mass": HistConf(
        [
            Axis(
                coll=f"HiggsSubLeading",
                field="mass",
                bins=16,
                start=80,
                stop=160,
                label=r"$M_{H_2}$",
            )
        ]
    ),
    "dRHiggs1": HistConf(
        [
            Axis(
                coll=f"HiggsLeading",
                field="dR",
                bins=16,
                start=0,
                stop=3,
                label=r"${H_1} \Delta R_{jj}$",
            )
        ],
    ),
    "dRHiggs2": HistConf(
        [
            Axis(
                coll=f"HiggsSubLeading",
                field="dR",
                bins=16,
                start=0,
                stop=4,
                label=r"${H_2} \Delta R_{jj}$",
            )
        ],
    ),
    # common
    "dR_min": HistConf(
        [
            Axis(
                coll=f"events",
                field="dR_min",
                bins=16,
                start=0,
                stop=2,
                label=r"$min \Delta R_{jj}$",
            )
        ],
    ),
    "dR_max": HistConf(
        [
            Axis(
                coll=f"events",
                field="dR_max",
                bins=16,
                start=0,
                stop=4,
                label=r"$max \Delta R_{jj}$",
            )
        ],
    ),
}


def get_variables_dict_sig_bkg_score(transformed_bins, y="", boosted=False):
    if not boosted:
        score_histograms = {
            "sig_bkg_dnn_score": HistConf(
                [
                    Axis(
                        coll="events",
                        field="sig_bkg_dnn_score",
                        bins=20,
                        start=0,
                        stop=1,
                        label="Signal vs Background DNN score",
                    )
                ],
                storage="weight",
            ),
        }
    else:
        score_histograms = {
            "sig_bkg_dnn_score_QCD": HistConf(
                [
                    Axis(
                        coll="events",
                        field="sig_bkg_dnn_score_QCD",
                        bins=20,
                        start=0,
                        stop=1,
                        label="Signal vs Background DNN score QCD",
                    )
                ],
                storage="weight",
            ),
            "sig_bkg_dnn_score_TTbar": HistConf(
                [
                    Axis(
                        coll="events",
                        field="sig_bkg_dnn_score_TTbar",
                        bins=20,
                        start=0,
                        stop=1,
                        label="Signal vs Background DNN score TTbar",
                    )
                ],
                storage="weight",
            ),
            "sig_bkg_dnn_score_VBF": HistConf(
                [
                    Axis(
                        coll="events",
                        field="sig_bkg_dnn_score_VBF",
                        bins=20,
                        start=0,
                        stop=1,
                        label="Signal vs Background DNN score VBF",
                    )
                ],
                storage="weight",
            ),
            "sig_bkg_dnn_score_ggF": HistConf(
                [
                    Axis(
                        coll="events",
                        field="sig_bkg_dnn_score_ggF",
                        bins=20,
                        start=0,
                        stop=1,
                        label="Signal vs Background DNN score ggF",
                    )
                ],
                storage="weight",
            ),
            "sig_bkg_dnn_score_VBFvsBKG": HistConf(
                [
                    Axis(
                        coll="events",
                        field="sig_bkg_dnn_score_VBFvsBKG",
                        bins=1000,
                        start=0,
                        stop=1,
                        label="Signal vs Background DNN score VBFvsBKG",
                    )
                ],
                storage="weight",
            ),
            "sig_bkg_dnn_score_ggFvsBKG": HistConf(
                [
                    Axis(
                        coll="events",
                        field="sig_bkg_dnn_score_ggFvsBKG",
                        bins=1000,
                        start=0,
                        stop=1,
                        label="Signal vs Background DNN score ggFvsBKG",
                    )
                ],
                storage="weight",
            ),
        }
    if transformed_bins:
        score_histograms[f"sig_bkg_dnn_score_transformed{y}"] = HistConf(
            [
                Axis(
                    coll="events",
                    field="sig_bkg_dnn_score",
                    bins=transformed_bins,
                    type="variable",
                    start=0,
                    stop=1,
                    label=f"Signal vs Background DNN score transformed {y}",
                )
            ],
            storage="weight",
        )
    return score_histograms


# Fit categories of the boosted DNN fit and the DNN score they are fitted in:
#   - single ggF category (boosted_single_ggf_cat): catdnnvbf, catdnnggf
#   - TXbb categories (boosted_no_ggf_cat_cut): cat09vbf, cat95, cat80, cat65
DNN_FIT_CATEGORY_LAYOUTS = {
    "single_ggf": {"catdnnvbf": "sig_bkg_dnn_score_VBFvsBKG", "catdnnggf": "sig_bkg_dnn_score_ggFvsBKG"},
    "txbb": {"cat09vbf": "sig_bkg_dnn_score_VBFvsBKG", "cat95": "sig_bkg_dnn_score_ggFvsBKG",
             "cat80": "sig_bkg_dnn_score_ggFvsBKG", "cat65": "sig_bkg_dnn_score_ggFvsBKG"},
}
DNN_FIT_CATEGORY_SCORES = {c: f for layout in DNN_FIT_CATEGORY_LAYOUTS.values() for c, f in layout.items()}
# VBF category of each layout (its edges start at the VBF score cut)
DNN_FIT_VBF_CATEGORIES = ("catdnnvbf", "cat09vbf")
DNN_FIT_TRANSFORMED_SUFFIX = "_transformed"


def dnn_fit_transformed_name(category):
    """Name of the variable-width histogram of a fit category: <score>_transformed for the single-ggF layout (one score
    per category), <score>_transformed_<category> for the TXbb layout (cat95/80/65 share the ggF score)."""
    field = DNN_FIT_CATEGORY_SCORES[category]
    if category in DNN_FIT_CATEGORY_LAYOUTS["single_ggf"]:
        return field + DNN_FIT_TRANSFORMED_SUFFIX
    return f"{field}{DNN_FIT_TRANSFORMED_SUFFIX}_{category}"


def get_variables_dict_dnn_fit_transformed(edges):
    """Variable-width ("transformed") histograms of the boosted fit scores, next to the fine (1000-bin) ones.

    `edges`: {category: bin edges} of the DNN fit categories (catdnnvbf, catdnnggf or cat09vbf, cat95, cat80, cat65), e.g.
    the optimised binning of scripts/optimise_boosted_categories.py --dnn-fit. Each category gets a histogram of its
    score with its edges, named by `dnn_fit_transformed_name` (filled in every category like all histograms; only the
    one of the category is used in the fit). The VBF one starts at the VBF score cut, lower values go to the underflow."""
    histograms = {}
    for category, bins in edges.items():
        if category not in DNN_FIT_CATEGORY_SCORES:
            raise ValueError(f"DNN fit binning: unknown category {category}, expected one of {sorted(DNN_FIT_CATEGORY_SCORES)}")
        field = DNN_FIT_CATEGORY_SCORES[category]
        bins = [float(e) for e in bins]
        if len(bins) < 2 or any(b >= a for a, b in zip(bins[1:], bins[:-1])):
            raise ValueError(f"DNN fit binning of {category}: edges must be increasing, got {bins}")
        histograms[dnn_fit_transformed_name(category)] = HistConf(
            [
                Axis(
                    coll="events",
                    field=field,
                    bins=bins,
                    type="variable",
                    start=bins[0],
                    stop=bins[-1],
                    label=f"{field} ({category} fit binning)",
                )
            ],
            storage="weight",
        )
    return histograms
