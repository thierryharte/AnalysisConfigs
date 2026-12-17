import configs.HH4b_common.dnn_input_variables as dnn_vars


from configs.HH4b_common.config_files.default_config import default_onnx_model_dict as onnx_model_dict

from configs.HH4b_common.config_files.default_config import default_config_options_dict as config_options_dict

# Copy of boosted_dnn_fit_thierry_kfold_sigbkg_cdf_negweights.py for the subtraction of the morphed ttbar
# (build_datacards.py / plot_2bMorphedvs4b.py --subtract-morphed-ttbar).
#
#   morphing model : kfold_onnx_alphaden/ -> alpha_C = 0.1088 (numerator), alpha_den = alpha_A = 0.0951 (ttbar
#                    subtracted also in the denominator): maps QCD of A onto QCD of C, so it is only correct on
#                    data - ttbar MC, i.e. together with --subtract-morphed-ttbar  [NEW]
#                    Same 20 folds as the previous run, only merged differently (ml_kfold_merge -al 0.1088 -ald 0.0951)
#   bkg_morphing_ttbar_postW = True : the ttbar MC in the *_postW categories carries the morphing weight  [NEW]
#   txbb_sf_ttbar = True            : TXbb SF also on the ttbar MC (as before)
#   save_chunk                      : new directory ..._ttbarsub_alphaden (the parquet files of the other runs are kept)  [NEW]
#
# Twin config with the previous model (alpha_den = 0): boosted_dnn_fit_thierry_kfold_sigbkg_cdf_negweights_ttbarsub.py

onnx_model_dict  |= {
    # alpha_C = 0.1088, alpha_den = 0.0951
    "bkg_morphing_dnn": "/work/tharte/datasets/ML_pytorch_matteo/out/kfold/boosted_vbf/1_16_23_1e-4_e20drop95_boosted_aligned_cutflow_cdf/kfold_onnx_alphaden/kfold_morphing_ttbar_subtracted_median.onnx",
    # "bkg_morphing_spread_dnn": "/work/tharte/datasets/ML_pytorch/out/bkg_reweighting/DHH_method_20_runs_postEE/best_models/ratio/all_ratios_model_onnx.onnx", # --> training on postEE
    # "sig_bkg_dnn": "/work/tharte/datasets/ML_pytorch_matteo/out/sig_bkg_classifier/boosted/1e-4_e20drop95_minDelta1em5_boosted_signal_background_classifier_50GeV_txbbwps_nomet_h2mass/state_dict/model_best_epoch_88.onnx",
    "sig_bkg_dnn": "/work/tharte/datasets/ML_pytorch_matteo/out/sig_bkg_classifier/boosted/1_16_23_1e-4_e20drop95_minDelta1em5_boosted_signal_bkg_aligned_cutflow_cdf/kfold_onnx/kfold_classifier_event_fold.onnx",
}


config_options_dict |= {
    "dnn_variables": True,
    "sig_bkg_dnn_input_variables": dnn_vars.sig_bkg_boosted_dnn_input_variables_other_group_txbb_wp_txbbwp_nomet_h1txbb_nomorph,
    "bkg_morphing_dnn_input_variables": dnn_vars.bkg_morphing_boosted_dnn_input_variables_other_group_txbb_wp_nomet_h1txbb_nomorph,
    "vbf_discriminator_input_variables": dnn_vars.vbf_discriminator_boosted_dnn_input_variables,
    "max_num_jets_vbf_discriminator": 2,
    "run2": False,
    "fifth_jet": "pt",
    "pad_value": -999.0,
    "add_jet_spanet": False,
    "boosted": True,
    "boosted_presel": True,
    "split_qcd": True,
    "approach": "boosted",
    # VBF
    "vbf_parton_matching": False,
    "vbf_analysis": True,
    "vbf_selection": True,
    "ggf_vbf_threshold": 0.95,
    "which_vbf_quark": "with_mothers_children",
    "max_num_jets_add_vbf": 2,
    "TXbb_order": True,
    "boosted_fit_sidebands": True,
    # Preselection = aligned cutflow of VBF_HH4b_boosted_cutflow.py (only read by the template VBF_HH4b_boosted_config.py)
    "alignment_cutflow_preselection": True,
    "region_setting": "50GeV",  # This defines the size of the signal and control regions in the boosted topology
    "cut_sub_above_lead": True,
    "txbb_cdf_wp_cuts": {
        "region_setting": "50GeV",
        "wps_C": [
            0.8,
            0.95,
            0.975,
            0.99
        ],
        "percentiles": [
            0.7121274550199148,
            0.9890811701689328,
            0.9984205466282104,
            0.99993132811427
        ],
        "cuts_A": [
            0.24522128854703637,
            0.5588154534179584,
            0.6310805876804183,
            0.6493271585349736
        ]
    },
    "txbb_cdf_max_wp": 3,
    "boosted_no_ggf_cat_cut": True,
    # cat09vbf (removed from cat95/80/65): VBFvsBKG > boosted_vbf_score_cut, mjj > boosted_vbf_mjj_min,
    # deta > boosted_vbf_deta_min (the options of catdnnvbf; None = no cut). 0.9 / 400 / 3.5 = the original cat09vbf
    "boosted_vbf_score_cut": 0.9,
    "boosted_vbf_mjj_min": 400.0,
    "boosted_vbf_deta_min": 3.5,
    # Need to activate only after I ran the signal_vs_bkg_score. Otherwise, it does not work...
    # "optimised_signal_cuts": {"txbb_c1": 0.95, "bdt_ggf_c1": -1, "txbb_vbf": 0.8, "bdt_vbf": -1, "txbb_c2a": 0.8, "bdt_ggf_c2b": -1, "bdt_ggf_bkg": -1},
    # morphing weight also on the ttbar MC in *_postW (needed by --subtract-morphed-ttbar)
    "bkg_morphing_ttbar_postW": True,
    # TXbb SF on ttbar: False -> SF = 1 for TTto* (signal keeps it)
    "txbb_sf_ttbar": False,
    "save_chunk": "root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/user/tharte/HH4b/1_16_23_boosted_dnn_fit_thierry_kfold_sigbkg_cdf_negweights_ttbarsub_alphaden",
} | onnx_model_dict
