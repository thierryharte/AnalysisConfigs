import configs.HH4b_common.dnn_input_variables as dnn_vars


from configs.HH4b_common.config_files.default_config import default_onnx_model_dict as onnx_model_dict

from configs.HH4b_common.config_files.default_config import default_config_options_dict as config_options_dict


onnx_model_dict  |= {
    # "bkg_morphing_dnn": "/work/tharte/datasets/ML_pytorch_matteo/out/kfold/boosted_vbf/1e-4_e20drop95_boosted_50GeV_lower_band_txbbwps_nomet_h1nomorph/kfold_onnx/kfold_morphing_ttbar_subtracted_average.onnx",
    # "bkg_morphing_spread_dnn": "/work/tharte/datasets/ML_pytorch/out/bkg_reweighting/DHH_method_20_runs_postEE/best_models/ratio/all_ratios_model_onnx.onnx", # --> training on postEE
    # "sig_bkg_dnn": "/work/tharte/datasets/ML_pytorch_matteo/out/sig_bkg_classifier/boosted/1e-4_e20drop95_minDelta1em5_boosted_signal_background_classifier_50GeV_txbbwps_nomet_h2mass/state_dict/model_best_epoch_88.onnx",
    # "sig_bkg_dnn": "/work/tharte/datasets/ML_pytorch_matteo/out/sig_bkg_classifier/boosted/1e-4_e20drop95_minDelta1em5_boosted_signal_background_classifier_50GeV_txbbwps_nomet_h2mass_2fold_by_events/kfold_onnx/kfold_classifier_event_fold.onnx",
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
    "boosted_no_ggf_cat_cut": True,
    "region_setting": "50GeV",  # This defines the size of the signal and control regions in the boosted topology
    "cut_sub_above_lead": True,
    "txbb_cdf_wp_cuts": "",
    "txbb_cdf_max_wp": 3,
    "optimised_signal_cuts": {"txbb_c1": 0.95, "bdt_ggf_c1": -1, "txbb_vbf": 0.8, "bdt_vbf": -1, "txbb_c2a": 0.8, "bdt_ggf_c2b": -1, "bdt_ggf_bkg": -1},
    "save_chunk": "root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/user/tharte/HH4b/1_16_23_boosted_dnn_fit_thierry_kfold_sigbkg_cdf_negweights",
} | onnx_model_dict
