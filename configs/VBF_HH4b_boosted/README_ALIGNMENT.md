# Alignment studies with the other groups

> [!IMPORTANT]
> Work in Progress

This folder contains the config templates and the workflow of the boosted (AK8 / `FatJet`) HH4b analysis:

- [`VBF_HH4b_boosted_cutflow.py`](./VBF_HH4b_boosted_cutflow.py): file to be used for cutflow comparisons.
- [`workflow.py`](./workflow.py): the boosted processor.

For the alingment studies, we do quite a lot of AI driven things, because basically it takes a lot of time to compare different workflows.
The base idea is, that we always run the agreed files and then download the provided files from the other groups and let AI compare them. Whatever important difference comes up, we should also confirm by hand.

To run the files we have a simple command:
```bash
run_pocket_coffea boosted_other_group_50GeV_lower_sideband VBF_HH4b_boosted_cutflow.py params/t3_run_options.yaml /work/tharte/datasets/samples_vbf_boosted/alignment_studies
```

### Datasets and how to get them
These following lines are directly from my notes, so they are not really a proper README. Hopefully some interesting things are in there too.
```
[tharte@lxplus988 AnalysisConfigs]$ dasgoclient -query="dataset file=/store/mc/RunIII2024Summer24MiniAODv6/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8/MINIAODSIM/PowhegBugFix_150X_mcRun3_2024_realistic_v2-v2/120000/90cd24f1-d1a5-421c-9582-70a6947e81d9.root"
/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24MiniAODv6-PowhegBugFix_150X_mcRun3_2024_realistic_v2-v2/MINIAODSIM
[tharte@lxplus988 AnalysisConfigs]$ dasgoclient -query="child dataset=/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24MiniAODv6-PowhegBugFix_150X_mcRun3_2024_realistic_v2-v2/MINIAODSIM"
/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-PowhegBugFix_150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM
```
confirmation:
```
[tharte@lxplus988 AnalysisConfigs]$ dasgoclient -query="parent file=/store/mc/RunIII2024Summer24NanoAODv15/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8/NANOAODSIM/PowhegBugFix_150X_mcRun3_2024_realistic_v2-v2/120000/0d50b0b1-9561-4557-8450-e6ae1ecb56ab.root"
/store/mc/RunIII2024Summer24MiniAODv6/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8/MINIAODSIM/PowhegBugFix_150X_mcRun3_2024_realistic_v2-v2/120000/90cd24f1-d1a5-421c-9582-70a6947e81d9.root
```

It seems, that this file should be the NanoAOD version to what they have:
```
{
    "GluGlutoHHto4B_kl-1p00_kt-1p00_c2-0p00_2024": {
        "metadata": {
            "das_names": "['/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-PowhegBugFix_150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM']",
            "sample": "GluGlutoHHto4B_kl-1p00_kt-1p00_c2-0p00",
            "year": "2024",
            "isMC": "True",
            "xsec": "0.01127",
            "nevents": "1988270",
            "size": "7559493451"
        },
        "files": [
            "root://cmsdcadisk.fnal.gov//dcache/uscmsdisk/store/mc/RunIII2024Summer24NanoAODv15/GluGluHHto4B_Par-c2-0p00-kl-1p00-kt-1p00_TuneCP5_13p6TeV_powheg-pythia8/NANOAODSIM/PowhegBugFix_150X_mcRun3_2024_realistic_v2-v2/120000/0d50b0b1-9561-4557-8450-e6ae1ecb56ab.root"
        ]
    }
}
```
The dataset for Data is this one:
```
root://t3dcachedb03.psi.ch:1094//pnfs/psi.ch/cms/trivcat/store/data/Run2024C/JetMET0/NANOAOD/MINIv6NANOv15-v1/2530000/af3e5a64-f76e-4728-b3b4-aaa3f1dbc0ad.root
```
All the datasets by now should be set correctly in the respective folder. We have ggF SM, VBF k\_2V=0 and data from Era C as files.
For the comparisons we also use the jet calibrations without JER, as that one is not deterministic per se. One possible issue right now (to be confirmed) is, that we do full Electron calibration with also smearing, which is a similar story and can influence the cutflow.

## Zichun's files (A2)
Usually he is sending a folder with the files. Currently:
https://cernbox.cern.ch/s/g9gN7817MD6Pcx9

## Aashwin's files (A1)
From him we only get MD files, but it is enough for cutflow comparisons. Generally we are at the moment closer aligning to him.

ggHH: https://cernbox.cern.ch/s/0WMuDpjN2laNt3k
vbf K2V=0: https://cernbox.cern.ch/s/BK5ylfiXGRHXxQA
data: https://cernbox.cern.ch/s/hKkJqDGtUsFgSzp

## Thierry (PC) - latest version
https://cernbox.cern.ch/s/YbXXr8i6rEljGY1
