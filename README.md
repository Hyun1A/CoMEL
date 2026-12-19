# CoMEL: Continual Multiple Instance Learning with Enhanced Localization for Histopathological Whole Slide Image Analysis (ICCV 2025)

## Installation
```
conda create -n CoMEL python=3.9
conda activate CoMEL
pip install -r requirements.txt
```

## Data
CAMELYON-16 (https://camelyon16.grand-challenge.org/Data/) and PAIP (http://www.wisepaip.org/).
Patches of 256x256 at 20x and UNI features as in CLAM (https://github.com/mahmoodlab/CLAM):
`{cm16,paip}/<organ>/extract_patch256_256_w_patch_labels_mixed/uni` with `label.csv`.
```
python tools/build_cache.py --src_root <features> --dst_root ./data/comel_cache
```

## Run
```
cd continual
GPU=0 FOLD=0 bash shell_scripts/continual_instance/run_cdatmil_ppl_owlora.sh
GPU=0 FOLD=0 bash shell_scripts/continual_instance/run_cdatmil_ppl_ft.sh
GPU=0 FOLD=0 BUFFER=30 bash shell_scripts/continual_instance/run_cdatmil_ppl_er.sh
GPU=0 FOLD=0 BUFFER=30 bash shell_scripts/continual_instance/run_conslide.sh
GPU=0 FOLD=0 SUPERVISION=weak bash shell_scripts/joint_instance/run_joint.sh
```
All runs and Table 1:
```
python tools/launch.py --gpus 0,1 --per_gpu 4 --folds 0,1,2 --dataset_root ./data/comel_cache
python tools/aggregate.py --output_dir output
```

Ablations: `--no_grad_proj`, `--lambda3 0`, `--lora_form ba`, `--use_ppl 0`.

## Analysis
```
python tools/make_fig5.py --output_dir output --metric {acc_inst|iou|dice}
python tools/subspace.py --titles comel_f0 --root ./data/comel_cache
GPU=0 bash tools/sweep_gate.sh "mixed:0.35 mixed:0.1 mixed:none"
```

## Paper
https://arxiv.org/abs/2507.02395
