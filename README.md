# CoMEL

Continual Multiple Instance Learning with Enhanced Localization for Histopathological Whole Slide Image Analysis (ICCV 2025, arXiv:2507.02395).
Continual instance classification on CM-16 + PAIP (5 organs), UNI patch features.

## Layout
```
continual/
  configs.py                          arguments
  dataloader.py                       bag dataset, stratified k-fold
  utils.py                            metrics (ACC_inst, IoU, Dice, ACC_bag, M.ACC_bag, Forget)
  cl_utils/buffer.py                  reservoir buffer (ER), region buffer (ConSlide)
  modules/mil_modules/datten.py       ABMIL attention pooling
  modules/mil_modules/hit.py          ConSlide HIT
  modules/cl_modules/cdatmil.py       GDAT + ABMIL + per-task heads
  modules/cl_modules/lora.py          OWLoRA linear layer
  main/continual_instance/
    base_trainer.py                   task loop, evaluation
    cdatmil_ppl_ft_trainer.py         GDAT + BPPL, sequential fine-tuning
    cdatmil_ppl_er_trainer.py         + experience replay
    cdatmil_ppl_owlora_trainer.py     CoMEL (GDAT + BPPL + OWLoRA)
    conslide_trainer.py               ConSlide
    run.py                            entry point
  main/joint_instance/joint_trainer.py  joint upper bounds
  shell_scripts/                      one script per method
tools/
  build_cache.py                      dataset construction
  launch.py                           multi-GPU job queue
  aggregate.py                        Table 1
  make_fig5.py                        Figure 5
  subspace.py                         OWLoRA adapter overlap / interference
  sweep_gate.sh                       BPPL gate threshold sweep
  job_queue.py                        GPU job queue with a live per-GPU limit
```

## Data
UNI features of 256x256 patches at 20x (CLAM), `{cm16,paip}/<organ>/extract_patch256_256_w_patch_labels_mixed/uni`, with `label.csv` (slide split of Tab. S1).
Tumor patches are removed from normal slides; features are stored as fp16.
```
python tools/build_cache.py --src_root <features> --dst_root ./data/comel_cache --workers 10
```
Task sequence: `mixed` (SLN, CM-16), `HCC` (liver), `prostate`, `HBP` (pancreas), `colon`. Labels are offset by `2 * task` (class-incremental, 10 classes, no task id at test time).

## Run
```
cd continual
GPU=0 FOLD=0 bash shell_scripts/continual_instance/run_cdatmil_ppl_owlora.sh        # CoMEL
GPU=0 FOLD=0 bash shell_scripts/continual_instance/run_cdatmil_ppl_ft.sh            # Finetune
GPU=0 FOLD=0 BUFFER=30 bash shell_scripts/continual_instance/run_cdatmil_ppl_er.sh
GPU=0 FOLD=0 BUFFER=30 bash shell_scripts/continual_instance/run_conslide.sh
GPU=0 FOLD=0 SUPERVISION=weak bash shell_scripts/joint_instance/run_joint.sh
cd ..
python tools/launch.py --gpus 0,1 --per_gpu 4 --folds 0,1,2 --dataset_root ./data/comel_cache
python tools/aggregate.py --output_dir output
```
Each run writes `output/<title>.json` (R[n][l] matrices for every metric, bag logits, per-epoch pseudo-label quality) and `output/<title>_task<k>.pt`.

## Settings
| | |
|---|---|
| GDAT | window F=16, eta=0.1, 2 blocks, 8 heads, dim 512 |
| BPPL | T=1.0, tau=0.35, lambda1=0.1, lambda2=0.1, stop-gradient through max(a) |
| OWLoRA | eps=0.99, d=16 (48 for qkv, 1 for the 256->1 attention projection), lambda3=1.0 |
| optimization | Adam 1e-4, wd 1e-5, cosine, 100 epochs per task, batch 1, bf16 autocast |
| evaluation | 3-fold CV per organ; instance threshold = Youden's J on a task's first evaluation, frozen afterwards |

T, lambda1, lambda2 are on the grids of Tab. S7/S8 (paper default 0.5 / 0.5 / 1.0).
Options: `--no_grad_proj`, `--lambda3 0`, `--lora_form ba`, `--owlora_proj_initial 1`, `--use_ppl 0`.

