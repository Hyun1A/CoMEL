#!/bin/bash
# Lower bound: sequential fine-tuning of GDAT+BPPL
source "$(dirname "$0")/../common.sh"
CUDA_VISIBLE_DEVICES=${GPU} ${PYTHON} ./main/continual_instance/run.py ${COMMON} \
  --cl_method ft --use_ppl 1 --title finetune_f${FOLD}
