#!/bin/bash
# CoMEL = GDAT + BPPL + OWLoRA
source "$(dirname "$0")/../common.sh"
CUDA_VISIBLE_DEVICES=${GPU} ${PYTHON} ./main/continual_instance/run.py ${COMMON} \
  --cl_method owlora --use_ppl 1 \
  --rank 16 --eps_singular 0.99 --lambda3 1.0 \
  --title comel_f${FOLD}
