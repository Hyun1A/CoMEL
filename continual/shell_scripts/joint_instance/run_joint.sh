#!/bin/bash
source "$(dirname "$0")/../common.sh"
SUPERVISION=${SUPERVISION:-weak}
CUDA_VISIBLE_DEVICES=${GPU} ${PYTHON} ./main/continual_instance/run.py ${COMMON} \
  --cl_method joint --joint_supervision ${SUPERVISION} --use_ppl 1 \
  --title joint_${SUPERVISION}_f${FOLD}
