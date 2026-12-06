#!/bin/bash
# Experience Replay on GDAT+BPPL. BUFFER is in WSI equivalents (30 or 100).
source "$(dirname "$0")/../common.sh"
BUFFER=${BUFFER:-30}
CUDA_VISIBLE_DEVICES=${GPU} ${PYTHON} ./main/continual_instance/run.py ${COMMON} \
  --cl_method er --buffer_size ${BUFFER} --use_ppl 1 --title er${BUFFER}_f${FOLD}
