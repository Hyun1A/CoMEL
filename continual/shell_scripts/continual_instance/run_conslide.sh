#!/bin/bash
# ConSlide: HIT backbone + BuRo rehearsal (its own MIL framework, no BPPL)
source "$(dirname "$0")/../common.sh"
BUFFER=${BUFFER:-30}
CUDA_VISIBLE_DEVICES=${GPU} ${PYTHON} ./main/continual_instance/run.py ${COMMON} \
  --cl_method conslide --buffer_size ${BUFFER} --patches_per_region 64 \
  --title conslide${BUFFER}_f${FOLD}
