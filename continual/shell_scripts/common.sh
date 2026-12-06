# Shared settings for the continual instance-classification experiments.
PYTHON=${PYTHON:-python}
ROOT_DIR=${ROOT_DIR:-./data/comel_cache}
ORGAN=${ORGAN:-mixed,HCC,prostate,HBP,colon}
NUM_EPOCH=${NUM_EPOCH:-100}
FOLD=${FOLD:-0}
GPU=${GPU:-0}
OUTPUT_PATH=${OUTPUT_PATH:-./output}
COMMON="--dataset_root ${ROOT_DIR} --organ ${ORGAN} --n_tasks 5 --cv_fold 3 --fold ${FOLD} \
  --num_epoch ${NUM_EPOCH} --lr 1e-4 --weight_decay 1e-5 --opt adam --lr_sche cosine \
  --input_dim 1024 --n_trans_layers 2 --window 16 --eta 0.1 --da_act tanh \
  --precision ${PRECISION:-bf16} --num_workers 3 --output_path ${OUTPUT_PATH} --log_iter 200"
