import argparse


def get_config(argv=None):
    p = argparse.ArgumentParser(description="CoMEL: continual MIL with enhanced localization")

    # ---------------------------------------------------------------- data
    p.add_argument('--dataset_root', default='./data/comel_cache', type=str)
    p.add_argument('--organ', default='mixed,HCC,prostate,HBP,colon', type=str,
                   help='task sequence; SLN(cm16), liver, prostate, pancreas, colon')
    p.add_argument('--cv_fold', default=3, type=int)
    p.add_argument('--fold', default=0, type=int, help='which CV fold to run')
    p.add_argument('--val_ratio', default=0., type=float)
    p.add_argument('--num_workers', default=6, type=int)
    p.add_argument('--max_patch', default=0, type=int, help='0 = use every patch')

    # --------------------------------------------------------------- train
    p.add_argument('--num_epoch', default=100, type=int)
    p.add_argument('--batch_size', default=1, type=int)
    p.add_argument('--lr', default=1e-4, type=float)
    p.add_argument('--weight_decay', default=1e-5, type=float)
    p.add_argument('--opt', default='adam', type=str, choices=['adam', 'adamw'])
    p.add_argument('--lr_sche', default='cosine', type=str, choices=['cosine', 'const'])
    p.add_argument('--clip_grad', default=0., type=float)
    p.add_argument('--amp', action='store_true', help='alias for --precision bf16')
    p.add_argument('--precision', default='fp32', type=str,
                   choices=['fp32', 'tf32', 'bf16', 'fp16'])
    p.add_argument('--seed', default=2021, type=int)
    p.add_argument('--eval_interval', default=0, type=int,
                   help='extra evaluations inside a task (0 = only at the end)')

    # --------------------------------------------------------------- model
    p.add_argument('--model', default='cdatmil', type=str, choices=['cdatmil', 'abmil', 'hit'])
    p.add_argument('--input_dim', default=1024, type=int)
    p.add_argument('--mlp_dim', default=512, type=int)
    p.add_argument('--n_classes', default=2, type=int, help='classes per task')
    p.add_argument('--n_trans_layers', default=2, type=int, help='GDAT blocks')
    p.add_argument('--n_heads', default=8, type=int)
    p.add_argument('--mlp_ratio', default=4., type=float)
    p.add_argument('--dropout', default=0.25, type=float)
    p.add_argument('--trans_drop_out', default=0.1, type=float)
    p.add_argument('--act', default='relu', type=str)
    p.add_argument('--da_act', default='tanh', type=str)
    p.add_argument('--qkv_bias', action='store_true')
    p.add_argument('--window', default=16, type=int, help='grouping window factor F (GDAT)')
    p.add_argument('--eta', default=0.1, type=float, help='weight of the residual value path (GDAT)')

    # ---------------------------------------------------------------- BPPL
    p.add_argument('--use_ppl', default=1, type=int)
    p.add_argument('--ppl_T', default=1.0, type=float,
                   help="temperature T; the paper's 0.5 makes the p_m > tau_1 gate "
                        "accept ~98%% of instances, 1.0 makes it actually filter")
    p.add_argument('--ppl_tau', default=0.35, type=float, help='tau in tau_1 = 0.5 + tau * E[1(Y_hat=Y)]')
    p.add_argument('--lambda1', default=0.1, type=float,
                   help="weight of the pseudo-label loss; paper uses 0.5, which drives "
                        "the positive set to run away here (0.1 is on its sweep grid)")
    p.add_argument('--lambda2', default=0.1, type=float,
                   help="weight of L_sep; the paper's 1.0 collapses the attention here "
                        "so we use 0.1, also on the paper's sweep grid")
    p.add_argument('--warmup_epoch', default=0, type=int, help='epochs before L_inst is switched on')
    p.add_argument('--detach_max', default=1, type=int,
                   help='stop-gradient through max(a) in the alpha normalisation')

    # ------------------------------------------------------------- OWLoRA
    p.add_argument('--rank', default=16, type=int, help='d')
    p.add_argument('--eps_singular', default=0.99, type=float, help='epsilon')
    p.add_argument('--lambda3', default=1.0, type=float, help='weight of L_in')
    p.add_argument('--no_grad_proj', action='store_true', help='ablate the inter-orthogonality projection')
    p.add_argument('--owlora_proj_initial', default=0, type=int,
                   help='include the first-task SVD basis in the inter-orthogonality projection')
    p.add_argument('--owlora_adapt_attn_out', default=1, type=int,
                   help='also adapt the attention output projection (out_features==1)')
    p.add_argument('--lora_form', default='svd', type=str, choices=['svd', 'ba'],
                   help="adapter form: 'svd' = U S V^T (OWLoRA), 'ba' = plain LoRA B A")
    p.add_argument('--warmup_epoch_cl', default=0, type=int,
                   help='BPPL warm-up epochs applied to tasks >= 1 (re-localisation)')

    # ------------------------------------------------------- CL / baselines
    p.add_argument('--cl_method', default='owlora', type=str,
                   choices=['ft', 'er', 'conslide', 'owlora', 'joint'])
    p.add_argument('--n_tasks', default=5, type=int)
    p.add_argument('--buffer_size', default=30, type=int, help='rehearsal buffer in WSI equivalents')
    p.add_argument('--freeze_old_heads', default=1, type=int)
    p.add_argument('--region_size', default=4096, type=int, help='ConSlide region edge in level-0 pixels')
    p.add_argument('--patches_per_region', default=64, type=int, help='ConSlide 16x16 patches per region')

    # ------------------------------------------------------------ joint run
    p.add_argument('--joint_supervision', default='weak', type=str, choices=['weak', 'full'])

    # ---------------------------------------------------------------- misc
    p.add_argument('--title', default='run', type=str)
    p.add_argument('--output_path', default='./output', type=str)
    p.add_argument('--log_iter', default=100, type=int)
    p.add_argument('--no_log', action='store_true')
    p.add_argument('--save_ckpt', default=1, type=int, help='save the model after every task')
    p.add_argument('--limit_train', default=0, type=int, help='debug: cap slides per task')
    p.add_argument('--limit_test', default=0, type=int, help='debug: cap test slides per task')

    args = p.parse_args(argv)
    if args.amp and args.precision == 'fp32':
        args.precision = 'bf16'
    return args
