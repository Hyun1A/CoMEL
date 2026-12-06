"""Build the continual-instance-classification dataset cache.

Source features are UNI patch embeddings extracted by CLAM at 256x256 / 20x.
For each organ, ``label.csv`` holds the tumor/normal slide-level split used by
the paper (PAIP organs are split in half at random; CM-16 uses official labels).

Following the paper, slides designated as *normal* must not contain any tumor
patch, so every patch with ``patch_label == 1`` is dropped from them.  Features
are stored as fp16 / uint8 / int32 which halves the on-disk size and lets the
whole corpus stay in the OS page cache during training.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

ORGANS = {
    "mixed": "{root}/cm16/mixed/extract_patch256_256_w_patch_labels_mixed/uni",
    "HCC": "{root}/paip/HCC/extract_patch256_256_w_patch_labels_mixed/uni",
    "prostate": "{root}/paip/prostate/extract_patch256_256_w_patch_labels_mixed/uni",
    "HBP": "{root}/paip/HBP/extract_patch256_256_w_patch_labels_mixed/uni",
    "colon": "{root}/paip/colon/extract_patch256_256_w_patch_labels_mixed/uni",
}


def read_labels(src):
    out = []
    with open(os.path.join(src, "label.csv")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            slide, label = line.split(",")
            out.append((slide, int(label)))
    return out


def convert_one(job):
    slide, label, src, dst = job
    out_path = os.path.join(dst, slide + ".pt")
    if os.path.exists(out_path):
        try:
            d = torch.load(out_path, map_location="cpu")
            return slide, label, int(d["features"].shape[0]), int((d["patch_labels"] == 1).sum())
        except Exception:
            os.remove(out_path)

    data = torch.load(os.path.join(src, "pt_w_patch_labels_coords", slide + ".pt"), map_location="cpu")
    feats = data["features"]
    plabels = data["patch_labels"].flatten().to(torch.uint8)
    coords = data["coords"].to(torch.int32)

    if label == 0:
        keep = plabels == 0
        feats, plabels, coords = feats[keep], plabels[keep], coords[keep]

    obj = {
        "features": feats.to(torch.float16).contiguous(),
        "patch_labels": plabels.contiguous(),
        "coords": coords.contiguous(),
    }
    tmp = out_path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, out_path)
    return slide, label, int(feats.shape[0]), int((plabels == 1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", default="./data/features")
    ap.add_argument("--dst_root", default="./data/comel_cache")
    ap.add_argument("--organs", default="mixed,HCC,prostate,HBP,colon")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    for organ in args.organs.split(","):
        src = ORGANS[organ].format(root=args.src_root)
        dst = os.path.join(args.dst_root, organ)
        os.makedirs(dst, exist_ok=True)

        labels = read_labels(src)
        jobs = [(s, l, src, dst) for s, l in labels]
        t0 = time.time()
        rows = []
        with ProcessPoolExecutor(args.workers) as ex:
            for i, r in enumerate(ex.map(convert_one, jobs, chunksize=1)):
                rows.append(r)
                if (i + 1) % 50 == 0:
                    el = time.time() - t0
                    print(f"[{organ}] {i+1}/{len(jobs)} {el:.0f}s eta {el/(i+1)*(len(jobs)-i-1):.0f}s", flush=True)

        rows.sort()
        with open(os.path.join(dst, "manifest.csv"), "w") as f:
            f.write("slide,slide_label,n_patch,n_pos_patch\n")
            for slide, label, n, npos in rows:
                f.write(f"{slide},{label},{n},{npos}\n")
        with open(os.path.join(dst, "label.csv"), "w") as f:
            for slide, label, _, _ in rows:
                f.write(f"{slide},{label}\n")

        n_pos_in_neg = sum(1 for s, l, n, npos in rows if l == 0 and npos > 0)
        print(
            f"[{organ}] done {len(rows)} slides in {time.time()-t0:.0f}s, "
            f"leaked-normal={n_pos_in_neg}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
