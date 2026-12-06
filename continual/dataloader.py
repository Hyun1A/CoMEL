import csv
import itertools
import bisect
import os
import random

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset


def readCSV(filename):
    with open(filename, "r") as f:
        return [line for line in csv.reader(f) if line]


def get_patient_label(csv_file):
    rows = readCSV(csv_file)
    patients = np.array([r[0] for r in rows], dtype=object)
    labels = np.array([int(r[1]) for r in rows], dtype=np.int64)
    return patients, labels


def data_split(full_list, ratio, shuffle=True, label=None, label_balance_val=True):
    if label_balance_val and label is not None:
        _label = label[full_list]
        sublist_1, sublist_2 = [], []
        for _l in np.unique(_label):
            _list = list(full_list[_label == _l])
            offset = int(len(_list) * ratio)
            if shuffle:
                random.shuffle(_list)
            sublist_1.extend(_list[:offset])
            sublist_2.extend(_list[offset:])
        return np.array(sublist_1), np.array(sublist_2)

    full_list = list(full_list)
    offset = int(len(full_list) * ratio)
    if len(full_list) == 0 or offset < 1:
        return np.array([]), np.array(full_list)
    if shuffle:
        random.shuffle(full_list)
    return np.array(full_list[:offset]), np.array(full_list[offset:])


def get_kflod(k, patients_array, labels_array, val_ratio=0., label_balance_val=True):
    """Stratified k-fold split, identical in spirit to the CoMEL reference code."""
    if k <= 1:
        raise NotImplementedError
    skf = StratifiedKFold(n_splits=k)
    train_p, train_l, test_p, test_l, val_p, val_l = [], [], [], [], [], []
    for train_index, test_index in skf.split(patients_array, labels_array):
        if val_ratio != 0.:
            val_index, train_index = data_split(train_index, val_ratio, True,
                                                labels_array, label_balance_val)
            x_val, y_val = patients_array[val_index], labels_array[val_index]
        else:
            x_val, y_val = np.array([], dtype=object), np.array([], dtype=np.int64)
        train_p.append(patients_array[train_index])
        train_l.append(labels_array[train_index])
        test_p.append(patients_array[test_index])
        test_l.append(labels_array[test_index])
        val_p.append(x_val)
        val_l.append(y_val)
    return train_p, train_l, test_p, test_l, val_p, val_l


class C16Dataset(Dataset):
    """Bags of UNI patch features cached as fp16 by ``tools/build_cache.py``."""

    def __init__(self, file_name, file_label, root, is_train=False,
                 return_coords=True, max_patch=0):
        super().__init__()
        self.file_name = list(file_name)
        self.slide_label = [int(l) for l in file_label]
        self.root = root
        self.is_train = is_train
        self.return_coords = return_coords
        self.max_patch = max_patch

    def __len__(self):
        return len(self.file_name)

    def __getitem__(self, idx):
        path = os.path.join(self.root, self.file_name[idx] + ".pt")
        data = torch.load(path, map_location="cpu")
        # kept in fp16 here; the trainer upcasts on the GPU (halves worker->main IPC)
        features = data["features"]
        patch_labels = data["patch_labels"].long()
        coords = data["coords"].long()

        if self.max_patch and features.shape[0] > self.max_patch:
            sel = torch.randperm(features.shape[0])[:self.max_patch].sort()[0]
            features, patch_labels, coords = features[sel], patch_labels[sel], coords[sel]

        label = int(self.slide_label[idx])
        if self.return_coords:
            return features, label, patch_labels, coords, self.file_name[idx]
        return features, label, patch_labels


class C16Dataset_Joint(Dataset):
    def __init__(self, single_datasets):
        self.single_datasets = single_datasets
        self.interval_datasets = [0] + list(itertools.accumulate(len(d) for d in single_datasets))

    def __len__(self):
        return self.interval_datasets[-1]

    def __getitem__(self, idx):
        pos = bisect.bisect_right(self.interval_datasets, idx) - 1
        return self.single_datasets[pos][idx - self.interval_datasets[pos]]


def collate_bag(batch):
    """Batch size is always 1 (bags have different lengths); keep tensors as-is."""
    assert len(batch) == 1
    return batch[0]
