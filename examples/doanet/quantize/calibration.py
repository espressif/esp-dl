import os
import pathlib

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from gi_doaenet_export import FS, microphone_positions


def resolve_dataset(dataset=None):
    root = pathlib.Path(dataset or os.environ.get("DOANET_CALIBRATION_DATASET", ""))
    if not root.is_dir():
        raise ValueError("Provide --dataset or set DOANET_CALIBRATION_DATASET")
    return root


class DoaClipDataset(Dataset):
    def __init__(self, records, mpe, samples, seed, dataset):
        self.records = records
        self.mpe = mpe.astype(np.float32)
        self.samples = samples
        self.seed = seed
        self.dataset = resolve_dataset(dataset)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        meta = self.records[index]
        wav = self.dataset / "recordings" / meta["name"]
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
        if sr != FS or audio.shape[1] < 4:
            raise ValueError(f"Unsupported audio: {wav}")
        rng = np.random.default_rng(self.seed + index)
        max_start = len(audio) - self.samples
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        clip = audio[start : start + self.samples, :4].T.copy()
        if len(clip[0]) < self.samples:
            clip = np.pad(clip, ((0, 0), (0, self.samples - clip.shape[1])))
        return torch.from_numpy(clip), torch.from_numpy(self.mpe)


def select_records(dataset, per_group=2):
    dataset = resolve_dataset(dataset)
    manifest = pd.read_csv(dataset / "manifest.csv")
    manifest["name"] = manifest.record_file.str.removeprefix("recordings/")
    groups = []
    for _, group in manifest.groupby(
        ["scene", "snr_db", "noise_type"], dropna=False, sort=True
    ):
        groups.append(group.sort_values("name").copy())
    calibration = []
    evaluation = []
    for group in groups:
        calibration.extend(group.iloc[:per_group].to_dict("records"))
        evaluation.extend(group.iloc[per_group : 2 * per_group].to_dict("records"))
    return calibration, evaluation


class FeatureDataset(Dataset):
    def __init__(self, source, stft_weight):
        self.source = source
        self.records = source.records
        self.weight = stft_weight

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        audio, mpe = self.source[index]
        with torch.no_grad():
            spectrum = torch.nn.functional.conv1d(
                audio.reshape(4, 1, -1), self.weight, stride=128
            )
        real, imag = spectrum.chunk(2, dim=1)
        return torch.cat([real, imag], dim=1), mpe


def make_loader(
    original,
    variant,
    samples,
    calib_steps,
    seed=20261117,
    feature_input=False,
    dataset=None,
):
    calibration, evaluation = select_records(dataset)
    mpe = original.MPE(torch.from_numpy(microphone_positions(variant)).unsqueeze(0))[
        0
    ].numpy()
    dataset_root = resolve_dataset(dataset)
    dataset = DoaClipDataset(calibration, mpe, samples, seed, dataset_root)
    eval_dataset = DoaClipDataset(evaluation, mpe, samples, seed + 1000, dataset_root)
    if feature_input:
        dataset = FeatureDataset(dataset, original.STFT.weight)
        eval_dataset = FeatureDataset(eval_dataset, original.STFT.weight)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    return loader, eval_dataset, min(calib_steps, len(dataset))
