import pathlib

import numpy as np
import soundfile as sf
import torch

from gi_doaenet_export import FS, load_models, microphone_positions

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]
WAV = pathlib.Path(
    "/home/shenxiaozheng/dataset/doa_dataset_rms12_20261109_194724/recordings/"
    "quiet__target-ch02-doa002p00__noise-none.wav"
)


def main():
    original, _ = load_models()
    mpe = original.MPE(torch.from_numpy(microphone_positions("ideal")).unsqueeze(0))[
        0
    ].numpy()
    values = ", ".join(f"{float(x):.9e}f" for x in mpe.reshape(-1))
    header = (
        "#pragma once\n\n"
        "namespace doanet {\n"
        "constexpr float kIdealMpe[4 * 128] = {\n"
        f"{values}\n"
        "};\n"
        "} // namespace doanet\n"
    )
    mpe_header = EXAMPLE.parents[1] / "models" / "doanet" / "mpe_ideal.hpp"
    mpe_header.write_text(header)

    audio, sr = sf.read(WAV, dtype="int16", always_2d=True)
    if sr != FS or audio.shape[1] < 4:
        raise ValueError("Expected four-channel 16 kHz PCM")
    clip = audio[: 4 * FS, :4]
    asset_dir = EXAMPLE / "main" / "assets"
    asset_dir.mkdir(exist_ok=True)
    output = asset_dir / "doanet_test_4ch_s16le"
    clip.tofile(output)
    print(f"Wrote {mpe_header}")
    print(f"Wrote {output}: {clip.shape}")


if __name__ == "__main__":
    main()
