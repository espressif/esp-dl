import hashlib
import json
import pathlib

import soundfile as sf

SOURCE = pathlib.Path(
    "/home/shenxiaozheng/dataset/array_4mic_r5cm_20260814/"
    "data_4mic_r5cm_quite/cmu_arctic_us_aew_a0001_angle_000deg.wav"
)
OUTPUT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "main"
    / "assets"
    / "cmu_angle000_s16le"
)


def main():
    audio, sr = sf.read(SOURCE, dtype="int16", always_2d=True)
    if sr != 16000 or audio.shape[1] != 4:
        raise ValueError("Expected four-channel 16 kHz PCM")
    OUTPUT.parent.mkdir(exist_ok=True)
    audio.tofile(OUTPUT)
    sha256 = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    metadata = {
        "source": str(SOURCE),
        "sample_rate": sr,
        "channels": audio.shape[1],
        "frames": len(audio),
        "duration_s": len(audio) / sr,
        "full_192ms_chunks": len(audio) // 3072,
        "tail_samples": len(audio) % 3072,
        "sha256": sha256,
        "asset": str(OUTPUT),
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
