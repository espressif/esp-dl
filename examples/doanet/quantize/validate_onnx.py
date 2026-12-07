import argparse
import pathlib

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from gi_doaenet_export import FS, load_models, microphone_positions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=pathlib.Path, required=True)
    parser.add_argument("--wav", type=pathlib.Path, required=True)
    parser.add_argument("--samples", type=int, default=16000)
    parser.add_argument("--variant", choices=["ideal", "measured"], default="ideal")
    args = parser.parse_args()

    audio, sr = sf.read(args.wav, dtype="float32", always_2d=True)
    if sr != FS or audio.shape[1] < 4 or len(audio) < args.samples:
        raise ValueError("Expected four-channel 16 kHz audio with enough samples")
    audio = torch.from_numpy(audio[: args.samples, :4].T.copy()).unsqueeze(0)
    original, deployment = load_models()
    mpe = original.MPE(
        torch.from_numpy(microphone_positions(args.variant)).unsqueeze(0)
    )
    with torch.no_grad():
        reference = deployment(audio, mpe).numpy()
    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"audio": audio.numpy(), "mpe": mpe.numpy()})[0]
    error = np.abs(reference - actual)
    agreement = np.mean(reference.argmax(axis=1) == actual.argmax(axis=1))
    print(f"shape={actual.shape}")
    print(f"max_abs_error={error.max():.9g}")
    print(f"mean_abs_error={error.mean():.9g}")
    print(f"argmax_agreement={agreement:.6f}")
    if agreement != 1.0 or error.max() > 1e-4:
        raise RuntimeError("ONNX numerical validation failed")


if __name__ == "__main__":
    main()
