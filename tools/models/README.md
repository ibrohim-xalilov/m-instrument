# ONNX modellarini qayta yasash / Re-exporting the ONNX models

The app downloads ready-made models from the GitHub release `models-v1`
(`desktop/scripts/fetch-assets.mjs models`). These scripts show how those files
were made, so anyone can rebuild them from the original checkpoints.

Environment used: Python 3.12, `torch 2.15 (CPU)`, `onnx 1.23`, `onnxruntime 1.32`,
`demucs 4.1.0`, `piano_transcription_inference 0.0.6`, `basic-pitch 0.4.0`, `einops`, `numpy`.

```sh
uv venv && uv pip install torch onnx onnxruntime demucs piano_transcription_inference basic-pitch einops numpy
```

Both scripts load the checkpoints with `torch.load(..., weights_only=True)`, so code
embedded in the pickle cannot run. After export, each one compares ONNX Runtime
output with PyTorch.

| File | Source checkpoint | License |
|---|---|---|
| `piano_transcription.onnx` | [Zenodo 4034264](https://zenodo.org/records/4034264): `CRNN_note_F1=0.9677_pedal_F1=0.9186.pth` (Kong et al., ByteDance) | CC-BY 4.0 |
| `htdemucs.onnx` | `https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th` (Meta) | MIT |
| `basic_pitch.onnx` | `basic_pitch/saved_models/icassp_2022/nmp.onnx` from the `basic-pitch` pip package (Spotify), copied as is | Apache 2.0 |

```sh
python export_piano_transcription.py "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth" piano_transcription.onnx
python export_demucs.py 955717e8-8726e21a.th htdemucs.onnx
```

Notes:

- **Demucs.** Only the neural core is exported. STFT, iSTFT and segment overlap-add
  run in Rust (`desktop/src-tauri/src/separate.rs`), because complex tensors do not
  export well. The script checks that splitting the model this way does not change
  its output.
- **Piano model.** The model takes 10 s segments at 16 kHz.

Put the resulting files in `<app data>/samples/models/`.
