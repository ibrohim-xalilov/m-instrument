"""Export the ByteDance piano transcription model (Note_pedal) to ONNX and
verify it against PyTorch.

The checkpoint is opened with weights_only=True so that no code embedded in
the pickle can run.
"""
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
from piano_transcription_inference.models import Note_pedal

ckpt_path, out_path = sys.argv[1], sys.argv[2]
SEGMENT = 16000 * 10
KEYS = [
    "reg_onset_output",
    "reg_offset_output",
    "frame_output",
    "velocity_output",
    "reg_pedal_onset_output",
    "reg_pedal_offset_output",
    "pedal_frame_output",
]

model = Note_pedal(frames_per_second=100, classes_num=88)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
# strict=True: every weight must match (fails loudly on missing/extra keys).
for part in ("note_model", "pedal_model"):
    getattr(model, part).load_state_dict(ckpt["model"][part], strict=True)
    print(f"{part}: all {len(ckpt['model'][part])} tensors loaded (strict)")
model.eval()


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, audio):
        d = self.m(audio)
        return tuple(d[k] for k in KEYS)


w = Wrapper(model).eval()
dummy = torch.randn(1, SEGMENT) * 0.1
with torch.no_grad():
    ref = w(dummy)
print("output shapes:", [tuple(r.shape) for r in ref])

t = time.time()
torch.onnx.export(
    w,
    (dummy,),
    out_path,
    input_names=["audio"],
    output_names=KEYS,
    dynamic_axes={"audio": {0: "batch"}, **{k: {0: "batch"} for k in KEYS}},
    opset_version=17,
    dynamo=False,
)
print(f"exported in {time.time() - t:.1f} s")

sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
for x in (dummy, torch.randn(2, SEGMENT) * 0.3):
    with torch.no_grad():
        tr = w(x)
    t = time.time()
    on = sess.run(None, {"audio": x.numpy().astype(np.float32)})
    dt = time.time() - t
    diffs = [float(np.abs(a.numpy() - b).max()) for a, b in zip(tr, on)]
    print(f"batch {x.shape[0]}: ort {dt:.2f} s, max |torch-onnx| per output:", ["%.2e" % d for d in diffs])
