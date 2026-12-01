"""Export the neural core of Demucs v4 (htdemucs) to ONNX.

STFT/iSTFT stay outside the graph (complex tensors do not export well); the
app does them in Rust. The core takes the (fixed-length) mixture and its
complex-as-channels spectrogram and returns the frequency-branch spectrogram
and the time-branch waveform of every source, exactly as HTDemucs.forward
computes them just before `_mask`/`_ispec`.

The checkpoint is opened with weights_only=True (allow-listing only what the
package needs), so no arbitrary code in the pickle can run.
"""
import sys
import time
from fractions import Fraction

import numpy as np
import onnxruntime as ort
import torch
from demucs.htdemucs import HTDemucs
from einops import rearrange

ckpt, out_path = sys.argv[1], sys.argv[2]

# Only plain data types besides the model class itself: numpy scalars/dtypes
# (hyper-parameters were saved as numpy numbers) and Fraction (segment length).
# NumPy 2 moved numpy.core → numpy._core; the pickle still names the old path.
_np_scalar = getattr(np, "_core", np.core).multiarray.scalar
torch.serialization.add_safe_globals(
    [
        HTDemucs,
        Fraction,
        (_np_scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("int64")),
    ]
)
pkg = torch.load(ckpt, map_location="cpu", weights_only=True)
print("package keys:", list(pkg.keys()))
model = HTDemucs(*pkg["args"], **pkg["kwargs"])
model.load_state_dict(pkg["state"], strict=True)
model.eval()
L = int(model.segment * model.samplerate)
print(f"sources {model.sources}, samplerate {model.samplerate}, segment {model.segment} -> {L} samples, "
      f"nfft {model.nfft}, hop {model.hop_length}, cac {model.cac}")


class Core(torch.nn.Module):
    """HTDemucs.forward from `x = mag` up to (but excluding) `_mask`/`_ispec`."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mix, mag):
        m = self.m
        x = mag
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)
        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
        if m.crosstransformer:
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_upsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_downsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, L)
        xt = xt * stdt[:, None] + meant[:, None]
        return x, xt


core = Core(model).eval()

# 1) The split must reproduce the original model exactly (in PyTorch).
torch.manual_seed(0)
mix = torch.randn(1, 2, L) * 0.2
with torch.no_grad():
    full = model(mix)
    z = model._spec(mix)
    mag = model._magnitude(z)
    x, xt = core(mix, mag)
    rebuilt = xt + model._ispec(model._mask(z, x), L)
print("mag shape", tuple(mag.shape), "| x", tuple(x.shape), "| xt", tuple(xt.shape))
print(f"split vs original model: max |diff| = {float((full - rebuilt).abs().max()):.2e}")

# 2) Export and compare ONNX vs PyTorch core.
t = time.time()
torch.onnx.export(core, (mix, mag), out_path, input_names=["mix", "mag"], output_names=["x", "xt"],
                  opset_version=17, dynamo=False)
print(f"exported in {time.time() - t:.1f} s")
sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
for trial in range(2):
    m2 = torch.randn(1, 2, L) * (0.1 + 0.3 * trial)
    with torch.no_grad():
        mg = model._magnitude(model._spec(m2))
        tx, txt = core(m2, mg)
    t = time.time()
    ox, oxt = sess.run(None, {"mix": m2.numpy(), "mag": mg.numpy()})
    dt = time.time() - t
    print(f"trial {trial}: ort {dt:.2f} s per {L / model.samplerate:.1f} s segment, "
          f"max |torch-onnx| x {np.abs(tx.numpy() - ox).max():.2e} (scale {np.abs(ox).max():.2f}), "
          f"xt {np.abs(txt.numpy() - oxt).max():.2e} (scale {np.abs(oxt).max():.2f})")
