//! Qo'shiqni cholg'u qismlariga ajratish: Demucs v4 (htdemucs, Meta, MIT).
//!
//! Neyron tarmoq ONNX ga o'girilgan; kompleks STFT/iSTFT esa ONNX ga yaxshi
//! o'tmagani uchun shu yerda yozilgan. Bu modul `demucs` paketidagi kodning
//! aynan ko'chirmasi:
//! - `HTDemucs._spec` / `_ispec` (spec.py: torch.stft/istft, normalized, Hann,
//!   center=True, reflect) — ikki qavatli reflect padding va kadrlarni kesish;
//! - `apply.apply_model` (split=True, overlap=0.25, shifts=0) — 7.8 s lik
//!   bo'laklar, markazga keltirib to'ldirish, uchburchak og'irliklar;
//! - `api.Separator` — butun trek bo'yicha normallashtirish.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;

pub const SAMPLE_RATE: u32 = 44_100;
pub const SOURCES: [&str; 4] = ["drums", "bass", "other", "vocals"];
/// int(44100 · 39/5) — model o'qitilgan bo'lak uzunligi.
const SEGMENT: usize = 343_980;
const NFFT: usize = 4096;
const HOP: usize = 1024;
const BINS: usize = NFFT / 2; // oxirgi (Nyquist) bin tashlanadi
/// ceil(SEGMENT / HOP)
const FRAMES: usize = SEGMENT.div_ceil(HOP);

/// Ajratilgan qismlar: har biri stereo (L, R), 44.1 kHz.
pub struct Stems {
    pub rate: u32,
    /// SOURCES tartibida.
    pub stems: Vec<[Vec<f32>; 2]>,
}

/// torch "reflect" padding (chekka namuna takrorlanmaydi).
fn reflect_pad(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(n + left + right);
    for i in (1..=left).rev() {
        out.push(x[i.min(n - 1)]);
    }
    out.extend_from_slice(x);
    for j in 0..right {
        out.push(x[n.saturating_sub(2 + j)]);
    }
    out
}

fn hann() -> Vec<f32> {
    // torch.hann_window(N) — periodik.
    (0..NFFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos()) as f32).collect()
}

struct Dsp {
    window: Vec<f32>,
    fwd: Arc<dyn realfft::RealToComplex<f32>>,
    inv: Arc<dyn realfft::ComplexToReal<f32>>,
}

impl Dsp {
    fn new() -> Self {
        let mut p = RealFftPlanner::<f32>::new();
        Dsp { window: hann(), fwd: p.plan_fft_forward(NFFT), inv: p.plan_fft_inverse(NFFT) }
    }

    /// `HTDemucs._spec` bitta kanal uchun: (BINS × FRAMES) kompleks, qatorma-qator [bin][kadr].
    fn spec(&self, x: &[f32]) -> Vec<Complex32> {
        let le = x.len().div_ceil(HOP);
        let pad = HOP / 2 * 3;
        let xp = reflect_pad(x, pad, pad + le * HOP - x.len());
        // torch.stft(center=True, pad_mode="reflect")
        let xc = reflect_pad(&xp, NFFT / 2, NFFT / 2);
        let n_frames = 1 + xp.len() / HOP;
        debug_assert_eq!(n_frames, le + 4);
        let scale = 1.0 / (NFFT as f32).sqrt(); // normalized=True
        let mut out = vec![Complex32::new(0.0, 0.0); BINS * le];
        let mut buf = self.fwd.make_input_vec();
        let mut spec = self.fwd.make_output_vec();
        for f in 2..2 + le {
            let s = f * HOP;
            for (k, b) in buf.iter_mut().enumerate() {
                *b = xc[s + k] * self.window[k];
            }
            self.fwd.process(&mut buf, &mut spec).expect("fft");
            for b in 0..BINS {
                out[b * le + (f - 2)] = spec[b] * scale;
            }
        }
        out
    }

    /// `HTDemucs._ispec` bitta kanal uchun: z (BINS × le) → `length` namuna.
    fn ispec(&self, z: &[Complex32], le: usize, length: usize) -> Vec<f32> {
        let pad = HOP / 2 * 3;
        let out_len = HOP * length.div_ceil(HOP) + 2 * pad;
        let n_frames = le + 4; // ikki chetga 2 tadan nol kadr
        let ola_len = NFFT + HOP * (n_frames - 1);
        let mut y = vec![0f32; ola_len];
        let mut env = vec![0f32; ola_len];
        let mut spec = self.inv.make_input_vec();
        let mut frame = self.inv.make_output_vec();
        // normalized=True: × sqrt(N); irfft (masshtabsiz) → / N.
        let scale = (NFFT as f32).sqrt() / NFFT as f32;
        for f in 0..n_frames {
            let s = f * HOP;
            for (k, w) in self.window.iter().enumerate() {
                env[s + k] += w * w;
            }
            if f < 2 || f >= 2 + le {
                continue; // nol kadr
            }
            for b in 0..BINS {
                spec[b] = z[b * le + (f - 2)];
            }
            spec[BINS] = Complex32::new(0.0, 0.0); // qo'shilgan Nyquist bin
            spec[0].im = 0.0; // C2R DC ning mavhum qismini e'tiborga olmaydi
            self.inv.process(&mut spec, &mut frame).expect("ifft");
            for (k, w) in self.window.iter().enumerate() {
                y[s + k] += frame[k] * scale * w;
            }
        }
        // center=True: NFFT/2 ni olib tashlab, out_len namuna; so'ng [pad, pad+length).
        let start = NFFT / 2;
        (0..length)
            .map(|i| {
                let j = start + pad + i;
                let e = env[j];
                debug_assert!(j < start + out_len);
                if e > 1e-11 { y[j] / e } else { 0.0 }
            })
            .collect()
    }
}

pub struct Separator {
    session: Session,
    dsp: Dsp,
}

impl Separator {
    pub fn load(model: &Path) -> Result<Self, String> {
        let e = |e: ort::Error| format!("Modelni yuklab bo'lmadi: {e}");
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let session = Session::builder(crate::transcribe::environment()?)
            .map_err(e)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|x| e(x.into()))?
            .with_intra_threads(threads)
            .map_err(|x| e(x.into()))?
            .commit_from_file(model)
            .map_err(e)?;
        Ok(Separator { session, dsp: Dsp::new() })
    }

    /// Bitta 7.8 s lik bo'lak (stereo, normallashtirilgan) → 4 qism (har biri stereo, SEGMENT).
    fn run_segment(&mut self, l: &[f32], r: &[f32]) -> Result<Vec<[Vec<f32>; 2]>, String> {
        let zl = self.dsp.spec(l);
        let zr = self.dsp.spec(r);
        // mag: [1, 4, BINS, FRAMES], kanal = audio_kanal*2 + (0 real, 1 mavhum).
        let mut mag = vec![0f32; 4 * BINS * FRAMES];
        for (c, z) in [&zl, &zr].iter().enumerate() {
            for (i, v) in z.iter().enumerate() {
                mag[(c * 2) * BINS * FRAMES + i] = v.re;
                mag[(c * 2 + 1) * BINS * FRAMES + i] = v.im;
            }
        }
        let mut mix = Vec::with_capacity(2 * SEGMENT);
        mix.extend_from_slice(l);
        mix.extend_from_slice(r);

        let outputs = self
            .session
            .run(ort::inputs![
                "mix" => TensorRef::from_array_view(([1usize, 2, SEGMENT], &mix[..])).map_err(|e| e.to_string())?,
                "mag" => TensorRef::from_array_view(([1usize, 4, BINS, FRAMES], &mag[..])).map_err(|e| e.to_string())?,
            ])
            .map_err(|e| format!("Model: {e}"))?;
        let (_, x) = outputs["x"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?; // [1,4,4,BINS,FRAMES]
        let (_, xt) = outputs["xt"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?; // [1,4,2,SEGMENT]

        let plane = BINS * FRAMES;
        let mut res = Vec::with_capacity(4);
        for s in 0..4 {
            let mut chans: [Vec<f32>; 2] = Default::default();
            for (c, ch) in chans.iter_mut().enumerate() {
                let re = &x[((s * 4) + c * 2) * plane..][..plane];
                let im = &x[((s * 4) + c * 2 + 1) * plane..][..plane];
                let z: Vec<Complex32> = re.iter().zip(im).map(|(a, b)| Complex32::new(*a, *b)).collect();
                let freq = self.dsp.ispec(&z, FRAMES, SEGMENT);
                let time = &xt[(s * 2 + c) * SEGMENT..][..SEGMENT];
                *ch = freq.iter().zip(time).map(|(a, b)| a + b).collect();
            }
            res.push(chans);
        }
        Ok(res)
    }

    /// To'liq trek (stereo, 44.1 kHz) → 4 qism. `progress(bajarilgan, jami)`.
    pub fn separate(
        &mut self,
        left: &[f32],
        right: &[f32],
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
    ) -> Result<Stems, String> {
        let length = left.len();
        if length == 0 {
            return Err("Audio bo'sh".into());
        }
        // api.Separator: ref = mono; (x - mean) / std (std — tanlanma, N-1).
        let n = length as f64;
        let mono: Vec<f64> = left.iter().zip(right).map(|(a, b)| (*a as f64 + *b as f64) / 2.0).collect();
        let mean = mono.iter().sum::<f64>() / n;
        let var = mono.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
        let std = var.sqrt() + 1e-8;
        let norm = |x: &[f32]| x.iter().map(|v| ((*v as f64 - mean) / std) as f32).collect::<Vec<f32>>();
        let (l, r) = (norm(left), norm(right));

        // apply_model(split=True, overlap=0.25)
        let stride = (0.75 * SEGMENT as f64) as usize;
        let offsets: Vec<usize> = (0..length).step_by(stride).collect();
        let half = SEGMENT / 2;
        let weight: Vec<f32> = (1..=half)
            .chain((1..=SEGMENT - half).rev())
            .map(|v| v as f32 / half.max(SEGMENT - half) as f32)
            .collect();

        let mut out: Vec<[Vec<f32>; 2]> = (0..4).map(|_| [vec![0f32; length], vec![0f32; length]]).collect();
        let mut sum_w = vec![0f32; length];
        for (k, &offset) in offsets.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("To'xtatildi".into());
            }
            let chunk_len = (length - offset).min(SEGMENT);
            // TensorChunk.padded: markazga keltirib, atrofdagi audio bilan (chetda nol).
            let delta = SEGMENT - chunk_len;
            let start = offset as isize - (delta / 2) as isize;
            let take = |x: &[f32]| -> Vec<f32> {
                (0..SEGMENT as isize)
                    .map(|i| {
                        let j = start + i;
                        if j >= 0 && (j as usize) < length { x[j as usize] } else { 0.0 }
                    })
                    .collect()
            };
            let res = self.run_segment(&take(&l), &take(&r))?;
            // center_trim(out, chunk_len): chapdan delta/2 kesiladi.
            let trim = delta / 2;
            for (s, chans) in res.iter().enumerate() {
                for c in 0..2 {
                    let src = &chans[c][trim..trim + chunk_len];
                    let dst = &mut out[s][c][offset..offset + chunk_len];
                    for i in 0..chunk_len {
                        dst[i] += weight[i] * src[i];
                    }
                }
            }
            for i in 0..chunk_len {
                sum_w[offset + i] += weight[i];
            }
            progress(k + 1, offsets.len());
        }
        for stem in out.iter_mut() {
            for ch in stem.iter_mut() {
                for (v, w) in ch.iter_mut().zip(&sum_w) {
                    *v = ((*v / w) as f64 * std + mean) as f32;
                }
            }
        }
        Ok(Stems { rate: SAMPLE_RATE, stems: out })
    }
}

/// Audio faylni stereo 44.1 kHz ga: (L, R). Mono bo'lsa — ikki kanal bir xil.
pub fn load_stereo(path: &Path, cancel: &AtomicBool) -> Result<(Vec<f32>, Vec<f32>), String> {
    let (ch, rate) = crate::transcribe::decode_file_channels(path, cancel)?;
    let (l, r) = match ch.len() {
        0 => return Err("Audio bo'sh".into()),
        1 => (ch[0].clone(), ch[0].clone()),
        _ => (ch[0].clone(), ch[1].clone()),
    };
    if rate == SAMPLE_RATE {
        return Ok((l, r));
    }
    let rs = |x: &[f32]| crate::transcribe::resample(x, rate, SAMPLE_RATE, cancel).ok_or("To'xtatildi".to_string());
    Ok((rs(&l)?, rs(&r)?))
}

/// 16-bit stereo WAV.
pub fn write_wav(path: &Path, l: &[f32], r: &[f32], rate: u32) -> Result<(), String> {
    let n = l.len().min(r.len());
    let data_len = (n * 4) as u32;
    let mut w = Vec::with_capacity(44 + n * 4);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data_len).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&rate.to_le_bytes());
    w.extend_from_slice(&(rate * 4).to_le_bytes());
    w.extend_from_slice(&4u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..n {
        for v in [l[i], r[i]] {
            w.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
    }
    std::fs::write(path, w).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_pad_matches_torch() {
        // torch.nn.functional.pad([1,2,3,4], (2,3), "reflect") = [3,2,1,2,3,4,3,2,1]
        assert_eq!(reflect_pad(&[1.0, 2.0, 3.0, 4.0], 2, 3), vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]);
    }

    /// Haqiqiy model, asl Python (demucs.apply_model) natijasi bilan solishtirish:
    /// `SEP_DIR=... cargo test --lib -- --ignored --nocapture separate_real`
    #[test]
    #[ignore]
    fn separate_real_model_matches_python() {
        let dir = std::path::PathBuf::from(std::env::var("SEP_DIR").unwrap());
        let read = |name: &str| -> (Vec<f32>, Vec<f32>) {
            let b = std::fs::read(dir.join(format!("{name}.f32"))).unwrap();
            let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let n = v.len() / 2;
            (v[..n].to_vec(), v[n..].to_vec())
        };
        let (l, r) = read("mix");
        let model = std::path::Path::new(&std::env::var("LOCALAPPDATA").unwrap())
            .join("uz.alien.minstrument/samples/models/htdemucs.onnx");
        let mut sep = Separator::load(&model).unwrap();
        let t = std::time::Instant::now();
        let out = sep.separate(&l, &r, &mut |d, n| eprint!("\r{d}/{n}"), &AtomicBool::new(false)).unwrap();
        eprintln!();
        println!("{:.1} s audio {:.1} s da ajratildi", l.len() as f32 / 44_100.0, t.elapsed().as_secs_f32());
        for (s, name) in SOURCES.iter().enumerate() {
            let (pl, pr) = read(name);
            let (mut sig, mut err) = (0f64, 0f64);
            for (a, b) in out.stems[s][0].iter().chain(&out.stems[s][1]).zip(pl.iter().chain(&pr)) {
                sig += (*b as f64).powi(2);
                err += (*a as f64 - *b as f64).powi(2);
            }
            let sdr = 10.0 * (sig / err.max(1e-20)).log10();
            println!("  {name:7}: Rust vs Python SDR {sdr:6.1} dB");
            assert!(sdr > 40.0, "{name}: Rust natijasi Python'dan farq qiladi ({sdr:.1} dB)");
        }
    }

    #[test]
    fn spec_ispec_roundtrip_is_identity_inside() {
        // STFT → iSTFT (o'zgartirishsiz) ichki qismda asl signalni qaytarishi kerak.
        // Chetlarda emas: `_spec` ikki chetdagi 2 tadan kadrni va Nyquist binini
        // tashlaydi, `_ispec` ularni nol bilan to'ldiradi — asl PyTorch'da ham shunday.
        let dsp = Dsp::new();
        let x: Vec<f32> = (0..SEGMENT)
            .map(|i| ((i as f32 * 0.013).sin() * 0.5 + (i as f32 * 0.17).cos() * 0.2) * if i % 977 == 0 { 3.0 } else { 1.0 })
            .collect();
        let z = dsp.spec(&x);
        let y = dsp.ispec(&z, FRAMES, SEGMENT);
        let edge = 2 * NFFT;
        let err = x[edge..SEGMENT - edge]
            .iter()
            .zip(&y[edge..SEGMENT - edge])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        // Signal cho'qqisi ~2.1; f32 FFT aniqligi — nisbatan ~1e-4.
        let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(err < 1e-3 * peak, "max xato {err} (cho'qqi {peak})");
    }
}
