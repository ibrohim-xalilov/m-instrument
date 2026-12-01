//! Har qanday cholg'u uchun ko'p ovozli nota ajratish: Spotify Basic Pitch
//! (ICASSP 2022, Apache 2.0). Model juda kichik (~230 KB, ONNX).
//!
//! `basic_pitch` paketidagi kodning aynan ko'chirmasi:
//! - inference.py: 22.05 kHz, 2 s oynalar, 30 kadr ustma-ust, chetlarini kesish;
//! - note_creation.py: `output_to_notes_polyphonic` (onsetlarni kadrlardan
//!   taxmin qilish, `argrelmax`, energiya bo'yicha nota tugashi, "melodia
//!   trick") va `model_frames_to_time` (oyna tuzatmasi bilan).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

use crate::transcribe::NoteEvent;

pub const SAMPLE_RATE: u32 = 22_050;
const FFT_HOP: usize = 256;
const ANNOTATIONS_FPS: usize = SAMPLE_RATE as usize / FFT_HOP; // 86
const ANNOT_N_FRAMES: usize = ANNOTATIONS_FPS * 2; // 172
const AUDIO_N_SAMPLES: usize = SAMPLE_RATE as usize * 2 - FFT_HOP; // 43844
const N_OVERLAP_FRAMES: usize = 30;
const OVERLAP_LEN: usize = N_OVERLAP_FRAMES * FFT_HOP;
const HOP_SIZE: usize = AUDIO_N_SAMPLES - OVERLAP_LEN;
const KEYS: usize = 88;
const MIDI_OFFSET: u8 = 21;
const MAX_FREQ_IDX: usize = 87;
/// Bir `run` da nechta oyna (tezlik uchun).
const BATCH: usize = 16;

pub struct Params {
    pub onset_threshold: f32,
    pub frame_threshold: f32,
    /// ms
    pub minimum_note_length: f32,
    pub melodia_trick: bool,
}

impl Default for Params {
    /// `basic_pitch.inference.predict` standart qiymatlari.
    fn default() -> Self {
        Params { onset_threshold: 0.5, frame_threshold: 0.3, minimum_note_length: 127.70, melodia_trick: true }
    }
}

/// Model chiqishi (n_frames × 88), qatorma-qator.
pub struct Output {
    pub n: usize,
    pub note: Vec<f32>,
    pub onset: Vec<f32>,
}

pub struct BasicPitch {
    session: Session,
}

impl BasicPitch {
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
        Ok(BasicPitch { session })
    }

    /// 22.05 kHz mono audio → kadrlar (inference.run_inference).
    pub fn infer(
        &mut self,
        audio: &[f32],
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
    ) -> Result<Output, String> {
        let original_length = audio.len();
        let mut padded = vec![0f32; OVERLAP_LEN / 2];
        padded.extend_from_slice(audio);
        let starts: Vec<usize> = (0..padded.len()).step_by(HOP_SIZE).collect();
        let n_olap = N_OVERLAP_FRAMES / 2;
        let keep = ANNOT_N_FRAMES - 2 * n_olap;
        let mut note = Vec::with_capacity(starts.len() * keep * KEYS);
        let mut onset = Vec::with_capacity(starts.len() * keep * KEYS);

        for (bi, batch) in starts.chunks(BATCH).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("To'xtatildi".into());
            }
            let mut input = vec![0f32; batch.len() * AUDIO_N_SAMPLES];
            for (w, &s) in batch.iter().enumerate() {
                let end = (s + AUDIO_N_SAMPLES).min(padded.len());
                input[w * AUDIO_N_SAMPLES..w * AUDIO_N_SAMPLES + (end - s)].copy_from_slice(&padded[s..end]);
            }
            let outputs = self
                .session
                .run(ort::inputs![
                    "serving_default_input_2:0" =>
                        TensorRef::from_array_view(([batch.len(), AUDIO_N_SAMPLES, 1], &input[..])).map_err(|e| e.to_string())?
                ])
                .map_err(|e| format!("Model: {e}"))?;
            // :1 — note, :2 — onset (inference.py dagi tartib).
            for (name, dst) in [("StatefulPartitionedCall:1", &mut note), ("StatefulPartitionedCall:2", &mut onset)] {
                let (shape, data) = outputs[name].try_extract_tensor::<f32>().map_err(|e| format!("{name}: {e}"))?;
                if shape.len() != 3 || shape[1] as usize != ANNOT_N_FRAMES || shape[2] as usize != KEYS {
                    return Err(format!("{name}: kutilmagan shakl {shape:?}"));
                }
                for w in 0..batch.len() {
                    let base = w * ANNOT_N_FRAMES * KEYS;
                    dst.extend_from_slice(&data[base + n_olap * KEYS..base + (n_olap + keep) * KEYS]);
                }
            }
            progress(bi * BATCH + batch.len(), starts.len());
        }
        let n_frames = (original_length as f64 * (ANNOTATIONS_FPS as f64 / SAMPLE_RATE as f64)).floor() as usize;
        let n = n_frames.min(note.len() / KEYS);
        note.truncate(n * KEYS);
        onset.truncate(n * KEYS);
        Ok(Output { n, note, onset })
    }
}

/// note_creation.get_infered_onsets (n_diff = 2).
fn inferred_onsets(onsets: &[f32], frames: &[f32], n: usize) -> Vec<f32> {
    let at = |t: isize, k: usize| if t < 0 { 0.0 } else { frames[t as usize * KEYS + k] };
    let mut diff = vec![0f32; n * KEYS];
    for t in 0..n {
        for k in 0..KEYS {
            let d1 = at(t as isize, k) - at(t as isize - 1, k);
            let d2 = at(t as isize, k) - at(t as isize - 2, k);
            diff[t * KEYS + k] = if t < 2 { 0.0 } else { d1.min(d2).max(0.0) };
        }
    }
    let max_on = onsets.iter().copied().fold(f32::MIN, f32::max);
    let max_diff = diff.iter().copied().fold(f32::MIN, f32::max);
    if max_diff > 0.0 {
        for v in diff.iter_mut() {
            *v = max_on * *v / max_diff;
        }
    }
    onsets.iter().zip(&diff).map(|(a, b)| a.max(*b)).collect()
}

/// note_creation.output_to_notes_polyphonic → (boshlanish kadri, tugash kadri, MIDI nota, amplituda).
pub fn notes_from_output(o: &Output, p: &Params) -> Vec<(usize, usize, u8, f32)> {
    let n = o.n;
    if n < 3 {
        return Vec::new();
    }
    let frames = &o.note;
    let energy_tol = 11;
    let min_note_len = (p.minimum_note_length / 1000.0 * (SAMPLE_RATE as f32 / FFT_HOP as f32)).round() as usize;
    let onsets = inferred_onsets(&o.onset, frames, n);

    // scipy.signal.argrelmax(axis=0): qat'iy lokal maksimum vaqt bo'yicha (chetlar emas).
    // np.where tartibi (vaqt, keyin nota) — teskarisiga (vaqt bo'yicha orqaga).
    let mut onset_idx = Vec::new();
    for t in 1..n - 1 {
        for k in 0..KEYS {
            let v = onsets[t * KEYS + k];
            if v > onsets[(t - 1) * KEYS + k] && v > onsets[(t + 1) * KEYS + k] && v >= p.onset_threshold {
                onset_idx.push((t, k));
            }
        }
    }
    onset_idx.reverse();

    let mut remaining = frames.clone();
    let mut events = Vec::new();
    let mean = |s: usize, e: usize, k: usize| -> f32 {
        if e <= s {
            return f32::NAN;
        }
        (s..e).map(|t| frames[t * KEYS + k]).sum::<f32>() / (e - s) as f32
    };

    for (start, k) in onset_idx {
        if start >= n - 1 {
            continue;
        }
        let mut i = start + 1;
        let mut c = 0;
        while i < n - 1 && c < energy_tol {
            if remaining[i * KEYS + k] < p.frame_threshold {
                c += 1;
            } else {
                c = 0;
            }
            i += 1;
        }
        i -= c;
        if i - start <= min_note_len {
            continue;
        }
        for t in start..i {
            remaining[t * KEYS + k] = 0.0;
            if k < MAX_FREQ_IDX {
                remaining[t * KEYS + k + 1] = 0.0;
            }
            if k > 0 {
                remaining[t * KEYS + k - 1] = 0.0;
            }
        }
        events.push((start, i, k as u8 + MIDI_OFFSET, mean(start, i, k)));
    }

    if p.melodia_trick {
        // Python har qadamda butun matritsadan np.argmax qiladi (sekin). Bu yerda
        // navbat: qiymatlar faqat nolga tushadi (hech qachon oshmaydi), shuning
        // uchun navbat boshidagi element o'zgarmagan bo'lsa — u joriy maksimum.
        // Tartib: qiymat kamayishi bo'yicha, teng bo'lsa kichik indeks oldin —
        // np.argmax'ning "birinchi uchragan" qoidasi bilan bir xil.
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let mut heap: BinaryHeap<(u32, Reverse<usize>)> = remaining
            .iter()
            .enumerate()
            .filter(|(_, v)| **v > p.frame_threshold)
            .map(|(j, v)| (v.to_bits(), Reverse(j))) // musbat f32 — bitlar tartibi = son tartibi
            .collect();
        loop {
            let Some((bits, Reverse(idx))) = heap.pop() else { break };
            let best = f32::from_bits(bits);
            if remaining[idx] != best {
                continue; // allaqachon nolga tushirilgan
            }
            if best <= p.frame_threshold {
                break;
            }
            let (i_mid, k) = (idx / KEYS, idx % KEYS);
            remaining[idx] = 0.0;
            let clear = |rem: &mut Vec<f32>, t: usize| {
                rem[t * KEYS + k] = 0.0;
                if k < MAX_FREQ_IDX {
                    rem[t * KEYS + k + 1] = 0.0;
                }
                if k > 0 {
                    rem[t * KEYS + k - 1] = 0.0;
                }
            };
            // oldinga
            let mut i = i_mid + 1;
            let mut c = 0;
            while i < n - 1 && c < energy_tol {
                if remaining[i * KEYS + k] < p.frame_threshold {
                    c += 1;
                } else {
                    c = 0;
                }
                clear(&mut remaining, i);
                i += 1;
            }
            let i_end = i - 1 - c;
            // orqaga
            let mut i = i_mid as isize - 1;
            let mut c = 0;
            while i > 0 && c < energy_tol {
                if remaining[i as usize * KEYS + k] < p.frame_threshold {
                    c += 1;
                } else {
                    c = 0;
                }
                clear(&mut remaining, i as usize);
                i -= 1;
            }
            let i_start = (i + 1 + c as isize) as usize;
            if i_end as isize - (i_start as isize) <= min_note_len as isize {
                continue;
            }
            events.push((i_start, i_end, k as u8 + MIDI_OFFSET, mean(i_start, i_end, k)));
        }
    }
    events
}

/// note_creation.model_frames_to_time
pub fn frame_time(f: usize) -> f64 {
    let original = f as f64 * FFT_HOP as f64 / SAMPLE_RATE as f64;
    let window_offset =
        (FFT_HOP as f64 / SAMPLE_RATE as f64) * (ANNOT_N_FRAMES as f64 - AUDIO_N_SAMPLES as f64 / FFT_HOP as f64) + 0.0018;
    original - window_offset * (f / ANNOT_N_FRAMES) as f64
}

/// Stereo (44.1 kHz) qism → notalar: mono (o'rtacha), 22.05 kHz, model, post-processing.
pub fn transcribe_stereo(
    model: &Path,
    left: &[f32],
    right: &[f32],
    rate: u32,
    cancel: &AtomicBool,
) -> Result<Vec<NoteEvent>, String> {
    let mono: Vec<f32> = left.iter().zip(right).map(|(a, b)| (a + b) * 0.5).collect();
    let audio = crate::transcribe::resample(&mono, rate, SAMPLE_RATE, cancel).ok_or("To'xtatildi")?;
    let mut bp = BasicPitch::load(model)?;
    let out = bp.infer(&audio, &mut |_, _| {}, cancel)?;
    Ok(to_note_events(&notes_from_output(&out, &Params::default())))
}

pub fn to_note_events(notes: &[(usize, usize, u8, f32)]) -> Vec<NoteEvent> {
    let mut v: Vec<NoteEvent> = notes
        .iter()
        .map(|&(s, e, note, amp)| NoteEvent {
            onset: frame_time(s),
            offset: frame_time(e),
            note,
            velocity: ((127.0 * amp).round() as i32).clamp(1, 127) as u8,
        })
        .collect();
    v.sort_by(|a, b| a.onset.total_cmp(&b.onset).then(a.note.cmp(&b.note)));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out(n: usize, f: impl Fn(usize, usize) -> (f32, f32)) -> Output {
        let mut note = vec![0f32; n * KEYS];
        let mut onset = vec![0f32; n * KEYS];
        for t in 0..n {
            for k in 0..KEYS {
                let (a, b) = f(t, k);
                note[t * KEYS + k] = a;
                onset[t * KEYS + k] = b;
            }
        }
        Output { n, note, onset }
    }

    #[test]
    fn single_note_from_onset_peak() {
        // C4 (k=39) 10..40 kadrda yangraydi, onset cho'qqisi 10-kadrda.
        let o = out(80, |t, k| {
            if k == 39 {
                (if (10..40).contains(&t) { 0.8 } else { 0.0 }, if t == 10 { 0.9 } else { 0.0 })
            } else {
                (0.0, 0.0)
            }
        });
        let notes = notes_from_output(&o, &Params::default());
        assert_eq!(notes.len(), 1, "{notes:?}");
        let (s, e, n, a) = notes[0];
        assert_eq!((s, e, n), (10, 40, 60));
        assert!((a - 0.8).abs() < 1e-6);
    }

    #[test]
    fn short_notes_are_dropped() {
        // 127.7 ms ≈ 11 kadr; 8 kadrlik nota tashlanadi (melodia ham olmaydi).
        let o = out(60, |t, k| if k == 50 { (if (5..13).contains(&t) { 0.8 } else { 0.0 }, if t == 5 { 0.9 } else { 0.0 }) } else { (0.0, 0.0) });
        assert!(notes_from_output(&o, &Params::default()).is_empty());
    }

    #[test]
    fn melodia_finds_note_without_onset() {
        // Onset yo'q, lekin uzoq kuchli energiya — melodia trick topadi.
        let o = out(100, |t, k| if k == 30 { (if (20..70).contains(&t) { 0.7 } else { 0.0 }, 0.0) } else { (0.0, 0.0) });
        let notes = notes_from_output(&o, &Params { onset_threshold: 0.99, ..Params::default() });
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert_eq!(notes[0].2, 51);
    }

    /// Haqiqiy model, asl Python (basic_pitch.predict) bilan solishtirish:
    /// `BP_DIR=... cargo test --lib -- --ignored --nocapture basic_pitch_real`
    #[test]
    #[ignore]
    fn basic_pitch_real_matches_python() {
        let dir = std::path::PathBuf::from(std::env::var("BP_DIR").unwrap());
        let raw = std::fs::read(dir.join("audio22k.f32")).unwrap();
        let audio: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let model = std::path::Path::new(&std::env::var("LOCALAPPDATA").unwrap())
            .join("uz.alien.minstrument/samples/models/basic_pitch.onnx");
        let mut bp = BasicPitch::load(&model).unwrap();
        let t = std::time::Instant::now();
        let o = bp.infer(&audio, &mut |_, _| {}, &AtomicBool::new(false)).unwrap();
        let t_model = t.elapsed().as_secs_f32();
        let t = std::time::Instant::now();
        let ours = to_note_events(&notes_from_output(&o, &Params::default()));
        println!(
            "{:.1} s audio: model {:.2} s, post-processing {:.2} s, {} kadr, {} nota",
            audio.len() as f32 / 22050.0,
            t_model,
            t.elapsed().as_secs_f32(),
            o.n,
            ours.len()
        );

        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("bp_ref.json")).unwrap()).unwrap();
        let reference: Vec<NoteEvent> = json
            .as_array()
            .unwrap()
            .iter()
            .map(|n| NoteEvent {
                onset: n["onset"].as_f64().unwrap(),
                offset: n["offset"].as_f64().unwrap(),
                note: n["note"].as_u64().unwrap() as u8,
                velocity: n["velocity"].as_u64().unwrap() as u8,
            })
            .collect();
        let mut used = vec![false; ours.len()];
        let mut same = 0;
        for r in &reference {
            if let Some(i) = (0..ours.len()).find(|&i| {
                !used[i]
                    && ours[i].note == r.note
                    && (ours[i].onset - r.onset).abs() < 1e-3
                    && (ours[i].offset - r.offset).abs() < 1e-3
                    && ours[i].velocity.abs_diff(r.velocity) <= 1
            }) {
                used[i] = true;
                same += 1;
            }
        }
        println!("Python bilan moslik: {same}/{} nota aynan bir xil (Rust {})", reference.len(), ours.len());
        assert!(same as f64 >= reference.len() as f64 * 0.99);
        assert!(ours.len().abs_diff(reference.len()) <= reference.len() / 100);
    }

    #[test]
    fn frame_time_matches_python() {
        // model_frames_to_time: 172-kadrdan boshlab har oyna ~10.33 ms ga suriladi.
        assert!((frame_time(86) - 86.0 * 256.0 / 22050.0).abs() < 1e-12);
        let wo = (256.0 / 22050.0) * (172.0 - 43844.0 / 256.0) + 0.0018;
        assert!((frame_time(172) - (172.0 * 256.0 / 22050.0 - wo)).abs() < 1e-12);
    }
}
