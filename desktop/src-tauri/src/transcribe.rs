//! Audio → nota: solo pianino yozuvini MIDI ga aylantirish.
//!
//! Model: "High-resolution Piano Transcription with Pedals by Regressing
//! Onsets and Offsets Times" (Qiuqiang Kong va boshq., ByteDance, 2020),
//! checkpoint CC-BY 4.0. PyTorch dan ONNX ga o'girilgan (og'irliklar
//! o'zgarmagan) va ONNX Runtime orqali ishlaydi — Python kerak emas.
//!
//! Bu yerdagi bo'laklash va post-processing `piano_transcription_inference`
//! (MIT) paketidagi Python kodining aynan ko'chirmasi: chegaralar, qo'shni
//! tekshiruvi, onset/offset siljishini hisoblash va hatto Python'ning
//! "0 — yolg'on" xatti-harakati ham bir xil (natija mos kelishi uchun).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

pub const SAMPLE_RATE: u32 = 16_000;
/// Model 10 s lik bo'laklar bilan ishlaydi; bo'laklar 50% ustma-ust.
const SEGMENT: usize = SAMPLE_RATE as usize * 10;
/// Bir bo'lakda model 1001 kadr qaytaradi (oxirgisi STFT `center=True` dan ortiqcha).
const SEGMENT_FRAMES: usize = 1001;
const FPS: f64 = 100.0;
const KEYS: usize = 88;
const BEGIN_NOTE: u8 = 21; // A0
const VELOCITY_SCALE: f32 = 128.0;
const ONSET_THRESHOLD: f32 = 0.3;
const OFFSET_THRESHOLD: f32 = 0.3;
const FRAME_THRESHOLD: f32 = 0.1;
const PEDAL_OFFSET_THRESHOLD: f32 = 0.2;
const PEDAL_FRAME_THRESHOLD: f32 = 0.5;

/// Modelning kadrlar bo'yicha chiqishlari (100 kadr/s), qatorma-qator.
#[derive(Default)]
pub struct Frames {
    pub n: usize,
    /// n × 88
    pub reg_onset: Vec<f32>,
    pub reg_offset: Vec<f32>,
    pub frame: Vec<f32>,
    pub velocity: Vec<f32>,
    /// n
    pub reg_pedal_onset: Vec<f32>,
    pub reg_pedal_offset: Vec<f32>,
    pub pedal_frame: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoteEvent {
    pub onset: f64,
    pub offset: f64,
    pub note: u8,
    pub velocity: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PedalEvent {
    pub onset: f64,
    pub offset: f64,
}

// ---------------- Audio o'qish va 16 kHz ga o'tkazish ----------------

/// Istalgan qo'llanadigan formatdagi faylni (WAV, MP3, FLAC, OGG) mono f32 ga.
/// `cancel` o'rnatilsa — to'xtaydi.
pub fn decode_file(path: &Path, cancel: &AtomicBool) -> Result<(Vec<f32>, u32), String> {
    let (ch, rate) = decode_file_channels(path, cancel)?;
    let n = ch.len() as f32;
    let len = ch.iter().map(|c| c.len()).min().unwrap_or(0);
    Ok(((0..len).map(|i| ch.iter().map(|c| c[i]).sum::<f32>() / n).collect(), rate))
}

/// Fayl → har bir kanal alohida (f32) va chastota.
pub fn decode_file_channels(path: &Path, cancel: &AtomicBool) -> Result<(Vec<Vec<f32>>, u32), String> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| format!("Audio formatini aniqlab bo'lmadi: {e}"))?;
    let track = format.default_track(TrackType::Audio).ok_or("Faylda audio yo'q")?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or("Audio parametrlari yo'q")?
        .clone();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|e| format!("Bu kodek qo'llanmaydi: {e}"))?;

    let mut chans: Vec<Vec<f32>> = Vec::new();
    let mut rate = 0u32;
    let mut buf: Vec<f32> = Vec::new();
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("To'xtatildi".into());
        }
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("O'qishda xato: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio) => {
                let ch = audio.spec().channels().count().max(1);
                rate = audio.spec().rate();
                buf.resize(audio.samples_interleaved(), 0.0);
                audio.copy_to_slice_interleaved(&mut buf);
                if chans.len() < ch {
                    chans.resize_with(ch, Vec::new);
                }
                for f in buf.chunks_exact(ch) {
                    for (c, v) in f.iter().enumerate() {
                        chans[c].push(*v);
                    }
                }
            }
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(format!("Dekodlashda xato: {e}")),
        }
    }
    if chans.first().is_none_or(|c| c.is_empty()) || rate == 0 {
        return Err("Faylda audio topilmadi".into());
    }
    Ok((chans, rate))
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-12 * sum {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

/// Kaiser oynali sinc bilan chastota o'zgartirish (oflayn, yuqori sifat).
/// Pastga o'tkazishda kesish chastotasi yangi Nyquist'ning 95% i — aliasing yo'q.
/// `cancel` o'rnatilsa — `None`.
pub fn resample(x: &[f32], from: u32, to: u32, cancel: &AtomicBool) -> Option<Vec<f32>> {
    if from == to {
        return Some(x.to_vec());
    }
    let ratio = to as f64 / from as f64;
    let cutoff = ratio.min(1.0) * 0.95; // kirish Nyquist'iga nisbatan
    // Kernel yarim kengligi: 16 ta nol kesishma (Kaiser β=8.6 bilan ~-80 dB to'xtash
    // zonasi) — 32 ta bilan farqi eshitilmaydi, lekin ikki baravar tez.
    let half = (16.0 / cutoff).ceil() as isize;
    let beta = 8.6;
    let i0b = bessel_i0(beta);

    // Kernel h(d) = sinc · Kaiser oynasi, d ∈ [0, half] — oldindan jadvalga
    // (har kirish namunasiga 512 nuqta), ichki siklda faqat chiziqli interpolyatsiya.
    const OVERSAMPLE: usize = 512;
    let table_len = half as usize * OVERSAMPLE + 2;
    let table: Vec<f32> = (0..table_len)
        .map(|k| {
            let d = k as f64 / OVERSAMPLE as f64;
            let r = d / half as f64;
            if r >= 1.0 {
                return 0.0;
            }
            let window = bessel_i0(beta * (1.0 - r * r).sqrt()) / i0b;
            let arg = std::f64::consts::PI * d * cutoff;
            let sinc = if arg.abs() < 1e-12 { 1.0 } else { arg.sin() / arg };
            (sinc * window * cutoff) as f32
        })
        .collect();
    let kernel = |d: f64| {
        let p = d.abs() * OVERSAMPLE as f64;
        let i = p as usize;
        if i + 1 >= table.len() {
            return 0.0;
        }
        let f = (p - i as f64) as f32;
        table[i] + (table[i + 1] - table[i]) * f
    };

    // Polifaza: chastotalar nisbati L/M (masalan 48000→16000 = 1/3,
    // 44100→16000 = 160/441). Chiqish namunasining kirishga nisbatan fazasi
    // faqat L xil bo'ladi — har faza uchun og'irliklar bir marta hisoblanadi,
    // ichki siklda faqat ko'paytirish-qo'shish qoladi.
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let g = gcd(from as u64, to as u64);
    let (l, m) = (to as u64 / g, from as u64 / g);
    let taps = (2 * half) as usize;
    let phases = l as usize;
    let mut weights = vec![0f32; phases * taps];
    if phases <= 4096 {
        for ph in 0..phases {
            let frac = ph as f64 / l as f64; // t - floor(t)
            let w = &mut weights[ph * taps..(ph + 1) * taps];
            for (k, wk) in w.iter_mut().enumerate() {
                // i = c - half + 1 + k  →  d = t - i = frac + half - 1 - k
                *wk = kernel(frac + (half - 1) as f64 - k as f64);
            }
            let s: f32 = w.iter().sum();
            if s.abs() > 1e-6 {
                w.iter_mut().for_each(|v| *v /= s);
            }
        }
    }

    /// 8 ta mustaqil yig'indi — kompilyator SIMD ga aylantira oladi
    /// (bitta ketma-ket yig'indi suzuvchi nuqta tartibi tufayli vektorlanmaydi).
    #[inline]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [0f32; 8];
        let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
        let (ra, rb) = (ca.remainder(), cb.remainder());
        for (x, y) in ca.zip(cb) {
            for k in 0..8 {
                acc[k] += x[k] * y[k];
            }
        }
        let mut s: f32 = acc.iter().sum();
        for (x, y) in ra.iter().zip(rb) {
            s += x * y;
        }
        s
    }

    let out_len = (x.len() as f64 * ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for j in 0..out_len {
        if j % 65_536 == 0 && cancel.load(Ordering::Relaxed) {
            return None;
        }
        let (c, w): (isize, Option<&[f32]>) = if phases <= 4096 {
            let pos = j as u64 * m; // t = pos / l
            let ph = (pos % l) as usize;
            ((pos / l) as isize, Some(&weights[ph * taps..(ph + 1) * taps]))
        } else {
            ((j as f64 / ratio).floor() as isize, None)
        };
        let start = c - half + 1;
        let interior = start >= 0 && ((start as usize + taps) <= x.len());
        let v = match w {
            Some(w) if interior => dot(&x[start as usize..start as usize + taps], w),
            _ => {
                // Chekkalar (yoki juda g'alati nisbat): to'g'ridan-to'g'ri hisoblash;
                // og'irliklar yig'indisiga bo'lib DC darajani saqlaymiz.
                let t = j as f64 / ratio;
                let (lo, hi) = (start.max(0), (c + half).min(x.len() as isize - 1));
                let (mut acc, mut wsum) = (0.0f32, 0.0f32);
                for i in lo..=hi {
                    let wk = kernel(t - i as f64);
                    acc += x[i as usize] * wk;
                    wsum += wk;
                }
                if wsum.abs() > 1e-6 { acc / wsum } else { 0.0 }
            }
        };
        out.push(v);
    }
    Some(out)
}

// ---------------- Model ----------------

pub(crate) fn environment() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("m-instrument")
            // ONNX Runtime standart holatda Windows'da telemetriya yuboradi — o'chiramiz.
            .with_telemetry(false)
            .build()
            .map_err(|e| format!("ONNX Runtime: {e}"))
    })
    .as_ref()
    .map_err(|e| e.clone())
}

pub struct Transcriber {
    session: Session,
}

const OUTPUTS: [&str; 7] = [
    "reg_onset_output",
    "reg_offset_output",
    "frame_output",
    "velocity_output",
    "reg_pedal_onset_output",
    "reg_pedal_offset_output",
    "pedal_frame_output",
];

impl Transcriber {
    pub fn load(model: &Path) -> Result<Self, String> {
        let e = |e: ort::Error| format!("Modelni yuklab bo'lmadi: {e}");
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let session = Session::builder(environment()?)
            .map_err(e)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|x| e(x.into()))?
            .with_intra_threads(threads)
            .map_err(|x| e(x.into()))?
            .commit_from_file(model)
            .map_err(e)?;
        Ok(Transcriber { session })
    }

    /// 16 kHz mono audio → kadrlar. `progress(bajarilgan, jami)` har bo'lakdan keyin;
    /// `cancel` o'rnatilsa — to'xtaydi.
    pub fn infer(
        &mut self,
        audio: &[f32],
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
    ) -> Result<Frames, String> {
        // Bo'lak uzunligiga karrali qilib to'ldiramiz, 50% qadam bilan bo'laklaymiz.
        let padded_len = audio.len().div_ceil(SEGMENT).max(1) * SEGMENT;
        let mut padded = audio.to_vec();
        padded.resize(padded_len, 0.0);
        let starts: Vec<usize> = (0..).map(|k| k * SEGMENT / 2).take_while(|s| s + SEGMENT <= padded_len).collect();
        let n_seg = starts.len();

        let mut f = Frames::default();
        for (si, &start) in starts.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("To'xtatildi".into());
            }
            let input = TensorRef::from_array_view(([1usize, SEGMENT], &padded[start..start + SEGMENT]))
                .map_err(|e| format!("Tensor: {e}"))?;
            let outputs = self.session.run(ort::inputs!["audio" => input]).map_err(|e| format!("Model: {e}"))?;

            // Bo'lakning qaysi kadrlari olinadi (deframe): bitta bo'lak — hammasi;
            // aks holda oxirgi ortiqcha kadrsiz 1000 tadan birinchisida [0, 750),
            // o'rtadagilarda [250, 750), oxirgisida [250, 1000).
            let range = if n_seg == 1 {
                0..SEGMENT_FRAMES
            } else if si == 0 {
                0..750
            } else if si == n_seg - 1 {
                250..1000
            } else {
                250..750
            };
            for (k, name) in OUTPUTS.iter().enumerate() {
                let (shape, data) = outputs[*name]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("{name}: {e}"))?;
                let cols = if k < 4 { KEYS } else { 1 };
                if shape.len() != 3 || shape[1] as usize != SEGMENT_FRAMES || shape[2] as usize != cols {
                    return Err(format!("{name}: kutilmagan shakl {shape:?}"));
                }
                let dst = match k {
                    0 => &mut f.reg_onset,
                    1 => &mut f.reg_offset,
                    2 => &mut f.frame,
                    3 => &mut f.velocity,
                    4 => &mut f.reg_pedal_onset,
                    5 => &mut f.reg_pedal_offset,
                    _ => &mut f.pedal_frame,
                };
                dst.extend_from_slice(&data[range.start * cols..range.end * cols]);
            }
            progress(si + 1, n_seg);
        }
        f.n = f.frame.len() / KEYS;
        Ok(f)
    }
}

// ---------------- Post-processing (Python kodining ko'chirmasi) ----------------

/// Python'dagi `if x:` — `None` ham, `0` ham yolg'on.
fn truthy(o: Option<usize>) -> bool {
    matches!(o, Some(v) if v != 0)
}

fn column(m: &[f32], n: usize, cols: usize, k: usize) -> Vec<f32> {
    (0..n).map(|i| m[i * cols + k]).collect()
}

fn is_monotonic_neighbour(x: &[f32], n: usize, neighbour: usize) -> bool {
    (0..neighbour).all(|i| x[n - i] >= x[n - i - 1] && x[n + i] >= x[n + i + 1])
}

/// Regressiya chiqishidagi lokal cho'qqilar → (bor/yo'q, kadrdan aniqroq siljish).
fn binarize(x: &[f32], threshold: f32, neighbour: usize) -> (Vec<bool>, Vec<f32>) {
    let n = x.len();
    let mut bin = vec![false; n];
    let mut shift = vec![0f32; n];
    if n > 2 * neighbour {
        for i in neighbour..n - neighbour {
            if x[i] > threshold && is_monotonic_neighbour(x, i, neighbour) {
                bin[i] = true;
                shift[i] = if x[i - 1] > x[i + 1] {
                    (x[i + 1] - x[i - 1]) / (x[i] - x[i + 1]) / 2.0
                } else {
                    (x[i + 1] - x[i - 1]) / (x[i] - x[i - 1]) / 2.0
                };
            }
        }
    }
    (bin, shift)
}

/// [bgn, fin, onset_shift, offset_shift, velocity]
type NoteTuple = (usize, usize, f32, f32, f32);

fn note_detection(
    frame: &[f32],
    onset: &[bool],
    onset_shift: &[f32],
    offset: &[bool],
    offset_shift: &[f32],
    velocity: &[f32],
) -> Vec<NoteTuple> {
    let mut out = Vec::new();
    let (mut bgn, mut frame_disappear, mut offset_occur): (Option<usize>, Option<usize>, Option<usize>) =
        (None, None, None);
    let n = onset.len();
    for i in 0..n {
        if onset[i] {
            if truthy(bgn) {
                // Ketma-ket onsetlar (masalan, pedal bosilgan holda bir nota ikki marta).
                let b = bgn.unwrap();
                out.push((b, i.saturating_sub(1), onset_shift[b], 0.0, velocity[b]));
                frame_disappear = None;
                offset_occur = None;
            }
            bgn = Some(i);
        }
        if truthy(bgn) && i > bgn.unwrap() {
            let b = bgn.unwrap();
            if frame[i] <= FRAME_THRESHOLD && !truthy(frame_disappear) {
                frame_disappear = Some(i);
            }
            if offset[i] && !truthy(offset_occur) {
                offset_occur = Some(i);
            }
            if truthy(frame_disappear) {
                let fd = frame_disappear.unwrap();
                let fin = match offset_occur {
                    Some(oo) if oo != 0 && oo as isize - b as isize > fd as isize - oo as isize => oo,
                    _ => fd,
                };
                out.push((b, fin, onset_shift[b], offset_shift[fin], velocity[b]));
                bgn = None;
                frame_disappear = None;
                offset_occur = None;
            }
            if truthy(bgn) && (i - bgn.unwrap() >= 600 || i == n - 1) {
                let b = bgn.unwrap();
                out.push((b, i, onset_shift[b], offset_shift[i], velocity[b]));
                bgn = None;
                frame_disappear = None;
                offset_occur = None;
            }
        }
    }
    out.sort_by_key(|t| t.0);
    out
}

fn pedal_detection(frame: &[f32], offset: &[bool], offset_shift: &[f32]) -> Vec<(usize, usize, f32, f32)> {
    let mut out = Vec::new();
    let (mut bgn, mut frame_disappear, mut offset_occur): (Option<usize>, Option<usize>, Option<usize>) =
        (None, None, None);
    for i in 1..frame.len() {
        if frame[i] >= PEDAL_FRAME_THRESHOLD && frame[i] > frame[i - 1] && !truthy(bgn) {
            bgn = Some(i);
        }
        if truthy(bgn) && i > bgn.unwrap() {
            let b = bgn.unwrap();
            if frame[i] <= PEDAL_FRAME_THRESHOLD && !truthy(frame_disappear) {
                frame_disappear = Some(i);
            }
            if offset[i] && !truthy(offset_occur) {
                offset_occur = Some(i);
            }
            if truthy(offset_occur) {
                let fin = offset_occur.unwrap();
                out.push((b, fin, 0.0, offset_shift[fin]));
                bgn = None;
                frame_disappear = None;
                offset_occur = None;
            }
            if truthy(frame_disappear) && i - frame_disappear.unwrap() >= 10 {
                let fin = frame_disappear.unwrap();
                out.push((b, fin, 0.0, offset_shift[fin]));
                bgn = None;
                frame_disappear = None;
                offset_occur = None;
            }
        }
    }
    out.sort_by_key(|t| t.0);
    out
}

pub fn postprocess(f: &Frames) -> (Vec<NoteEvent>, Vec<PedalEvent>) {
    let mut notes = Vec::new();
    for k in 0..KEYS {
        let (onset, onset_shift) = binarize(&column(&f.reg_onset, f.n, KEYS, k), ONSET_THRESHOLD, 2);
        let (offset, offset_shift) = binarize(&column(&f.reg_offset, f.n, KEYS, k), OFFSET_THRESHOLD, 4);
        let frame = column(&f.frame, f.n, KEYS, k);
        let velocity = column(&f.velocity, f.n, KEYS, k);
        for (b, e, os, fs, v) in note_detection(&frame, &onset, &onset_shift, &offset, &offset_shift, &velocity) {
            notes.push(NoteEvent {
                onset: (b as f64 + os as f64) / FPS,
                offset: (e as f64 + fs as f64) / FPS,
                note: BEGIN_NOTE + k as u8,
                velocity: ((v * VELOCITY_SCALE) as i32).clamp(1, 127) as u8,
            });
        }
    }
    let (poff, poff_shift) = binarize(&f.reg_pedal_offset, PEDAL_OFFSET_THRESHOLD, 4);
    let pedals = pedal_detection(&f.pedal_frame, &poff, &poff_shift)
        .into_iter()
        .map(|(b, e, os, fs)| PedalEvent { onset: (b as f64 + os as f64) / FPS, offset: (e as f64 + fs as f64) / FPS })
        .collect();
    (notes, pedals)
}

// ---------------- MIDI fayl yozish ----------------

/// MAESTRO uslubida SMF (format 1, 384 tik/beat, 120 BPM): 0-trek tempo,
/// 1-trek notalar va sustain pedal (CC64).
pub fn to_midi(notes: &[NoteEvent], pedals: &[PedalEvent]) -> Vec<u8> {
    const TPB: u16 = 384;
    let ticks = |t: f64| (t.max(0.0) * TPB as f64 * 2.0).round() as u64; // 120 BPM: 2 beat/s

    // (tik, tartib, xabar) — bir vaqtda: avval o'chishlar, keyin yoqilishlar.
    let mut ev: Vec<(u64, u8, [u8; 3])> = Vec::new();
    for n in notes {
        ev.push((ticks(n.onset), 2, [0x90, n.note, n.velocity.max(1)]));
        ev.push((ticks(n.offset.max(n.onset + 0.01)), 0, [0x80, n.note, 0]));
    }
    for p in pedals {
        ev.push((ticks(p.onset), 1, [0xB0, 64, 127]));
        ev.push((ticks(p.offset.max(p.onset)), 0, [0xB0, 64, 0]));
    }
    ev.sort_by_key(|e| (e.0, e.1));

    fn vlq(mut v: u64, out: &mut Vec<u8>) {
        let mut buf = vec![(v & 0x7F) as u8];
        v >>= 7;
        while v > 0 {
            buf.push((v & 0x7F) as u8 | 0x80);
            v >>= 7;
        }
        out.extend(buf.iter().rev());
    }
    fn track(body: Vec<u8>) -> Vec<u8> {
        let mut t = b"MTrk".to_vec();
        t.extend_from_slice(&(body.len() as u32).to_be_bytes());
        t.extend(body);
        t
    }

    let mut t0 = vec![0x00, 0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20]; // tempo 500000 us
    t0.extend_from_slice(&[0x00, 0xFF, 0x58, 0x04, 4, 2, 24, 8]); // 4/4
    t0.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);

    let mut t1 = Vec::new();
    let name = b"Piano (transkripsiya)";
    t1.extend_from_slice(&[0x00, 0xFF, 0x03, name.len() as u8]);
    t1.extend_from_slice(name);
    t1.extend_from_slice(&[0x00, 0xC0, 0x00]); // Acoustic Grand Piano
    let mut last = 0u64;
    for (t, _, msg) in ev {
        vlq(t - last, &mut t1);
        t1.extend_from_slice(&msg);
        last = t;
    }
    t1.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);

    let mut f = b"MThd".to_vec();
    f.extend_from_slice(&6u32.to_be_bytes());
    f.extend_from_slice(&1u16.to_be_bytes());
    f.extend_from_slice(&2u16.to_be_bytes());
    f.extend_from_slice(&TPB.to_be_bytes());
    f.extend(track(t0));
    f.extend(track(t1));
    f
}

/// Ko'p trekli MIDI uchun bitta trek.
pub struct MidiTrack<'a> {
    pub name: &'a str,
    /// 0..15 (9 — GM baraban).
    pub channel: u8,
    /// General MIDI program.
    pub program: u8,
    pub notes: &'a [NoteEvent],
}

/// Format 1, 384 tik/beat, 120 BPM: 0-trek tempo, keyin har trek o'z kanalida.
pub fn to_midi_multi(tracks: &[MidiTrack]) -> Vec<u8> {
    const TPB: u16 = 384;
    let ticks = |t: f64| (t.max(0.0) * TPB as f64 * 2.0).round() as u64;
    fn vlq(mut v: u64, out: &mut Vec<u8>) {
        let mut buf = vec![(v & 0x7F) as u8];
        v >>= 7;
        while v > 0 {
            buf.push((v & 0x7F) as u8 | 0x80);
            v >>= 7;
        }
        out.extend(buf.iter().rev());
    }
    fn chunk(body: Vec<u8>) -> Vec<u8> {
        let mut t = b"MTrk".to_vec();
        t.extend_from_slice(&(body.len() as u32).to_be_bytes());
        t.extend(body);
        t
    }
    let mut f = b"MThd".to_vec();
    f.extend_from_slice(&6u32.to_be_bytes());
    f.extend_from_slice(&1u16.to_be_bytes());
    f.extend_from_slice(&(tracks.len() as u16 + 1).to_be_bytes());
    f.extend_from_slice(&TPB.to_be_bytes());
    let mut t0 = vec![0x00, 0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20];
    t0.extend_from_slice(&[0x00, 0xFF, 0x58, 0x04, 4, 2, 24, 8, 0x00, 0xFF, 0x2F, 0x00]);
    f.extend(chunk(t0));
    for tr in tracks {
        let ch = tr.channel & 0x0F;
        let mut ev: Vec<(u64, u8, [u8; 3])> = Vec::new();
        for n in tr.notes {
            ev.push((ticks(n.onset), 1, [0x90 | ch, n.note, n.velocity.max(1)]));
            ev.push((ticks(n.offset.max(n.onset + 0.01)), 0, [0x80 | ch, n.note, 0]));
        }
        ev.sort_by_key(|e| (e.0, e.1));
        let mut body = Vec::new();
        let name = tr.name.as_bytes();
        body.extend_from_slice(&[0x00, 0xFF, 0x03, name.len().min(127) as u8]);
        body.extend_from_slice(&name[..name.len().min(127)]);
        body.extend_from_slice(&[0x00, 0xC0 | ch, tr.program & 0x7F]);
        let mut last = 0u64;
        for (t, _, msg) in ev {
            vlq(t - last, &mut body);
            body.extend_from_slice(&msg);
            last = t;
        }
        body.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
        f.extend(chunk(body));
    }
    f
}

// ---------------- Baholash (mir_eval uslubida) ----------------

/// Nota aniqligi: balandlik bir xil va onset ±50 ms ichida bo'lsa — to'g'ri.
/// Har bir haqiqiy nota faqat bitta topilgan nota bilan juftlanadi.
/// (precision, recall, F1)
#[cfg(test)]
pub fn note_f1(reference: &[NoteEvent], estimated: &[NoteEvent], tolerance: f64) -> (f64, f64, f64) {
    let mut used = vec![false; estimated.len()];
    let mut by_pitch: std::collections::HashMap<u8, Vec<usize>> = Default::default();
    for (i, e) in estimated.iter().enumerate() {
        by_pitch.entry(e.note).or_default().push(i);
    }
    let mut matched = 0usize;
    for r in reference {
        let Some(cands) = by_pitch.get(&r.note) else { continue };
        let best = cands
            .iter()
            .filter(|&&i| !used[i] && (estimated[i].onset - r.onset).abs() <= tolerance)
            .min_by(|&&a, &&b| (estimated[a].onset - r.onset).abs().total_cmp(&(estimated[b].onset - r.onset).abs()));
        if let Some(&i) = best {
            used[i] = true;
            matched += 1;
        }
    }
    let p = if estimated.is_empty() { 0.0 } else { matched as f64 / estimated.len() as f64 };
    let r = if reference.is_empty() { 0.0 } else { matched as f64 / reference.len() as f64 };
    let f = if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 };
    (p, r, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binarize_finds_peak_with_subframe_shift() {
        // Cho'qqi 5-kadrda, o'ng qo'shnisi baland — haqiqiy cho'qqi biroz o'ngda.
        let x = [0.0, 0.0, 0.1, 0.2, 0.4, 0.9, 0.7, 0.3, 0.1, 0.0, 0.0];
        let (b, s) = binarize(&x, 0.3, 2);
        assert_eq!(b.iter().filter(|v| **v).count(), 1);
        assert!(b[5]);
        // x[n-1] < x[n+1] → (0.7-0.4)/(0.9-0.4)/2 = 0.3
        assert!((s[5] - 0.3).abs() < 1e-6, "{}", s[5]);
        // Monoton bo'lmagan "tishli" cho'qqi olinmaydi.
        let (b, _) = binarize(&[0.0, 0.0, 0.5, 0.2, 0.6, 0.1, 0.0, 0.0], 0.3, 2);
        assert!(!b.iter().any(|v| *v));
    }

    #[test]
    fn note_detection_ends_on_frame_disappear() {
        let n = 30;
        let mut frame = vec![0f32; n];
        let mut onset = vec![false; n];
        frame[5..15].fill(0.9);
        onset[5] = true;
        let zeros = vec![0f32; n];
        let notes = note_detection(&frame, &onset, &zeros, &vec![false; n], &zeros, &vec![0.5; n]);
        assert_eq!(notes, vec![(5, 15, 0.0, 0.0, 0.5)]);
    }

    #[test]
    fn note_detection_python_falsy_zero_onset() {
        // Python'da `if bgn:` 0 da yolg'on — 0-kadrdagi onset hech qachon nota bermaydi.
        let n = 10;
        let mut onset = vec![false; n];
        onset[0] = true;
        let zeros = vec![0f32; n];
        assert!(note_detection(&vec![0.9; n], &onset, &zeros, &vec![false; n], &zeros, &zeros).is_empty());
    }

    #[test]
    fn resample_preserves_tone_and_removes_alias() {
        // 48 kHz → 16 kHz: 1 kHz saqlanadi, 10 kHz (yangi Nyquist'dan yuqori) yo'qoladi.
        let x: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                (2.0 * std::f32::consts::PI * 1000.0 * t).sin() * 0.5 + (2.0 * std::f32::consts::PI * 10_000.0 * t).sin() * 0.5
            })
            .collect();
        let y = resample(&x, 48_000, 16_000, &AtomicBool::new(false)).unwrap();
        assert_eq!(y.len(), 16_000);
        let tone = |f: f64| {
            let w = 2.0 * std::f64::consts::PI * f / 16_000.0;
            let (mut re, mut im) = (0.0, 0.0);
            for (i, v) in y[2000..14000].iter().enumerate() {
                re += *v as f64 * (w * i as f64).cos();
                im += *v as f64 * (w * i as f64).sin();
            }
            (re * re + im * im).sqrt() * 2.0 / 12_000.0
        };
        assert!((tone(1000.0) - 0.5).abs() < 0.02, "1 kHz: {}", tone(1000.0));
        // 10 kHz 16 kHz da 6 kHz ga "qaytib" tushardi (alias) — bo'lmasligi kerak.
        assert!(tone(6000.0) < 0.005, "alias 6 kHz: {}", tone(6000.0));
    }

    #[test]
    fn midi_roundtrip_through_parser() {
        let notes = vec![
            NoteEvent { onset: 0.5, offset: 1.0, note: 60, velocity: 80 },
            NoteEvent { onset: 1.0, offset: 2.0, note: 64, velocity: 70 },
        ];
        let pedals = vec![PedalEvent { onset: 0.4, offset: 1.9 }];
        let s = crate::midi::parse(&to_midi(&notes, &pedals), "t").unwrap();
        assert_eq!(s.info.notes, 2);
        let on: Vec<_> = s
            .events
            .iter()
            .filter_map(|e| match e.kind {
                crate::midi::SeqKind::NoteOn { note, .. } => Some((note, (e.time * 1000.0).round() as i64)),
                _ => None,
            })
            .collect();
        assert_eq!(on, vec![(60, 500), (64, 1000)]);
        assert!(s.events.iter().any(|e| e.kind == crate::midi::SeqKind::Pedal(true)));
    }

    /// Haqiqiy model bilan: `TX_DIR=... MIDI_FILE=... cargo test --lib -- --ignored --nocapture transcribe_real`
    /// TX_DIR da: audio16k.f32 va ref.json (asl Python kodi natijasi), nocturne_grand.wav.
    #[test]
    #[ignore]
    fn transcribe_real_model() {
        let dir = std::path::PathBuf::from(std::env::var("TX_DIR").unwrap());
        let model = std::path::Path::new(&std::env::var("LOCALAPPDATA").unwrap())
            .join("uz.alien.minstrument/samples/models/piano_transcription.onnx");
        let t = std::time::Instant::now();
        let mut tr = Transcriber::load(&model).unwrap();
        println!("model yuklandi: {:.1} s", t.elapsed().as_secs_f32());
        let cancel = AtomicBool::new(false);

        // ---- (A) Python bilan moslik: aynan bir xil 16 kHz kirish ----
        let raw = std::fs::read(dir.join("audio16k.f32")).unwrap();
        let audio: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let t = std::time::Instant::now();
        let frames = tr.infer(&audio, &mut |_, _| {}, &cancel).unwrap();
        let (notes, pedals) = postprocess(&frames);
        println!(
            "Rust: {:.1} s audio {:.1} s da, {} kadr, {} nota, {} pedal",
            audio.len() as f32 / 16000.0,
            t.elapsed().as_secs_f32(),
            frames.n,
            notes.len(),
            pedals.len()
        );

        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ref.json")).unwrap()).unwrap();
        let reference: Vec<NoteEvent> = json["notes"]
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
        let ref_pedals = json["pedals"].as_array().unwrap().len();
        // Bir xil nota (balandlik), onset/offset 1 ms ichida, kuch ±1.
        let mut same = 0;
        let mut used = vec![false; notes.len()];
        for r in &reference {
            if let Some(i) = notes.iter().enumerate().position(|(i, e)| {
                !used[i]
                    && e.note == r.note
                    && (e.onset - r.onset).abs() < 1e-3
                    && (e.offset - r.offset).abs() < 1e-3
                    && e.velocity.abs_diff(r.velocity) <= 1
            }) {
                used[i] = true;
                same += 1;
            }
        }
        println!(
            "Python bilan moslik: {same}/{} nota aynan bir xil (Rust {}), pedal {} / {}",
            reference.len(),
            notes.len(),
            pedals.len(),
            ref_pedals
        );
        assert!(same as f64 >= reference.len() as f64 * 0.99, "Rust ko'chirmasi Python'dan farq qiladi");
        assert_eq!(notes.len(), reference.len());
        assert_eq!(pedals.len(), ref_pedals);

        // ---- (B) Aniqlik: o'z dekoder + resampler, asl MIDI bilan solishtirish ----
        let (pcm, rate) = decode_file(&dir.join("nocturne_grand.wav"), &cancel).unwrap();
        let t = std::time::Instant::now();
        let a16 = resample(&pcm, rate, SAMPLE_RATE, &cancel).unwrap();
        println!("dekod {} Hz → 16 kHz: {:.2} s", rate, t.elapsed().as_secs_f32());
        let (own, _) = postprocess(&tr.infer(&a16, &mut |_, _| {}, &cancel).unwrap());

        let midi = std::fs::read(std::env::var("MIDI_FILE").unwrap()).unwrap();
        let seq = crate::midi::parse(&midi, "gt").unwrap();
        let limit = 59.0; // render 60 s; oxirgi sekunddagi notalar to'liq eshitilmaydi
        let gt: Vec<NoteEvent> = seq
            .events
            .iter()
            .filter_map(|e| match e.kind {
                crate::midi::SeqKind::NoteOn { note, .. } if e.time < limit => {
                    Some(NoteEvent { onset: e.time, offset: e.time, note, velocity: 64 })
                }
                _ => None,
            })
            .collect();
        let cut = |v: &[NoteEvent]| v.iter().copied().filter(|n| n.onset < limit).collect::<Vec<_>>();
        let (p, r, f) = note_f1(&gt, &cut(&own), 0.05);
        println!("Rust (o'z resampler) vs asl MIDI: {} nota, precision {:.3}, recall {:.3}, F1 {:.3}", gt.len(), p, r, f);
        let (p, r, f) = note_f1(&gt, &cut(&reference), 0.05);
        println!("Python (librosa)     vs asl MIDI: precision {:.3}, recall {:.3}, F1 {:.3}", p, r, f);

        // Ortiqcha (asl MIDI da yo'q) notalar tahlili: qanday xato turlari.
        let own = cut(&own);
        let mut used = vec![false; gt.len()];
        let mut extra = Vec::new();
        for e in &own {
            match gt.iter().enumerate().position(|(i, g)| !used[i] && g.note == e.note && (g.onset - e.onset).abs() <= 0.05) {
                Some(i) => used[i] = true,
                None => extra.push(*e),
            }
        }
        let mut kinds = std::collections::BTreeMap::<&str, usize>::new();
        let mut vel = Vec::new();
        for e in &extra {
            vel.push(e.velocity);
            // Shu vaqt atrofida (±50 ms) yangi boshlangan asl notalar.
            let near: Vec<_> = gt.iter().filter(|g| (g.onset - e.onset).abs() <= 0.05).collect();
            let sounding = gt.iter().any(|g| g.note == e.note && g.onset < e.onset && e.onset - g.onset < 3.0);
            let kind = if near.iter().any(|g| g.note == e.note) {
                "takror (shu nota ikki marta)"
            } else if near.iter().any(|g| (e.note as i32 - g.note as i32).abs() == 12) {
                "oktava (+/-12)"
            } else if near.iter().any(|g| matches!(e.note as i32 - g.note as i32, 19 | 24 | 28)) {
                "oberton (+19/+24/+28)"
            } else if sounding {
                "shu nota oldinroq chalingan (qayta zarba)"
            } else if near.is_empty() {
                "yonida asl nota yo'q"
            } else {
                "boshqa"
            };
            *kinds.entry(kind).or_default() += 1;
        }
        vel.sort();
        println!(
            "ortiqcha notalar: {} ta, turlari {:?}, kuch mediana {}",
            extra.len(),
            kinds,
            vel.get(vel.len() / 2).copied().unwrap_or(0)
        );
        // Oktava xatolari: yo'nalish va qaysi asl nota bilan birga.
        let mut dirs = std::collections::BTreeMap::<String, usize>::new();
        for e in &extra {
            if let Some(g) = gt.iter().find(|g| (g.onset - e.onset).abs() <= 0.05 && (e.note as i32 - g.note as i32).abs() == 12) {
                *dirs.entry(format!("{:+} (asl {}→topilgan {})", e.note as i32 - g.note as i32, g.note, e.note)).or_default() += 1;
            }
        }
        let mut top: Vec<_> = dirs.into_iter().collect();
        top.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        println!("eng ko'p oktava xatolari: {:?}", &top[..top.len().min(8)]);
    }

    /// Yakka notalar: Grand (Salamander) da 48..76 notalarni bittadan chalib,
    /// transkripsiya qiladi — "soyali" oktava (+12) paydo bo'ladimi.
    /// `cargo test --lib -- --ignored --nocapture isolated_notes`
    #[test]
    #[ignore]
    fn isolated_notes_octave_ghosts() {
        use crate::engine::{Command, Engine, Param};
        let base = std::path::PathBuf::from(std::env::var("LOCALAPPDATA").unwrap()).join("uz.alien.minstrument/samples");
        let sfz = crate::sfz::find_sfz(&base, "salamander").unwrap();
        let specs = crate::sfz::thin_layers(crate::sfz::parse(&std::fs::read_to_string(&sfz).unwrap(), sfz.parent().unwrap()), 2);
        let bank = std::sync::Arc::new(crate::sfz::load_bank(&specs, false, &Default::default()).unwrap());
        let mut tr = Transcriber::load(&base.join("models/piano_transcription.onnx")).unwrap();

        for (label, inst) in [("Grand (Salamander)", 2.0f32), ("Piano (fizik model)", 1.0)] {
            let mut e = Engine::new(16_000.0);
            e.handle(Command::Set(Param::Instrument, inst));
            e.handle(Command::Set(Param::Room, 0.0));
            e.handle(Command::LoadBank(bank.clone()));
            // Har 1.5 s da bitta nota, 1 s ushlab turiladi.
            let notes: Vec<u8> = (48..=76).collect();
            let mut audio = Vec::new();
            for &n in &notes {
                e.handle(Command::NoteOn { note: n, velocity: 0.75 });
                for _ in 0..16_000 {
                    audio.push(e.next_frame().0);
                }
                e.handle(Command::NoteOff { note: n });
                for _ in 0..8_000 {
                    audio.push(e.next_frame().0);
                }
            }
            let (found, _) = postprocess(&tr.infer(&audio, &mut |_, _| {}, &AtomicBool::new(false)).unwrap());
            let mut ok = 0;
            let mut ghosts = Vec::new();
            let mut other = 0;
            for (i, &n) in notes.iter().enumerate() {
                let t = i as f64 * 1.5;
                let here: Vec<_> = found.iter().filter(|f| (f.onset - t).abs() < 0.1).collect();
                if here.iter().any(|f| f.note == n) {
                    ok += 1;
                }
                for f in &here {
                    if f.note == n + 12 {
                        ghosts.push(n);
                    } else if f.note != n {
                        other += 1;
                    }
                }
            }
            println!(
                "{label}: {ok}/{} nota topildi; +12 soya {} ta {:?}; boshqa ortiqcha {}",
                notes.len(),
                ghosts.len(),
                ghosts,
                other
            );
        }
    }

    #[test]
    fn f1_matches_within_tolerance() {
        let n = |on: f64, note: u8| NoteEvent { onset: on, offset: on + 0.5, note, velocity: 64 };
        let reference = [n(1.0, 60), n(2.0, 62), n(3.0, 64)];
        let est = [n(1.03, 60), n(2.2, 62), n(3.0, 65), n(4.0, 67)];
        let (p, r, f) = note_f1(&reference, &est, 0.05);
        assert_eq!((p, r), (0.25, 1.0 / 3.0));
        assert!((f - 2.0 * 0.25 * (1.0 / 3.0) / (0.25 + 1.0 / 3.0)).abs() < 1e-12);
    }
}
