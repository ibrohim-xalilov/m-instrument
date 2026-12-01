//! Barabandan notalar: kick / snare / hi-hat zarbalari (GM 36 / 38 / 42).
//!
//! Usul — yarim-adaptiv NMF (Dittmar & Gärtner, 2014): spektrogramma
//! (log-chastota polosalari) uch komponentga ajratiladi, har birining
//! spektral "shabloni" umumiy ko'rinishdan boshlanib, shu qo'shiqqa
//! moslashadi (W asta-sekin yangilanadi). Har komponentning faolligi (H)
//! — o'sha baraban qachon va qanchalik qattiq chalingani; undan cho'qqilar
//! olinadi. Oddiy polosa-flux'dan afzalligi: snare'ning yuqori shovqini
//! hi-hat deb, kick'ning "chertishi" snare deb olinmaydi (komponentlar
//! bir-birini tushuntirib beradi).

use realfft::RealFftPlanner;

use crate::transcribe::NoteEvent;

const NFFT: usize = 2048;
const HOP: usize = 256;
const BANDS: usize = 48;
const F_LO: f64 = 30.0;
const F_HI: f64 = 16000.0;

/// (GM nota, nomi)
pub const CLASSES: [(u8, &str); 3] = [(36, "kick"), (38, "snare"), (42, "hi-hat")];

/// Log-chastota polosalari bo'yicha amplituda spektrogrammasi: `[kadr][polosa]`.
fn band_spectrogram(y: &[f32], sr: u32, cancel: &std::sync::atomic::AtomicBool) -> Option<(Vec<[f32; BANDS]>, [f64; BANDS])> {
    let n = y.len();
    let n_frames = 1 + n / HOP;
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(NFFT);
    let window: Vec<f32> =
        (0..NFFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos()) as f32).collect();
    // Uchburchak filtrlar: chegaralar log-masshtabda teng.
    let edges: Vec<f64> = (0..BANDS + 2).map(|i| F_LO * (F_HI / F_LO).powf(i as f64 / (BANDS + 1) as f64)).collect();
    let mut centers = [0f64; BANDS];
    let bin_hz = sr as f64 / NFFT as f64;
    // Har polosa: (bin, og'irlik) ro'yxati. Past polosalar bitta bindan tor —
    // eng yaqin bin baribir olinadi.
    let mut fb: Vec<Vec<(usize, f32)>> = Vec::with_capacity(BANDS);
    for b in 0..BANDS {
        let (lo, c, hi) = (edges[b], edges[b + 1], edges[b + 2]);
        centers[b] = c;
        let mut w = Vec::new();
        for k in 1..NFFT / 2 {
            let f = k as f64 * bin_hz;
            let v = if f > lo && f <= c {
                (f - lo) / (c - lo)
            } else if f > c && f < hi {
                (hi - f) / (hi - c)
            } else {
                0.0
            };
            if v > 0.0 {
                w.push((k, v as f32));
            }
        }
        if w.is_empty() {
            w.push((((c / bin_hz).round() as usize).clamp(1, NFFT / 2 - 1), 1.0));
        }
        let s: f32 = w.iter().map(|x| x.1).sum();
        w.iter_mut().for_each(|x| x.1 /= s);
        fb.push(w);
    }
    let mut buf = fft.make_input_vec();
    let mut out = fft.make_output_vec();
    let mut spec = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        if t % 4096 == 0 && cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let c = (t * HOP) as isize - (NFFT / 2) as isize;
        for (k, b) in buf.iter_mut().enumerate() {
            let i = c + k as isize;
            *b = if i >= 0 && (i as usize) < n { y[i as usize] * window[k] } else { 0.0 };
        }
        fft.process(&mut buf, &mut out).ok();
        let mut row = [0f32; BANDS];
        for (b, w) in fb.iter().enumerate() {
            row[b] = w.iter().map(|&(k, g)| out[k].norm() * g).sum();
        }
        spec.push(row);
    }
    Some((spec, centers))
}

/// Boshlang'ich shablonlar (har ustun yig'indisi 1):
/// kick — ~80 Hz atrofi, keng (zarba boshidagi ~150–200 Hz "sirpanish" ham
/// kick'niki bo'lsin); snare — asosan 1–8 kHz shovqini, ~200 Hz tanasi kuchsiz
/// (aks holda kick boshini snare "o'g'irlaydi"); hi-hat — 7 kHz dan yuqori.
/// Qiymatlar sintetik ritmda tanlangan (Python prototip, o'rtacha F1 0.95).
fn initial_templates(centers: &[f64; BANDS]) -> [[f32; BANDS]; 3] {
    let g = |f: f64, c: f64, w: f64| (-(f / c).log2().powi(2) / (2.0 * w * w)).exp();
    let mut w = [[0f32; BANDS]; 3];
    for (b, &f) in centers.iter().enumerate() {
        w[0][b] = (g(f, 80.0, 1.2) + 0.02) as f32;
        w[1][b] = (0.1 * g(f, 200.0, 0.6) + 0.6 * g(f, 3000.0, 1.3) + 0.02) as f32;
        w[2][b] = (1.0 / (1.0 + (-(f / 7000.0).log2() * 5.0).exp()) + 0.01) as f32;
    }
    for col in w.iter_mut() {
        let s: f32 = col.iter().sum();
        col.iter_mut().for_each(|v| *v /= s);
    }
    w
}

/// KL-divergensiyali NMF, W yarim-adaptiv: har iteratsiyada
/// W = (1-a)·W0 + a·W_yangilangan, a = (i/n)^4 — oxiriga borib erkinroq.
fn nmf(v: &[[f32; BANDS]], w0: [[f32; BANDS]; 3], iters: usize) -> ([[f32; BANDS]; 3], Vec<[f32; 3]>) {
    const EPS: f32 = 1e-9;
    let t_n = v.len();
    let mut w = w0;
    let mut h = vec![[0f32; 3]; t_n];
    // Boshlanishi: har kadr energiyasini shablonlarga moslik bo'yicha bo'lish.
    for (t, row) in v.iter().enumerate() {
        let tot: f32 = row.iter().sum();
        for k in 0..3 {
            h[t][k] = tot / 3.0 + EPS;
        }
    }
    let mut ratio = vec![[0f32; BANDS]; t_n];
    for it in 0..iters {
        // R = V / (W·H)
        for t in 0..t_n {
            for b in 0..BANDS {
                let approx = w[0][b] * h[t][0] + w[1][b] * h[t][1] + w[2][b] * h[t][2] + EPS;
                ratio[t][b] = v[t][b] / approx;
            }
        }
        // H ← H ⊙ (Wᵀ R) / (Wᵀ 1); ustunlar yig'indisi 1 bo'lgani uchun maxraj = 1.
        for t in 0..t_n {
            for k in 0..3 {
                let mut s = 0.0;
                for b in 0..BANDS {
                    s += w[k][b] * ratio[t][b];
                }
                let wsum: f32 = w[k].iter().sum();
                h[t][k] *= s / (wsum + EPS);
            }
        }
        // W yangilanishi (R qayta hisoblanadi — H o'zgardi).
        let a = ((it + 1) as f32 / iters as f32).powi(4);
        if a < 1e-3 {
            continue;
        }
        for t in 0..t_n {
            for b in 0..BANDS {
                let approx = w[0][b] * h[t][0] + w[1][b] * h[t][1] + w[2][b] * h[t][2] + EPS;
                ratio[t][b] = v[t][b] / approx;
            }
        }
        for k in 0..3 {
            let hsum: f32 = h.iter().map(|r| r[k]).sum::<f32>() + EPS;
            let mut upd = [0f32; BANDS];
            for b in 0..BANDS {
                let mut s = 0.0;
                for t in 0..t_n {
                    s += h[t][k] * ratio[t][b];
                }
                upd[b] = w[k][b] * s / hsum;
            }
            let us: f32 = upd.iter().sum::<f32>() + EPS;
            for b in 0..BANDS {
                w[k][b] = (1.0 - a) * w0[k][b] + a * upd[b] / us;
            }
        }
    }
    (w, h)
}

fn percentile(xs: &[f32], p: f32) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    let i = ((v.len() - 1) as f32 * p) as usize;
    v.select_nth_unstable_by(i, |a, b| a.partial_cmp(b).unwrap());
    v[i]
}

/// Bitta komponent faolligidan zarbalar: (vaqt, daraja dB — kuchli zarbalarga nisbatan).
/// Zarba — faollikning dB da keskin o'sishi (oldingi 3 kadr minimumidan
/// `rise_db` dan ko'p); vaqti — eng tik o'sgan kadr. Sekin "to'lqinlanish"
/// (so'nayotgan ovozning tebranishi) zarba emas.
fn pick_hits(act: &[f32], sr: u32, min_gap: f64, rel_db: f32, rise_db: f32) -> Vec<(f64, f32)> {
    let n = act.len();
    let reference = percentile(act, 0.995);
    if n < 4 || reference <= 0.0 {
        return vec![];
    }
    let floor = reference * 1e-3;
    let ref_db = 20.0 * reference.log10();
    let l: Vec<f32> = act.iter().map(|v| 20.0 * (v + floor).log10()).collect();
    let fps = sr as f64 / HOP as f64;
    let wait = (min_gap * fps).round() as usize;
    let mut hits = Vec::new();
    let mut last: Option<usize> = None;
    let mut t = 2;
    while t < n - 1 {
        let before = l[t.saturating_sub(4)..t - 1].iter().copied().fold(f32::MAX, f32::min);
        if l[t] - before < rise_db {
            t += 1;
            continue;
        }
        // O'sish qismi: t..=e (to'xtaguncha).
        let mut e = t;
        while e + 1 < n && l[e + 1] > l[e] {
            e += 1;
        }
        let level = l[t..(e + 2).min(n)].iter().copied().fold(f32::MIN, f32::max) - ref_db;
        let steep = (t..=e).max_by(|&a, &b| (l[a] - l[a - 1]).partial_cmp(&(l[b] - l[b - 1])).unwrap()).unwrap();
        if level >= rel_db && last.map_or(true, |p| steep - p >= wait) {
            last = Some(steep);
            hits.push((steep as f64 / fps, level));
        }
        t = e + 1;
    }
    hits
}

pub struct DrumParams {
    /// Har sinf uchun eng past daraja (dB, kuchli zarbalarga nisbatan):
    /// kick odatda bir tekis baland, hi-hat esa ancha past bo'lishi mumkin.
    pub rel_db: [f32; 3],
    pub rise_db: f32,
    pub min_gap: [f64; 3],
    pub iters: usize,
}

impl Default for DrumParams {
    fn default() -> Self {
        Self { rel_db: [-15.0, -22.0, -40.0], rise_db: 6.0, min_gap: [0.05, 0.05, 0.05], iters: 40 }
    }
}

/// Mono signal → baraban zarbalari (GM 36/38/42, qisqa davomiylik).
pub fn transcribe(y: &[f32], sr: u32, p: &DrumParams, cancel: &std::sync::atomic::AtomicBool) -> Option<Vec<NoteEvent>> {
    let (spec, centers) = band_spectrogram(y, sr, cancel)?;
    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let (_, h) = nmf(&spec, initial_templates(&centers), p.iters);
    let mut out = Vec::new();
    for (k, &(note, _)) in CLASSES.iter().enumerate() {
        let act: Vec<f32> = h.iter().map(|r| r[k]).collect();
        for (t, db) in pick_hits(&act, sr, p.min_gap[k], p.rel_db[k], p.rise_db) {
            // 0 dB → 127, -12 dB → ~64, -30 dB → ~23.
            let velocity = (127.0 * 10f32.powf(db.min(0.0) / 40.0)).round().clamp(1.0, 127.0) as u8;
            out.push(NoteEvent { onset: t, offset: t + 0.1, note, velocity });
        }
    }
    out.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap().then(a.note.cmp(&b.note)));
    Some(out)
}

/// Stereo qism (masalan Demucs "drums") → zarbalar.
pub fn transcribe_stereo(
    l: &[f32],
    r: &[f32],
    rate: u32,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<Vec<NoteEvent>, String> {
    let mono: Vec<f32> = l.iter().zip(r).map(|(a, b)| 0.5 * (a + b)).collect();
    transcribe(&mono, rate, &DrumParams::default(), cancel).ok_or_else(|| "bekor qilindi".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Command, Engine, Param};
    use std::sync::Arc;

    /// Sinf bo'yicha F1 (±50 ms).
    fn f1(truth: &[(f64, u8)], found: &[NoteEvent], note: u8) -> (f64, usize, usize, usize) {
        let t: Vec<f64> = truth.iter().filter(|x| x.1 == note).map(|x| x.0).collect();
        let f: Vec<f64> = found.iter().filter(|x| x.note == note).map(|x| x.onset).collect();
        let mut used = vec![false; f.len()];
        let mut tp = 0;
        for &a in &t {
            if let Some(j) = (0..f.len()).filter(|&j| !used[j] && (f[j] - a).abs() <= 0.05).min_by(|&i, &j| {
                (f[i] - a).abs().partial_cmp(&(f[j] - a).abs()).unwrap()
            }) {
                used[j] = true;
                tp += 1;
            }
        }
        let p = tp as f64 / f.len().max(1) as f64;
        let r = tp as f64 / t.len().max(1) as f64;
        (if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 }, tp, f.len(), t.len())
    }

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            let (u, v) = (self.f().max(1e-12), self.f());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        }
    }

    /// Pop/EDM uslubidagi ritm: kick 1/3 (+sinkopalar), snare 2/4, hi-hat
    /// 8-lik (har 4-taktda 16-lik), velocity tasodifiy, ±5 ms "jonli" siljish.
    fn pattern(bars: usize, bpm: f64, rng: &mut Rng) -> Vec<(f64, u8, u8)> {
        let beat = 60.0 / bpm;
        let mut ev = vec![];
        for bar in 0..bars {
            let t0 = 0.5 + bar as f64 * 4.0 * beat;
            for s in 0..16 {
                let t = t0 + s as f64 * beat / 4.0 + (rng.f() - 0.5) * 0.01;
                let mut v = |lo: f64, hi: f64| (lo + (hi - lo) * rng.f()) as u8;
                if s == 0 || s == 8 || (s == 10 && bar % 2 == 1) || (s == 7 && bar % 3 == 2) || (s % 8 == 4 && bar % 8 == 7) {
                    ev.push((t, 36, v(85.0, 125.0)));
                }
                if s == 4 || s == 12 || (s == 15 && bar % 4 == 1) {
                    ev.push((t, 38, v(70.0, 120.0)));
                }
                if s % 2 == 0 || bar % 4 == 3 {
                    ev.push((t, 42, v(45.0, 105.0)));
                }
            }
        }
        ev
    }

    /// Sintetik (808 uslubidagi) baraban: kick — 160→50 Hz sirpanuvchi sinus +
    /// chertish, snare — 190 Hz ton + shovqin, hi-hat — yuqori chastotali shovqin.
    fn render(ev: &[(f64, u8, u8)], sr: u32, rng: &mut Rng) -> Vec<f32> {
        let dur = ev.iter().map(|e| e.0).fold(0.0, f64::max) + 1.5;
        let mut y = vec![0f64; (dur * sr as f64) as usize];
        for &(t0, note, vel) in ev {
            let v = vel as f64 / 127.0;
            let i0 = (t0 * sr as f64) as usize;
            let len = (match note { 36 => 0.5, 38 => 0.4, _ => 0.15 } * sr as f64) as usize;
            let (mut phase, mut prev, mut prev2) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..len.min(y.len() - i0) {
                let t = i as f64 / sr as f64;
                let nz = rng.gauss();
                let d1 = nz - prev;
                let d2 = d1 - prev2;
                prev = nz;
                prev2 = d1;
                let s = match note {
                    36 => {
                        phase += 2.0 * std::f64::consts::PI * (50.0 + 110.0 * (-t / 0.03).exp()) / sr as f64;
                        phase.sin() * (-t / 0.15).exp() + 0.3 * d1 * (-t / 0.003).exp()
                    }
                    38 => {
                        0.6 * (2.0 * std::f64::consts::PI * 190.0 * t).sin() * (-t / 0.06).exp()
                            + 0.42 * d1 * (-t / 0.1).exp()
                    }
                    _ => 0.175 * d2 * (-t / 0.035).exp(),
                };
                y[i0 + i] += v * s;
            }
        }
        y.iter().map(|s| (*s + 1e-3 * rng.gauss()) as f32).collect()
    }

    fn report(truth: &[(f64, u8, u8)], found: &[NoteEvent]) -> [f64; 3] {
        let truth2: Vec<(f64, u8)> = truth.iter().map(|x| (x.0, x.1)).collect();
        let mut out = [0.0; 3];
        for (k, (note, name)) in CLASSES.iter().enumerate() {
            let (f, tp, nf, nt) = f1(&truth2, found, *note);
            println!("  {name:7} F1 {f:.3}  (to'g'ri {tp}, topilgan {nf}, haqiqiy {nt})");
            out[k] = f;
        }
        out
    }

    /// Ma'lum ritm (ikki xil tasodifiy variant) sintetik barabanda — har sinf F1.
    #[test]
    fn synthetic_drums_accuracy() {
        let sr = 44100;
        let mut all = vec![];
        for seed in [3u64, 5] {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed);
            let truth = pattern(16, 124.0, &mut rng);
            let y = render(&truth, sr, &mut rng);
            let t = std::time::Instant::now();
            let found = transcribe(&y, sr, &DrumParams::default(), &Default::default()).unwrap();
            println!("seed {seed}: {:.0} s → {} zarba, {:.2} s", y.len() as f64 / sr as f64, found.len(), t.elapsed().as_secs_f32());
            all.push(report(&truth, &found));
        }
        let mean: f64 = all.iter().flatten().sum::<f64>() / 6.0;
        println!("o'rtacha F1 {mean:.3}");
        for (k, (_, name)) in CLASSES.iter().enumerate() {
            let f = (all[0][k] + all[1][k]) / 2.0;
            assert!(f > 0.85, "{name} F1 past: {f:.3}");
        }
    }

    /// VSCO orkestr to'plami (DrumKit.sfz) bilan, Engine orqali — faqat statistika:
    /// unda haqiqiy hi-hat yo'q (tamburin) va konsert katta barabani "to'lqinlanadi".
    #[test]
    fn drumkit_render_stats() {
        let base = std::env::var("LOCALAPPDATA").unwrap_or_default();
        let samples = std::path::Path::new(&base).join("uz.alien.minstrument/samples");
        // KIT=vsco — eski orkestr to'plami; aks holda Salamander Drumkit.
        let (dir, file) = if std::env::var("KIT").as_deref() == Ok("vsco") {
            (samples.join("VSCO-2-CE"), "DrumKit.sfz")
        } else {
            (samples.join("SalamanderDrumkit"), "drumkit.sfz")
        };
        let Ok(text) = std::fs::read_to_string(dir.join(file)) else {
            eprintln!("{file} yo'q — test o'tkazildi");
            return;
        };
        let t = std::time::Instant::now();
        let bank = crate::sfz::load_bank(&crate::sfz::parse(&text, &dir), false, &Default::default()).unwrap();
        println!("{file}: {} region, {} MB, {:.1} s", bank.notes.len(), bank.bytes() / 1048576, t.elapsed().as_secs_f32());
        let set = crate::orchestra::StringSet { banks: Default::default(), drums: Some(Arc::new(bank)) };
        let mut rng = Rng(12345);
        let truth = pattern(13, 110.0, &mut rng);
        let notes: Vec<NoteEvent> =
            truth.iter().map(|&(t, n, v)| NoteEvent { onset: t, offset: t + 0.1, note: n, velocity: v }).collect();
        let bytes = crate::transcribe::to_midi_multi(&[crate::transcribe::MidiTrack {
            name: "drums",
            channel: 9,
            program: 0,
            notes: &notes,
        }]);
        let seq = Arc::new(crate::midi::parse(&bytes, "t").unwrap());
        assert_eq!(seq.info.notes, truth.len());
        let sr = 44100u32;
        let mut e = Engine::new(sr as f32);
        e.handle(Command::Set(Param::Instrument, 2.0));
        e.handle(Command::LoadStrings(Arc::new(set)));
        e.handle(Command::Play(seq.clone()));
        let total = ((seq.duration + 1.5) * sr as f64) as usize;
        let mut y = Vec::with_capacity(total);
        let mut peak = 0f32;
        for _ in 0..total {
            let (l, r) = e.next_frame();
            peak = peak.max(l.abs());
            y.push(0.5 * (l + r));
        }
        assert!(peak > 0.05, "baraban eshitilmadi (peak {peak})");
        if let Ok(path) = std::env::var("OUT_WAV") {
            let mut f = Vec::new();
            let n = y.len() as u32 * 2;
            for (tag, v) in [(b"RIFF", 36 + n), (b"WAVE", 0)] {
                f.extend_from_slice(tag);
                if v > 0 {
                    f.extend_from_slice(&v.to_le_bytes());
                }
            }
            f.truncate(8);
            f.extend_from_slice(b"WAVEfmt ");
            f.extend_from_slice(&16u32.to_le_bytes());
            f.extend_from_slice(&1u16.to_le_bytes());
            f.extend_from_slice(&1u16.to_le_bytes());
            f.extend_from_slice(&sr.to_le_bytes());
            f.extend_from_slice(&(sr * 2).to_le_bytes());
            f.extend_from_slice(&2u16.to_le_bytes());
            f.extend_from_slice(&16u16.to_le_bytes());
            f.extend_from_slice(b"data");
            f.extend_from_slice(&n.to_le_bytes());
            for v in &y {
                f.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
            }
            std::fs::write(&path, f).unwrap();
            let csv: String = truth.iter().map(|(t, n, v)| format!("{t},{n},{v}
")).collect();
            std::fs::write(format!("{path}.csv"), csv).unwrap();
        }
        let found = transcribe(&y, sr, &DrumParams::default(), &Default::default()).unwrap();
        println!("DrumKit render: peak {:.2}, {} zarba", peak, found.len());
        report(&truth, &found);
    }

    /// Haqiqiy Demucs "drums" qismida (DRUMS_WAV) — statistika: zarbalar soni,
    /// kick oralig'idan tempo.
    #[test]
    #[ignore]
    fn drums_stem_stats() {
        let path = std::env::var("DRUMS_WAV").expect("DRUMS_WAV kerak");
        let (l, r) = crate::separate::load_stereo(std::path::Path::new(&path), &Default::default()).unwrap();
        let rate = 44100;
        let t = std::time::Instant::now();
        let found = transcribe_stereo(&l, &r, rate, &Default::default()).unwrap();
        println!("{:.0} s → {} zarba, {:.2} s", l.len() as f64 / rate as f64, found.len(), t.elapsed().as_secs_f32());
        for (note, name) in CLASSES {
            let on: Vec<f64> = found.iter().filter(|n| n.note == note).map(|n| n.onset).collect();
            let mut gaps: Vec<f64> = on.windows(2).map(|w| w[1] - w[0]).filter(|g| *g > 0.2 && *g < 2.0).collect();
            gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = gaps.get(gaps.len() / 2).copied().unwrap_or(0.0);
            println!("  {name:7} {:4} zarba, oraliq medianasi {:.3} s", on.len(), med);
        }
        if let Ok(out) = std::env::var("OUT_MID") {
            let bytes = crate::transcribe::to_midi_multi(&[crate::transcribe::MidiTrack {
                name: "drums",
                channel: 9,
                program: 0,
                notes: &found,
            }]);
            std::fs::write(out, bytes).unwrap();
        }
    }
}
