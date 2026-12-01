//! Bir ovozli (monofonik) balandlik kuzatuvi va notalarga bo'lish — vokal va bas uchun.
//!
//! 1) pYIN (Mauch & Dixon, 2014): `librosa.pyin` (librosa 1.0, ISC) ning
//!    aynan ko'chirmasi — CMND (YIN), beta taqsimotli chegaralar, Boltzmann
//!    trough prior, parabolik aniqlashtirish, ovozli/ovozsiz holatli
//!    HMM va (o'tishlari kesilgan) Viterbi.
//! 2) Balandlik egri chizig'ini notalarga bo'lish (bu loyihaning o'zi):
//!    vibrato ±0.75 yarim ton ichida bitta nota; barqaror o'zgarish — yangi
//!    nota; qisqa uzilishlar (undoshlar) chidaladi; ovoz balandligining
//!    keskin oshishi — bir xil notani qayta chalish.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use realfft::RealFftPlanner;

use crate::transcribe::NoteEvent;

pub struct PyinParams {
    pub sr: u32,
    pub fmin: f64,
    pub fmax: f64,
    pub frame_length: usize,
}

impl PyinParams {
    /// Vokal: C2 (65.4 Hz) – C6 (1046.5 Hz). Kadr 1024 (46 ms) — tez notalar
    /// (melizma) ajralsin; 65 Hz davri (338 namuna) bunga bemalol sig'adi.
    pub fn vocals() -> Self {
        PyinParams { sr: 22_050, fmin: 65.406_391_325_149_66, fmax: 1046.502_261_202_394_7, frame_length: 1024 }
    }
    /// Bas: C1 (32.7 Hz) – G4 (392 Hz).
    pub fn bass() -> Self {
        PyinParams { sr: 22_050, fmin: 32.703_195_662_574_83, fmax: 391.995_435_981_749_3, frame_length: 2048 }
    }
    pub fn hop(&self) -> usize {
        self.frame_length / 4
    }
}

pub struct PitchTrack {
    /// Hz; ovozsiz kadrda NaN.
    pub f0: Vec<f64>,
    pub voiced: Vec<bool>,
    pub voiced_prob: Vec<f64>,
}

const N_THRESHOLDS: usize = 100;
const BETA: (u32, u32) = (2, 18);
const BOLTZMANN: f64 = 2.0;
const RESOLUTION: f64 = 0.1;
const MAX_TRANSITION_RATE: f64 = 35.92;
const SWITCH_PROB: f64 = 0.01;
const NO_TROUGH_PROB: f64 = 0.01;
const TRANSITION_MIN_PROB: f64 = 1e-4;

/// Butun parametrli beta taqsimotning CDF i: I_x(a, b) = Σ_{j=a}^{a+b-1} C(n, j) x^j (1-x)^{n-j}, n = a+b-1.
fn beta_cdf(x: f64, a: u32, b: u32) -> f64 {
    let n = a + b - 1;
    let mut s = 0.0;
    let mut c = 1.0f64; // C(n, 0)
    for j in 0..=n {
        if j > 0 {
            c = c * (n - j + 1) as f64 / j as f64;
        }
        if j >= a {
            s += c * x.powi(j as i32) * (1.0 - x).powi((n - j) as i32);
        }
    }
    s
}

/// scipy.stats.boltzmann.pmf(k, λ, N)
fn boltzmann_pmf(k: usize, lambda: f64, n: usize) -> f64 {
    if k >= n || n == 0 {
        return 0.0;
    }
    (1.0 - (-lambda).exp()) / (1.0 - (-lambda * n as f64).exp()) * (-lambda * k as f64).exp()
}

/// numpy.round (juftga yaxlitlash).
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { r }
}

pub fn pyin(y: &[f32], p: &PyinParams, cancel: &AtomicBool) -> Option<PitchTrack> {
    let sr = p.sr as f64;
    let fl = p.frame_length;
    let hop = p.hop();
    // center=True, pad_mode="constant"
    let mut yp = vec![0f64; fl / 2];
    yp.extend(y.iter().map(|v| *v as f64));
    yp.extend(std::iter::repeat_n(0.0, fl / 2));
    if yp.len() < fl {
        return Some(PitchTrack { f0: vec![], voiced: vec![], voiced_prob: vec![] });
    }
    let n_frames = 1 + (yp.len() - fl) / hop;
    let min_period = (sr / p.fmax).floor() as usize;
    let max_period = ((sr / p.fmin).ceil() as usize).min(fl - 1);
    let n_periods = max_period - min_period + 1;

    let thresholds: Vec<f64> = (0..=N_THRESHOLDS).map(|i| i as f64 / N_THRESHOLDS as f64).collect();
    let beta_probs: Vec<f64> =
        (0..N_THRESHOLDS).map(|i| beta_cdf(thresholds[i + 1], BETA.0, BETA.1) - beta_cdf(thresholds[i], BETA.0, BETA.1)).collect();
    let bins_per_semitone = (1.0 / RESOLUTION).ceil() as usize;
    let n_bins = (12.0 * bins_per_semitone as f64 * (p.fmax / p.fmin).log2()).floor() as usize + 1;
    let n_states = 2 * n_bins;

    // Autokorrelyatsiya FFT bilan (audio.autocorrelate): n_pad = next_fast_len(2·fl - 1).
    let n_pad = (2 * fl - 1).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(n_pad);
    let inv = planner.plan_fft_inverse(n_pad);
    let mut buf = fwd.make_input_vec();
    let mut spec = fwd.make_output_vec();
    let mut acf = inv.make_output_vec();

    // Kuzatuv ehtimolliklari (kadr × holat) va ovozlilik.
    let mut obs = vec![0f64; n_frames * n_states];
    let mut voiced_prob = vec![0f64; n_frames];
    let mut yin = vec![0f64; n_periods];
    for t in 0..n_frames {
        if t % 256 == 0 && cancel.load(Ordering::Relaxed) {
            return None;
        }
        let x = &yp[t * hop..t * hop + fl];
        buf.fill(0.0);
        buf[..fl].copy_from_slice(x);
        fwd.process(&mut buf, &mut spec).ok()?;
        for c in spec.iter_mut() {
            *c = realfft::num_complex::Complex::new(c.norm_sqr(), 0.0);
        }
        inv.process(&mut spec, &mut acf).ok()?;
        let r = |k: usize| acf[k] / n_pad as f64;
        // _cumulative_mean_normalized_difference
        let mut cs = Vec::with_capacity(max_period + 1); // Σ_{i≤m} x²
        let mut s = 0.0;
        for v in x.iter().take(max_period + 1) {
            s += v * v;
            cs.push(s);
        }
        let mut d = vec![0f64; max_period + 1];
        for k in 1..=max_period {
            d[k] = 2.0 * (r(0) - r(k)) - cs[k - 1];
        }
        let mut cum = 0.0;
        let mut cmean = vec![0f64; max_period + 1]; // cmean[k] = Σ_{1..k} d / k
        for k in 1..=max_period {
            cum += d[k];
            cmean[k] = cum / k as f64;
        }
        for (i, per) in (min_period..=max_period).enumerate() {
            yin[i] = d[per] / (cmean[per] + f32::MIN_POSITIVE as f64);
        }

        // __pyin_helper
        let mut is_trough = vec![false; n_periods];
        for i in 1..n_periods.saturating_sub(1) {
            is_trough[i] = yin[i] < yin[i - 1] && yin[i] <= yin[i + 1];
        }
        if n_periods >= 2 {
            is_trough[n_periods - 1] = yin[n_periods - 1] < yin[n_periods - 2];
            is_trough[0] = yin[0] < yin[1];
        }
        let troughs: Vec<usize> = (0..n_periods).filter(|&i| is_trough[i]).collect();
        if troughs.is_empty() {
            let base = t * n_states;
            for s in n_bins..n_states {
                obs[base + s] = 1.0 / n_bins as f64;
            }
            continue;
        }
        let heights: Vec<f64> = troughs.iter().map(|&i| yin[i]).collect();
        let mut probs = vec![0f64; troughs.len()];
        for j in 0..N_THRESHOLDS {
            let thr = thresholds[j + 1];
            let n_below = heights.iter().filter(|h| **h < thr).count();
            let mut pos = 0usize;
            for (ti, h) in heights.iter().enumerate() {
                if *h < thr {
                    probs[ti] += boltzmann_pmf(pos, BOLTZMANN, n_below) * beta_probs[j];
                    pos += 1;
                }
            }
        }
        let gmin = (0..heights.len()).fold(0, |b, i| if heights[i] < heights[b] { i } else { b });
        let n_thr_below_min = (0..N_THRESHOLDS).filter(|&j| !(heights[gmin] < thresholds[j + 1])).count();
        probs[gmin] += NO_TROUGH_PROB * beta_probs[..n_thr_below_min].iter().sum::<f64>();

        let base = t * n_states;
        for (ti, &per) in troughs.iter().enumerate() {
            if probs[ti] == 0.0 {
                continue; // np.nonzero
            }
            let interior = per > 0 && per < n_periods - 1;
            let ps = per.clamp(1, n_periods.saturating_sub(2).max(1));
            let (vc, vp, vm) = (yin[ps], yin[(ps + 1).min(n_periods - 1)], yin[ps - 1]);
            let a = vp + vm - 2.0 * vc;
            let b = 0.5 * (vp - vm);
            let shift = if interior && b.abs() < a.abs() { -b / a } else { 0.0 };
            let period = (min_period + per) as f64 + shift;
            let f0 = sr / period;
            let bin = round_even(12.0 * bins_per_semitone as f64 * (f0 / p.fmin).log2()).clamp(0.0, n_bins as f64) as usize;
            obs[base + bin] = probs[ti];
        }
        let vp: f64 = obs[base..base + n_bins].iter().sum::<f64>().clamp(0.0, 1.0);
        voiced_prob[t] = vp;
        for s in n_bins..n_states {
            obs[base + s] = (1.0 - vp) / n_bins as f64;
        }
    }

    // O'tish matritsasi: kron(transition_loop(2, 1-switch), transition_local(triangle)).
    let max_semitones = (MAX_TRANSITION_RATE * 12.0 * hop as f64 / sr).round() as usize;
    let width = max_semitones * bins_per_semitone + 1;
    let half = width / 2;
    let tri = |k: usize| -> f64 {
        // scipy triang(width, sym=True), width toq
        let c = (width - 1) as f64 / 2.0;
        1.0 - ((k as f64 - c).abs()) / ((width + 1) as f64 / 2.0)
    };
    let mut local = vec![0f64; n_bins * n_bins]; // [i][j]
    for i in 0..n_bins {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n_bins);
        let mut s = 0.0;
        for j in lo..hi {
            let v = tri(j + half - i);
            local[i * n_bins + j] = v;
            s += v;
        }
        for j in lo..hi {
            local[i * n_bins + j] /= s;
        }
    }
    let sw = [[1.0 - SWITCH_PROB, SWITCH_PROB], [SWITCH_PROB, 1.0 - SWITCH_PROB]];
    let trans = |k: usize, j: usize| -> f64 { sw[k / n_bins][j / n_bins] * local[(k % n_bins) * n_bins + (j % n_bins)] };

    // Viterbi (log, epsilon = tiny(f64)), o'tishlar transition_min_prob bo'yicha kesilgan.
    let eps = f64::MIN_POSITIVE;
    let thr = (TRANSITION_MIN_PROB + eps).ln();
    let mut preds: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_states];
    for (j, pj) in preds.iter_mut().enumerate() {
        let (bj, jj) = (j / n_bins, j % n_bins);
        for bk in 0..2 {
            let lo = jj.saturating_sub(half);
            let hi = (jj + half + 1).min(n_bins);
            for kk in lo..hi {
                let k = bk * n_bins + kk;
                let lt = (trans(k, j) + eps).ln();
                if lt >= thr {
                    pj.push((k, lt));
                }
            }
        }
        pj.sort_by_key(|x| x.0);
        let _ = bj;
    }
    let log_init = (1.0 / n_states as f64 + eps).ln();
    let mut value: Vec<f64> = (0..n_states).map(|s| (obs[s] + eps).ln() + log_init).collect();
    let mut ptr = vec![0u16; n_frames * n_states];
    let mut next = vec![0f64; n_states];
    for t in 1..n_frames {
        if t % 256 == 0 && cancel.load(Ordering::Relaxed) {
            return None;
        }
        for j in 0..n_states {
            let mut best = f64::NEG_INFINITY;
            let mut arg = 0usize;
            for &(k, lt) in &preds[j] {
                let c = value[k] + lt;
                if c > best {
                    best = c;
                    arg = k;
                }
            }
            ptr[t * n_states + j] = arg as u16;
            next[j] = (obs[t * n_states + j] + eps).ln() + best;
        }
        std::mem::swap(&mut value, &mut next);
    }
    let mut state = vec![0usize; n_frames];
    if n_frames > 0 {
        state[n_frames - 1] = (0..n_states).fold(0, |b, s| if value[s] > value[b] { s } else { b });
        for t in (0..n_frames - 1).rev() {
            state[t] = ptr[(t + 1) * n_states + state[t + 1]] as usize;
        }
    }
    let freqs: Vec<f64> = (0..n_bins).map(|i| p.fmin * 2f64.powf(i as f64 / (12.0 * bins_per_semitone as f64))).collect();
    let voiced: Vec<bool> = state.iter().map(|s| *s < n_bins).collect();
    let f0 = state.iter().zip(&voiced).map(|(s, v)| if *v { freqs[s % n_bins] } else { f64::NAN }).collect();
    Some(PitchTrack { f0, voiced, voiced_prob })
}

// ---------------- Onset detektori (SuperFlux) ----------------

/// Notalar boshlanishi (s). SuperFlux (Böck & Widmer, 2013): log-spektrning
/// musbat o'zgarishi, oldingi kadr chastota bo'yicha maksimum-filtrdan
/// o'tkaziladi — vibrato (balandlikning kichik tebranishi) onset bermaydi.
/// Keyin adaptiv chegara bilan cho'qqilar olinadi.
/// pYIN o'zi yangi zarbani ko'rmaydi (bir xil nota qayta chalinsa) va ~60 ms
/// kech "ovozli" bo'ladi — shu ikkalasi uchun kerak.
pub fn onset_times(y: &[f32], sr: u32, max_hz: f64, min_gap: f64) -> Vec<f64> {
    const NFFT: usize = 2048;
    const HOP: usize = 256;
    const LAG: usize = 2;
    let n = y.len();
    if n < NFFT {
        return vec![];
    }
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(NFFT);
    let window: Vec<f32> =
        (0..NFFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos()) as f32).collect();
    let bins = ((max_hz / (sr as f64 / NFFT as f64)) as usize).clamp(8, NFFT / 2);
    let n_frames = 1 + n / HOP;
    let mut spec: Vec<Vec<f32>> = Vec::with_capacity(n_frames);
    let mut buf = fft.make_input_vec();
    let mut out = fft.make_output_vec();
    for t in 0..n_frames {
        let c = (t * HOP) as isize - (NFFT / 2) as isize; // markazlashgan kadr
        for (k, b) in buf.iter_mut().enumerate() {
            let i = c + k as isize;
            *b = if i >= 0 && (i as usize) < n { y[i as usize] * window[k] } else { 0.0 };
        }
        fft.process(&mut buf, &mut out).ok();
        spec.push(out[..bins].iter().map(|z| (1.0 + 100.0 * z.norm()).ln()).collect());
    }
    let mut flux = vec![0f32; n_frames];
    for t in LAG..n_frames {
        let prev = &spec[t - LAG];
        let mut s = 0.0;
        for k in 0..bins {
            let m = prev[k.saturating_sub(1)].max(prev[k]).max(prev[(k + 1).min(bins - 1)]);
            s += (spec[t][k] - m).max(0.0);
        }
        flux[t] = s;
    }
    let mx = flux.iter().copied().fold(0f32, f32::max);
    if mx <= 0.0 {
        return vec![];
    }
    for v in flux.iter_mut() {
        *v /= mx;
    }
    // librosa.util.peak_pick uslubida: lokal maksimum (±3 kadr), atrofidagi o'rtachadan
    // `delta` yuqori, oldingi onsetdan kamida `min_gap` keyin.
    let (pre_max, post_max, pre_avg, post_avg, delta) = (3usize, 3usize, 10usize, 7usize, 0.06f32);
    let wait = (min_gap * sr as f64 / HOP as f64).round() as usize;
    let mut onsets = Vec::new();
    let mut last: Option<usize> = None;
    for t in 1..n_frames {
        let a = t.saturating_sub(pre_max);
        let b = (t + post_max + 1).min(n_frames);
        if flux[a..b].iter().any(|v| *v > flux[t]) {
            continue;
        }
        let a = t.saturating_sub(pre_avg);
        let b = (t + post_avg + 1).min(n_frames);
        let avg = flux[a..b].iter().sum::<f32>() / (b - a) as f32;
        if flux[t] < avg + delta {
            continue;
        }
        if last.is_some_and(|l| t - l < wait) {
            continue;
        }
        last = Some(t);
        onsets.push(t as f64 * HOP as f64 / sr as f64);
    }
    onsets
}

// ---------------- Notalarga bo'lish ----------------

pub struct SegmentParams {
    /// Shu chegaradan uzoq vibrato/sirpanish yangi nota emas (yarim ton).
    pub tolerance: f64,
    /// Balandlik shuncha kadr barqaror o'zgarsa — yangi nota.
    pub change_frames: usize,
    /// Shuncha ovozsiz kadrgacha nota uzilmaydi (undoshlar).
    pub gap_frames: usize,
    /// Eng qisqa nota (s).
    pub min_duration: f64,
    /// Onset (yangi zarba) nota boshidan kamida shuncha kadr keyin bo'lsa — nota bo'linadi.
    pub min_split_frames: usize,
    /// Onset detektori: shu chastotagacha (Hz) va onsetlar orasi kamida (s).
    pub onset_max_hz: f64,
    pub onset_min_gap: f64,
}

impl SegmentParams {
    pub fn vocals() -> Self {
        SegmentParams {
            tolerance: 0.75,
            change_frames: 3,
            gap_frames: 3,
            min_duration: 0.06,
            min_split_frames: 4,
            onset_max_hz: 6000.0,
            onset_min_gap: 0.06,
        }
    }
    pub fn bass() -> Self {
        SegmentParams {
            tolerance: 0.6,
            change_frames: 3,
            gap_frames: 1,
            min_duration: 0.09,
            min_split_frames: 3,
            onset_max_hz: 2000.0,
            onset_min_gap: 0.08,
        }
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// Kadr bo'yicha ovoz balandligi (dB), pYIN kadrlari bilan bir xil joylashuvda.
pub fn frame_db(y: &[f32], p: &PyinParams, n_frames: usize) -> Vec<f64> {
    let (fl, hop) = (p.frame_length, p.hop());
    (0..n_frames)
        .map(|t| {
            let c = (t * hop) as isize; // center=True: kadr markazi t·hop da
            let (a, b) = ((c - fl as isize / 2).max(0) as usize, ((c + fl as isize / 2) as usize).min(y.len()));
            if b <= a {
                return -120.0;
            }
            let e = y[a..b].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / (b - a) as f64;
            10.0 * (e + 1e-12).log10()
        })
        .collect()
}

pub fn segment_notes(
    track: &PitchTrack,
    db: &[f64],
    onsets: &[f64],
    p: &PyinParams,
    s: &SegmentParams,
) -> Vec<NoteEvent> {
    let n = track.f0.len();
    let dt = p.hop() as f64 / p.sr as f64;
    // Qaysi pYIN kadrida onset bor.
    let mut onset_at = vec![false; n];
    for o in onsets {
        let f = (o / dt).round() as usize;
        if f < n {
            onset_at[f] = true;
        }
    }
    // Nota boshini eng yaqin onsetga suramiz (pYIN ~60 ms kech "ovozli" bo'ladi).
    let refine = |t: f64| -> f64 {
        let i = onsets.partition_point(|o| *o < t - 0.12);
        onsets[i..]
            .iter()
            .take_while(|o| **o <= t + 0.05)
            .min_by(|a, b| (*a - t).abs().total_cmp(&(*b - t).abs()))
            .copied()
            .unwrap_or(t)
    };
    // MIDI balandlik; 5 kadrlik median (faqat ovozli qo'shnilar bilan) — yakka sakrashlarni yo'qotadi.
    let raw: Vec<f64> =
        track.f0.iter().map(|f| if f.is_finite() && *f > 0.0 { 69.0 + 12.0 * (f / 440.0).log2() } else { f64::NAN }).collect();
    let midi: Vec<f64> = (0..n)
        .map(|i| {
            if raw[i].is_nan() {
                return f64::NAN;
            }
            let mut w: Vec<f64> = (i.saturating_sub(2)..(i + 3).min(n)).map(|k| raw[k]).filter(|v| !v.is_nan()).collect();
            median(&mut w)
        })
        .collect();

    let mut notes = Vec::new();
    let emit = |start: usize, end: usize, pitches: &mut Vec<f64>, notes: &mut Vec<NoteEvent>| {
        let dur = (end - start) as f64 * dt;
        if pitches.is_empty() || dur < s.min_duration {
            return;
        }
        let pitch = median(pitches).round().clamp(0.0, 127.0) as u8;
        let mean_db = db[start..end].iter().sum::<f64>() / (end - start) as f64;
        // -50 dB → 30, -10 dB → 120 (taxminiy ovoz balandligi → kuch).
        let velocity = (30.0 + (mean_db + 50.0) * 2.25).round().clamp(20.0, 127.0) as u8;
        let mut onset = refine(start as f64 * dt);
        // Oldingi nota bilan ustma-ust tushmasin.
        if let Some(prev) = notes.last() {
            onset = onset.max(prev.offset.min(start as f64 * dt));
        }
        notes.push(NoteEvent { onset, offset: end as f64 * dt, note: pitch, velocity });
    };

    let mut i = 0;
    while i < n {
        if midi[i].is_nan() {
            i += 1;
            continue;
        }
        let start = i;
        let mut pitches = vec![midi[i]];
        let mut center = midi[i];
        let mut last_voiced = i;
        let mut j = i + 1;
        let mut split_at: Option<usize> = None;
        while j < n {
            if midi[j].is_nan() {
                if j - last_voiced > s.gap_frames {
                    break;
                }
                j += 1;
                continue;
            }
            // Yangi zarba (onset) — bir xil balandlikda bo'lsa ham yangi nota (takroriy
            // notalar, yangi bo'g'in, bas zarbasi).
            // Ortidan deyarli sukunat kelsa — bu ovoz kesilishining "chertishi", yangi
            // zarba emas. (Kamon bilan qayta chalish oldingisidan jimroq boshlanishi
            // mumkin — shuning uchun faqat keskin pasayish rad etiladi.)
            let cutoff = db[j..(j + 3).min(n)].iter().copied().fold(f64::MAX, f64::min) < db[j - 1] - 15.0;
            if onset_at[j] && j >= start + s.min_split_frames && !cutoff {
                split_at = Some(j);
                break;
            }
            if (midi[j] - center).abs() > s.tolerance {
                // Barqaror o'zgarishmi: keyingi change_frames kadr ham yangi balandlik atrofida.
                let k_end = (j + s.change_frames).min(n);
                let stable = (j..k_end).all(|k| !midi[k].is_nan() && (midi[k] - midi[j]).abs() <= s.tolerance);
                if stable && k_end - j == s.change_frames {
                    split_at = Some(j);
                    break;
                }
                // yakka chetga chiqish — e'tiborsiz (sirpanish, vibrato cho'qqisi)
                last_voiced = j;
                j += 1;
                continue;
            }
            pitches.push(midi[j]);
            if pitches.len() <= 8 || pitches.len() % 8 == 0 {
                let mut tmp = pitches.clone();
                center = median(&mut tmp);
            }
            last_voiced = j;
            j += 1;
        }
        let end = last_voiced + 1;
        emit(start, end.max(start + 1), &mut pitches, &mut notes);
        i = split_at.unwrap_or(j.max(end));
    }
    notes
}

/// Stereo qism → notalar: mono, 22.05 kHz, pYIN, bo'lish.
pub fn transcribe_stereo(
    left: &[f32],
    right: &[f32],
    rate: u32,
    vocals: bool,
    cancel: &AtomicBool,
) -> Result<Vec<NoteEvent>, String> {
    let p = if vocals { PyinParams::vocals() } else { PyinParams::bass() };
    let s = if vocals { SegmentParams::vocals() } else { SegmentParams::bass() };
    let mono: Vec<f32> = left.iter().zip(right).map(|(a, b)| (a + b) * 0.5).collect();
    let y = crate::transcribe::resample(&mono, rate, p.sr, cancel).ok_or("To'xtatildi")?;
    let track = pyin_parallel(&y, &p, cancel).ok_or("To'xtatildi")?;
    let db = frame_db(&y, &p, track.f0.len());
    let onsets = onset_times(&y, p.sr, s.onset_max_hz, s.onset_min_gap);
    Ok(segment_notes(&track, &db, &onsets, &p, &s))
}

/// Uzun audio uchun: bo'laklarga bo'lib parallel pYIN (har bo'lak 30 s, 2 s ustma-ust,
/// ustma-ust qismning yarmi har tomondan tashlanadi). Viterbi lokal bo'lgani uchun
/// bo'lak chetidan uzoqda natija butun trekdagidek bo'ladi.
pub fn pyin_parallel(y: &[f32], p: &PyinParams, cancel: &AtomicBool) -> Option<PitchTrack> {
    let hop = p.hop();
    let chunk_frames = (30 * p.sr as usize) / hop;
    let olap = (2 * p.sr as usize) / hop;
    let total_frames = 1 + y.len() / hop;
    if total_frames <= chunk_frames + 2 * olap {
        return pyin(y, p, cancel);
    }
    let starts: Vec<usize> = (0..total_frames).step_by(chunk_frames).collect();
    let y = Arc::new(y.to_vec());
    let results: Vec<Option<(usize, PitchTrack)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = starts
            .iter()
            .map(|&f0| {
                let y = y.clone();
                sc.spawn(move || {
                    let a = f0.saturating_sub(olap);
                    let b = (f0 + chunk_frames + olap).min(total_frames);
                    let (sa, sb) = (a * hop, (b * hop).min(y.len()));
                    let tr = pyin(&y[sa..sb], p, cancel)?;
                    Some((f0 - a, tr))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().ok().flatten()).collect()
    });
    let mut out = PitchTrack { f0: vec![], voiced: vec![], voiced_prob: vec![] };
    for (ci, r) in results.into_iter().enumerate() {
        let (skip, tr) = r?;
        let take = if ci + 1 == starts.len() { total_frames - starts[ci] } else { chunk_frames };
        let end = (skip + take).min(tr.f0.len());
        out.f0.extend_from_slice(&tr.f0[skip..end]);
        out.voiced.extend_from_slice(&tr.voiced[skip..end]);
        out.voiced_prob.extend_from_slice(&tr.voiced_prob[skip..end]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freqs: &[(f64, f64)], sr: f64) -> Vec<f32> {
        // (chastota, davomiylik) ketma-ketligi, faza uzluksiz.
        let mut out = Vec::new();
        let mut ph = 0.0f64;
        for &(f, d) in freqs {
            for _ in 0..(d * sr) as usize {
                if f > 0.0 {
                    ph += 2.0 * std::f64::consts::PI * f / sr;
                    out.push((ph.sin() * 0.3 + (2.0 * ph).sin() * 0.1) as f32);
                } else {
                    out.push(0.0);
                }
            }
        }
        out
    }

    /// librosa.pyin bilan solishtirish: `PYIN_DIR=... cargo test --lib -- --ignored --nocapture pyin_real`
    #[test]
    #[ignore]
    fn pyin_real_matches_librosa() {
        let dir = std::path::PathBuf::from(std::env::var("PYIN_DIR").unwrap());
        for (tag, p) in [("vocals", PyinParams::vocals()), ("bass", PyinParams::bass())] {
            let rd = |ext: &str| std::fs::read(dir.join(format!("{tag}_{ext}"))).unwrap();
            let y: Vec<f32> = rd("y.f32").chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let rf0: Vec<f64> = rd("f0.f64").chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
            let rv: Vec<bool> = rd("voiced.u8").iter().map(|v| *v != 0).collect();
            let t = std::time::Instant::now();
            let tr = pyin(&y, &p, &AtomicBool::new(false)).unwrap();
            let el = t.elapsed().as_secs_f32();
            assert_eq!(tr.f0.len(), rf0.len());
            let same_v = tr.voiced.iter().zip(&rv).filter(|(a, b)| a == b).count();
            let both: Vec<f64> = (0..rf0.len())
                .filter(|&i| tr.voiced[i] && rv[i])
                .map(|i| 1200.0 * (tr.f0[i] / rf0[i]).log2().abs())
                .collect();
            let within = both.iter().filter(|c| **c < 1.0).count();
            println!(
                "{tag}: Rust {el:.2} s | ovozli/ovozsiz bir xil {}/{} ({:.2}%) | ikkalasi ovozli {} kadr, 1 sentdan kam farq {} ({:.2}%)",
                same_v,
                rv.len(),
                same_v as f64 / rv.len() as f64 * 100.0,
                both.len(),
                within,
                within as f64 / both.len().max(1) as f64 * 100.0
            );
            assert!(same_v as f64 >= rv.len() as f64 * 0.99);
            assert!(within as f64 >= both.len() as f64 * 0.99);

            // Parallel bo'laklash butun trekdagidek natija beradimi (bu yerda 30 s — bitta bo'lak;
            // shuning uchun 4 marta takrorlangan audioda tekshiramiz).
            let long: Vec<f32> = y.iter().chain(&y).chain(&y).chain(&y).copied().collect();
            let full = pyin(&long, &p, &AtomicBool::new(false)).unwrap();
            let t = std::time::Instant::now();
            let par = pyin_parallel(&long, &p, &AtomicBool::new(false)).unwrap();
            let el_par = t.elapsed().as_secs_f32();
            assert_eq!(full.f0.len(), par.f0.len());
            let agree = (0..full.f0.len())
                .filter(|&i| full.voiced[i] == par.voiced[i] && (!full.voiced[i] || (full.f0[i] - par.f0[i]).abs() < 1e-9))
                .count();
            println!(
                "  parallel ({:.0} s audio, {el_par:.2} s): butun trek bilan bir xil {}/{} kadr",
                long.len() as f32 / 22_050.0,
                agree,
                full.f0.len()
            );
            assert!(agree as f64 >= full.f0.len() as f64 * 0.995);
        }
    }

    /// Asl notalar bilan aniqlik: MIDI dagi bitta kanal render qilingan WAV ga qarshi.
    /// `MIDI_FILE=... MONO_WAV=... MONO_CH=<0..15> MONO_KIND=vocals|bass cargo test --lib -- --ignored --nocapture mono_accuracy`
    #[test]
    #[ignore]
    fn mono_accuracy_against_midi() {
        let wav = std::env::var("MONO_WAV").unwrap();
        let ch: u8 = std::env::var("MONO_CH").unwrap().parse().unwrap();
        let vocals = std::env::var("MONO_KIND").unwrap() == "vocals";
        let cancel = AtomicBool::new(false);
        let (chans, rate) = crate::transcribe::decode_file_channels(std::path::Path::new(&wav), &cancel).unwrap();
        let t = std::time::Instant::now();
        let est = transcribe_stereo(&chans[0], &chans[1], rate, vocals, &cancel).unwrap();
        let dur = chans[0].len() as f64 / rate as f64;
        let seq = crate::midi::parse(&std::fs::read(std::env::var("MIDI_FILE").unwrap()).unwrap(), "gt").unwrap();
        let limit = dur - 1.0;
        let gt: Vec<NoteEvent> = seq
            .events
            .iter()
            .filter(|e| e.channel == ch && e.time < limit)
            .filter_map(|e| match e.kind {
                crate::midi::SeqKind::NoteOn { note, .. } => Some(NoteEvent { onset: e.time, offset: e.time, note, velocity: 64 }),
                _ => None,
            })
            .collect();
        let est: Vec<NoteEvent> = est.into_iter().filter(|n| n.onset < limit).collect();
        println!("{:.0} s audio, {:.1} s da: asl {} nota, topilgan {}", dur, t.elapsed().as_secs_f32(), gt.len(), est.len());
        for tol in [0.05, 0.1] {
            let (p, r, f) = crate::transcribe::note_f1(&gt, &est, tol);
            println!("  onset ±{:.0} ms: precision {p:.3}, recall {r:.3}, F1 {f:.3}", tol * 1000.0);
        }
        // Balandlik to'g'riligi (vaqtdan qat'i nazar): topilgan har notaga eng yaqin asl nota.
        let mut pitch_ok = 0;
        let mut octave = 0;
        for e in &est {
            if let Some(g) = gt.iter().min_by(|a, b| (a.onset - e.onset).abs().total_cmp(&(b.onset - e.onset).abs())) {
                if (g.onset - e.onset).abs() < 0.15 {
                    if g.note == e.note {
                        pitch_ok += 1;
                    } else if g.note.abs_diff(e.note) == 12 {
                        octave += 1;
                    }
                }
            }
        }
        println!("  ±150 ms ichidagi juftlarda: balandlik to'g'ri {pitch_ok}, oktava xato {octave}");

        // Diagnostika: onset siljishi va o'tkazib yuborilgan notalar turi.
        let mut gt_full: Vec<(f64, f64, u8)> = Vec::new(); // (on, off, nota)
        let mut open: std::collections::HashMap<u8, f64> = Default::default();
        for e in seq.events.iter().filter(|e| e.channel == ch) {
            match e.kind {
                crate::midi::SeqKind::NoteOn { note, .. } => {
                    open.insert(note, e.time);
                }
                crate::midi::SeqKind::NoteOff { note } => {
                    if let Some(on) = open.remove(&note) {
                        if on < limit {
                            gt_full.push((on, e.time, note));
                        }
                    }
                }
                _ => {}
            }
        }
        gt_full.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut shifts: Vec<f64> = Vec::new();
        let (mut miss_rep, mut miss_short, mut miss_other) = (0, 0, 0);
        for (gi, g) in gt_full.iter().enumerate() {
            let m = est.iter().filter(|e| e.note == g.2 && (e.onset - g.0).abs() < 0.15).min_by(|a, b| {
                (a.onset - g.0).abs().total_cmp(&(b.onset - g.0).abs())
            });
            match m {
                Some(e) => shifts.push(e.onset - g.0),
                None => {
                    let rep = gi > 0 && gt_full[gi - 1].2 == g.2 && g.0 - gt_full[gi - 1].1 < 0.05;
                    if rep {
                        miss_rep += 1;
                    } else if g.1 - g.0 < 0.08 {
                        miss_short += 1;
                    } else {
                        miss_other += 1;
                    }
                }
            }
        }
        shifts.sort_by(|a, b| a.total_cmp(b));
        let durs: Vec<f64> = gt_full.iter().map(|g| g.1 - g.0).collect();
        let mut ds = durs.clone();
        ds.sort_by(|a, b| a.total_cmp(b));
        if !shifts.is_empty() {
            println!(
                "  onset siljishi (topilgan − asl): mediana {:+.0} ms, 10%..90% {:+.0}..{:+.0} ms",
                shifts[shifts.len() / 2] * 1000.0,
                shifts[shifts.len() / 10] * 1000.0,
                shifts[shifts.len() * 9 / 10] * 1000.0
            );
        }
        println!(
            "  o'tkazib yuborilgan: qayta chalingan bir xil nota {miss_rep}, juda qisqa (<80 ms) {miss_short}, boshqa {miss_other} | asl nota uzunligi mediana {:.0} ms",
            ds.get(ds.len() / 2).copied().unwrap_or(0.0) * 1000.0
        );
    }

    #[test]
    fn beta_cdf_matches_scipy() {
        // scipy.stats.beta.cdf(x, 2, 18) aniq qiymatlari.
        for (x, want) in [(0.1, 0.579_735_021_168_402_6), (0.05, 0.245_292_794_929_384_52), (0.37, 0.998_127_772_328_602_6)] {
            assert!((beta_cdf(x, 2, 18) - want).abs() < 1e-14, "x={x}: {} != {want}", beta_cdf(x, 2, 18));
        }
        assert!((beta_cdf(1.0, 2, 18) - 1.0).abs() < 1e-12);
        assert_eq!(beta_cdf(0.0, 2, 18), 0.0);
    }

    #[test]
    fn tracks_melody_and_segments_notes() {
        // A3 (220) 0.5 s, sukut 0.2 s, C4 (261.63) 0.5 s, E4 (329.63) 0.5 s (legato).
        let sr = 22_050.0;
        let y = sine(&[(220.0, 0.5), (0.0, 0.2), (261.63, 0.5), (329.63, 0.5), (0.0, 0.3)], sr);
        let p = PyinParams::vocals();
        let tr = pyin(&y, &p, &AtomicBool::new(false)).unwrap();
        let db = frame_db(&y, &p, tr.f0.len());
        let sp = SegmentParams::vocals();
        let on = onset_times(&y, p.sr, sp.onset_max_hz, sp.onset_min_gap);
        let notes = segment_notes(&tr, &db, &on, &p, &sp);
        let pitches: Vec<u8> = notes.iter().map(|n| n.note).collect();
        assert_eq!(pitches, vec![57, 60, 64], "{notes:?}");
        assert!((notes[0].onset - 0.0).abs() < 0.06 && (notes[1].onset - 0.7).abs() < 0.06 && (notes[2].onset - 1.2).abs() < 0.08);
    }

    #[test]
    fn repeated_same_note_is_split_by_onsets() {
        // A3 uch marta: har biri 0.3 s, har zarba keskin boshlanib so'nadi (kamon/bo'g'in),
        // orada sukut yo'q — pYIN uchun bitta uzluksiz balandlik.
        let sr = 22_050.0;
        let mut ph = 0.0f64;
        let y: Vec<f32> = (0..(0.9 * sr) as usize)
            .map(|i| {
                let t = (i as f64 / sr) % 0.3;
                let env = (1.0 - (-t / 0.004).exp()) * (0.35 + 0.65 * (-t / 0.08).exp());
                ph += 2.0 * std::f64::consts::PI * 220.0 / sr;
                ((ph.sin() * 0.3 + (2.0 * ph).sin() * 0.15) * env) as f32
            })
            .collect();
        let p = PyinParams::vocals();
        let sp = SegmentParams::vocals();
        let tr = pyin(&y, &p, &AtomicBool::new(false)).unwrap();
        let db = frame_db(&y, &p, tr.f0.len());
        let on = onset_times(&y, p.sr, sp.onset_max_hz, sp.onset_min_gap);
        let notes = segment_notes(&tr, &db, &on, &p, &sp);
        let starts: Vec<f64> = notes.iter().map(|n| (n.onset * 100.0).round() / 100.0).collect();
        assert_eq!(notes.iter().map(|n| n.note).collect::<Vec<_>>(), vec![57, 57, 57], "{notes:?} onsetlar {on:?}");
        assert!((notes[1].onset - 0.3).abs() < 0.03 && (notes[2].onset - 0.6).abs() < 0.03, "{starts:?}");
    }

    #[test]
    fn vibrato_stays_one_note() {
        // A4 ±40 sent vibrato 6 Hz, 1 s — bitta nota bo'lishi kerak.
        let sr = 22_050.0;
        let mut ph = 0.0f64;
        let y: Vec<f32> = (0..sr as usize)
            .map(|i| {
                let t = i as f64 / sr;
                let f = 440.0 * 2f64.powf(0.4 / 12.0 * (2.0 * std::f64::consts::PI * 6.0 * t).sin());
                ph += 2.0 * std::f64::consts::PI * f / sr;
                (ph.sin() * 0.3) as f32
            })
            .collect();
        let p = PyinParams::vocals();
        let tr = pyin(&y, &p, &AtomicBool::new(false)).unwrap();
        let db = frame_db(&y, &p, tr.f0.len());
        let sp = SegmentParams::vocals();
        let on = onset_times(&y, p.sr, sp.onset_max_hz, sp.onset_min_gap);
        let notes = segment_notes(&tr, &db, &on, &p, &sp);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert_eq!(notes[0].note, 69);
    }
}
