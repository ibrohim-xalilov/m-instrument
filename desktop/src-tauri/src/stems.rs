//! Ajratilgan qismlarni (drums, bass, other, vocals) tinglash.
//!
//! Qismlar xotirada (44.1 kHz stereo); audio oqimi ularni dvigatel
//! chastotasiga Hermite interpolyatsiyasi bilan o'tkazib aralashtiradi.
//! Har bir qismning balandligi atomik — interfeys chalish paytida qismlarni
//! yoqib/o'chira oladi (audio thread'da qulf yo'q).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

pub struct StemSet {
    pub name: String,
    pub rate: f32,
    pub len: usize,
    /// separate::SOURCES tartibida; har biri (L, R).
    pub data: Vec<[Vec<f32>; 2]>,
    gains: Vec<AtomicU32>,
    pub position_ms: AtomicU64,
    pub playing: AtomicBool,
}

impl StemSet {
    pub fn new(name: String, rate: f32, data: Vec<[Vec<f32>; 2]>) -> Self {
        let len = data.iter().map(|s| s[0].len().min(s[1].len())).min().unwrap_or(0);
        let gains = data.iter().map(|_| AtomicU32::new(1f32.to_bits())).collect();
        StemSet { name, rate, len, data, gains, position_ms: AtomicU64::new(0), playing: AtomicBool::new(false) }
    }

    pub fn set_gain(&self, i: usize, g: f32) {
        if let Some(a) = self.gains.get(i) {
            a.store(g.clamp(0.0, 2.0).to_bits(), Ordering::Relaxed);
        }
    }

    pub fn gain(&self, i: usize) -> f32 {
        self.gains.get(i).map_or(0.0, |a| f32::from_bits(a.load(Ordering::Relaxed)))
    }

    pub fn duration(&self) -> f64 {
        self.len as f64 / self.rate as f64
    }

    pub fn bytes(&self) -> usize {
        self.data.iter().map(|s| (s[0].len() + s[1].len()) * 4).sum()
    }
}

/// 4 nuqtali Hermite interpolyatsiya.
#[inline]
fn hermite(xm1: f32, x0: f32, x1: f32, x2: f32, t: f32) -> f32 {
    let c = (x1 - xm1) * 0.5;
    let v = x0 - x1;
    let w = c + v;
    let a = w + v + (x2 - x0) * 0.5;
    let b = w + a;
    ((a * t - b) * t + c) * t + x0
}

pub struct StemPlayer {
    set: Arc<StemSet>,
    pos: f64,
    step: f64,
    cur: Vec<f32>,
    smooth: f32,
    frame: u64,
}

impl StemPlayer {
    pub fn new(set: Arc<StemSet>, start_sec: f64, sr: f32) -> Self {
        let n = set.data.len();
        let cur = (0..n).map(|i| set.gain(i)).collect();
        set.playing.store(true, Ordering::Relaxed);
        StemPlayer {
            pos: (start_sec.max(0.0) * set.rate as f64).min(set.len as f64),
            step: set.rate as f64 / sr as f64,
            cur,
            smooth: (-1.0 / (0.01 * sr)).exp(), // ~10 ms
            frame: 0,
            set,
        }
    }

    pub fn stop(&self) {
        self.set.playing.store(false, Ordering::Relaxed);
    }

    /// Keyingi stereo kadr; oxiriga yetganda `None`.
    #[inline]
    pub fn next(&mut self) -> Option<(f32, f32)> {
        let i = self.pos as usize;
        if i + 2 >= self.set.len {
            self.set.position_ms.store((self.set.duration() * 1000.0) as u64, Ordering::Relaxed);
            self.stop();
            return None;
        }
        let t = (self.pos - i as f64) as f32;
        let im1 = i.saturating_sub(1);
        let (mut l, mut r) = (0f32, 0f32);
        for (s, stem) in self.set.data.iter().enumerate() {
            let target = self.set.gain(s);
            let g = &mut self.cur[s];
            *g = target + (*g - target) * self.smooth;
            if *g < 1e-4 && target == 0.0 {
                continue;
            }
            let at = |c: usize| hermite(stem[c][im1], stem[c][i], stem[c][i + 1], stem[c][i + 2], t);
            l += at(0) * *g;
            r += at(1) * *g;
        }
        self.pos += self.step;
        self.frame += 1;
        if self.frame % 512 == 0 {
            self.set
                .position_ms
                .store((self.pos / self.set.rate as f64 * 1000.0) as u64, Ordering::Relaxed);
        }
        Some((l, r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutes_and_resamples() {
        // 2 ta qism: 1-si doimiy 0.5, 2-si doimiy 0.25 (44.1 kHz, 1 s).
        let n = 44_100;
        let set = Arc::new(StemSet::new(
            "t".into(),
            44_100.0,
            vec![[vec![0.5; n], vec![0.5; n]], [vec![0.25; n], vec![0.25; n]]],
        ));
        let mut p = StemPlayer::new(set.clone(), 0.0, 48_000.0);
        let (l, _) = p.next().unwrap();
        assert!((l - 0.75).abs() < 1e-6);
        set.set_gain(0, 0.0);
        for _ in 0..4800 {
            p.next();
        }
        let (l, r) = p.next().unwrap();
        assert!((l - 0.25).abs() < 1e-3 && (r - 0.25).abs() < 1e-3, "{l}");
        // 44.1 → 48 kHz: 1 s ≈ 48000 kadr, keyin tugaydi.
        let mut frames = 4802;
        while p.next().is_some() {
            frames += 1;
        }
        assert!((47_990..=48_000).contains(&frames), "{frames}");
        assert!(!set.playing.load(Ordering::Relaxed));
    }
}
