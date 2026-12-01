//! Namuna (sample) asosidagi cholg'ular: haqiqiy cholg'udan yozib olingan
//! ovozlarni chaladi (Salamander royali, VSCO torlari). Xaritalash SFZ
//! fayldan olinadi (sfz.rs).
//!
//! Hamma namunalar xotiraga oldindan yuklanadi; audio oqimida faqat
//! o'qish bor — disk, xotira ajratish yoki qulf yo'q.

use std::sync::Arc;

/// Ovoz klaviatura / tanlangan asbobdan kelgan (MIDI kanalga tegishli emas).
pub const LIVE: u8 = 255;

/// Bitta SFZ "region": qaysi klavish va kuchda qaysi namuna chalinadi.
pub struct Region {
    pub lo: u8,
    pub hi: u8,
    pub vel_lo: u8,
    pub vel_hi: u8,
    /// Namunaning asl notasi.
    pub root: u8,
    /// Stereo, ketma-ket (L, R, L, R, ...), 16-bit.
    pub data: Arc<[i16]>,
    /// `volume` (dB) dan olingan chiziqli ko'paytiruvchi.
    pub gain: f32,
    /// `amp_veltrack` (0..1): kuch ovoz balandligiga qanchalik ta'sir qiladi.
    pub veltrack: f32,
    /// `pitch_keytrack` (0..1): 0 — balandlik surilmaydi.
    pub keytrack: f32,
    /// `ampeg_release` (s): klavish qo'yib yuborilgandan keyin so'nish.
    pub release: f32,
    /// `rt_decay` (dB/s): release ovozi klavish qancha ushlangan bo'lsa,
    /// shuncha jimroq.
    pub rt_decay: f32,
    /// `tune` (sent): namunaning sozlash tuzatmasi.
    pub tune: f32,
    /// Tasodifiy round-robin oralig'i (`lorand..hirand`).
    pub lorand: f32,
    pub hirand: f32,
    /// Ketma-ket round-robin (`seq_length`, `seq_position`).
    pub seq_length: u8,
    pub seq_position: u8,
    /// Cho'ziladigan namunada loop (kadrlar): nota ushlab turilganda
    /// shu oraliq takrorlanadi (sfz::bake_loop).
    pub loop_range: Option<(usize, usize)>,
}

impl Region {
    fn covers(&self, note: u8) -> bool {
        note >= self.lo && note <= self.hi
    }

    fn vel_distance(&self, vel: u8) -> u8 {
        if vel < self.vel_lo {
            self.vel_lo - vel
        } else {
            vel.saturating_sub(self.vel_hi)
        }
    }
}

pub struct SampleBank {
    pub sample_rate: f32,
    /// Oddiy (klavish bosilganda) regionlar.
    pub notes: Vec<Region>,
    /// `trigger=release`: klavish qo'yib yuborilganda chalinadiganlar.
    pub release: Vec<Region>,
    /// Butun bank uchun balandlik tuzatmasi (cholg'ular orasidagi muvozanat).
    pub trim: f32,
}

/// Round-robin tanlovi uchun: tasodifiy son (0..1) va ketma-ketlik hisoblagichi.
#[derive(Clone, Copy, Default)]
pub struct Pick {
    pub rand: f32,
    pub seq: u32,
}

impl SampleBank {
    pub fn bytes(&self) -> usize {
        self.notes
            .iter()
            .chain(self.release.iter())
            .map(|r| r.data.len() * 2)
            .sum()
    }

    /// Bankning taxminiy balandligi (muvozanat uchun): eng baland kuch
    /// qatlamidagi namunalarning `window` (soniyalar) oralig'idagi RMS ×
    /// region `volume`, medianasi. Ikki bankni solishtirganda oyna bir xil
    /// bo'lishi kerak: cho'ziladigan ovoz uchun 0.1–1.1 s, pizzicato kabi tez
    /// so'nadigan uchun zarbaning o'zi (0.02–0.32 s).
    pub fn reference_level(&self, window: (f32, f32)) -> f32 {
        let top = self.notes.iter().map(|r| r.vel_hi).max().unwrap_or(127);
        let sr = self.sample_rate;
        let mut levels: Vec<f32> = self
            .notes
            .iter()
            .filter(|r| r.vel_hi == top)
            .filter_map(|r| {
                let frames = r.data.len() / 2;
                let (a, b) = (((window.0 * sr) as usize).min(frames), ((window.1 * sr) as usize).min(frames));
                if b <= a {
                    return None;
                }
                let sum: f64 = r.data[a * 2..b * 2].iter().map(|s| (*s as f64 / 32768.0).powi(2)).sum();
                Some((sum / ((b - a) * 2) as f64).sqrt() as f32 * r.gain)
            })
            .collect();
        if levels.is_empty() {
            return 0.0;
        }
        levels.sort_by(|a, b| a.total_cmp(b));
        levels[levels.len() / 2]
    }

    /// Nota uchun region:
    /// 1) klavish — nota o'zi, u qoplanmagan bo'lsa ±12 yarim ton ichidagi eng
    ///    yaqin qoplangan klavish (namuna balandlikka suriladi);
    /// 2) kuch — mos qatlam, bo'lmasa eng yaqini;
    /// 3) round-robin — `seq_*` va `lorand/hirand` bo'yicha variant.
    /// Xotira ajratmaydi (audio oqimida chaqiriladi).
    pub fn find(regions: &[Region], note: u8, vel: u8, pick: Pick) -> Option<usize> {
        let key = if regions.iter().any(|r| r.covers(note)) {
            note
        } else {
            let mut best: Option<(u8, u8)> = None; // (masofa, klavish)
            for r in regions {
                let k = if note < r.lo { r.lo } else { r.hi };
                let d = k.abs_diff(note);
                if best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, k));
                }
            }
            match best {
                Some((d, k)) if d <= 12 => k,
                _ => return None,
            }
        };
        let target = regions.iter().filter(|r| r.covers(key)).map(|r| r.vel_distance(vel)).min()?;
        let layer = |r: &Region| r.covers(key) && r.vel_distance(vel) == target;
        let seq_ok = |r: &Region| r.seq_length <= 1 || pick.seq % r.seq_length as u32 + 1 == r.seq_position as u32;
        let rand_ok = |r: &Region| pick.rand >= r.lorand && pick.rand < r.hirand;
        let first = |f: &dyn Fn(&Region) -> bool| regions.iter().position(|r| layer(r) && f(r));
        first(&|r| seq_ok(r) && rand_ok(r))
            .or_else(|| first(&seq_ok))
            .or_else(|| first(&rand_ok))
            .or_else(|| first(&|_| true))
    }

    /// Release regionlari ko'pincha faqat ma'lum kuchdan yuqorida chalinadi
    /// (masalan, torlar rezonansi `lovel=45`) — bu yerda yaqinini olmaymiz.
    fn find_all_release(&self, note: u8, vel: u8, out: &mut [usize; 4]) -> usize {
        let mut n = 0;
        for (i, r) in self.release.iter().enumerate() {
            if r.covers(note) && vel >= r.vel_lo && vel <= r.vel_hi && n < out.len() {
                out[n] = i;
                n += 1;
            }
        }
        n
    }
}

/// SFZ standarti: kuch egri chizig'i v², `amp_veltrack` foizda.
/// 127 da 0 dB, `veltrack = 1` da 1 da ~ -84 dB.
fn velocity_gain(vel: u8, veltrack: f32) -> f32 {
    let v = (vel.max(1) as f32 / 127.0).powi(2);
    // dB = 20·log10(v) · veltrack  →  gain = v^veltrack
    v.powf(veltrack)
}

pub fn to_midi_velocity(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 126.0 + 1.0).round() as u8
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Idle,
    Held,
    Pedaled,
    Released,
}

#[derive(Clone, Copy)]
pub struct SamplerVoice {
    pub note: u8,
    pub state: State,
    /// Qaysi bank: 0 — Grand (Salamander), 1.. — torli cholg'ular.
    pub bank: u8,
    /// MIDI kanal (0..15) yoki `LIVE`.
    pub chan: u8,
    /// `true` — bu release ovozi (torlar rezonansi / bolg'acha shovqini).
    is_release: bool,
    region: usize,
    pos: f64,
    step: f64,
    gain: f32,
    env: f32,
    env_coef: f32,
    /// Stereo joylashuv (kanalning CC10 pan qiymati).
    gl: f32,
    gr: f32,
    /// Nota ushlab turilibdi — loop oralig'i takrorlanadi.
    looping: bool,
}

fn t60_coef(seconds: f32, sr: f32) -> f32 {
    (-6.9 / (seconds.max(0.005) * sr)).exp()
}

/// 4 nuqtali Hermite interpolyatsiya — chiziqlidan tozaroq, juda arzon.
#[inline]
fn hermite(xm1: f32, x0: f32, x1: f32, x2: f32, t: f32) -> f32 {
    let c = (x1 - xm1) * 0.5;
    let v = x0 - x1;
    let w = c + v;
    let a = w + v + (x2 - x0) * 0.5;
    let b = w + a;
    ((a * t - b) * t + c) * t + x0
}

fn pitch_step(r: &Region, note: u8, bank_rate: f32, sr: f32) -> f64 {
    let semis = (note as f64 - r.root as f64) * r.keytrack as f64 + r.tune as f64 / 100.0;
    2f64.powf(semis / 12.0) * bank_rate as f64 / sr as f64
}

/// Teng quvvatli stereo joylashuv: 0 — chap, 0.5 — markaz, 1 — o'ng.
/// Markazda (1, 1) — stereo namuna o'zgarmaydi.
pub fn pan_gains(pan: f32) -> (f32, f32) {
    let a = pan.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
    (a.cos() * std::f32::consts::SQRT_2, a.sin() * std::f32::consts::SQRT_2)
}

impl SamplerVoice {
    pub const IDLE: SamplerVoice = SamplerVoice {
        note: 0,
        state: State::Idle,
        bank: 0,
        chan: LIVE,
        is_release: false,
        region: 0,
        pos: 0.0,
        step: 0.0,
        gain: 0.0,
        env: 0.0,
        env_coef: 1.0,
        gl: 1.0,
        gr: 1.0,
        looping: false,
    };

    pub fn is_active(&self) -> bool {
        self.state != State::Idle
    }

    pub fn is_release_noise(&self) -> bool {
        self.is_release
    }

    /// Hozirgi taxminiy balandlik (gain × envelope) — eng jim ovozni topish uchun.
    pub fn level(&self) -> f32 {
        if self.is_active() { self.gain * self.env } else { 0.0 }
    }

    /// Notani boshlaydi. Bankda mos namuna bo'lmasa `false`.
    /// `gain` — qo'shimcha ko'paytiruvchi (kanal balandligi, CC7/CC11).
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &mut self,
        bank: &SampleBank,
        bank_idx: u8,
        chan: u8,
        note: u8,
        velocity: f32,
        sr: f32,
        pick: Pick,
        gain: f32,
        pan: (f32, f32),
    ) -> bool {
        let vel = to_midi_velocity(velocity);
        let Some(ri) = SampleBank::find(&bank.notes, note, vel, pick) else {
            return false;
        };
        let r = &bank.notes[ri];
        *self = SamplerVoice {
            note,
            state: State::Held,
            bank: bank_idx,
            chan,
            is_release: false,
            region: ri,
            pos: 0.0,
            step: pitch_step(r, note, bank.sample_rate, sr),
            gain: r.gain * velocity_gain(vel, r.veltrack) * bank.trim * gain,
            env: 1.0,
            env_coef: 1.0,
            gl: pan.0,
            gr: pan.1,
            looping: r.loop_range.is_some(),
        };
        true
    }

    /// Shu nota va kuch uchun release regionlari (4 tagacha).
    pub fn release_regions(bank: &SampleBank, note: u8, velocity: f32, out: &mut [usize; 4]) -> usize {
        bank.find_all_release(note, to_midi_velocity(velocity), out)
    }

    /// Release ovozini boshlaydi (faqat Grand). `held_secs` — klavish qancha
    /// ushlab turilgani: `rt_decay` bo'yicha shuncha jimroq chalinadi.
    pub fn start_release(&mut self, bank: &SampleBank, region: usize, note: u8, velocity: f32, held_secs: f32, sr: f32) {
        let r = &bank.release[region];
        let vel = to_midi_velocity(velocity);
        let decay_db = r.rt_decay * held_secs;
        *self = SamplerVoice {
            note,
            state: State::Released,
            is_release: true,
            region,
            step: pitch_step(r, note, bank.sample_rate, sr),
            gain: r.gain * velocity_gain(vel, r.veltrack) * 10f32.powf(-decay_db / 20.0) * bank.trim,
            env: 1.0,
            ..SamplerVoice::IDLE
        };
    }

    /// Damper tushdi / kamon to'xtadi: SFZ dagi `ampeg_release` vaqtida so'nadi.
    pub fn damp(&mut self, bank: &SampleBank, sr: f32) {
        self.state = State::Released;
        self.looping = false;
        if self.is_release {
            return;
        }
        if let Some(r) = bank.notes.get(self.region) {
            self.env_coef = self.env_coef.min(t60_coef(r.release, sr));
        }
    }

    pub fn kill(&mut self, sr: f32) {
        self.state = State::Released;
        self.looping = false;
        self.env_coef = self.env_coef.min(t60_coef(0.03, sr));
    }

    #[inline]
    pub fn next(&mut self, bank: &SampleBank) -> (f32, f32) {
        let regions = if self.is_release { &bank.release } else { &bank.notes };
        let Some(r) = regions.get(self.region) else {
            self.state = State::Idle;
            return (0.0, 0.0);
        };
        if self.looping {
            if let Some((s, e)) = r.loop_range {
                if self.pos >= e as f64 {
                    self.pos -= (e - s) as f64;
                }
            }
        }
        let d = &r.data;
        let frames = d.len() / 2;
        let i = self.pos as usize;
        if i + 2 >= frames || self.env < 1e-4 {
            self.state = State::Idle;
            return (0.0, 0.0);
        }
        let t = (self.pos - i as f64) as f32;
        let at = |k: usize, ch: usize| d[k * 2 + ch] as f32;
        let im1 = i.saturating_sub(1);
        let l = hermite(at(im1, 0), at(i, 0), at(i + 1, 0), at(i + 2, 0), t);
        let rr = hermite(at(im1, 1), at(i, 1), at(i + 1, 1), at(i + 2, 1), t);

        self.pos += self.step;
        let g = self.gain * self.env * (1.0 / 32768.0);
        self.env *= self.env_coef;
        (l * g * self.gl, rr * g * self.gr)
    }
}
