//! Pianinoning fizik (modal) modeli.
//!
//! Haqiqiy pianino tori qanday tebransa, shunga yaqin qilib hosil qilamiz:
//! - Obertonlar (partial) aniq karrali emas: f_k = k·f0·√(1 + B·k²) —
//!   tor qattiqligi tufayli "inharmoniklik". Pianino rangining asosiy siri.
//! - Har bir obertonni ikkita biroz farqli sozlangan "tor" chaladi: biri tez
//!   so'nadi (zarba ovozi), ikkinchisi uzoq yangraydi (aftersound). Ular
//!   orasidagi farq jonli tebranish (beating) beradi.
//! - Bolg'acha torni 1/7 nuqtasidan uradi va yumshoq kigiz bilan uradi:
//!   bu obertonlar balandligini belgilaydi. Kuchli zarba — yorqinroq ovoz.
//! - Yuqori obertonlar tezroq so'nadi: ovoz avval yorqin, keyin yumshaydi.
//! - Damper: klavish qo'yib yuborilganda tor tinchitiladi (eng yuqori
//!   notalarda haqiqiy pianinodagidek damper yo'q).

use std::f32::consts::PI;

pub const MAX_PARTIALS: usize = 40;
const MAX_OSC: usize = MAX_PARTIALS * 2;
/// Bu notadan yuqorida damper yo'q (taxminan G6 dan yuqori).
const NO_DAMPER_FROM: u8 = 91;
const CHECK_EVERY: u32 = 64;

#[derive(Clone, Copy, Debug)]
pub struct PianoParams {
    /// 0..1 — bolg'acha qattiqligi (tembr yorqinligi).
    pub brightness: f32,
    /// So'nish vaqtiga ko'paytiruvchi (0.25..4).
    pub decay: f32,
    /// 0..1 — torlar orasidagi sozlash farqi (beating).
    pub detune: f32,
    /// 0..1 — bolg'acha zarbasi shovqini.
    pub hammer: f32,
}

impl Default for PianoParams {
    fn default() -> Self {
        PianoParams { brightness: 0.5, decay: 1.0, detune: 0.5, hammer: 0.5 }
    }
}

/// "Magic circle" ossillyator: har namunada 2 ta ko'paytirish, amplitudasi
/// barqaror, sin() chaqirilmaydi — ko'p obertonli model uchun juda arzon.
#[derive(Clone, Copy, Default)]
struct Osc {
    x: f32,
    y: f32,
    e: f32,
    decay: f32,
}

impl Osc {
    fn new(freq: f32, amp: f32, t60: f32, sr: f32) -> Self {
        Osc {
            x: amp,
            y: 0.0,
            e: 2.0 * (PI * freq / sr).sin(),
            decay: t60_coef(t60, sr),
        }
    }
}

fn t60_coef(seconds: f32, sr: f32) -> f32 {
    (-6.9 / (seconds.max(0.005) * sr)).exp()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Idle,
    /// Klavish bosib turilibdi.
    Held,
    /// Klavish qo'yib yuborilgan, lekin pedal bosilgan.
    Pedaled,
    /// Damper tushgan (yoki tez o'chirilyapti).
    Released,
}

#[derive(Clone, Copy)]
pub struct PianoVoice {
    pub note: u8,
    pub state: State,
    pub started: u64,
    osc: [Osc; MAX_OSC],
    count: usize,
    pan_l: f32,
    pan_r: f32,
    // Bolg'acha shovqini.
    noise_amp: f32,
    noise_decay: f32,
    noise_lp: f32,
    noise_z: f32,
    rng: u32,
    check: u32,
    /// Oxirgi tekshiruvdagi energiya (ovoz almashtirishda eng jimini topish uchun).
    pub energy: f32,
}

/// Nota raqamidan barqaror "tasodifiy" son (0..1): har bir nota o'ziga xos
/// sozlanadi, lekin har gal bir xil.
fn hash01(n: u32) -> f32 {
    let mut x = n.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    (x & 0xFFFF) as f32 / 65535.0
}

impl PianoVoice {
    pub const IDLE: PianoVoice = PianoVoice {
        note: 0,
        state: State::Idle,
        started: 0,
        osc: [Osc { x: 0.0, y: 0.0, e: 0.0, decay: 0.0 }; MAX_OSC],
        count: 0,
        pan_l: 0.0,
        pan_r: 0.0,
        noise_amp: 0.0,
        noise_decay: 0.0,
        noise_lp: 0.0,
        noise_z: 0.0,
        rng: 1,
        check: 0,
        energy: 0.0,
    };

    pub fn is_active(&self) -> bool {
        self.state != State::Idle
    }

    pub fn strike(&mut self, note: u8, velocity: f32, p: &PianoParams, sr: f32, clock: u64) {
        let n = note as f32;
        let vel = velocity.clamp(0.02, 1.0);
        let f0 = 440.0 * 2f32.powf((n - 69.0) / 12.0);

        // Inharmoniklik: bassda kichik, yuqori registrda katta.
        let b = 7e-5 * (0.045 * (n - 21.0)).exp();
        // Asosiy tonning "aftersound" so'nish vaqti (T60): bass ~50 s,
        // o'rta C ~13 s, eng yuqori ~2.5 s. Zarba qismi bundan 4 marta tezroq.
        let t60_1 = 50.0 * 2f32.powf(-(n - 21.0) / 20.0) * p.decay;
        // Bolg'acha spektri: kuchliroq zarba va qattiqroq kigiz — yuqoriroq kesish.
        let hammer_fc = (900.0 + 7000.0 * vel * vel) * (0.35 + 1.3 * p.brightness);
        let strike_pos = 1.0 / 7.3;
        // Torlar orasidagi farq: 0..~2.5 sent, har nota uchun o'ziga xos.
        let cents = (0.3 + 2.2 * hash01(note as u32)) * p.detune;
        let ratio = 2f32.powf(cents / 2400.0);
        let max_f = (0.45 * sr).min(18_000.0);

        // Avval normalizatsiya: hamma notalar taxminan bir xil balandlikda.
        let mut norm = 0.0f32;
        let mut amps = [0.0f32; MAX_PARTIALS];
        let mut freqs = [0.0f32; MAX_PARTIALS];
        let mut partials = 0;
        for k in 1..=MAX_PARTIALS {
            let kf = k as f32;
            let fk = kf * f0 * (1.0 + b * kf * kf).sqrt();
            if fk * ratio > max_f {
                break;
            }
            let base = (PI * kf * strike_pos).sin().abs() / kf.powf(0.7);
            norm += base * base;
            let hammer = 1.0 / (1.0 + (fk / hammer_fc).powi(2));
            amps[k - 1] = base * hammer;
            freqs[k - 1] = fk;
            partials = k;
        }
        let loud = vel.powf(1.6) * 0.32 / norm.sqrt().max(1e-6);

        let mut c = 0;
        for k in 0..partials {
            let kf = (k + 1) as f32;
            let fk = freqs[k];
            let a = amps[k] * loud;
            let t60 = t60_1 / (1.0 + 0.12 * (kf - 1.0) + (fk / 2500.0).powi(2));
            // Zarba (tez so'nadigan) + aftersound (uzoq yangraydigan).
            self.osc[c] = Osc::new(fk / ratio, a * 0.7, t60 * 0.25, sr);
            self.osc[c + 1] = Osc::new(fk * ratio, a * 0.3, t60, sr);
            c += 2;
        }
        self.count = c;

        // Past notalar chapda, balandlari o'ngda (pianinochi eshitganidek).
        let pan = ((n - 21.0) / 87.0).clamp(0.0, 1.0) * 1.2 - 0.6;
        let angle = (pan + 1.0) * PI / 4.0;
        self.pan_l = angle.cos() * std::f32::consts::SQRT_2;
        self.pan_r = angle.sin() * std::f32::consts::SQRT_2;

        self.noise_amp = 0.05 * p.hammer * vel * vel;
        self.noise_decay = t60_coef(0.025, sr);
        let noise_fc = (1500.0 + 5000.0 * vel) * (0.5 + p.brightness);
        self.noise_lp = 1.0 - (-2.0 * PI * noise_fc / sr).exp();
        self.noise_z = 0.0;
        self.rng = 0x1234_5678 ^ (clock as u32).wrapping_mul(747_796_405) ^ note as u32;

        self.note = note;
        self.state = State::Held;
        self.started = clock;
        self.check = 0;
        self.energy = 1.0;
    }

    /// Damperni tushiradi (eng yuqori notalarda damper yo'q).
    pub fn damp(&mut self, sr: f32) {
        self.state = State::Released;
        if self.note >= NO_DAMPER_FROM {
            return;
        }
        // Kigiz damper: bassda biroz sekinroq tinchitadi.
        let t = 0.35 - 0.22 * ((self.note as f32 - 21.0) / 70.0).clamp(0.0, 1.0);
        let d = t60_coef(t, sr);
        for o in &mut self.osc[..self.count] {
            o.decay = o.decay.min(d);
        }
    }

    /// Juda tez o'chirish (ovoz boshqa notaga kerak bo'lganda) — chirsillamasdan.
    pub fn kill(&mut self, sr: f32) {
        self.state = State::Released;
        let d = t60_coef(0.03, sr);
        for o in &mut self.osc[..self.count] {
            o.decay = o.decay.min(d);
        }
        self.noise_amp = 0.0;
    }

    #[inline]
    pub fn next(&mut self) -> (f32, f32) {
        let mut s = 0.0;
        for o in &mut self.osc[..self.count] {
            o.x -= o.e * o.y;
            o.y += o.e * o.x;
            o.x *= o.decay;
            o.y *= o.decay;
            s += o.y;
        }

        if self.noise_amp > 1e-6 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            let white = (self.rng as f32 / u32::MAX as f32) * 2.0 - 1.0;
            self.noise_z += self.noise_lp * (white - self.noise_z);
            s += self.noise_z * self.noise_amp;
            self.noise_amp *= self.noise_decay;
        }

        self.check += 1;
        if self.check >= CHECK_EVERY {
            self.check = 0;
            self.housekeeping();
        }
        (s * self.pan_l, s * self.pan_r)
    }

    /// Jim bo'lib qolgan obertonlarni o'chiradi va ovoz tugaganini aniqlaydi.
    fn housekeeping(&mut self) {
        while self.count > 0 {
            let o = &self.osc[self.count - 1];
            if o.x * o.x + o.y * o.y < 1e-11 {
                self.count -= 1;
            } else {
                break;
            }
        }
        let mut e = 0.0;
        for o in &self.osc[..self.count] {
            e += o.x * o.x + o.y * o.y;
        }
        self.energy = e;
        if e < 1e-9 && self.noise_amp < 1e-6 {
            *self = PianoVoice { rng: self.rng, ..PianoVoice::IDLE };
        }
    }

    #[cfg(test)]
    pub fn partial_count(&self) -> usize {
        self.count / 2
    }
}

