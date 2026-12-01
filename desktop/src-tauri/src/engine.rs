//! M-Instrument sintez dvigateli.
//!
//! Hamma narsa audio oqimida (real-time thread) ishlaydi: bu yerda
//! xotira ajratish, qulf (mutex) yoki bloklovchi chaqiruvlar yo'q.

use std::f32::consts::PI;
use std::sync::Arc;

use crate::midi::{SeqKind, Sequence};
use crate::piano::{PianoParams, PianoVoice, State as PianoState};
use crate::reverb::Reverb;
use crate::orchestra::{self, StringSet};
use crate::sampler::{pan_gains, Pick, SampleBank, SamplerVoice, State as SamplerState, LIVE};

const MAX_VOICES: usize = 16;
const MAX_PIANO_VOICES: usize = 24;
/// Tez asarlarda har nota bir nechta ovoz band qiladi (nota, ~1 s so'nish,
/// torlar rezonansi, bolg'acha shovqini) — 48 ta yetmaydi (MIDI render testida
/// 4675 notadan 4371 tasida ovoz olib qo'yilgan edi).
const MAX_SAMPLER_VOICES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instrument {
    Synth,
    /// Fizik model (piano.rs).
    Piano,
    /// Yozib olingan namunalar (sampler.rs, Salamander).
    Grand,
}

impl Instrument {
    fn from_index(v: f32) -> Self {
        match v.round() as i32 {
            0 => Instrument::Synth,
            2 => Instrument::Grand,
            _ => Instrument::Piano,
        }
    }
}
/// Envelope "jim" deb hisoblanadigan daraja (~ -80 dB).
const SILENCE: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waveform {
    Sine,
    Square,
    Saw,
    Triangle,
}

impl Waveform {
    pub fn from_index(i: u32) -> Self {
        match i {
            1 => Waveform::Square,
            2 => Waveform::Saw,
            3 => Waveform::Triangle,
            _ => Waveform::Sine,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Param {
    Instrument,
    Waveform,
    Attack,
    Decay,
    Sustain,
    Release,
    Cutoff,
    Resonance,
    Volume,
    Room,
    Brightness,
    PianoDecay,
    Detune,
    Hammer,
}

impl Param {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "instrument" => Param::Instrument,
            "waveform" => Param::Waveform,
            "attack" => Param::Attack,
            "decay" => Param::Decay,
            "sustain" => Param::Sustain,
            "release" => Param::Release,
            "cutoff" => Param::Cutoff,
            "resonance" => Param::Resonance,
            "volume" => Param::Volume,
            "room" => Param::Room,
            "brightness" => Param::Brightness,
            "piano_decay" => Param::PianoDecay,
            "detune" => Param::Detune,
            "hammer" => Param::Hammer,
            _ => return None,
        })
    }
}

pub enum Command {
    NoteOn { note: u8, velocity: f32 },
    NoteOff { note: u8 },
    AllNotesOff,
    Pedal(bool),
    Set(Param, f32),
    /// Namunalar banki tayyor bo'ldi (fonda yuklangan).
    LoadBank(Arc<SampleBank>),
    /// Torli cholg'ular (VSCO) tayyor bo'ldi.
    LoadStrings(Arc<StringSet>),
    /// Ajratilgan qismlarni berilgan soniyadan chalish.
    StemsPlay(Arc<crate::stems::StemSet>, f64),
    StemsStop,
    /// MIDI ketma-ketlikni boshidan chalish.
    Play(Arc<Sequence>),
    /// Chalishni to'xtatish (barcha notalar o'chadi).
    Stop,
}

/// Audio oqimi ichidagi MIDI pleyer: hodisalar namuna aniqligida beriladi.
struct Player {
    seq: Arc<Sequence>,
    next: usize,
    start: u64,
    /// Qaysi (kanal, nota) hozir chalinmoqda — bit = nota.
    sounding: [u128; 16],
    /// Har bir notani nechta kanal chalyapti (unison: Violini I va II bir xil
    /// notani chalsa, biri qo'yib yuborganda ikkinchisi o'chib qolmasin).
    /// Faqat tanlangan asbobga yo'naltirilgan kanallar uchun.
    holders: [u8; 128],
    /// Qaysi (kanal, nota) torli cholg'uda chalinyapti — NoteOff qayerga
    /// borishini bilish uchun (program nota o'rtasida o'zgarsa ham).
    strung: [u128; 16],
    /// Kanal holati: GM program, CC7 balandlik, CC11 ifoda, CC10 joy.
    program: [u8; 16],
    volume: [u8; 16],
    expression: [u8; 16],
    pan: [u8; 16],
}

impl Player {
    fn new(seq: Arc<Sequence>, start: u64) -> Self {
        Player {
            seq,
            next: 0,
            start,
            sounding: [0; 16],
            holders: [0; 128],
            strung: [0; 16],
            program: [0; 16],
            volume: [100; 16],
            expression: [127; 16],
            pan: [64; 16],
        }
    }

    /// Kanal balandligi: GM egri chizig'i (qiymat²). CC7 = 100 (standart) → 1.0.
    fn channel_gain(&self, ch: usize) -> f32 {
        let v = self.volume[ch] as f32 / 100.0;
        let e = self.expression[ch] as f32 / 127.0;
        (v * v * e * e).min(2.0)
    }
}

/// Pleyer hodisasini bajarish (pleyer qarzini bo'shatgandan keyin).
enum Action {
    Live(Command),
    StringOn { bank: usize, ch: u8, note: u8, velocity: f32, gain: f32, pan: (f32, f32) },
    StringOff { ch: u8, note: u8 },
    /// GM 10-kanal: bir martalik zarba (NoteOff kutilmaydi).
    DrumHit { note: u8, velocity: f32, gain: f32, pan: (f32, f32) },
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Clone, Copy)]
struct Voice {
    note: u8,
    velocity: f32,
    phase: f32,
    phase_inc: f32,
    stage: Stage,
    level: f32,
    /// Qachon yoqilgani (eng eskisini almashtirish uchun).
    started: u64,
}

impl Voice {
    const IDLE: Voice = Voice {
        note: 0,
        velocity: 0.0,
        phase: 0.0,
        phase_inc: 0.0,
        stage: Stage::Idle,
        level: 0.0,
        started: 0,
    };

    fn is_active(&self) -> bool {
        self.stage != Stage::Idle
    }

    fn is_held(&self) -> bool {
        matches!(self.stage, Stage::Attack | Stage::Decay | Stage::Sustain)
    }
}

/// ADSR uchun oldindan hisoblangan koeffitsientlar.
struct Envelope {
    attack_step: f32,
    decay_coef: f32,
    sustain: f32,
    release_coef: f32,
}

/// Exponensial so'nish koeffitsienti: `seconds` ichida ~ -60 dB ga tushadi.
/// Ovozning banki: 0 — Grand, 1.. — torli cholg'ular.
#[inline]
fn bank_of<'a>(grand: Option<&'a SampleBank>, strings: Option<&'a StringSet>, idx: u8) -> Option<&'a SampleBank> {
    if idx == 0 {
        grand
    } else if idx == orchestra::DRUM_BANK {
        strings.and_then(|s| s.drums.as_deref())
    } else {
        strings.and_then(|s| s.get(idx as usize - 1))
    }
}

fn exp_coef(seconds: f32, sr: f32) -> f32 {
    (-6.9 / (seconds.max(0.001) * sr)).exp()
}

/// PolyBLEP: saw/square to'lqinlaridagi keskin sakrashlarni yumshatib,
/// "aliasing" (qo'shimcha metall shovqin) ni kamaytiradi.
fn poly_blep(t: f32, dt: f32) -> f32 {
    if t < dt {
        let t = t / dt;
        t + t - t * t - 1.0
    } else if t > 1.0 - dt {
        let t = (t - 1.0) / dt;
        t * t + t + t + 1.0
    } else {
        0.0
    }
}

pub struct Engine {
    sr: f32,
    voices: [Voice; MAX_VOICES],
    clock: u64,

    instrument: Instrument,
    bank: Option<Arc<SampleBank>>,
    strings: Option<Arc<StringSet>>,
    sampler: [SamplerVoice; MAX_SAMPLER_VOICES],
    /// Round-robin: tasodifiy sonlar va har bank uchun ketma-ketlik hisoblagichi.
    rng: u32,
    seq_counter: [u32; 12],
    /// Har bir notaning oxirgi kuchi (damper ovozi balandligi uchun).
    last_velocity: [f32; 128],
    /// Har bir nota qachon bosilgani (namunalarda), release ovozi uchun.
    note_on_time: [u64; 128],
    /// Hosil qilingan kadrlar soni (vaqt o'lchovi).
    time: u64,
    player: Option<Player>,
    stems: Option<crate::stems::StemPlayer>,
    /// Bo'sh ovoz qolmay, hali yangrayotgan ovoz olib qo'yilgan holatlar soni.
    pub sampler_steals: u64,
    /// Shulardan eshitiladigan darajada (> -40 dB) bo'lganlari.
    pub sampler_loud_steals: u64,
    piano: [PianoVoice; MAX_PIANO_VOICES],
    piano_params: PianoParams,
    pedal: bool,
    reverb: Reverb,
    room_target: f32,
    room: f32,

    waveform: Waveform,
    attack: f32,
    decay: f32,
    release: f32,
    env: Envelope,

    // Parametr silliqlash (keskin o'zgarishda "chirsillash" bo'lmasligi uchun).
    volume_target: f32,
    volume: f32,
    cutoff_target: f32,
    cutoff: f32,
    resonance: f32,
    smooth_coef: f32,

    // Master lowpass filtr (TPT state-variable filter).
    ic1: f32,
    ic2: f32,
}

impl Engine {
    pub fn new(sample_rate: f32) -> Self {
        let mut e = Engine {
            sr: sample_rate,
            voices: [Voice::IDLE; MAX_VOICES],
            clock: 0,
            instrument: Instrument::Piano,
            bank: None,
            strings: None,
            sampler: [SamplerVoice::IDLE; MAX_SAMPLER_VOICES],
            rng: 0x9E37_79B9,
            seq_counter: [0; 12],
            last_velocity: [0.0; 128],
            note_on_time: [0; 128],
            time: 0,
            player: None,
            stems: None,
            sampler_steals: 0,
            sampler_loud_steals: 0,
            piano: [PianoVoice::IDLE; MAX_PIANO_VOICES],
            piano_params: PianoParams::default(),
            pedal: false,
            reverb: Reverb::new(sample_rate),
            room_target: 0.25,
            room: 0.25,
            waveform: Waveform::Saw,
            attack: 0.005,
            decay: 0.3,
            release: 0.4,
            env: Envelope {
                attack_step: 0.0,
                decay_coef: 0.0,
                sustain: 0.6,
                release_coef: 0.0,
            },
            volume_target: 0.7,
            volume: 0.7,
            cutoff_target: 6000.0,
            cutoff: 6000.0,
            resonance: 0.2,
            smooth_coef: exp_coef(0.02, sample_rate),
            ic1: 0.0,
            ic2: 0.0,
        };
        e.update_envelope();
        e
    }

    fn update_envelope(&mut self) {
        self.env.attack_step = 1.0 / (self.attack.max(0.001) * self.sr);
        self.env.decay_coef = exp_coef(self.decay, self.sr);
        self.env.release_coef = exp_coef(self.release, self.sr);
    }

    pub fn handle(&mut self, cmd: Command) {
        match cmd {
            Command::NoteOn { note, velocity } => {
                let note = note.min(127);
                self.last_velocity[note as usize] = velocity;
                self.note_on_time[note as usize] = self.time;
                match self.instrument {
                    Instrument::Synth => self.note_on(note, velocity),
                    Instrument::Piano => self.piano_on(note, velocity),
                    Instrument::Grand => self.sampler_on(note, velocity),
                }
            }
            Command::NoteOff { note } => {
                for v in self.voices.iter_mut() {
                    if v.note == note && v.is_held() {
                        v.stage = Stage::Release;
                    }
                }
                let (sr, pedal) = (self.sr, self.pedal);
                for v in self.piano.iter_mut() {
                    if v.note == note && v.state == PianoState::Held {
                        if pedal {
                            v.state = PianoState::Pedaled;
                        } else {
                            v.damp(sr);
                        }
                    }
                }
                if let Some(bank) = self.bank.clone() {
                    let mut damped = false;
                    // Faqat jonli (klaviatura / tanlangan asbob) ovozlar — MIDI
                    // torli kanallarining notalariga tegmaymiz.
                    for v in self.sampler.iter_mut() {
                        if v.note == note && v.chan == LIVE && v.state == SamplerState::Held {
                            if pedal {
                                v.state = SamplerState::Pedaled;
                            } else {
                                v.damp(&bank, sr);
                                damped = true;
                            }
                        }
                    }
                    // Pedal bosilgan bo'lsa, release ovozi pedal qo'yilganda chalinadi.
                    if damped {
                        self.release_sounds(&bank, note);
                    }
                }
            }
            Command::AllNotesOff => self.all_notes_off(),
            Command::Pedal(down) => {
                self.pedal = down;
                if !down {
                    let sr = self.sr;
                    for v in self.piano.iter_mut() {
                        if v.state == PianoState::Pedaled {
                            v.damp(sr);
                        }
                    }
                    if let Some(bank) = self.bank.clone() {
                        let mut lifted = [false; 128];
                        for v in self.sampler.iter_mut() {
                            if v.chan == LIVE && v.state == SamplerState::Pedaled {
                                v.damp(&bank, sr);
                                lifted[v.note as usize] = true;
                            }
                        }
                        for (note, _) in lifted.iter().enumerate().filter(|(_, l)| **l) {
                            self.release_sounds(&bank, note as u8);
                        }
                    }
                }
            }
            Command::Set(param, value) => self.set(param, value),
            Command::Play(seq) => {
                self.stop_player();
                seq.reset();
                seq.playing.store(true, std::sync::atomic::Ordering::Relaxed);
                self.player = Some(Player::new(seq, self.time));
            }
            Command::Stop => self.stop_player(),
            Command::StemsPlay(set, from) => {
                if let Some(p) = self.stems.take() {
                    p.stop();
                }
                self.stems = Some(crate::stems::StemPlayer::new(set, from, self.sr));
            }
            Command::StemsStop => {
                if let Some(p) = self.stems.take() {
                    p.stop();
                }
            }
            Command::LoadBank(bank) => {
                // Eski bank bilan chalinayotgan ovozlar yangi bankda boshqa
                // namunaga tushib qolmasin.
                for v in self.sampler.iter_mut() {
                    if v.bank == 0 {
                        *v = SamplerVoice::IDLE;
                    }
                }
                self.bank = Some(bank);
            }
            Command::LoadStrings(set) => {
                for v in self.sampler.iter_mut() {
                    if v.bank != 0 {
                        *v = SamplerVoice::IDLE;
                    }
                }
                self.strings = Some(set);
            }
        }
    }

    fn stop_player(&mut self) {
        if let Some(p) = self.player.take() {
            p.seq.playing.store(false, std::sync::atomic::Ordering::Relaxed);
            p.seq.keys[0].store(0, std::sync::atomic::Ordering::Relaxed);
            p.seq.keys[1].store(0, std::sync::atomic::Ordering::Relaxed);
            self.all_notes_off();
        }
    }

    /// Vaqti kelgan MIDI hodisalarini beradi. Har kadrda chaqiriladi, shuning
    /// uchun nota boshlanishi ~0.02 ms aniqlikda (bufer o'lchamiga bog'liq emas).
    #[inline]
    fn run_player(&mut self) {
        let Some(p) = self.player.as_mut() else { return };
        let elapsed = (self.time - p.start) as f64 / self.sr as f64;
        if (self.time - p.start) % 512 == 0 {
            p.seq.position_ms.store((elapsed * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let seq = p.seq.clone();
        while let Some(ev) = seq.events.get(self.player.as_ref().map_or(usize::MAX, |p| p.next)) {
            if ev.time > elapsed {
                return;
            }
            let ev = *ev;
            let orchestra = seq.orchestra.load(std::sync::atomic::Ordering::Relaxed);
            let strings = self.strings.clone();
            let action = {
                let Some(p) = self.player.as_mut() else { return };
                p.next += 1;
                let ch = (ev.channel & 15) as usize;
                match ev.kind {
                    SeqKind::Program(prog) => {
                        p.program[ch] = prog;
                        None
                    }
                    SeqKind::Control { cc, value } => {
                        match cc {
                            7 => p.volume[ch] = value,
                            10 => p.pan[ch] = value,
                            11 => p.expression[ch] = value,
                            _ => {}
                        }
                        None
                    }
                    // Baraban: to'plam bo'lsa — unda, bo'lmasa jim (pianoda
                    // chalinsa tasodifiy notalar bo'lib eshitiladi).
                    SeqKind::NoteOn { note, velocity } if ch == 9 => {
                        let has_kit = strings.as_ref().is_some_and(|s| s.drums.is_some());
                        (seq.channel_enabled(ev.channel) && has_kit).then(|| Action::DrumHit {
                            note,
                            velocity,
                            gain: p.channel_gain(ch),
                            pan: pan_gains(p.pan[ch] as f32 / 127.0),
                        })
                    }
                    SeqKind::NoteOff { .. } if ch == 9 => None,
                    SeqKind::NoteOn { note, velocity } if seq.channel_enabled(ev.channel) => {
                        let (bit, n) = (1u128 << (note & 127), (note & 127) as usize);
                        seq.set_key(note, true);
                        // Orkestr rejimi: torli kanal o'z cholg'usida (VSCO).
                        let string_bank = orchestra
                            .then(|| orchestra::route(p.program[ch], seq.avg_note[ch]))
                            .flatten()
                            .filter(|&b| strings.as_ref().is_some_and(|s| s.get(b).is_some()));
                        if let Some(bank) = string_bank {
                            p.strung[ch] |= bit;
                            let pan = pan_gains(p.pan[ch] as f32 / 127.0);
                            Some(Action::StringOn { bank, ch: ev.channel, note, velocity, gain: p.channel_gain(ch), pan })
                        } else {
                            // Shu kanal qo'yib yubormasdan yana bossa — hisoblagich oshmaydi.
                            if p.sounding[ch] & bit == 0 {
                                p.sounding[ch] |= bit;
                                p.holders[n] = p.holders[n].saturating_add(1);
                            }
                            Some(Action::Live(Command::NoteOn { note, velocity }))
                        }
                    }
                    SeqKind::NoteOn { .. } => None,
                    // O'chirilgan kanaldagi NoteOff ham ishlanadi: kanal chalish
                    // paytida o'chirilsa, u boshlagan notalar osilib qolmasin.
                    SeqKind::NoteOff { note } => {
                        let (bit, n) = (1u128 << (note & 127), (note & 127) as usize);
                        if p.strung[ch] & bit != 0 {
                            p.strung[ch] &= !bit;
                            if p.holders[n] == 0 {
                                seq.set_key(note, false);
                            }
                            Some(Action::StringOff { ch: ev.channel, note })
                        } else {
                            if p.sounding[ch] & bit != 0 {
                                p.sounding[ch] &= !bit;
                                p.holders[n] = p.holders[n].saturating_sub(1);
                            }
                            // Notani endi hech bir kanal ushlab turmasa — o'chiramiz.
                            if p.holders[n] == 0 {
                                seq.set_key(note, false);
                                Some(Action::Live(Command::NoteOff { note }))
                            } else {
                                None
                            }
                        }
                    }
                    // Pedal faqat tanlangan asbobga (torli cholg'uda pedal yo'q).
                    SeqKind::Pedal(down) if seq.channel_enabled(ev.channel) => {
                        Some(Action::Live(Command::Pedal(down)))
                    }
                    SeqKind::Pedal(_) => None,
                }
            };
            match action {
                Some(Action::Live(cmd)) => self.handle(cmd),
                Some(Action::StringOn { bank, ch, note, velocity, gain, pan }) => {
                    self.string_on(bank, ch, note, velocity, gain, pan)
                }
                Some(Action::StringOff { ch, note }) => self.string_off(ch, note),
                Some(Action::DrumHit { note, velocity, gain, pan }) => self.drum_hit(note, velocity, gain, pan),
                None => {}
            }
        }
        // Hamma hodisa berildi: dumi (pedal, so'nish) uchun yana 3 s kutib, tugatamiz.
        if elapsed > seq.duration + 3.0 {
            seq.position_ms.store((seq.duration * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed);
            seq.playing.store(false, std::sync::atomic::Ordering::Relaxed);
            self.player = None;
        }
    }

    fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            if v.is_active() {
                v.stage = Stage::Release;
            }
        }
        self.pedal = false;
        let sr = self.sr;
        for v in self.piano.iter_mut() {
            if v.is_active() {
                v.damp(sr);
            }
        }
        let (grand, strings) = (self.bank.as_deref(), self.strings.as_deref());
        for v in self.sampler.iter_mut() {
            if v.is_active() {
                match bank_of(grand, strings, v.bank) {
                    Some(b) => v.damp(b, sr),
                    None => v.kill(sr),
                }
            }
        }
    }

    fn next_pick(&mut self, bank: usize) -> Pick {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        let seq = self.seq_counter[bank.min(11)];
        self.seq_counter[bank.min(11)] = seq.wrapping_add(1);
        Pick { rand: (self.rng >> 8) as f32 / (1u32 << 24) as f32, seq }
    }

    /// Ovoz egallash (bo'sh bo'lmasa eng jimi), statistika bilan.
    fn take_slot(&mut self) -> usize {
        let i = self.sampler_slot();
        if self.sampler[i].is_active() {
            self.sampler_steals += 1;
            // -40 dB dan baland ovozni kesish eshitiladigan "chertish" beradi.
            if self.sampler[i].level() > 0.01 {
                self.sampler_loud_steals += 1;
            }
        }
        i
    }

    /// MIDI torli kanal notasi: `bank` — orchestra::STRINGS indeksi.
    fn string_on(&mut self, bank: usize, ch: u8, note: u8, velocity: f32, gain: f32, pan: (f32, f32)) {
        let Some(set) = self.strings.clone() else { return };
        let Some(b) = set.get(bank) else { return };
        let sr = self.sr;
        // Shu kanal shu notani qayta chalsa — eskisini tez o'chiramiz.
        for v in self.sampler.iter_mut() {
            if v.is_active() && v.chan == ch && v.note == note && v.state != SamplerState::Released {
                v.kill(sr);
            }
        }
        let pick = self.next_pick(bank + 1);
        let i = self.take_slot();
        self.sampler[i].start(b, bank as u8 + 1, ch, note, velocity, sr, pick, gain, pan);
    }

    fn drum_hit(&mut self, note: u8, velocity: f32, gain: f32, pan: (f32, f32)) {
        let Some(set) = self.strings.clone() else { return };
        let Some(b) = set.drums.as_deref() else { return };
        let sr = self.sr;
        let bank = orchestra::DRUM_BANK;
        // Yopiq/pedal hi-hat ochiq hi-hatni bo'g'adi; bir xil zarba qayta
        // chalinsa eskisi tez so'nadi (ovozlar to'lib ketmasin).
        let choke = |n: u8| n == note || (matches!(note, 42 | 44) && n == 46);
        for v in self.sampler.iter_mut() {
            if v.is_active() && v.bank == bank && choke(v.note) && v.state != SamplerState::Released {
                v.damp(b, sr);
            }
        }
        let pick = self.next_pick(bank as usize);
        let i = self.take_slot();
        self.sampler[i].start(b, bank, 9, note, velocity, sr, pick, gain, pan);
    }

    fn string_off(&mut self, ch: u8, note: u8) {
        let sr = self.sr;
        let strings = self.strings.as_deref();
        for v in self.sampler.iter_mut() {
            if v.chan == ch && v.note == note && v.bank != 0 && v.state == SamplerState::Held {
                match strings.and_then(|s| s.get(v.bank as usize - 1)) {
                    Some(b) => v.damp(b, sr),
                    None => v.kill(sr),
                }
            }
        }
    }

    /// Sampler uchun bo'sh ovoz: avval bo'shi, bo'lmasa eng jim ovoz
    /// (qo'yib yuborilganlar ushlab turilganlardan oldin olinadi).
    fn sampler_slot(&self) -> usize {
        if let Some(i) = self.sampler.iter().position(|v| !v.is_active()) {
            return i;
        }
        let score = |v: &SamplerVoice| {
            v.level() * if v.state == SamplerState::Released { 1.0 } else { 1000.0 }
        };
        let mut best = 0;
        for (i, v) in self.sampler.iter().enumerate() {
            if score(v) < score(&self.sampler[best]) {
                best = i;
            }
        }
        best
    }

    fn sampler_on(&mut self, note: u8, velocity: f32) {
        let Some(bank) = self.bank.clone() else { return };
        self.clock += 1;
        let sr = self.sr;
        // Qayta bosilgan nota: eskisini tez o'chiramiz (bolg'acha qayta urgandek).
        for v in self.sampler.iter_mut() {
            if v.is_active()
                && v.chan == LIVE
                && v.note == note
                && !v.is_release_noise()
                && v.state != SamplerState::Released
            {
                v.kill(sr);
            }
        }
        let pick = self.next_pick(0);
        let i = self.take_slot();
        self.sampler[i].start(&bank, 0, LIVE, note, velocity, sr, pick, 1.0, (1.0, 1.0));
    }

    /// Klavish qo'yib yuborilgandagi ovozlar: torlar rezonansi, bolg'acha
    /// shovqini va h.k. (SFZ dagi `trigger=release` regionlari). Bo'sh ovoz
    /// bo'lmasa — o'tkazib yuboriladi (asosiy notalarni o'chirmaymiz).
    fn release_sounds(&mut self, bank: &SampleBank, note: u8) {
        let vel = self.last_velocity[note as usize];
        let held = self.time.saturating_sub(self.note_on_time[note as usize]) as f32 / self.sr;
        let mut regions = [0usize; 4];
        let n = SamplerVoice::release_regions(bank, note, vel, &mut regions);
        for &r in &regions[..n] {
            let Some(i) = self.sampler.iter().position(|v| !v.is_active()) else { return };
            self.sampler[i].start_release(bank, r, note, vel, held, self.sr);
        }
    }

    fn piano_on(&mut self, note: u8, velocity: f32) {
        self.clock += 1;
        let sr = self.sr;
        // Shu nota hali yangrayotgan bo'lsa — uni tez o'chirib, yangi zarba
        // beramiz (bolg'acha torni qayta urgandek).
        for v in self.piano.iter_mut() {
            if v.is_active() && v.note == note && v.state != PianoState::Released {
                v.kill(sr);
            }
        }
        let idx = self
            .piano
            .iter()
            .position(|v| !v.is_active())
            .unwrap_or_else(|| {
                // Eng jim ovozni olamiz (qo'yib yuborilganlar birinchi navbatda).
                let mut best = 0;
                let score = |v: &PianoVoice| {
                    v.energy * if v.state == PianoState::Released { 1.0 } else { 1000.0 }
                };
                for (i, v) in self.piano.iter().enumerate() {
                    if score(v) < score(&self.piano[best]) {
                        best = i;
                    }
                }
                best
            });
        let p = self.piano_params;
        self.piano[idx].strike(note, velocity, &p, sr, self.clock);
    }

    fn set(&mut self, param: Param, value: f32) {
        if !value.is_finite() {
            return;
        }
        match param {
            Param::Instrument => {
                let next = Instrument::from_index(value);
                if next != self.instrument {
                    self.all_notes_off();
                    self.instrument = next;
                }
            }
            Param::Room => self.room_target = value.clamp(0.0, 1.0),
            Param::Brightness => self.piano_params.brightness = value.clamp(0.0, 1.0),
            Param::PianoDecay => self.piano_params.decay = value.clamp(0.25, 4.0),
            Param::Detune => self.piano_params.detune = value.clamp(0.0, 1.0),
            Param::Hammer => self.piano_params.hammer = value.clamp(0.0, 1.0),
            Param::Waveform => self.waveform = Waveform::from_index(value as u32),
            Param::Attack => {
                self.attack = value.clamp(0.001, 10.0);
                self.update_envelope();
            }
            Param::Decay => {
                self.decay = value.clamp(0.001, 10.0);
                self.update_envelope();
            }
            Param::Sustain => self.env.sustain = value.clamp(0.0, 1.0),
            Param::Release => {
                self.release = value.clamp(0.001, 10.0);
                self.update_envelope();
            }
            Param::Cutoff => self.cutoff_target = value.clamp(20.0, self.sr * 0.45),
            Param::Resonance => self.resonance = value.clamp(0.0, 0.97),
            Param::Volume => self.volume_target = value.clamp(0.0, 1.0),
        }
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        self.clock += 1;
        let freq = 440.0 * 2f32.powf((note as f32 - 69.0) / 12.0);

        // 1) Shu nota allaqachon chalinayotgan bo'lsa — o'shani qayta ishga tushiramiz.
        // 2) Aks holda bo'sh ovoz. 3) Bo'lmasa — eng jim / eng eski ovozni olamiz.
        let idx = self
            .voices
            .iter()
            .position(|v| v.is_active() && v.note == note)
            .or_else(|| self.voices.iter().position(|v| !v.is_active()))
            .unwrap_or_else(|| {
                let mut best = 0;
                for (i, v) in self.voices.iter().enumerate() {
                    let b = &self.voices[best];
                    let releasing = v.stage == Stage::Release;
                    let best_releasing = b.stage == Stage::Release;
                    if (releasing && !best_releasing)
                        || (releasing == best_releasing && v.started < b.started)
                    {
                        best = i;
                    }
                }
                best
            });

        let v = &mut self.voices[idx];
        if !v.is_active() {
            v.phase = 0.0;
            v.level = 0.0;
        }
        // Agar ovoz band bo'lsa, `level` joyida qoladi — attack shu joydan
        // davom etadi, shuning uchun chirsillash bo'lmaydi.
        v.note = note;
        v.velocity = velocity.clamp(0.0, 1.0);
        v.phase_inc = freq / self.sr;
        v.stage = Stage::Attack;
        v.started = self.clock;
    }

    #[inline]
    fn oscillator(waveform: Waveform, t: f32, dt: f32) -> f32 {
        match waveform {
            Waveform::Sine => (2.0 * PI * t).sin(),
            Waveform::Saw => 2.0 * t - 1.0 - poly_blep(t, dt),
            Waveform::Square => {
                let naive = if t < 0.5 { 1.0 } else { -1.0 };
                naive + poly_blep(t, dt) - poly_blep((t + 0.5) % 1.0, dt)
            }
            Waveform::Triangle => 4.0 * (t - 0.5).abs() - 1.0,
        }
    }

    /// Bitta stereo kadr (chap, o'ng) hosil qiladi.
    #[inline]
    pub fn next_frame(&mut self) -> (f32, f32) {
        self.run_player();
        self.time += 1;
        let synth = self.synth_sample();

        let (mut pl, mut pr) = (0.0, 0.0);
        for v in self.piano.iter_mut() {
            if v.is_active() {
                let (l, r) = v.next();
                pl += l;
                pr += r;
            }
        }
        let (grand, strings) = (self.bank.as_deref(), self.strings.as_deref());
        for v in self.sampler.iter_mut() {
            if v.is_active() {
                match bank_of(grand, strings, v.bank) {
                    Some(b) => {
                        let (l, r) = v.next(b);
                        pl += l;
                        pr += r;
                    }
                    None => *v = SamplerVoice::IDLE,
                }
            }
        }

        let k = self.smooth_coef;
        self.volume = self.volume_target + (self.volume - self.volume_target) * k;
        self.room = self.room_target + (self.room - self.room_target) * k;

        let dry_l = synth + pl;
        let dry_r = synth + pr;
        let (wet_l, wet_r) = self.reverb.process(dry_l, dry_r);
        let room = self.room;
        // Xona ko'payganda to'g'ridan-to'g'ri ovoz biroz kamayadi.
        let dry = 1.0 - 0.3 * room;
        let (mut out_l, mut out_r) = (
            ((dry_l * dry + wet_l * room) * self.volume).tanh(),
            ((dry_r * dry + wet_r * room) * self.volume).tanh(),
        );
        // Ajratilgan qismlar — tayyor audio: reverb va soft-clip'siz qo'shiladi.
        if let Some(p) = self.stems.as_mut() {
            match p.next() {
                Some((l, r)) => {
                    out_l = (out_l + l * self.volume).clamp(-1.0, 1.0);
                    out_r = (out_r + r * self.volume).clamp(-1.0, 1.0);
                }
                None => self.stems = None,
            }
        }
        (out_l, out_r)
    }

    /// Sintezator qismi (filtrdan o'tgan, ovoz balandligisiz mono).
    #[inline]
    fn synth_sample(&mut self) -> f32 {
        let env = &self.env;
        let waveform = self.waveform;
        let mut mix = 0.0;

        for v in self.voices.iter_mut() {
            if !v.is_active() {
                continue;
            }

            match v.stage {
                Stage::Attack => {
                    v.level += env.attack_step;
                    if v.level >= 1.0 {
                        v.level = 1.0;
                        v.stage = Stage::Decay;
                    }
                }
                Stage::Decay => {
                    v.level = env.sustain + (v.level - env.sustain) * env.decay_coef;
                    if (v.level - env.sustain).abs() < SILENCE {
                        v.level = env.sustain;
                        v.stage = Stage::Sustain;
                    }
                }
                Stage::Sustain => v.level = env.sustain,
                Stage::Release => {
                    v.level *= env.release_coef;
                    if v.level < SILENCE {
                        *v = Voice::IDLE;
                        continue;
                    }
                }
                Stage::Idle => {}
            }

            mix += Self::oscillator(waveform, v.phase, v.phase_inc) * v.level * v.velocity;

            v.phase += v.phase_inc;
            if v.phase >= 1.0 {
                v.phase -= 1.0;
            }
        }

        // Silliqlangan cutoff (keskin o'zgarishda chirsillamasligi uchun).
        let k = self.smooth_coef;
        self.cutoff = self.cutoff_target + (self.cutoff - self.cutoff_target) * k;

        // TPT SVF lowpass (Zavalishin / Cytomic).
        let g = (PI * self.cutoff / self.sr).tan();
        let damping = 2.0 - 2.0 * self.resonance;
        let a1 = 1.0 / (1.0 + g * (g + damping));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = mix * 0.25 - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        v2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f32 = 48_000.0;

    /// Chap kanal (mono testlar uchun yetarli).
    fn render(e: &mut Engine, n: usize) -> Vec<f32> {
        (0..n).map(|_| e.next_frame().0).collect()
    }

    fn peak(x: &[f32]) -> f32 {
        x.iter().fold(0f32, |m, s| m.max(s.abs()))
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }

    /// Goertzel: berilgan chastotadagi amplituda.
    fn tone(x: &[f32], f: f32) -> f32 {
        let w = 2.0 * std::f64::consts::PI * f as f64 / SR as f64;
        let c = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for &v in x {
            let s = v as f64 + c * s1 - s2;
            s2 = s1;
            s1 = s;
        }
        ((s1 * s1 + s2 * s2 - c * s1 * s2).sqrt() / x.len() as f64 * 2.0) as f32
    }

    fn synth() -> Engine {
        let mut e = Engine::new(SR);
        e.handle(Command::Set(Param::Instrument, 0.0));
        e.handle(Command::Set(Param::Room, 0.0));
        e
    }

    fn piano() -> Engine {
        let mut e = Engine::new(SR);
        e.handle(Command::Set(Param::Instrument, 1.0));
        e.handle(Command::Set(Param::Room, 0.0));
        e.room = 0.0;
        e
    }

    #[test]
    fn silent_without_notes() {
        let mut e = Engine::new(SR);
        assert!(render(&mut e, 4800).iter().all(|s| s.abs() < 1e-6));
    }

    #[test]
    fn note_produces_sound_then_releases_to_silence() {
        let mut e = synth();
        for w in 0..4 {
            e.handle(Command::Set(Param::Waveform, w as f32));
            e.handle(Command::NoteOn { note: 60, velocity: 1.0 });
            let on = render(&mut e, 4800);
            let peak = on.iter().fold(0f32, |m, s| m.max(s.abs()));
            assert!(peak > 0.05, "waveform {w} too quiet: {peak}");
            assert!(on.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

            e.handle(Command::NoteOff { note: 60 });
            render(&mut e, 48_000 * 3);
            assert!(e.voices.iter().all(|v| !v.is_active()));
        }
    }

    #[test]
    fn more_notes_than_voices_steals() {
        let mut e = synth();
        for n in 0..(MAX_VOICES as u8 + 8) {
            e.handle(Command::NoteOn { note: 40 + n, velocity: 1.0 });
        }
        assert_eq!(e.voices.iter().filter(|v| v.is_active()).count(), MAX_VOICES);
        let out = render(&mut e, 4800);
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    // ---------------- Piano ----------------

    #[test]
    fn piano_partials_are_inharmonic() {
        // A1 = 55 Hz. Pianinoda 12-oberton 660 Hz dan biroz YUQORIDA bo'ladi.
        let mut e = piano();
        e.handle(Command::NoteOn { note: 33, velocity: 0.9 });
        let x = render(&mut e, SR as usize); // 1 s
        let b = 7e-5 * (0.045f32 * 12.0).exp();
        let inharmonic = 12.0 * 55.0 * (1.0 + b * 144.0).sqrt();
        assert!(inharmonic - 660.0 > 2.0, "test sozlamasi: farq juda kichik");
        let at_true = tone(&x, inharmonic);
        let at_harmonic = tone(&x, 660.0);
        assert!(
            at_true > 3.0 * at_harmonic,
            "inharmonik {inharmonic:.1} Hz: {at_true}, garmonik 660 Hz: {at_harmonic}"
        );
    }

    #[test]
    fn piano_harder_strike_is_louder_and_brighter() {
        let measure = |vel: f32| {
            let mut e = piano();
            e.handle(Command::NoteOn { note: 60, velocity: vel });
            let x = render(&mut e, 9600);
            let f0 = 261.63;
            (rms(&x), tone(&x, f0 * 6.0 * (1.0 + 4e-4f32 * 36.0).sqrt()) / tone(&x, f0))
        };
        let (soft_rms, soft_bright) = measure(0.3);
        let (hard_rms, hard_bright) = measure(1.0);
        assert!(hard_rms > 2.0 * soft_rms, "{hard_rms} vs {soft_rms}");
        assert!(hard_bright > 1.5 * soft_bright, "{hard_bright} vs {soft_bright}");
    }

    #[test]
    fn piano_decays_in_two_stages() {
        // Avval tez (zarba), keyin sekin (aftersound) so'nish — dB/s bo'yicha.
        let mut e = piano();
        e.handle(Command::NoteOn { note: 48, velocity: 0.8 });
        let block = |e: &mut Engine| rms(&render(e, 4800));
        let db = |a: f32, b: f32| 20.0 * (a / b).log10();
        let a0 = block(&mut e);
        render(&mut e, 48_000 - 4800);
        let a1 = block(&mut e); // ~1 s
        render(&mut e, 48_000 * 3 - 4800);
        let a4 = block(&mut e); // ~4 s
        let early = db(a0, a1); // dB / 1 s
        let late = db(a1, a4) / 3.0; // dB / 1 s
        assert!(a4 > 0.0005, "4 s dan keyin ham eshitilishi kerak: {a4}");
        assert!(early > 1.5 * late, "boshida {early:.1} dB/s, keyin {late:.1} dB/s");
        // Haqiqiy royalda C3 aftersound'i ~3–6 dB/s so'nadi; juda tez bo'lsa
        // ovoz "chertilgan tor"ga o'xshab qoladi.
        assert!(late < 8.0, "aftersound juda tez so'nyapti: {late:.1} dB/s");
        println!("C3: boshida {early:.1} dB/s, keyin {late:.1} dB/s");
    }

    #[test]
    fn piano_damper_and_pedal() {
        // Damper: qo'yib yuborilgach tez jim bo'ladi.
        let mut e = piano();
        e.handle(Command::NoteOn { note: 60, velocity: 0.8 });
        render(&mut e, 4800);
        e.handle(Command::NoteOff { note: 60 });
        render(&mut e, 48_000);
        assert!(e.piano.iter().all(|v| !v.is_active()), "damper ishlamadi");

        // Pedal bosilgan: qo'yib yuborilsa ham yangrab turadi, pedal qo'yilsa o'chadi.
        let mut e = piano();
        e.handle(Command::Pedal(true));
        e.handle(Command::NoteOn { note: 60, velocity: 0.8 });
        render(&mut e, 4800);
        e.handle(Command::NoteOff { note: 60 });
        render(&mut e, 48_000);
        assert!(rms(&render(&mut e, 4800)) > 0.002, "pedal ushlab turmadi");
        e.handle(Command::Pedal(false));
        render(&mut e, 48_000);
        assert!(e.piano.iter().all(|v| !v.is_active()), "pedal qo'yilganda o'chmadi");

        // Eng yuqori notalarda damper yo'q (haqiqiy pianinodagidek).
        let mut e = piano();
        e.handle(Command::NoteOn { note: 100, velocity: 0.8 });
        render(&mut e, 2400);
        e.handle(Command::NoteOff { note: 100 });
        render(&mut e, 4800);
        assert!(e.piano.iter().any(|v| v.is_active()), "yuqori nota damperlanmasligi kerak");
    }

    #[test]
    fn piano_full_chords_stay_in_range() {
        let mut e = piano();
        e.handle(Command::Set(Param::Room, 0.6));
        e.handle(Command::Pedal(true));
        for n in [21u8, 33, 45, 48, 52, 55, 60, 64, 67, 72, 76, 79, 84, 88, 96, 108] {
            e.handle(Command::NoteOn { note: n, velocity: 1.0 });
        }
        let x = render(&mut e, 48_000);
        assert!(x.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(peak(&x) > 0.2);
        for v in e.piano.iter().filter(|v| v.is_active()) {
            assert!(v.partial_count() <= crate::piano::MAX_PARTIALS);
        }
    }

    #[test]
    fn piano_repeated_note_does_not_pile_up() {
        let mut e = piano();
        for _ in 0..50 {
            e.handle(Command::NoteOn { note: 60, velocity: 0.8 });
            render(&mut e, 480);
            e.handle(Command::NoteOff { note: 60 });
        }
        render(&mut e, 48_000);
        assert!(e.piano.iter().all(|v| !v.is_active()));
    }

    // ---------------- Grand (sampler) ----------------

    use crate::sampler::Region;

    /// Sun'iy bank: C4 (60) da 1 s lik sinus (namuna chastotasi 44.1 kHz),
    /// ikki kuch qatlami (jim / baland) va bitta release ovozi.
    fn test_bank() -> Arc<SampleBank> {
        let rate = 44_100.0f32;
        let sine = |freq: f32, amp: f32, secs: f32| -> Arc<[i16]> {
            let n = (rate * secs) as usize;
            let mut d = Vec::with_capacity(n * 2);
            for i in 0..n {
                let s = ((2.0 * PI * freq * i as f32 / rate).sin() * amp * 32767.0) as i16;
                d.extend_from_slice(&[s, s]);
            }
            d.into()
        };
        let region = |vel_lo, vel_hi, data: Arc<[i16]>, release: f32| Region {
            lo: 48,
            hi: 72,
            vel_lo,
            vel_hi,
            root: 60,
            data,
            gain: 1.0,
            veltrack: 0.0,
            keytrack: 1.0,
            release,
            rt_decay: 0.0,
            tune: 0.0,
            lorand: 0.0,
            hirand: 1.0,
            seq_length: 1,
            seq_position: 1,
            loop_range: None,
        };
        Arc::new(SampleBank {
            sample_rate: rate,
            notes: vec![
                region(1, 63, sine(261.63, 0.1, 3.0), 0.3),
                region(64, 127, sine(261.63, 0.8, 3.0), 0.3),
            ],
            release: vec![Region { keytrack: 0.0, ..region(1, 127, sine(1000.0, 0.3, 0.2), 1.0) }],
            trim: 1.0,
        })
    }

    fn grand() -> Engine {
        let mut e = Engine::new(SR);
        e.handle(Command::Set(Param::Instrument, 2.0));
        e.handle(Command::Set(Param::Room, 0.0));
        e.room = 0.0;
        e.handle(Command::LoadBank(test_bank()));
        e
    }

    #[test]
    fn grand_without_bank_is_silent() {
        let mut e = Engine::new(SR);
        e.handle(Command::Set(Param::Instrument, 2.0));
        e.handle(Command::NoteOn { note: 60, velocity: 1.0 });
        assert!(render(&mut e, 4800).iter().all(|s| *s == 0.0));
    }

    #[test]
    fn grand_pitch_shift_and_resampling() {
        // D#4 (63) — C4 namunasi 3 yarim ton yuqoriga suriladi; 44.1 → 48 kHz ham hisobga olinadi.
        let mut e = grand();
        e.handle(Command::NoteOn { note: 63, velocity: 0.9 });
        let x = render(&mut e, 24_000);
        let want = 261.63 * 2f32.powf(3.0 / 12.0);
        assert!(tone(&x, want) > 10.0 * tone(&x, 261.63), "{} vs {}", tone(&x, want), tone(&x, 261.63));
    }

    #[test]
    fn grand_velocity_picks_layer() {
        let level = |vel: f32| {
            let mut e = grand();
            e.handle(Command::NoteOn { note: 60, velocity: vel });
            rms(&render(&mut e, 9600))
        };
        assert!(level(1.0) > 4.0 * level(0.2), "{} vs {}", level(1.0), level(0.2));
    }

    #[test]
    fn grand_damper_release_sound_and_pedal() {
        // Klavish qo'yilganda: asosiy ovoz so'nadi, 1 kHz release ovozi chalinadi.
        let mut e = grand();
        e.handle(Command::NoteOn { note: 60, velocity: 0.9 });
        render(&mut e, 4800);
        e.handle(Command::NoteOff { note: 60 });
        let after = render(&mut e, 4800);
        assert!(tone(&after, 1000.0) > 0.005, "release ovozi chalinmadi");
        render(&mut e, 48_000);
        assert!(e.sampler.iter().all(|v| !v.is_active()), "damper ishlamadi");

        // Pedal bilan: klavish qo'yilsa ham yangraydi, release ovozi pedal qo'yilganda.
        let mut e = grand();
        e.handle(Command::Pedal(true));
        e.handle(Command::NoteOn { note: 60, velocity: 0.9 });
        render(&mut e, 4800);
        e.handle(Command::NoteOff { note: 60 });
        let held = render(&mut e, 9600);
        assert!(tone(&held, 261.63) > 0.05, "pedal ushlab turmadi");
        assert!(tone(&held, 1000.0) < 0.002, "release ovozi pedal qo'yilishini kutishi kerak");
        e.handle(Command::Pedal(false));
        let lifted = render(&mut e, 4800);
        assert!(tone(&lifted, 1000.0) > 0.005, "pedal qo'yilganda release ovozi chalinmadi");
        render(&mut e, 48_000);
        assert!(e.sampler.iter().all(|v| !v.is_active()));
    }

    #[test]
    fn grand_out_of_range_note_is_ignored() {
        let mut e = grand();
        e.handle(Command::NoteOn { note: 100, velocity: 0.9 }); // bankda 48..72
        assert!(render(&mut e, 4800).iter().all(|s| *s == 0.0));
    }

    /// Haqiqiy Salamander banki bilan (kompyuterda bo'lsa):
    /// `cargo test --lib -- --ignored --nocapture salamander`
    #[test]
    #[ignore]
    fn salamander_real_bank() {
        let base = std::env::var("LOCALAPPDATA").unwrap();
        let dir = std::path::Path::new(&base).join("uz.alien.minstrument").join("samples");
        let sfz_path = crate::sfz::find_sfz(&dir, "salamander").expect("SFZ topilmadi");
        assert!(sfz_path.to_string_lossy().contains("SalamanderGrandPianoV3.sfz"), "{sfz_path:?}");
        let text = std::fs::read_to_string(&sfz_path).unwrap();
        let all = crate::sfz::parse(&text, sfz_path.parent().unwrap());
        let specs = crate::sfz::thin_layers(all.clone(), 2);
        let notes = all.iter().filter(|r| !r.release_trigger).count();
        let rel = all.iter().filter(|r| r.release_trigger).count();
        println!("SFZ: {notes} nota regioni, {rel} release regioni; yupqalashdan keyin {}", specs.len());
        let missing: Vec<_> = specs.iter().filter(|s| !s.sample.exists()).map(|s| s.sample.clone()).collect();
        assert!(missing.is_empty(), "fayllar yo'q: {missing:?}");

        let progress = std::sync::atomic::AtomicUsize::new(0);
        let t = std::time::Instant::now();
        let bank = Arc::new(crate::sfz::load_bank(&specs, false, &progress).unwrap());
        println!(
            "yuklandi: {:.1} s, {} MB, {} Hz",
            t.elapsed().as_secs_f32(),
            bank.bytes() / (1024 * 1024),
            bank.sample_rate
        );

        // Har bir klavish (A0..C8) va kuch uchun namuna bo'lishi kerak.
        for note in 21..=108u8 {
            for vel in [0.05f32, 0.5, 1.0] {
                let mut v = crate::sampler::SamplerVoice::IDLE;
                assert!(
                    v.start(&bank, 0, LIVE, note, vel, SR, Pick::default(), 1.0, (1.0, 1.0)),
                    "nota {note} kuch {vel} uchun namuna yo'q"
                );
            }
        }

        let mut e = Engine::new(SR);
        e.handle(Command::Set(Param::Instrument, 2.0));
        e.handle(Command::Set(Param::Room, 0.0));
        e.room = 0.0;
        e.handle(Command::LoadBank(bank));
        let level = |e: &mut Engine, vel: f32| {
            e.handle(Command::NoteOn { note: 60, velocity: vel });
            let x = render(e, 24_000);
            e.handle(Command::AllNotesOff);
            render(e, 48_000);
            (rms(&x), tone(&x, 261.63), peak(&x))
        };
        // Spektrdagi eng kuchli cho'qqi (balandlik to'g'riligini tekshirish uchun).
        {
            e.handle(Command::NoteOn { note: 60, velocity: 0.8 });
            let x = render(&mut e, 48_000);
            e.handle(Command::AllNotesOff);
            render(&mut e, 48_000);
            let mut best = (0.0f32, 0.0f32);
            let mut f = 100.0f32;
            while f < 2000.0 {
                let m = tone(&x, f);
                if m > best.1 {
                    best = (f, m);
                }
                f += 0.5;
            }
            println!("C4 (nota 60): eng kuchli cho'qqi {:.1} Hz (kutilgan 261.6 yoki uning karralisi)", best.0);
            let ratio = best.0 / 261.63;
            let nearest = ratio.round().max(1.0);
            let cents = 1200.0 * (ratio / nearest).log2();
            println!("  = {nearest} × f0, farq {cents:+.1} sent");
            assert!(cents.abs() < 25.0, "balandlik noto'g'ri: {cents:+.1} sent");
        }
        // Barcha 88 klavish: to'g'ri balandlik ±1 yarim tondan kuchliroq bo'lishi kerak.
        let mut wrong = Vec::new();
        for note in 21..=108u8 {
            e.handle(Command::NoteOn { note, velocity: 0.7 });
            render(&mut e, 2400); // zarba qismini o'tkazib yuboramiz
            let f0 = 440.0 * 2f32.powf((note as f32 - 69.0) / 12.0);
            // Yarim ton farqini ajrata oladigan oyna uzunligi.
            let n = ((4.0 * SR / (0.236 * f0)) as usize).clamp(2048, 40_000);
            let x = render(&mut e, n);
            e.handle(Command::AllNotesOff);
            render(&mut e, 24_000);
            let energy = |shift: f32| -> f32 {
                (1..=4).map(|k| tone(&x, k as f32 * f0 * 2f32.powf(shift / 12.0))).sum()
            };
            let (here, up, down) = (energy(0.0), energy(1.0), energy(-1.0));
            // Ma'lum istisno: Salamander'ning C8 namunasi (B7 va C8 klavishlari
            // shundan chalinadi) yozuvning o'zida ~yarim ton baland eshitiladi;
            // muallifning "Retuned" SFZ i ham uni to'liq tuzatmagan. Xaritalash to'g'ri.
            if note >= 107 {
                continue;
            }
            if here < up || here < down {
                wrong.push((note, here, up, down));
            }
        }
        // Eng yuqori notalar: asosiy ton atrofida eng kuchli chastota.
        for note in [100u8, 104, 105, 106, 107, 108] {
            e.handle(Command::NoteOn { note, velocity: 0.7 });
            render(&mut e, 480);
            let x = render(&mut e, 9600);
            e.handle(Command::AllNotesOff);
            render(&mut e, 24_000);
            let f0 = 440.0 * 2f32.powf((note as f32 - 69.0) / 12.0);
            let mut best = (0.0f32, 0.0f32);
            let mut f = f0 * 0.8;
            while f < f0 * 1.25 {
                let m = tone(&x, f);
                if m > best.1 {
                    best = (f, m);
                }
                f += 1.0;
            }
            println!(
                "  nota {note}: kutilgan {f0:.0} Hz, eng kuchli {:.0} Hz ({:+.0} sent, amp {:.4})",
                best.0,
                1200.0 * (best.0 / f0).log2(),
                best.1
            );
        }
        println!("88 klavishdan noto'g'ri balandlikdagilar: {}", wrong.len());
        assert!(wrong.is_empty(), "noto'g'ri balandlik: {wrong:?}");

        // So'nish: dvigatel chiqishi xom WAV bilan bir xil shaklda bo'lishi kerak.
        {
            let dir = sfz_path.parent().unwrap();
            let (rate, raw) = crate::sfz::read_wav(&dir.join("44.1khz16bit").join("C4v12.wav")).unwrap();
            let raw_l: Vec<f32> = raw.iter().step_by(2).map(|s| *s as f32 / 32768.0).collect();
            let at = |x: &[f32], secs: f32, sr: f32| {
                let i = (secs * sr) as usize;
                rms(&x[i.min(x.len())..(i + (sr * 0.1) as usize).min(x.len())])
            };
            // velocity 0.7 → MIDI 89 → v12 (89..96) qatlami, ammo yupqalashdan keyin
            // v12 qoldirilgan (juft qatlamlar) — xuddi shu fayl.
            e.handle(Command::NoteOn { note: 60, velocity: 0.7 });
            let x = render(&mut e, 48_000 * 6);
            e.handle(Command::AllNotesOff);
            render(&mut e, 48_000);
            let times = [0.1f32, 0.5, 1.0, 2.0, 4.0, 5.9];
            let r0 = at(&raw_l, 0.1, rate as f32);
            let e0 = at(&x, 0.1, SR);
            print!("C4 so'nish (dB, 0.1 s ga nisbatan)\n  xom WAV :");
            for t in times {
                print!(" {t}s {:+.1}", 20.0 * (at(&raw_l, t, rate as f32) / r0).log10());
            }
            print!("\n  dvigatel:");
            for t in times {
                print!(" {t}s {:+.1}", 20.0 * (at(&x, t, SR) / e0).log10());
            }
            println!("\n  WAV uzunligi {:.1} s", raw_l.len() as f32 / rate as f32);
        }

        let soft = level(&mut e, 0.2);
        let hard = level(&mut e, 1.0);
        println!("C4 jim:  rms {:.4} f0 {:.4} peak {:.3}", soft.0, soft.1, soft.2);
        println!("C4 kuchli: rms {:.4} f0 {:.4} peak {:.3}", hard.0, hard.1, hard.2);
        assert!(hard.0 > 2.0 * soft.0);
        assert!(hard.2 < 1.0);
    }

    // ---------------- MIDI pleyer ----------------

    use crate::midi::{MidiInfo, SeqEvent};

    fn sequence(events: Vec<SeqEvent>, mask: u32) -> Arc<Sequence> {
        let duration = events.last().map(|e| e.time).unwrap_or(0.0);
        Arc::new(Sequence {
            events,
            duration,
            info: MidiInfo {
                name: "t".into(),
                duration,
                notes: 0,
                channels: vec![],
                all_mask: 0xFFFF,
                piano_mask: 0,
            },
            position_ms: Default::default(),
            playing: Default::default(),
            orchestra: Default::default(),
            avg_note: [60.0; 16],
            channel_mask: std::sync::atomic::AtomicU32::new(mask),
            keys: Default::default(),
        })
    }

    fn ev(time: f64, channel: u8, kind: SeqKind) -> SeqEvent {
        SeqEvent { time, channel, kind }
    }

    /// Synth bilan: C4 ushlab turilgan ovoz bormi.
    fn c4_held(e: &Engine) -> bool {
        e.voices.iter().any(|v| v.note == 60 && v.is_held())
    }

    #[test]
    fn player_unison_note_survives_first_release() {
        // Ikki kanal bir xil C4: 1-kanal 0.1 s da, 2-kanal 0.3 s da qo'yib yuboradi.
        let seq = sequence(
            vec![
                ev(0.0, 0, SeqKind::NoteOn { note: 60, velocity: 0.8 }),
                ev(0.0, 1, SeqKind::NoteOn { note: 60, velocity: 0.8 }),
                ev(0.1, 0, SeqKind::NoteOff { note: 60 }),
                ev(0.3, 1, SeqKind::NoteOff { note: 60 }),
            ],
            0b11,
        );
        let mut e = synth();
        e.handle(Command::Play(seq.clone()));
        render(&mut e, (0.2 * SR) as usize);
        assert!(c4_held(&e), "1-kanal qo'yib yuborganda 2-kanalning notasi o'chib qoldi");
        assert_eq!(seq.active_keys(), vec![60]);
        render(&mut e, (0.2 * SR) as usize);
        assert!(!c4_held(&e), "oxirgi kanal qo'yib yuborganda nota o'chishi kerak");
        assert!(seq.active_keys().is_empty());
    }

    #[test]
    fn player_channel_mask_and_disable_midway() {
        let events = vec![
            ev(0.0, 0, SeqKind::NoteOn { note: 60, velocity: 0.8 }),
            ev(0.0, 1, SeqKind::NoteOn { note: 64, velocity: 0.8 }),
            ev(0.5, 0, SeqKind::NoteOff { note: 60 }),
            ev(0.5, 1, SeqKind::NoteOff { note: 64 }),
        ];
        // Faqat 1-kanal yoqilgan: E4 chalinmaydi.
        let mut e = synth();
        e.handle(Command::Play(sequence(events.clone(), 0b01)));
        render(&mut e, 4800);
        assert!(c4_held(&e));
        assert!(!e.voices.iter().any(|v| v.note == 64 && v.is_active()), "o'chirilgan kanal chalindi");

        // Chalish paytida kanal o'chirilsa, u boshlagan nota baribir yopiladi.
        let seq = sequence(events, 0b11);
        let mut e = synth();
        e.handle(Command::Play(seq.clone()));
        render(&mut e, 4800);
        seq.channel_mask.store(0b01, std::sync::atomic::Ordering::Relaxed);
        render(&mut e, (0.6 * SR) as usize);
        assert!(!e.voices.iter().any(|v| v.is_held()), "nota osilib qoldi");
    }

    // ---------------- Orkestr (torli cholg'ular) ----------------

    /// Sun'iy torli to'plam: har bir bankda 4 s lik sinus (chastota bank
    /// raqamiga bog'liq — qaysi bank chalganini ajratish uchun), kamonlilarda loop.
    fn test_strings() -> Arc<StringSet> {
        let rate = 44_100u32;
        let mut banks: [Option<Arc<SampleBank>>; 10] = Default::default();
        for (i, slot) in banks.iter_mut().enumerate() {
            let freq = 200.0 + 50.0 * i as f32; // namunaning asl chastotasi (root 60 da)
            let n = rate as usize * 4;
            let mut d: Vec<i16> = (0..n)
                .flat_map(|k| {
                    let s = ((2.0 * PI * freq * k as f32 / rate as f32).sin() * 16_000.0) as i16;
                    [s, s]
                })
                .collect();
            let looped = orchestra::STRINGS[i].2;
            let lp = if looped { crate::sfz::bake_loop(&mut d, rate) } else { None };
            *slot = Some(Arc::new(SampleBank {
                sample_rate: rate as f32,
                notes: vec![crate::sampler::Region {
                    lo: 0,
                    hi: 127,
                    vel_lo: 1,
                    vel_hi: 127,
                    root: 60,
                    data: d.into(),
                    gain: 1.0,
                    veltrack: 0.0,
                    keytrack: 1.0,
                    release: 0.3,
                    rt_decay: 0.0,
                    tune: 0.0,
                    lorand: 0.0,
                    hirand: 1.0,
                    seq_length: 1,
                    seq_position: 1,
                    loop_range: lp,
                }],
                release: vec![],
                trim: 1.0,
            }));
        }
        Arc::new(StringSet { banks, drums: None })
    }

    fn orchestra_engine() -> Engine {
        let mut e = grand();
        e.handle(Command::LoadStrings(test_strings()));
        e
    }

    #[test]
    fn orchestra_long_note_loops_past_sample_end() {
        // Skripka (program 40) C4 ni 10 s ushlab turadi — namuna atigi 4 s.
        let seq = sequence(
            vec![
                ev(0.0, 0, SeqKind::Program(40)),
                ev(0.0, 0, SeqKind::NoteOn { note: 60, velocity: 0.8 }),
                ev(10.0, 0, SeqKind::NoteOff { note: 60 }),
            ],
            0xFFFF,
        );
        seq.orchestra.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut e = orchestra_engine();
        e.handle(Command::Play(seq));
        render(&mut e, (8.0 * SR) as usize);
        let x = render(&mut e, 9600); // 8.0–8.2 s
        // Solo skripka banki (0) — 200 Hz.
        assert!(tone(&x, 200.0) > 0.05, "nota 8 s da ham yangrashi kerak (loop): {}", tone(&x, 200.0));
        assert!(e.sampler.iter().any(|v| v.is_active() && v.chan == 0 && v.bank == 1));
        render(&mut e, (3.0 * SR) as usize);
        assert!(!e.sampler.iter().any(|v| v.is_active()), "NoteOff dan keyin so'nishi kerak");
    }

    #[test]
    fn orchestra_routes_channels_and_isolates_live_keyboard() {
        // Kanal 0: skripkalar (48, o'rtacha 74), kanal 1: klavesin (6) → Grand.
        let mut seq = Arc::try_unwrap(sequence(
            vec![
                ev(0.0, 0, SeqKind::Program(48)),
                ev(0.0, 1, SeqKind::Program(6)),
                ev(0.0, 0, SeqKind::NoteOn { note: 60, velocity: 0.8 }),
                ev(0.0, 1, SeqKind::NoteOn { note: 60, velocity: 0.8 }),
                ev(5.0, 0, SeqKind::NoteOff { note: 60 }),
                ev(5.0, 1, SeqKind::NoteOff { note: 60 }),
            ],
            0xFFFF,
        ))
        .ok()
        .unwrap();
        seq.avg_note[0] = 74.0;
        seq.orchestra.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut e = orchestra_engine();
        e.handle(Command::Play(Arc::new(seq)));
        render(&mut e, 4800);
        // Skripkalar = STRINGS[2] → bank 3; klavesin → Grand (bank 0, LIVE).
        assert!(e.sampler.iter().any(|v| v.is_active() && v.bank == 3 && v.chan == 0), "skripkalar banki");
        assert!(e.sampler.iter().any(|v| v.is_active() && v.bank == 0 && v.chan == LIVE), "klavesin → Grand");

        // Klaviaturadan C4 qo'yib yuborilsa — torli ovozga tegmasligi kerak.
        e.handle(Command::NoteOff { note: 60 });
        assert!(
            e.sampler.iter().any(|v| v.bank == 3 && v.state == SamplerState::Held),
            "jonli NoteOff torli notani o'chirib qo'ydi"
        );
    }

    #[test]
    fn orchestra_pizzicato_program_switch() {
        // Program 48 → 45 (pizzicato) → nota pizz bankida chalinadi.
        let mut seq = Arc::try_unwrap(sequence(
            vec![
                ev(0.0, 0, SeqKind::Program(48)),
                ev(0.0, 0, SeqKind::NoteOn { note: 60, velocity: 0.8 }),
                ev(0.5, 0, SeqKind::NoteOff { note: 60 }),
                ev(1.0, 0, SeqKind::Program(45)),
                ev(1.0, 0, SeqKind::NoteOn { note: 62, velocity: 0.8 }),
                ev(1.5, 0, SeqKind::NoteOff { note: 62 }),
            ],
            0xFFFF,
        ))
        .ok()
        .unwrap();
        seq.avg_note[0] = 74.0;
        seq.orchestra.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut e = orchestra_engine();
        e.handle(Command::Play(Arc::new(seq)));
        render(&mut e, (1.1 * SR) as usize);
        // Skripkalar (pizz.) = STRINGS[3] → bank 4.
        assert!(e.sampler.iter().any(|v| v.is_active() && v.note == 62 && v.bank == 4));
    }

    /// MIDI faylni haqiqiy Salamander banki bilan WAV ga render qiladi va tahlil qiladi:
    /// `MIDI_FILE=... OUT_WAV=... cargo test --lib -- --ignored --nocapture render_midi`
    #[test]
    #[ignore]
    fn render_midi_to_wav() {
        let path = std::env::var("MIDI_FILE").expect("MIDI_FILE kerak");
        let out = std::env::var("OUT_WAV").expect("OUT_WAV kerak");
        let bytes = std::fs::read(&path).unwrap();
        let seq = Arc::new(crate::midi::parse(&bytes, "test").unwrap());
        println!(
            "MIDI: {:.1} s, {} nota, kanallar: {:?}",
            seq.duration,
            seq.info.notes,
            seq.info.channels.iter().map(|c| (c.channel, c.name.clone(), c.program, c.notes)).collect::<Vec<_>>()
        );
        let pedals = seq.events.iter().filter(|e| matches!(e.kind, SeqKind::Pedal(_))).count();
        println!("pedal hodisalari: {pedals}");

        let base = std::env::var("LOCALAPPDATA").unwrap();
        let dir = std::path::Path::new(&base).join("uz.alien.minstrument").join("samples");
        let sfz_path = crate::sfz::find_sfz(&dir, "salamander").unwrap();
        let specs = crate::sfz::thin_layers(
            crate::sfz::parse(&std::fs::read_to_string(&sfz_path).unwrap(), sfz_path.parent().unwrap()),
            2,
        );
        let bank = Arc::new(crate::sfz::load_bank(&specs, false, &std::sync::atomic::AtomicUsize::new(0)).unwrap());

        let mut e = Engine::new(SR);
        e.handle(Command::Set(Param::Instrument, 2.0));
        // ORCHESTRA=0 — hammasi Grand'da; aks holda torli kanallar VSCO'da.
        if std::env::var("ORCHESTRA").map_or(true, |v| v != "0") {
            let l = crate::orchestra::load(&dir.join("VSCO-2-CE"), Some(&bank), |_, _| {});
            println!("torli cholg'ular: {:?}, {} MB, xatolar {:?}", l.names, l.bytes / 1048576, l.errors);
            for (i, b) in l.set.banks.iter().enumerate() {
                if let Some(b) = b {
                    let loops = b.notes.iter().filter(|r| r.loop_range.is_some()).count();
                    println!(
                        "  {:24} regionlar {:3}, loop {:3}, trim {:.3} ({:+.1} dB)",
                        crate::orchestra::name(i),
                        b.notes.len(),
                        loops,
                        b.trim,
                        20.0 * b.trim.log10()
                    );
                }
            }
            e.handle(Command::LoadStrings(Arc::new(l.set)));
        } else {
            seq.orchestra.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        e.handle(Command::LoadBank(bank));
        // MASK=0x.. — faqat shu kanallar (solo tekshiruv); RENDER_SECS — qisqa render.
        if let Some(m) = std::env::var("MASK").ok().and_then(|m| u32::from_str_radix(m.trim_start_matches("0x"), 16).ok()) {
            seq.channel_mask.store(m, std::sync::atomic::Ordering::Relaxed);
        }
        e.handle(Command::Play(seq.clone()));

        let t = std::time::Instant::now();
        let full = (seq.duration + 3.5) * SR as f64;
        let total = std::env::var("RENDER_SECS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .map_or(full, |s| (s * SR as f64).min(full)) as usize;
        let mut pcm: Vec<i16> = Vec::with_capacity(total * 2);
        let (mut peak, mut clipped, mut max_voices) = (0f32, 0usize, 0usize);
        for i in 0..total {
            let (l, r) = e.next_frame();
            for s in [l, r] {
                peak = peak.max(s.abs());
                if s.abs() > 0.99 {
                    clipped += 1;
                }
                pcm.push((s.clamp(-1.0, 1.0) * 32767.0) as i16);
            }
            if i % 256 == 0 {
                max_voices = max_voices.max(e.sampler.iter().filter(|v| v.is_active()).count());
            }
        }
        let el = t.elapsed().as_secs_f64();
        let rms_all = (pcm.iter().map(|s| (*s as f64 / 32768.0).powi(2)).sum::<f64>() / pcm.len() as f64).sqrt();
        println!(
            "render: {:.1} s audio {:.1} s da (real vaqtdan {:.0}x tez) | peak {:.3} ({:+.1} dBFS) | rms {:+.1} dBFS | clipping {} namuna | max ovoz {}/{} | olib qo'yilgan ovoz {} (eshitiladigan {})",
            total as f64 / SR as f64,
            el,
            total as f64 / SR as f64 / el,
            peak,
            20.0 * peak.log10(),
            20.0 * rms_all.log10(),
            clipped,
            max_voices,
            MAX_SAMPLER_VOICES,
            e.sampler_steals,
            e.sampler_loud_steals
        );
        if total as f64 >= full - 1.0 {
            assert!(!seq.playing.load(std::sync::atomic::Ordering::Relaxed), "pleyer tugamadi");
        }

        // 16-bit stereo WAV.
        let mut w = Vec::with_capacity(44 + pcm.len() * 2);
        let data_len = (pcm.len() * 2) as u32;
        w.extend_from_slice(b"RIFF");
        w.extend_from_slice(&(36 + data_len).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        w.extend_from_slice(&16u32.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&2u16.to_le_bytes());
        w.extend_from_slice(&(SR as u32).to_le_bytes());
        w.extend_from_slice(&(SR as u32 * 4).to_le_bytes());
        w.extend_from_slice(&4u16.to_le_bytes());
        w.extend_from_slice(&16u16.to_le_bytes());
        w.extend_from_slice(b"data");
        w.extend_from_slice(&data_len.to_le_bytes());
        for s in pcm {
            w.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&out, w).unwrap();
        println!("WAV: {out}");
    }

    /// Ishlash tezligi: `cargo test --release -- --ignored --nocapture perf`
    #[test]
    #[ignore]
    fn perf_worst_case() {
        let mut e = piano();
        e.handle(Command::Set(Param::Room, 0.5));
        e.handle(Command::Pedal(true));
        for i in 0..MAX_PIANO_VOICES as u8 {
            e.handle(Command::NoteOn { note: 24 + i * 2, velocity: 1.0 });
        }
        let t = std::time::Instant::now();
        let mut acc = 0.0;
        for _ in 0..48_000 {
            acc += e.next_frame().0;
        }
        let el = t.elapsed();
        println!(
            "1 s audio ({} ovoz) {:.1} ms da hisoblandi = CPU {:.1}% (acc {acc})",
            MAX_PIANO_VOICES,
            el.as_secs_f64() * 1000.0,
            el.as_secs_f64() * 100.0
        );
    }
}
