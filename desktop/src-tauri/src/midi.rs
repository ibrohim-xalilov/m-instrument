//! Standart MIDI fayl (SMF) → soniyalarda belgilangan hodisalar ro'yxati.
//!
//! Dvigatel bu ro'yxatni audio oqimi ichida namuna aniqligida chaladi
//! (engine.rs, `Command::Play`), shuning uchun ritm thread uyqusiga
//! bog'liq emas va "suzmaydi".

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SeqKind {
    NoteOn { note: u8, velocity: f32 },
    NoteOff { note: u8 },
    Pedal(bool),
    /// Cholg'u almashishi (masalan, arco → pizzicato).
    Program(u8),
    /// CC7 (kanal balandligi), CC10 (stereo joy), CC11 (ifoda/dinamika).
    Control { cc: u8, value: u8 },
}

#[derive(Clone, Copy, Debug)]
pub struct SeqEvent {
    /// Boshidan boshlab soniyalar.
    pub time: f64,
    /// MIDI kanal (0..=15).
    pub channel: u8,
    pub kind: SeqKind,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChannelInfo {
    /// 1..=16 (odamlar uchun).
    pub channel: u8,
    /// Shu kanal notalari turgan trek nomi (masalan "Violini I").
    pub name: String,
    /// General MIDI cholg'u raqami (0 = Acoustic Grand Piano).
    pub program: u8,
    pub notes: usize,
    /// GM pianino oilasi (0–7: pianinolar, klavesin, klavinet).
    pub piano: bool,
    /// O'rtacha nota balandligi (torli cholg'uni registr bo'yicha tanlash uchun).
    pub avg_note: f32,
    /// Orkestr rejimida qaysi torli cholg'uda chalinadi (boshlang'ich program bo'yicha).
    pub orchestra: Option<String>,
}

#[derive(Debug, Serialize, Clone)]
pub struct MidiInfo {
    pub name: String,
    pub duration: f64,
    /// Barcha kanallardagi notalar soni (baraban ham).
    pub notes: usize,
    pub channels: Vec<ChannelInfo>,
    /// Notasi bor hamma kanal, baraban ham (bit = kanal 0..15).
    pub all_mask: u32,
    /// Faqat pianino oilasidagi kanallar (bo'lmasa 0).
    pub piano_mask: u32,
}

/// Chalish uchun tayyor ketma-ketlik. Atomiklar orqali dvigatel
/// interfeysga holatni bildiradi (audio thread'da qulf yo'q).
pub struct Sequence {
    pub events: Vec<SeqEvent>,
    pub duration: f64,
    pub info: MidiInfo,
    pub position_ms: AtomicU64,
    pub playing: AtomicBool,
    /// Qaysi kanallar chalinadi (bit = kanal). Chalish paytida ham o'zgartirish mumkin.
    pub channel_mask: AtomicU32,
    /// Orkestr rejimi: torli kanallar o'z cholg'usida (VSCO) chalinadi;
    /// o'chiq bo'lsa — hammasi tanlangan asbobda.
    pub orchestra: AtomicBool,
    /// Har kanalning o'rtacha nota balandligi (0..15).
    pub avg_note: [f32; 16],
    /// Hozir bosilgan notalar (128 bit) — klaviaturada ko'rsatish uchun.
    pub keys: [AtomicU64; 2],
}

impl Sequence {
    pub fn channel_enabled(&self, ch: u8) -> bool {
        self.channel_mask.load(Ordering::Relaxed) & (1 << ch) != 0
    }

    pub fn reset(&self) {
        self.position_ms.store(0, Ordering::Relaxed);
        self.playing.store(false, Ordering::Relaxed);
        self.keys[0].store(0, Ordering::Relaxed);
        self.keys[1].store(0, Ordering::Relaxed);
    }

    pub fn set_key(&self, note: u8, down: bool) {
        let (w, b) = ((note as usize / 64).min(1), note % 64);
        if down {
            self.keys[w].fetch_or(1 << b, Ordering::Relaxed);
        } else {
            self.keys[w].fetch_and(!(1 << b), Ordering::Relaxed);
        }
    }

    pub fn active_keys(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (w, word) in self.keys.iter().enumerate() {
            let bits = word.load(Ordering::Relaxed);
            for b in 0..64 {
                if bits & (1 << b) != 0 {
                    out.push((w * 64 + b) as u8);
                }
            }
        }
        out
    }
}

/// Hodisa turi bir vaqtga to'g'ri kelganda tartibi: avval nota o'chadi,
/// keyin pedal, keyin yangi nota (qayta chalingan nota kesilib qolmasin).
fn rank(k: &SeqKind) -> u8 {
    match k {
        SeqKind::NoteOff { .. } => 0,
        SeqKind::Pedal(_) | SeqKind::Program(_) | SeqKind::Control { .. } => 1,
        SeqKind::NoteOn { .. } => 2,
    }
}

pub fn parse(bytes: &[u8], name: &str) -> Result<Sequence, String> {
    let smf = Smf::parse(bytes).map_err(|e| format!("MIDI faylni o'qib bo'lmadi: {e}"))?;

    // 1) Hamma treklardan hodisalarni absolyut tik bilan yig'amiz.
    #[derive(Clone, Copy)]
    enum Raw {
        Tempo(u32),
        Program(u8, u8),
        Ev(u8, SeqKind),
    }
    let mut raw: Vec<(u64, usize, Raw)> = Vec::new();
    let mut track_names = vec![String::new(); smf.tracks.len()];
    for (ti, track) in smf.tracks.iter().enumerate() {
        let mut tick = 0u64;
        for ev in track {
            tick += ev.delta.as_int() as u64;
            let item = match ev.kind {
                TrackEventKind::Meta(MetaMessage::TrackName(n)) => {
                    if track_names[ti].is_empty() {
                        track_names[ti] = String::from_utf8_lossy(n).trim().to_string();
                    }
                    continue;
                }
                TrackEventKind::Meta(MetaMessage::Tempo(t)) => Raw::Tempo(t.as_int()),
                TrackEventKind::Midi { channel, message } => {
                    let ch = channel.as_int();
                    match message {
                        MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => Raw::Ev(
                            ch,
                            SeqKind::NoteOn { note: key.as_int(), velocity: vel.as_int() as f32 / 127.0 },
                        ),
                        MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                            Raw::Ev(ch, SeqKind::NoteOff { note: key.as_int() })
                        }
                        MidiMessage::Controller { controller, value } if controller.as_int() == 64 => {
                            Raw::Ev(ch, SeqKind::Pedal(value.as_int() >= 64))
                        }
                        MidiMessage::Controller { controller, value } if matches!(controller.as_int(), 7 | 10 | 11) => {
                            Raw::Ev(ch, SeqKind::Control { cc: controller.as_int(), value: value.as_int() })
                        }
                        MidiMessage::ProgramChange { program } => Raw::Program(ch, program.as_int()),
                        _ => continue,
                    }
                }
                _ => continue,
            };
            raw.push((tick, ti, item));
        }
    }
    raw.sort_by_key(|(tick, ti, r)| {
        let r = match r {
            Raw::Tempo(_) | Raw::Program(..) => 0,
            Raw::Ev(_, k) => 1 + rank(k),
        };
        (*tick, r, *ti)
    });

    // 2) Kanallar: qaysi cholg'u, nechta nota, qaysi trekda.
    let mut program = [0u8; 16];
    let mut program_set = [false; 16];
    let mut counts = [0usize; 16];
    let mut note_sum = [0f64; 16];
    let mut names: [Option<usize>; 16] = [None; 16];
    for (_, ti, r) in &raw {
        match *r {
            Raw::Program(ch, p) if !program_set[ch as usize] => {
                program[ch as usize] = p;
                program_set[ch as usize] = true;
            }
            Raw::Ev(ch, SeqKind::NoteOn { note, .. }) => {
                counts[ch as usize] += 1;
                note_sum[ch as usize] += note as f64;
                names[ch as usize].get_or_insert(*ti);
            }
            _ => {}
        }
    }
    let mut avg_note = [60f32; 16];
    for ch in 0..16 {
        if counts[ch] > 0 {
            avg_note[ch] = (note_sum[ch] / counts[ch] as f64) as f32;
        }
    }
    // 10-kanal (indeks 9) — GM barabanlari: baraban to'plamida chalinadi,
    // "faqat piano" rejimiga kirmaydi.
    let has_notes = |ch: usize| counts[ch] > 0;
    let all_mask: u32 = (0..16).filter(|&ch| has_notes(ch)).map(|ch| 1 << ch).sum();
    let piano_mask: u32 =
        (0..16).filter(|&ch| has_notes(ch) && ch != 9 && program[ch] <= 7).map(|ch| 1 << ch).sum();

    // 3) Tik → soniya (tempo o'zgarishlari bilan).
    let (ppq, fixed_tick_secs) = match smf.header.timing {
        Timing::Metrical(t) => (t.as_int().max(1) as f64, None),
        Timing::Timecode(fps, sub) => (1.0, Some(1.0 / (fps.as_f32() as f64 * sub.max(1) as f64))),
    };
    let mut tempo_us = 500_000.0f64; // 120 BPM
    let mut last_tick = 0u64;
    let mut secs = 0.0f64;
    let mut events = Vec::new();
    for (tick, _, r) in raw {
        let dt = (tick - last_tick) as f64;
        secs += match fixed_tick_secs {
            Some(s) => dt * s,
            None => dt * tempo_us / 1_000_000.0 / ppq,
        };
        last_tick = tick;
        match r {
            Raw::Tempo(t) => tempo_us = t.max(1) as f64,
            Raw::Ev(ch, kind) if all_mask & (1 << ch) != 0 => {
                events.push(SeqEvent { time: secs, channel: ch, kind })
            }
            Raw::Program(ch, p) if all_mask & (1 << ch) != 0 => {
                events.push(SeqEvent { time: secs, channel: ch, kind: SeqKind::Program(p) })
            }
            _ => {}
        }
    }
    if all_mask == 0 {
        return Err("Faylda chalinadigan nota topilmadi".into());
    }
    let duration = events.last().map(|e| e.time).unwrap_or(0.0);
    let notes = (0..16).filter(|&ch| has_notes(ch)).map(|ch| counts[ch]).sum();
    let channels = (0..16)
        .filter(|&ch| counts[ch] > 0)
        .map(|ch| ChannelInfo {
            channel: ch as u8 + 1,
            name: names[ch].map(|t| track_names[t].clone()).unwrap_or_default(),
            program: program[ch],
            notes: counts[ch],
            piano: ch != 9 && program[ch] <= 7,
            avg_note: avg_note[ch],
            orchestra: if ch == 9 {
                Some("Baraban".to_string())
            } else {
                crate::orchestra::route(program[ch], avg_note[ch]).map(|i| crate::orchestra::name(i).to_string())
            },
        })
        .collect();

    Ok(Sequence {
        info: MidiInfo { name: name.to_string(), duration, notes, channels, all_mask, piano_mask },
        events,
        duration,
        position_ms: AtomicU64::new(0),
        playing: AtomicBool::new(false),
        // Standart: hamma kanal (fayldagi barcha notalar eshitilsin).
        channel_mask: AtomicU32::new(all_mask),
        orchestra: AtomicBool::new(true),
        avg_note,
        keys: [AtomicU64::new(0), AtomicU64::new(0)],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kichik MIDI fayl yasaydi: format 1, 480 PPQ, tempo trekida 120 → 60 BPM.
    fn build_midi() -> Vec<u8> {
        fn vlq(mut v: u32, out: &mut Vec<u8>) {
            let mut buf = vec![(v & 0x7F) as u8];
            v >>= 7;
            while v > 0 {
                buf.push((v & 0x7F) as u8 | 0x80);
                v >>= 7;
            }
            out.extend(buf.iter().rev());
        }
        fn track(events: &[(u32, &[u8])]) -> Vec<u8> {
            let mut body = Vec::new();
            for (d, e) in events {
                vlq(*d, &mut body);
                body.extend_from_slice(e);
            }
            body.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
            let mut t = b"MTrk".to_vec();
            t.extend_from_slice(&(body.len() as u32).to_be_bytes());
            t.extend(body);
            t
        }
        let mut f = b"MThd".to_vec();
        f.extend_from_slice(&6u32.to_be_bytes());
        f.extend_from_slice(&[0, 1, 0, 3, 0x01, 0xE0]); // format 1, 3 trek, 480 PPQ
        // Tempo: boshida 120 BPM (500000 us), 1 beat dan keyin 60 BPM (1000000 us).
        f.extend(track(&[(0, &[0xFF, 0x51, 3, 0x07, 0xA1, 0x20]), (480, &[0xFF, 0x51, 3, 0x0F, 0x42, 0x40])]));
        // Pianino (kanal 1): C4 0 da, pedal, 1 beat da o'chadi (vel=0 NoteOn), E4 2 beat da.
        f.extend(track(&[
            (0, &[0xC0, 0x00]),
            (0, &[0x90, 60, 100]),
            (0, &[0xB0, 64, 127]),
            (480, &[0x90, 60, 0]),
            (480, &[0x90, 64, 80]),
            (240, &[0x80, 64, 0]),
            (0, &[0xB0, 64, 0]),
        ]));
        // Skripka (kanal 2, program 40) va baraban (kanal 10).
        f.extend(track(&[(0, &[0xC1, 40]), (0, &[0x91, 72, 90]), (0, &[0x99, 36, 90]), (960, &[0x81, 72, 0])]));
        f
    }

    #[test]
    fn parses_tempo_map_and_channels() {
        let s = parse(&build_midi(), "t").unwrap();
        // Pianino (2) + skripka (1) + baraban (1) notalari.
        assert_eq!(s.info.notes, 4);
        let ch: Vec<_> = s.info.channels.iter().map(|c| (c.channel, c.program, c.piano)).collect();
        assert_eq!(ch, vec![(1, 0, true), (2, 40, false), (10, 0, false)]);
        assert_eq!((s.info.all_mask, s.info.piano_mask), (0b10_0000_0011, 0b01));
        assert_eq!(s.info.channels[2].orchestra.as_deref(), Some("Baraban"));
        // Standart: hamma kanal chalinadi, baraban ham.
        assert!(s.channel_enabled(0) && s.channel_enabled(1) && s.channel_enabled(9));
        assert!(s.events.iter().any(|e| e.channel == 9 && matches!(e.kind, SeqKind::NoteOn { note: 36, .. })));

        // Skripka: 0 s da boshlanib, 960 tik (0.5 s + 1.0 s) da tugaydi.
        let violin: Vec<_> =
            s.events.iter().filter(|e| e.channel == 1).map(|e| ((e.time * 1000.0).round() as i64, e.kind)).collect();
        assert_eq!(
            violin,
            vec![
                (0, SeqKind::Program(40)),
                (0, SeqKind::NoteOn { note: 72, velocity: 90.0 / 127.0 }),
                (1500, SeqKind::NoteOff { note: 72 })
            ]
        );
        assert_eq!(s.avg_note[0], 62.0); // (60 + 64) / 2
        assert_eq!(s.avg_note[1], 72.0);

        let ev: Vec<_> = s
            .events
            .iter()
            .filter(|e| e.channel == 0)
            .map(|e| ((e.time * 1000.0).round() as i64, e.kind))
            .collect();
        assert_eq!(
            ev,
            vec![
                // Bir vaqtda: program va pedal notadan oldin (rank: off < pedal/program < on).
                (0, SeqKind::Program(0)),
                (0, SeqKind::Pedal(true)),
                (0, SeqKind::NoteOn { note: 60, velocity: 100.0 / 127.0 }),
                // 1 beat @120 BPM = 0.5 s
                (500, SeqKind::NoteOff { note: 60 }),
                // keyingi beat @60 BPM = +1.0 s
                (1500, SeqKind::NoteOn { note: 64, velocity: 80.0 / 127.0 }),
                (2000, SeqKind::NoteOff { note: 64 }),
                (2000, SeqKind::Pedal(false)),
            ]
        );
        assert!((s.duration - 2.0).abs() < 1e-9);
    }

    /// Fayl tahlili: `MIDI_FILE=... cargo test --lib -- --ignored --nocapture midi_inspect`
    #[test]
    #[ignore]
    fn midi_inspect() {
        let path = std::env::var("MIDI_FILE").unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let smf = Smf::parse(&bytes).unwrap();
        println!("format {:?}, timing {:?}, treklar {}", smf.header.format, smf.header.timing, smf.tracks.len());
        for (i, t) in smf.tracks.iter().enumerate() {
            let mut name = String::new();
            let mut programs = std::collections::BTreeSet::new();
            let mut notes = std::collections::BTreeMap::<u8, usize>::new();
            for e in t {
                match e.kind {
                    TrackEventKind::Meta(MetaMessage::TrackName(n)) => name = String::from_utf8_lossy(n).to_string(),
                    TrackEventKind::Midi { channel, message: MidiMessage::ProgramChange { program } } => {
                        programs.insert((channel.as_int() + 1, program.as_int()));
                    }
                    TrackEventKind::Midi { channel, message: MidiMessage::NoteOn { vel, .. } } if vel.as_int() > 0 => {
                        *notes.entry(channel.as_int() + 1).or_default() += 1;
                    }
                    _ => {}
                }
            }
            println!("  trek {i:2} {name:?}: program {programs:?}, notalar (kanal→soni) {notes:?}");
        }
        // Kanal bo'yicha: program almashinuvlari (vaqt bilan), CC7/CC11, nota oralig'i, eng uzun nota.
        let ppq = match smf.header.timing {
            Timing::Metrical(t) => t.as_int() as f64,
            _ => 480.0,
        };
        for (i, t) in smf.tracks.iter().enumerate() {
            let mut tick = 0u64;
            let mut on: std::collections::HashMap<u8, u64> = Default::default();
            let (mut lo, mut hi, mut longest, mut sum, mut n) = (127u8, 0u8, 0u64, 0u64, 0u64);
            let mut progs = Vec::new();
            let mut cc = std::collections::BTreeMap::<u8, usize>::new();
            for e in t {
                tick += e.delta.as_int() as u64;
                if let TrackEventKind::Midi { message, .. } = e.kind {
                    match message {
                        MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                            let k = key.as_int();
                            lo = lo.min(k);
                            hi = hi.max(k);
                            sum += k as u64;
                            n += 1;
                            on.insert(k, tick);
                        }
                        MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                            if let Some(s) = on.remove(&key.as_int()) {
                                longest = longest.max(tick - s);
                            }
                        }
                        MidiMessage::ProgramChange { program } => progs.push((tick as f64 / ppq, program.as_int())),
                        MidiMessage::Controller { controller, .. } => *cc.entry(controller.as_int()).or_default() += 1,
                        _ => {}
                    }
                }
            }
            if n > 0 {
                println!(
                    "  trek {i}: nota {lo}..{hi} (o'rtacha {:.0}), eng uzun {:.1} beat, program(beat) {:?}, CC {:?}",
                    sum as f64 / n as f64,
                    longest as f64 / ppq,
                    progs,
                    cc
                );
            }
        }
        let s = parse(&bytes, "x").unwrap();
        println!(
            "{} nota; all_mask {:#06x}, piano_mask {:#06x}; kanallar {:?}",
            s.info.notes,
            s.info.all_mask,
            s.info.piano_mask,
            s.info.channels.iter().map(|c| (c.channel, c.name.clone(), c.program, c.notes, c.piano)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse(b"not a midi file", "x").is_err());
    }
}
