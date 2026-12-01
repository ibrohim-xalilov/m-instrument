mod audio;
mod basic_pitch;
mod drums;
mod engine;
mod midi;
mod orchestra;
mod piano;
mod pyin;
mod reverb;
mod sampler;
mod separate;
mod sfz;
mod stems;
mod transcribe;
#[cfg(windows)]
mod wasapi_exclusive;

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Serialize;
use tauri::{Manager, State};

use audio::{AudioInfo, Running};
use engine::{Command, Param};
use sampler::SampleBank;

struct AudioSlot {
    running: Option<Running>,
    /// Oxirgi ishga tushirish xatosi (audio umuman ochilmagan bo'lsa).
    error: Option<String>,
    /// Yuklangan namunalar banki — audio qayta ochilganda yangi dvigatelga
    /// ham yuboriladi.
    bank: Option<Arc<SampleBank>>,
    strings: Option<Arc<orchestra::StringSet>>,
}

struct Audio(Mutex<AudioSlot>);

impl Audio {
    fn new(exclusive: bool) -> Self {
        let slot = match audio::start(exclusive) {
            Ok(r) => AudioSlot { running: Some(r), error: None, bank: None, strings: None },
            Err(e) => {
                eprintln!("[audio] {e}");
                AudioSlot { running: None, error: Some(e), bank: None, strings: None }
            }
        };
        Audio(Mutex::new(slot))
    }

    fn set_bank(&self, bank: Arc<SampleBank>) {
        if let Ok(mut slot) = self.0.lock() {
            slot.bank = Some(bank.clone());
            if let Some(r) = slot.running.as_mut() {
                let _ = r.tx.push(Command::LoadBank(bank));
            }
        }
    }

    fn set_strings(&self, set: Arc<orchestra::StringSet>) {
        if let Ok(mut slot) = self.0.lock() {
            slot.strings = Some(set.clone());
            if let Some(r) = slot.running.as_mut() {
                let _ = r.tx.push(Command::LoadStrings(set));
            }
        }
    }

    fn send(&self, cmd: Command) -> Result<(), String> {
        let mut slot = self.0.lock().map_err(|_| "Audio qulfi buzilgan")?;
        let r = slot.running.as_mut().ok_or("Audio ishlamayapti")?;
        r.tx.push(cmd).map_err(|_| "Buyruqlar navbati to'lgan".into())
    }

    fn info(&self) -> Result<AudioInfo, String> {
        let slot = self.0.lock().map_err(|_| "Audio qulfi buzilgan")?;
        match (&slot.running, &slot.error) {
            (Some(r), _) => Ok(r.info.clone()),
            (None, Some(e)) => Err(e.clone()),
            (None, None) => Err("Audio ishlamayapti".into()),
        }
    }

    fn restart(&self, exclusive: bool) -> Result<AudioInfo, String> {
        let mut slot = self.0.lock().map_err(|_| "Audio qulfi buzilgan")?;
        // Avval eskisini yopamiz — exclusive qurilmani bo'shatishi kerak.
        if let Some(old) = slot.running.take() {
            old.stop();
        }
        match audio::start(exclusive) {
            Ok(mut r) => {
                let info = r.info.clone();
                if let Some(bank) = slot.bank.clone() {
                    let _ = r.tx.push(Command::LoadBank(bank));
                }
                if let Some(set) = slot.strings.clone() {
                    let _ = r.tx.push(Command::LoadStrings(set));
                }
                slot.running = Some(r);
                slot.error = None;
                Ok(info)
            }
            Err(e) => {
                slot.error = Some(e.clone());
                Err(e)
            }
        }
    }
}

#[tauri::command]
fn note_on(audio: State<Audio>, note: u8, velocity: f32) -> Result<(), String> {
    audio.send(Command::NoteOn { note, velocity })
}

#[tauri::command]
fn note_off(audio: State<Audio>, note: u8) -> Result<(), String> {
    audio.send(Command::NoteOff { note })
}

#[tauri::command]
fn all_notes_off(audio: State<Audio>) -> Result<(), String> {
    audio.send(Command::AllNotesOff)
}

#[tauri::command]
fn pedal(audio: State<Audio>, down: bool) -> Result<(), String> {
    audio.send(Command::Pedal(down))
}

#[tauri::command]
fn set_param(audio: State<Audio>, name: String, value: f32) -> Result<(), String> {
    let param = Param::parse(&name).ok_or_else(|| format!("Noma'lum parametr: {name}"))?;
    audio.send(Command::Set(param, value))
}

#[tauri::command]
fn audio_info(audio: State<Audio>) -> Result<AudioInfo, String> {
    audio.info()
}

/// Audio rejimini almashtiradi. Dvigatel yangidan yaratiladi, shuning
/// uchun interfeys keyin barcha parametrlarni qayta yuborishi kerak.
#[tauri::command]
fn set_audio_mode(audio: State<Audio>, exclusive: bool) -> Result<AudioInfo, String> {
    audio.restart(exclusive)
}

// ---------------- MIDI pleyer ----------------

#[derive(Default)]
struct Midi(Mutex<Option<Arc<midi::Sequence>>>);

fn load_midi(midi: &Midi, bytes: &[u8], name: &str) -> Result<midi::MidiInfo, String> {
    let seq = midi::parse(bytes, name)?;
    let info = seq.info.clone();
    *midi.0.lock().map_err(|_| "MIDI qulfi buzilgan")? = Some(Arc::new(seq));
    Ok(info)
}

/// Interfeysdan tanlangan fayl (baytlari bilan).
#[tauri::command]
fn midi_load(midi: State<Midi>, audio: State<Audio>, bytes: Vec<u8>, name: String) -> Result<midi::MidiInfo, String> {
    let _ = audio.send(Command::Stop);
    load_midi(&midi, &bytes, &name)
}

/// Diskdagi fayl yo'li bilan (tekshiruv va kelajakdagi "so'nggi fayllar" uchun).
#[tauri::command]
fn midi_load_path(midi: State<Midi>, audio: State<Audio>, path: String) -> Result<midi::MidiInfo, String> {
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let name = std::path::Path::new(&path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or(path.clone());
    let _ = audio.send(Command::Stop);
    load_midi(&midi, &bytes, &name)
}

// ---------------- Audio → nota (pianino transkripsiyasi) ----------------

#[derive(Clone, Serialize)]
#[serde(tag = "state", rename_all = "lowercase")]
enum TxStatus {
    Idle,
    Decoding { name: String },
    Running { name: String, done: usize, total: usize },
    Done { name: String, notes: usize, pedals: usize, duration: f64, seconds: f32 },
    Error { message: String },
}

struct Tx {
    status: Mutex<TxStatus>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    /// Oxirgi natija (.mid saqlash uchun): fayl nomi va MIDI baytlari.
    last: Mutex<Option<(String, Vec<u8>)>>,
}

fn model_path(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    Ok(app.path().app_local_data_dir().map_err(|e| e.to_string())?.join("samples/models/piano_transcription.onnx"))
}

/// Audio faylni (WAV/MP3/FLAC/OGG) fonda notalarga aylantiradi; natija
/// MIDI pleyerga yuklanadi (darhol chalish mumkin).
#[tauri::command]
fn transcribe_start(app: tauri::AppHandle, tx: State<Tx>, path: String) -> Result<(), String> {
    {
        let st = tx.status.lock().map_err(|_| "qulf buzilgan")?;
        if matches!(*st, TxStatus::Decoding { .. } | TxStatus::Running { .. }) {
            return Err("Transkripsiya allaqachon ketmoqda".into());
        }
    }
    let name = std::path::Path::new(&path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.clone());
    tx.cancel.store(false, Ordering::Relaxed);
    *tx.status.lock().unwrap() = TxStatus::Decoding { name: name.clone() };

    std::thread::Builder::new()
        .name("transcribe".into())
        .spawn(move || {
            let tx = app.state::<Tx>();
            let set = |s: TxStatus| {
                if let Ok(mut st) = tx.status.lock() {
                    *st = s;
                }
            };
            let result = (|| -> Result<TxStatus, String> {
                let t0 = Instant::now();
                let (pcm, rate) = transcribe::decode_file(std::path::Path::new(&path), &tx.cancel)?;
                let audio = transcribe::resample(&pcm, rate, transcribe::SAMPLE_RATE, &tx.cancel).ok_or("To'xtatildi")?;
                drop(pcm);
                let duration = audio.len() as f64 / transcribe::SAMPLE_RATE as f64;

                // Model har gal yuklanadi (~0.4 s) va ishdan keyin bo'shatiladi:
                // ONNX Runtime ichki xotira zaxirasini (~800 MB) sessiya yopilguncha
                // qaytarmaydi — ilova doim shuncha xotira egallab turmasin.
                let mp = model_path(&app)?;
                if !mp.is_file() {
                    return Err(format!("Model topilmadi: {}", mp.display()));
                }
                let mut model = transcribe::Transcriber::load(&mp)?;
                let frames = model.infer(
                    &audio,
                    &mut |done, total| set(TxStatus::Running { name: name.clone(), done, total }),
                    &tx.cancel,
                )?;
                drop(model);
                drop(audio);

                let (notes, pedals) = transcribe::postprocess(&frames);
                let bytes = transcribe::to_midi(&notes, &pedals);
                let midi_name = format!("{} (transkripsiya)", name);
                let audio_state = app.state::<Audio>();
                let _ = audio_state.send(Command::Stop);
                load_midi(&app.state::<Midi>(), &bytes, &midi_name)?;
                *tx.last.lock().map_err(|_| "qulf buzilgan")? = Some((name.clone(), bytes));
                Ok(TxStatus::Done {
                    name: name.clone(),
                    notes: notes.len(),
                    pedals: pedals.len(),
                    duration,
                    seconds: t0.elapsed().as_secs_f32(),
                })
            })();
            set(result.unwrap_or_else(|message| TxStatus::Error { message }));
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn transcribe_status(tx: State<Tx>) -> TxStatus {
    tx.status.lock().map(|s| s.clone()).unwrap_or(TxStatus::Idle)
}

#[tauri::command]
fn transcribe_cancel(tx: State<Tx>) {
    tx.cancel.store(true, Ordering::Relaxed);
}

/// Oxirgi transkripsiya natijasini .mid fayl sifatida saqlaydi.
#[tauri::command]
fn transcribe_save(tx: State<Tx>, path: String) -> Result<(), String> {
    let last = tx.last.lock().map_err(|_| "qulf buzilgan")?;
    let (_, bytes) = last.as_ref().ok_or("Hali transkripsiya qilinmagan")?;
    std::fs::write(&path, bytes).map_err(|e| format!("{path}: {e}"))
}

// ---------------- Qo'shiqni qismlarga ajratish (Demucs) ----------------

#[derive(Clone, Serialize)]
#[serde(tag = "state", rename_all = "lowercase")]
enum SepStatus {
    Idle,
    Decoding { name: String },
    Running { name: String, done: usize, total: usize },
    Done { name: String, duration: f64, seconds: f32, megabytes: usize },
    Error { message: String },
}

struct Sep {
    status: Mutex<SepStatus>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    stems: Mutex<Option<Arc<stems::StemSet>>>,
}

#[tauri::command]
fn separate_start(app: tauri::AppHandle, sep: State<Sep>, path: String) -> Result<(), String> {
    {
        let st = sep.status.lock().map_err(|_| "qulf buzilgan")?;
        if matches!(*st, SepStatus::Decoding { .. } | SepStatus::Running { .. }) {
            return Err("Ajratish allaqachon ketmoqda".into());
        }
    }
    let name = std::path::Path::new(&path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.clone());
    sep.cancel.store(false, Ordering::Relaxed);
    *sep.status.lock().unwrap() = SepStatus::Decoding { name: name.clone() };

    std::thread::Builder::new()
        .name("separate".into())
        .spawn(move || {
            let sep = app.state::<Sep>();
            let set = |s: SepStatus| {
                if let Ok(mut st) = sep.status.lock() {
                    *st = s;
                }
            };
            let result = (|| -> Result<SepStatus, String> {
                let t0 = Instant::now();
                let (l, r) = separate::load_stereo(std::path::Path::new(&path), &sep.cancel)?;
                let mp = app
                    .path()
                    .app_local_data_dir()
                    .map_err(|e| e.to_string())?
                    .join("samples/models/htdemucs.onnx");
                if !mp.is_file() {
                    return Err(format!("Model topilmadi: {}", mp.display()));
                }
                // Model har gal yuklanadi va ishdan keyin bo'shatiladi (ONNX Runtime
                // ichki xotira zaxirasini sessiya yopilguncha qaytarmaydi).
                let mut model = separate::Separator::load(&mp)?;
                let out = model.separate(
                    &l,
                    &r,
                    &mut |done, total| set(SepStatus::Running { name: name.clone(), done, total }),
                    &sep.cancel,
                )?;
                drop(model);
                let data = out.stems.into_iter().collect();
                let stem_set = Arc::new(stems::StemSet::new(name.clone(), out.rate as f32, data));
                let status = SepStatus::Done {
                    name: name.clone(),
                    duration: stem_set.duration(),
                    seconds: t0.elapsed().as_secs_f32(),
                    megabytes: stem_set.bytes() / (1024 * 1024),
                };
                let _ = app.state::<Audio>().send(Command::StemsStop);
                *sep.stems.lock().map_err(|_| "qulf buzilgan")? = Some(stem_set);
                Ok(status)
            })();
            set(result.unwrap_or_else(|message| SepStatus::Error { message }));
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[derive(Serialize)]
struct SepState {
    status: SepStatus,
    /// Qismlar: nomi, yoqilganmi (balandlik > 0).
    stems: Vec<(String, bool)>,
    playing: bool,
    position: f64,
    duration: f64,
}

#[tauri::command]
fn separate_status(sep: State<Sep>) -> SepState {
    let status = sep.status.lock().map(|s| s.clone()).unwrap_or(SepStatus::Idle);
    match sep.stems.lock().ok().and_then(|s| s.clone()) {
        Some(s) => SepState {
            status,
            stems: separate::SOURCES.iter().enumerate().map(|(i, n)| (n.to_string(), s.gain(i) > 0.0)).collect(),
            playing: s.playing.load(Ordering::Relaxed),
            position: s.position_ms.load(Ordering::Relaxed) as f64 / 1000.0,
            duration: s.duration(),
        },
        None => SepState { status, stems: vec![], playing: false, position: 0.0, duration: 0.0 },
    }
}

#[tauri::command]
fn separate_cancel(sep: State<Sep>) {
    sep.cancel.store(true, Ordering::Relaxed);
}

#[tauri::command]
fn stems_play(sep: State<Sep>, audio: State<Audio>, from: f64) -> Result<(), String> {
    let s = sep.stems.lock().map_err(|_| "qulf buzilgan")?.clone().ok_or("Avval qo'shiqni ajrating")?;
    audio.send(Command::StemsPlay(s, from))
}

#[tauri::command]
fn stems_stop(sep: State<Sep>, audio: State<Audio>) -> Result<(), String> {
    if let Some(s) = sep.stems.lock().ok().and_then(|s| s.clone()) {
        s.playing.store(false, Ordering::Relaxed);
    }
    audio.send(Command::StemsStop)
}

/// Qismni yoqish/o'chirish (chalish paytida ham ishlaydi).
#[tauri::command]
fn stems_set_gain(sep: State<Sep>, index: usize, on: bool) -> Result<(), String> {
    let s = sep.stems.lock().map_err(|_| "qulf buzilgan")?.clone().ok_or("Avval qo'shiqni ajrating")?;
    s.set_gain(index, if on { 1.0 } else { 0.0 });
    Ok(())
}

/// Har bir qismni `dir` ga "<nom> - <qism>.wav" qilib saqlaydi.
#[tauri::command]
fn stems_save(sep: State<Sep>, dir: String) -> Result<Vec<String>, String> {
    let s = sep.stems.lock().map_err(|_| "qulf buzilgan")?.clone().ok_or("Avval qo'shiqni ajrating")?;
    let base = std::path::Path::new(&s.name).file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut saved = Vec::new();
    for (i, name) in separate::SOURCES.iter().enumerate() {
        let path = std::path::Path::new(&dir).join(format!("{base} - {name}.wav"));
        separate::write_wav(&path, &s.data[i][0], &s.data[i][1], s.rate as u32)?;
        saved.push(path.display().to_string());
    }
    Ok(saved)
}

#[derive(Serialize)]
struct StemNotes {
    info: midi::MidiInfo,
    notes: usize,
    seconds: f32,
}

/// Qismdan notalar: har qism o'z usuli bilan —
/// "other" → Basic Pitch (ko'p ovozli), "bass"/"vocals" → pYIN + onsetlar (bir ovozli),
/// "drums" → NMF bilan kick/snare/hi-hat zarbalari.
fn stem_notes(model: &std::path::Path, set: &stems::StemSet, index: usize) -> Result<Vec<transcribe::NoteEvent>, String> {
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let (l, r, rate) = (&set.data[index][0], &set.data[index][1], set.rate as u32);
    match separate::SOURCES[index] {
        "other" => basic_pitch::transcribe_stereo(model, l, r, rate, &cancel),
        "bass" => pyin::transcribe_stereo(l, r, rate, false, &cancel),
        "vocals" => pyin::transcribe_stereo(l, r, rate, true, &cancel),
        "drums" => drums::transcribe_stereo(l, r, rate, &cancel),
        _ => Err("Bunday qism yo'q".into()),
    }
}

/// (qism indeksi, trek nomi, MIDI kanal, GM program)
const STEM_TRACKS: [(usize, &str, u8, u8); 4] = [
    (2, "Boshqa (lead, akkordlar)", 0, 0), // Acoustic Grand Piano
    (1, "Bas", 1, 33),                     // Electric Bass (finger)
    (3, "Vokal", 2, 53),                   // Voice Oohs
    (0, "Baraban", 9, 0),                  // GM 10-kanal
];

/// Ajratilgan qismdan notalar (index = 0 baraban, 1 bas, 2 boshqa, 3 vokal) yoki
/// `index = 99` — to'rtalasi parallel, 4 trekli MIDI. Natija MIDI pleyerga yuklanadi va
/// "Saqlash (.mid)" uchun saqlanadi. async: UI thread'ini bloklamaydi.
#[tauri::command]
async fn stems_transcribe(app: tauri::AppHandle, index: usize) -> Result<StemNotes, String> {
    let set = app
        .state::<Sep>()
        .stems
        .lock()
        .map_err(|_| "qulf buzilgan")?
        .clone()
        .ok_or("Avval qo'shiqni ajrating")?;
    let model = app
        .path()
        .app_local_data_dir()
        .map_err(|e| e.to_string())?
        .join("samples/models/basic_pitch.onnx");
    if !model.is_file() {
        return Err(format!("Model topilmadi: {}", model.display()));
    }
    let wanted: Vec<(usize, &'static str, u8, u8)> = if index == 99 {
        STEM_TRACKS.to_vec()
    } else {
        vec![*STEM_TRACKS.iter().find(|t| t.0 == index).ok_or("Bunday qism yo'q")?]
    };
    let set2 = set.clone();
    let t0 = Instant::now();
    let w2 = wanted.clone();
    let results: Vec<Vec<transcribe::NoteEvent>> = tauri::async_runtime::spawn_blocking(move || {
        std::thread::scope(|sc| {
            let hs: Vec<_> = w2.iter().map(|t| sc.spawn(|| stem_notes(&model, &set2, t.0))).collect();
            hs.into_iter().map(|h| h.join().map_err(|_| "thread xatosi".to_string())?).collect::<Result<Vec<_>, String>>()
        })
    })
    .await
    .map_err(|e| e.to_string())??;

    let tracks: Vec<transcribe::MidiTrack> = wanted
        .iter()
        .zip(&results)
        .map(|((_, name, ch, prog), notes)| transcribe::MidiTrack { name, channel: *ch, program: *prog, notes })
        .collect();
    let bytes = transcribe::to_midi_multi(&tracks);
    let total: usize = results.iter().map(|r| r.len()).sum();
    let base = std::path::Path::new(&set.name).file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let label = if index == 99 { "hammasi".to_string() } else { separate::SOURCES[index].to_string() };
    let _ = app.state::<Audio>().send(Command::Stop);
    let info = load_midi(&app.state::<Midi>(), &bytes, &format!("{base} — {label} (notalar)"))?;
    *app.state::<Tx>().last.lock().map_err(|_| "qulf buzilgan")? = Some((format!("{base} - {label}"), bytes));
    Ok(StemNotes { info, notes: total, seconds: t0.elapsed().as_secs_f32() })
}

/// MIDI pleyerda bitta kanalni yoqish/o'chirish (chalish paytida ham).
#[tauri::command]
fn midi_toggle_channel(midi: State<Midi>, channel: u8, on: bool) -> Result<u32, String> {
    let seq = midi.0.lock().map_err(|_| "MIDI qulfi buzilgan")?.clone().ok_or("Avval MIDI fayl oching")?;
    let bit = 1u32 << (channel & 15);
    let mask = if on {
        seq.channel_mask.fetch_or(bit, Ordering::Relaxed) | bit
    } else {
        seq.channel_mask.fetch_and(!bit, Ordering::Relaxed) & !bit
    };
    Ok(mask)
}

#[tauri::command]
fn midi_play(midi: State<Midi>, audio: State<Audio>) -> Result<(), String> {
    let seq = midi.0.lock().map_err(|_| "MIDI qulfi buzilgan")?.clone().ok_or("Avval MIDI fayl oching")?;
    audio.send(Command::Play(seq))
}

#[tauri::command]
fn midi_stop(midi: State<Midi>, audio: State<Audio>) -> Result<(), String> {
    if let Some(seq) = midi.0.lock().ok().and_then(|s| s.clone()) {
        seq.playing.store(false, Ordering::Relaxed);
    }
    audio.send(Command::Stop)
}

/// Qanday chalinadi:
/// "orchestra" — hamma kanal, torli kanallar o'z cholg'usida (VSCO);
/// "all" — hamma kanal tanlangan asbobda; "piano" — faqat pianino oilasi.
/// Chalish paytida ham ishlaydi.
#[tauri::command]
fn midi_set_channels(midi: State<Midi>, mode: String) -> Result<u32, String> {
    let seq = midi.0.lock().map_err(|_| "MIDI qulfi buzilgan")?.clone().ok_or("Avval MIDI fayl oching")?;
    let (mask, orchestra) = match mode.as_str() {
        "piano" if seq.info.piano_mask != 0 => (seq.info.piano_mask, false),
        "piano" => return Err("Faylda pianino kanali yo'q".into()),
        "all" => (seq.info.all_mask, false),
        _ => (seq.info.all_mask, true),
    };
    seq.channel_mask.store(mask, Ordering::Relaxed);
    seq.orchestra.store(orchestra, Ordering::Relaxed);
    Ok(mask)
}

#[derive(Serialize)]
struct MidiStatus {
    loaded: Option<midi::MidiInfo>,
    playing: bool,
    position: f64,
    keys: Vec<u8>,
}

#[tauri::command]
fn midi_status(midi: State<Midi>) -> MidiStatus {
    match midi.0.lock().ok().and_then(|s| s.clone()) {
        Some(seq) => MidiStatus {
            loaded: Some(seq.info.clone()),
            playing: seq.playing.load(Ordering::Relaxed),
            position: seq.position_ms.load(Ordering::Relaxed) as f64 / 1000.0,
            keys: seq.active_keys(),
        },
        None => MidiStatus { loaded: None, playing: false, position: 0.0, keys: Vec::new() },
    }
}

// ---------------- Namunalar banki (Salamander) ----------------

#[derive(Clone, Serialize)]
#[serde(tag = "state", rename_all = "lowercase")]
enum BankStatus {
    Loading { done: usize, total: usize, path: String },
    Ready { zones: usize, samples: usize, megabytes: usize, seconds: f32, path: String },
    Missing { path: String },
    Error { message: String, path: String },
}

struct Bank {
    status: Mutex<BankStatus>,
    progress: Arc<AtomicUsize>,
    strings: Mutex<StringsStatus>,
}

#[tauri::command]
fn bank_status(bank: State<Bank>) -> BankStatus {
    let mut s = bank.status.lock().map(|s| s.clone()).unwrap_or(BankStatus::Missing { path: String::new() });
    if let BankStatus::Loading { done, .. } = &mut s {
        *done = bank.progress.load(Ordering::Relaxed);
    }
    s
}

/// Xotirani tejash uchun 16 ta kuch qatlamidan har ikkinchisi yuklanadi
/// (~1.2 GB o'rniga ~600 MB). Hammasini yuklash: `M_INSTRUMENT_ALL_LAYERS=1`.
fn layer_stride() -> usize {
    if std::env::var("M_INSTRUMENT_ALL_LAYERS").is_ok_and(|v| v == "1") { 1 } else { 2 }
}

fn load_samples(app: tauri::AppHandle, dir: PathBuf) {
    let bank = app.state::<Bank>();
    let set = |s: BankStatus| {
        if let Ok(mut st) = bank.status.lock() {
            *st = s;
        }
    };
    let path = dir.display().to_string();
    let Some(sfz_path) = sfz::find_sfz(&dir, "salamander") else {
        set(BankStatus::Missing { path });
        return;
    };
    let text = match std::fs::read_to_string(&sfz_path) {
        Ok(t) => t,
        Err(e) => return set(BankStatus::Error { message: e.to_string(), path }),
    };
    let base = sfz_path.parent().unwrap_or(&dir);
    let specs = sfz::thin_layers(sfz::parse(&text, base), layer_stride());
    if specs.is_empty() {
        return set(BankStatus::Error { message: "SFZ faylda region topilmadi".into(), path });
    }
    let mut files: Vec<_> = specs.iter().map(|s| &s.sample).collect();
    files.sort();
    files.dedup();
    set(BankStatus::Loading { done: 0, total: files.len(), path: path.clone() });

    let t0 = Instant::now();
    match sfz::load_bank(&specs, false, &bank.progress) {
        Ok(b) => {
            let mut zones: Vec<_> = b.notes.iter().map(|r| (r.lo, r.hi)).collect();
            zones.sort();
            zones.dedup();
            let status = BankStatus::Ready {
                zones: zones.len(),
                samples: files.len(),
                megabytes: b.bytes() / (1024 * 1024),
                seconds: t0.elapsed().as_secs_f32(),
                path,
            };
            let b = Arc::new(b);
            app.state::<Audio>().set_bank(b.clone());
            set(status);
            load_strings(&app, dir.join("VSCO-2-CE"), Some(&b));
        }
        Err(message) => set(BankStatus::Error { message, path }),
    }
}

// ---------------- Torli cholg'ular (VSCO 2 CE) ----------------

#[derive(Clone, Serialize)]
#[serde(tag = "state", rename_all = "lowercase")]
enum StringsStatus {
    Waiting,
    Loading { done: usize, total: usize },
    Ready { instruments: Vec<String>, megabytes: usize, seconds: f32, errors: Vec<String> },
    Missing { path: String },
    Error { message: String },
}

#[tauri::command]
fn strings_status(bank: State<Bank>) -> StringsStatus {
    bank.strings.lock().map(|s| s.clone()).unwrap_or(StringsStatus::Waiting)
}

/// Torli cholg'ularni yuklab, dvigatelga yuboradi (orchestra::load).
fn load_strings(app: &tauri::AppHandle, dir: PathBuf, grand: Option<&SampleBank>) {
    let bank = app.state::<Bank>();
    let set = |s: StringsStatus| {
        if let Ok(mut st) = bank.strings.lock() {
            *st = s;
        }
    };
    if !dir.is_dir() {
        return set(StringsStatus::Missing { path: dir.display().to_string() });
    }
    let t0 = Instant::now();
    let l = orchestra::load(&dir, grand, |done, total| set(StringsStatus::Loading { done, total }));
    if l.names.is_empty() {
        return set(StringsStatus::Error { message: l.errors.join("; ") });
    }
    app.state::<Audio>().set_strings(Arc::new(l.set));
    set(StringsStatus::Ready {
        instruments: l.names,
        megabytes: l.bytes / (1024 * 1024),
        seconds: t0.elapsed().as_secs_f32(),
        errors: l.errors,
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(Audio::new(true))
        .manage(Midi::default())
        .manage(Sep {
            status: Mutex::new(SepStatus::Idle),
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            stems: Mutex::new(None),
        })
        .manage(Tx {
            status: Mutex::new(TxStatus::Idle),
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            last: Mutex::new(None),
        })
        .manage(Bank {
            // "Yuklanmoqda" dan boshlaymiz: interfeys yuklovchi thread
            // boshlanishidan oldin so'rasa ham, "topilmadi" deb to'xtab qolmasin.
            status: Mutex::new(BankStatus::Loading { done: 0, total: 0, path: String::new() }),
            strings: Mutex::new(StringsStatus::Waiting),
            progress: Arc::new(AtomicUsize::new(0)),
        })
        .setup(|app| {
            // Namunalar katta (~1 GB), shuning uchun ilova bilan birga emas,
            // foydalanuvchining lokal ma'lumotlar papkasida saqlanadi:
            // %LOCALAPPDATA%\uz.alien.minstrument\samples
            let dir = app.path().app_local_data_dir()?.join("samples");
            let handle = app.handle().clone();
            std::thread::Builder::new()
                .name("sample-loader".into())
                .spawn(move || load_samples(handle, dir))?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            note_on,
            note_off,
            all_notes_off,
            pedal,
            set_param,
            audio_info,
            set_audio_mode,
            bank_status,
            midi_load,
            midi_load_path,
            midi_play,
            midi_stop,
            midi_status,
            midi_set_channels,
            strings_status,
            transcribe_start,
            transcribe_status,
            transcribe_cancel,
            transcribe_save,
            separate_start,
            separate_status,
            separate_cancel,
            stems_play,
            stems_stop,
            stems_set_gain,
            stems_save,
            stems_transcribe,
            midi_toggle_channel
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
