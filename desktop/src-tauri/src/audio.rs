//! Audio chiqishni boshqarish: avval WASAPI exclusive (Windows), bo'lmasa
//! cpal orqali oddiy (shared) rejim.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, FromSample, SampleFormat, SizedSample, StreamConfig, SupportedBufferSize};
use rtrb::{Consumer, Producer, RingBuffer};
use serde::Serialize;

use crate::engine::{Command, Engine};

/// Shared rejimda so'raladigan bufer (kadrlarda). Drayver ruxsat bergan
/// eng kichik qiymatga tekislanadi.
const PREFERRED_BUFFER: u32 = 256;

#[derive(Clone, Debug, Serialize)]
pub struct AudioInfo {
    pub host: String,
    /// "exclusive" yoki "shared".
    pub mode: String,
    pub device: String,
    pub sample_rate: u32,
    pub channels: u16,
    /// Bufer kattaligi (kadr). `None` — drayver o'zi tanlagan.
    pub buffer_frames: Option<u32>,
    pub format: String,
    /// Masalan: exclusive nega ochilmagani.
    pub note: Option<String>,
}

/// Ishlab turgan audio oqimi. `stop()` bilan to'xtatiladi.
pub struct Running {
    pub tx: Producer<Command>,
    pub info: AudioInfo,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Running {
    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.shutdown();
    }
}

type Ready = Sender<Result<AudioInfo, String>>;

/// Audio thread'ni ishga tushiradi va qurilma ochilguncha kutadi.
fn spawn<F>(body: F) -> Result<Running, String>
where
    F: FnOnce(Consumer<Command>, Arc<AtomicBool>, Ready) + Send + 'static,
{
    let (tx, rx) = RingBuffer::<Command>::new(1024);
    let stop = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = mpsc::channel();
    let stop2 = stop.clone();
    let thread = std::thread::Builder::new()
        .name("m-instrument-audio".into())
        .spawn(move || body(rx, stop2, ready_tx))
        .map_err(|e| e.to_string())?;

    match ready_rx.recv() {
        Ok(Ok(info)) => Ok(Running { tx, info, stop, thread: Some(thread) }),
        Ok(Err(e)) => {
            let _ = thread.join();
            Err(e)
        }
        Err(_) => {
            let _ = thread.join();
            Err("Audio thread kutilmaganda to'xtadi".into())
        }
    }
}

/// `exclusive = true` bo'lsa avval exclusive rejimni sinaydi; ochilmasa
/// shared rejimga o'tadi va sababini `info.note` ga yozadi.
pub fn start(exclusive: bool) -> Result<Running, String> {
    let mut note = None;
    #[cfg(windows)]
    if exclusive {
        match spawn(crate::wasapi_exclusive::run) {
            Ok(r) => return Ok(r),
            Err(e) => {
                eprintln!("[audio] exclusive ochilmadi: {e}");
                note = Some(format!("Exclusive ochilmadi: {e}"));
            }
        }
    }
    #[cfg(not(windows))]
    if exclusive {
        note = Some("Exclusive rejim faqat Windows'da bor".into());
    }
    let mut r = spawn(run_shared)?;
    r.info.note = note;
    Ok(r)
}

pub fn default_device_name() -> String {
    cpal::default_host()
        .default_output_device()
        .and_then(|d| d.description().ok())
        .map(|d| d.name().to_string())
        .unwrap_or_else(|| "Noma'lum qurilma".into())
}

// ---------------- Shared rejim (cpal) ----------------

fn run_shared(consumer: Consumer<Command>, stop: Arc<AtomicBool>, ready: Ready) {
    match open_shared(consumer) {
        Ok((stream, info)) => {
            let _ = ready.send(Ok(info));
            while !stop.load(Ordering::Relaxed) {
                std::thread::park_timeout(Duration::from_millis(200));
            }
            drop(stream);
        }
        Err(e) => {
            let _ = ready.send(Err(e));
        }
    }
}

fn open_shared(consumer: Consumer<Command>) -> Result<(cpal::Stream, AudioInfo), String> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or("Ovoz chiqarish qurilmasi topilmadi")?;
    let supported = device
        .default_output_config()
        .map_err(|e| format!("Qurilma sozlamasini o'qib bo'lmadi: {e}"))?;

    let format = supported.sample_format();
    let fixed = match supported.buffer_size() {
        SupportedBufferSize::Range { min, max } => Some(PREFERRED_BUFFER.clamp(*min, *max)),
        SupportedBufferSize::Unknown => None,
    };
    let mut config: StreamConfig = supported.config();

    let device_name = device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "Noma'lum qurilma".into());

    // Avval kichik bufer bilan urinib ko'ramiz; bo'lmasa drayver standarti.
    let mut consumer = Some(consumer);
    let mut last_err = String::new();
    for buffer in [fixed.map(BufferSize::Fixed), Some(BufferSize::Default)]
        .into_iter()
        .flatten()
    {
        config.buffer_size = buffer;
        let cons = consumer.take().expect("consumer");
        match build(&device, config.clone(), format, cons) {
            Ok(stream) => {
                stream
                    .play()
                    .map_err(|e| format!("Oqimni boshlab bo'lmadi: {e}"))?;
                let info = AudioInfo {
                    host: host.id().name().to_string(),
                    mode: "shared".into(),
                    device: device_name,
                    sample_rate: config.sample_rate,
                    channels: config.channels,
                    buffer_frames: match buffer {
                        BufferSize::Fixed(n) => Some(n),
                        BufferSize::Default => None,
                    },
                    format: format!("{format:?}"),
                    note: None,
                };
                return Ok((stream, info));
            }
            Err((e, cons)) => {
                last_err = e;
                consumer = Some(cons);
            }
        }
    }
    Err(format!("Audio oqimini ochib bo'lmadi: {last_err}"))
}

type BuildResult = Result<cpal::Stream, (String, Consumer<Command>)>;

fn build(
    device: &cpal::Device,
    config: StreamConfig,
    format: SampleFormat,
    consumer: Consumer<Command>,
) -> BuildResult {
    match format {
        SampleFormat::F32 => build_typed::<f32>(device, config, consumer),
        SampleFormat::I16 => build_typed::<i16>(device, config, consumer),
        SampleFormat::U16 => build_typed::<u16>(device, config, consumer),
        SampleFormat::I32 => build_typed::<i32>(device, config, consumer),
        other => Err((format!("Qo'llanmaydigan format: {other:?}"), consumer)),
    }
}

fn build_typed<T>(device: &cpal::Device, config: StreamConfig, consumer: Consumer<Command>) -> BuildResult
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let sample_rate = config.sample_rate as f32;

    // Consumer callback'ka "slot" orqali beriladi: oqim ochilmasa uni
    // qaytarib olib, boshqa bufer o'lchami bilan qayta urinish mumkin.
    // Qulf faqat birinchi callback'da bir marta ishlatiladi.
    let slot = Arc::new(Mutex::new(Some(consumer)));
    let slot_cb = slot.clone();
    let mut cons: Option<Consumer<Command>> = None;
    let mut engine = Engine::new(sample_rate);

    let result = device.build_output_stream::<T, _, _>(
        config,
        move |data: &mut [T], _| {
            if cons.is_none() {
                cons = slot_cb.try_lock().ok().and_then(|mut s| s.take());
            }
            if let Some(c) = cons.as_mut() {
                while let Ok(cmd) = c.pop() {
                    engine.handle(cmd);
                }
            }
            for frame in data.chunks_mut(channels) {
                let (l, r) = engine.next_frame();
                match frame {
                    [m] => *m = T::from_sample((l + r) * 0.5),
                    [a, b, rest @ ..] => {
                        *a = T::from_sample(l);
                        *b = T::from_sample(r);
                        rest.fill(T::from_sample(0.0));
                    }
                    [] => {}
                }
            }
        },
        |err| eprintln!("[audio] oqim xatosi: {err}"),
        None,
    );

    match result {
        Ok(stream) => Ok(stream),
        Err(e) => {
            let cons = slot
                .lock()
                .ok()
                .and_then(|mut s| s.take())
                .expect("consumer hali callback'ka berilmagan");
            Err((e.to_string(), cons))
        }
    }
}
