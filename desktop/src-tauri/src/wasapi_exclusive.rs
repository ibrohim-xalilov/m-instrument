//! WASAPI exclusive rejim (faqat Windows).
//!
//! Shared rejimda Windows ovozni o'z mikseri orqali o'tkazadi va bufer
//! odatda ~10 ms bo'ladi. Exclusive rejimda biz qurilmaga to'g'ridan-to'g'ri
//! yozamiz va uning eng kichik davrini (odatda 2–3 ms) so'raymiz.
//! Kamchiligi: ilova ochiq turganda boshqa dasturlar shu qurilmadan ovoz
//! chiqara olmaydi.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use rtrb::Consumer;
use windows::core::{w, HRESULT, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::*;
use windows::Win32::Media::KernelStreaming::{
    KSDATAFORMAT_SUBTYPE_PCM, SPEAKER_FRONT_LEFT, SPEAKER_FRONT_RIGHT, WAVE_FORMAT_EXTENSIBLE,
};
use windows::Win32::Media::Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
    COINIT_MULTITHREADED,
};
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, CreateEventW,
    WaitForSingleObject,
};

use crate::audio::AudioInfo;
use crate::engine::{Command, Engine};

#[derive(Clone, Copy, Debug)]
enum Sample {
    F32,
    /// 32-bit konteyner (ichida 24 yoki 32 bit foydali).
    I32,
    /// 3 baytlik zich 24-bit.
    I24,
    I16,
}

impl Sample {
    fn bytes(self) -> usize {
        match self {
            Sample::F32 | Sample::I32 => 4,
            Sample::I24 => 3,
            Sample::I16 => 2,
        }
    }
}

struct Stream {
    client: IAudioClient,
    render: IAudioRenderClient,
    event: HANDLE,
    frames: u32,
    channels: usize,
    sample: Sample,
    sample_rate: u32,
}

/// Audio thread ichida chaqiriladi: qurilmani ochadi, `ready` orqali
/// natijani bildiradi, so'ng `stop` bo'lguncha ovoz chiqaradi.
pub fn run(consumer: Consumer<Command>, stop: Arc<AtomicBool>, ready: Sender<Result<AudioInfo, String>>) {
    unsafe {
        if let Err(e) = CoInitializeEx(None, COINIT_MULTITHREADED).ok() {
            let _ = ready.send(Err(format!("COM: {e}")));
            return;
        }
        match open() {
            Ok((stream, info)) => {
                let _ = ready.send(Ok(info));
                render_loop(&stream, consumer, &stop);
                let _ = stream.client.Stop();
                let _ = CloseHandle(stream.event);
            }
            Err(e) => {
                let _ = ready.send(Err(e));
            }
        }
        CoUninitialize();
    }
}

fn explain(e: &windows::core::Error) -> String {
    let c = e.code();
    let why = if c == AUDCLNT_E_DEVICE_IN_USE {
        "qurilma boshqa dastur tomonidan band (exclusive)"
    } else if c == AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED {
        "Windows sozlamalarida exclusive rejim o'chirilgan"
    } else if c == AUDCLNT_E_UNSUPPORTED_FORMAT {
        "qurilma bu formatni qo'llamaydi"
    } else if c == AUDCLNT_E_ENDPOINT_CREATE_FAILED || c == AUDCLNT_E_DEVICE_INVALIDATED {
        "qurilmaga ulanib bo'lmadi"
    } else {
        ""
    };
    if why.is_empty() {
        format!("{e}")
    } else {
        format!("{why} ({:#010x})", c.0 as u32)
    }
}

fn make_format(rate: u32, channels: u16, sample: Sample, valid_bits: u16) -> WAVEFORMATEXTENSIBLE {
    let container = (sample.bytes() * 8) as u16;
    let block = channels * container / 8;
    WAVEFORMATEXTENSIBLE {
        Format: WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_EXTENSIBLE as u16,
            nChannels: channels,
            nSamplesPerSec: rate,
            nAvgBytesPerSec: rate * block as u32,
            nBlockAlign: block,
            wBitsPerSample: container,
            cbSize: 22,
        },
        Samples: WAVEFORMATEXTENSIBLE_0 { wValidBitsPerSample: valid_bits },
        dwChannelMask: SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT,
        SubFormat: if matches!(sample, Sample::F32) {
            KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        } else {
            KSDATAFORMAT_SUBTYPE_PCM
        },
    }
}

/// Qurilma exclusive rejimda qabul qiladigan birinchi formatni topadi.
unsafe fn pick_format(client: &IAudioClient) -> Result<(WAVEFORMATEXTENSIBLE, Sample, u16), String> {
    // Avval Windows mikserining chastotasini sinaymiz (odatda 48 kHz).
    let mix_rate = unsafe {
        client
            .GetMixFormat()
            .map(|p| {
                let r = (*p).nSamplesPerSec;
                CoTaskMemFree(Some(p as _));
                r
            })
            .unwrap_or(48_000)
    };
    let mut rates = vec![mix_rate];
    for r in [48_000, 44_100, 96_000] {
        if !rates.contains(&r) {
            rates.push(r);
        }
    }
    let kinds = [
        (Sample::F32, 32),
        (Sample::I32, 32),
        (Sample::I32, 24),
        (Sample::I24, 24),
        (Sample::I16, 16),
    ];
    for &rate in &rates {
        for &(sample, valid) in &kinds {
            let fmt = make_format(rate, 2, sample, valid);
            let hr = unsafe {
                client.IsFormatSupported(
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    &fmt as *const _ as *const WAVEFORMATEX,
                    None,
                )
            };
            if hr == HRESULT(0) {
                return Ok((fmt, sample, valid));
            }
        }
    }
    Err("qurilma exclusive rejimda mos stereo formatni qo'llamaydi".into())
}

unsafe fn initialize(client: &IAudioClient, period: i64, fmt: &WAVEFORMATEXTENSIBLE) -> windows::core::Result<()> {
    unsafe {
        client.Initialize(
            AUDCLNT_SHAREMODE_EXCLUSIVE,
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
            period,
            period,
            fmt as *const _ as *const WAVEFORMATEX,
            None,
        )
    }
}

unsafe fn open() -> Result<(Stream, AudioInfo), String> {
    unsafe {
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).map_err(|e| explain(&e))?;
        let device = enumerator
            .GetDefaultAudioEndpoint(eRender, eConsole)
            .map_err(|e| explain(&e))?;
        let mut client: IAudioClient = device.Activate(CLSCTX_ALL, None).map_err(|e| explain(&e))?;

        let (mut default_period, mut min_period) = (0i64, 0i64);
        client
            .GetDevicePeriod(Some(&mut default_period), Some(&mut min_period))
            .map_err(|e| explain(&e))?;

        let (fmt, sample, valid_bits) = pick_format(&client)?;
        let rate = fmt.Format.nSamplesPerSec;

        let mut period = min_period.max(1);
        match initialize(&client, period, &fmt) {
            Ok(()) => {}
            // Qurilma boshqa (tekislangan) bufer o'lchamini xohlaydi: o'shani
            // o'lchab, yangi client bilan qayta urinamiz.
            Err(e) if e.code() == AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED => {
                let frames = client.GetBufferSize().map_err(|e| explain(&e))?;
                period = (10_000_000.0 * frames as f64 / rate as f64).round() as i64;
                client = device.Activate(CLSCTX_ALL, None).map_err(|e| explain(&e))?;
                initialize(&client, period, &fmt).map_err(|e| explain(&e))?;
            }
            Err(e) => return Err(explain(&e)),
        }

        let event = CreateEventW(None, false, false, PCWSTR::null()).map_err(|e| e.to_string())?;
        client.SetEventHandle(event).map_err(|e| explain(&e))?;
        let frames = client.GetBufferSize().map_err(|e| explain(&e))?;
        let render: IAudioRenderClient = client.GetService().map_err(|e| explain(&e))?;

        // Boshlashdan oldin buferni jimlik bilan to'ldiramiz.
        render.GetBuffer(frames).map_err(|e| explain(&e))?;
        render
            .ReleaseBuffer(frames, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)
            .map_err(|e| explain(&e))?;
        client.Start().map_err(|e| explain(&e))?;

        let format = match sample {
            Sample::F32 => "32-bit float".to_string(),
            Sample::I32 => format!("{valid_bits}-bit (32-bit konteyner)"),
            Sample::I24 => "24-bit".to_string(),
            Sample::I16 => "16-bit".to_string(),
        };
        let info = AudioInfo {
            host: "WASAPI".into(),
            mode: "exclusive".into(),
            device: crate::audio::default_device_name(),
            sample_rate: rate,
            channels: 2,
            buffer_frames: Some(frames),
            format,
            note: None,
        };
        Ok((
            Stream { client, render, event, frames, channels: 2, sample, sample_rate: rate },
            info,
        ))
    }
}

unsafe fn render_loop(s: &Stream, mut consumer: Consumer<Command>, stop: &AtomicBool) {
    let mut task_index = 0u32;
    let mmcss = unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut task_index).ok() };
    let mut engine = Engine::new(s.sample_rate as f32);
    let n = s.frames as usize * s.channels;

    while !stop.load(Ordering::Relaxed) {
        // 100 ms kutish — to'xtash bayrog'ini tekshirib turish uchun.
        if unsafe { WaitForSingleObject(s.event, 100) } != WAIT_OBJECT_0 {
            continue;
        }
        while let Ok(cmd) = consumer.pop() {
            engine.handle(cmd);
        }
        let ptr = match unsafe { s.render.GetBuffer(s.frames) } {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[audio] exclusive: {}", explain(&e));
                break;
            }
        };
        unsafe {
            // Format har doim stereo (pick_format 2 kanal so'raydi).
            match s.sample {
                Sample::F32 => {
                    let out = std::slice::from_raw_parts_mut(ptr as *mut f32, n);
                    for f in out.chunks_exact_mut(2) {
                        let (l, r) = engine.next_frame();
                        f[0] = l;
                        f[1] = r;
                    }
                }
                Sample::I32 => {
                    let out = std::slice::from_raw_parts_mut(ptr as *mut i32, n);
                    let q = |v: f32| (v as f64 * i32::MAX as f64) as i32;
                    for f in out.chunks_exact_mut(2) {
                        let (l, r) = engine.next_frame();
                        f[0] = q(l);
                        f[1] = q(r);
                    }
                }
                Sample::I16 => {
                    let out = std::slice::from_raw_parts_mut(ptr as *mut i16, n);
                    let q = |v: f32| (v * i16::MAX as f32) as i16;
                    for f in out.chunks_exact_mut(2) {
                        let (l, r) = engine.next_frame();
                        f[0] = q(l);
                        f[1] = q(r);
                    }
                }
                Sample::I24 => {
                    let out = std::slice::from_raw_parts_mut(ptr, n * 3);
                    let put = |c: &mut [u8], v: f32| {
                        let v = (v * 8_388_607.0) as i32;
                        c.copy_from_slice(&[v as u8, (v >> 8) as u8, (v >> 16) as u8]);
                    };
                    for f in out.chunks_exact_mut(6) {
                        let (l, r) = engine.next_frame();
                        put(&mut f[0..3], l);
                        put(&mut f[3..6], r);
                    }
                }
            }
            if let Err(e) = s.render.ReleaseBuffer(s.frames, 0) {
                eprintln!("[audio] exclusive: {}", explain(&e));
                break;
            }
        }
    }

    if let Some(h) = mmcss {
        let _ = unsafe { AvRevertMmThreadCharacteristics(h) };
    }
}
