# M-Instrument

Eksperimental musiqa ilovasi. Kompyuter klaviaturasida pianino chalish, MIDI fayllarni orkestr bilan chalish va audiodan notalarni ajratib olish mumkin. FL Studio yoki boshqa DAW kerak emas.
Desktop: **Tauri 2 + Rust** (audio dvigatel) + vanilla TypeScript.

*An experimental music app: play a sampled grand piano from your computer keyboard with low latency, play MIDI files with a sampled orchestra and drum kit, and turn audio into notes (stem separation plus transcription). English summary [below](#english).*

> Holati: tajriba loyihasi. Faqat **Windows 11** da sinalgan. macOS va Linux'da kod kompilyatsiya bo'lishi kerak, lekin u yerda sinalmagan. Exclusive audio rejimi esa faqat Windows'da ishlaydi.

## Nimalar bor

**Asboblar**
- **Grand.** Salamander Grand Piano (Yamaha C5) namunalari. 8 ta kuch qatlami, Hermite interpolyatsiyasi, damper va release ovozlari.
- **Piano.** Pianinoning fizik (modal) modeli: ovoz namunalarsiz, noldan hosil qilinadi.
- **Synth.** Oddiy sintezator: 4 xil to'lqin, ADSR, filtr.
- **Torli cholg'ular** (VSCO 2 CE): skripka, alt, violonchel, kontrabas. Har biri ikki usulda chalinadi: kamon bilan (loop qilingan) va pizzicato.
- **Baraban** (Salamander Drumkit): MIDI 10-kanali shu to'plamda chalinadi.

**Ovoz**
- O'z Rust audio dvigateli.
- Ikki rejim:
  - **Shared**: cpal orqali.
  - **Exclusive**: o'zimiz yozgan WASAPI backend, ~3 ms bufer.

**MIDI pleyer**
- Barcha kanallar chalinadi. Torli kanallar GM program va registr bo'yicha kerakli cholg'uga yo'naltiriladi.
- Har bir kanalni alohida yoqib-o'chirsa bo'ladi.

**Audio → nota**
- Solo pianino yozuvidan nota va pedal ajratiladi. Model: ByteDance piano transcription.
- Qo'shiq 4 qismga ajratiladi: baraban, bas, boshqa cholg'ular, vokal. Model: Demucs v4.
- Har bir qism o'z usuli bilan notaga aylantiriladi:

  | Qism | Usul |
  |---|---|
  | Boshqa cholg'ular | Basic Pitch |
  | Vokal, bas | pYIN + onset detektori |
  | Baraban | NMF: kick, snare, hi-hat |

- Natija ko'p trekli `.mid` fayl bo'ladi. Uni ilovada chalish yoki saqlash mumkin.

Hamma hisoblash qurilmaning o'zida bajariladi: modellar ONNX Runtime orqali, STFT va boshqa qismlar Rust'da. Python kerak emas.

## O'rnatish

Kerak bo'ladi:
- [Rust](https://rustup.rs) (stable)
- [Node.js](https://nodejs.org) 18 yoki yangiroq
- Windows'da WebView2. Windows 11'da u allaqachon o'rnatilgan.
- Diskda ~2.5 GB joy (namunalar va modellar uchun)
- Xotirada (RAM) ~1.1 GB, Grand va orkestr yuklanganda

```sh
git clone https://github.com/ibrohim-xalilov/m-instrument
cd m-instrument/desktop
npm install

# Namunalar va modellarni yuklab olish (~1.2 GB yuklanadi, bir marta)
node scripts/fetch-assets.mjs

npm run tauri dev        # ishga tushirish (dev)
npm run tauri build      # o'rnatuvchi (installer) yasash
```

`fetch-assets.mjs` fayllarni ilova papkasiga joylaydi:

| OS | Papka |
|---|---|
| Windows | `%LOCALAPPDATA%\uz.alien.minstrument\samples\` |
| macOS | `~/Library/Application Support/uz.alien.minstrument/samples/` |
| Linux | `~/.local/share/uz.alien.minstrument/samples/` |

Skript qismlarni alohida ham yuklay oladi: `node scripts/fetch-assets.mjs piano strings drums models`. Boshqa papkaga yuklash uchun `--dest <papka>` bering.

| Qism | Manba | Hajmi |
|---|---|---|
| `piano` | Salamander Grand Piano V3, freepats.zenvoid.org | ~410 MB yuklanadi, ochilganda 1.2 GB |
| `strings` | VSCO 2 CE, GitHub (faqat kerakli 10 ta cholg'u) | ~430 MB |
| `drums` | Salamander Drumkit, Internet Archive | ~370 MB yuklanadi, 300 MB qoladi |
| `models` | Shu repo'ning [`models-v1` release'i](https://github.com/ibrohim-xalilov/m-instrument/releases/tag/models-v1) (SHA-256 tekshiriladi) | ~315 MB |

Biror qism bo'lmasa, ilova ishlayveradi, faqat o'sha imkoniyat o'chiq bo'ladi. Masalan, `piano` bo'lmasa Grand ishlamaydi.

## Foydalanish

**Klaviatura (tracker uslubi)**
- Pastki qator `Z S X D C V …`: bitta oktava.
- Yuqori qator `Q 2 W 3 E R …` va `[ = ]`: keyingi oktava.
- `←` va `→`: oktavani o'zgartirish.
- `Space`: sustain pedal.

**MIDI**
- **MIDI ochish** tugmasi bilan fayl tanlanadi.
- Ro'yxatdan chalish usulini tanlang:
  - **Orkestr**: torli kanallar VSCO'da chalinadi.
  - **Hammasi**: barcha kanal tanlangan asbobda chalinadi.
  - **Faqat piano.**
- Pastdagi chiplar bilan alohida kanallarni yoqib-o'chirasiz.

**Audio → nota**
- Solo pianino yozuvi uchun **Audio → nota** tugmasini bosing.
- Qo'shiq uchun:
  1. **Qismlarga ajratish** tugmasini bosing. 3 daqiqalik qo'shiq ~1.5–2.5 daqiqa ajratiladi.
  2. Qismlarni tinglab ko'rish mumkin.
  3. **→ nota** tugmasini bosing. Bu bosqich bir necha soniya oladi.
  4. **Saqlash (.mid)** bilan natijani saqlang.

## Arxitektura

```
desktop/
  index.html, src/main.ts      UI (vanilla TS)
  scripts/fetch-assets.mjs     namunalar va modellarni o'rnatish
  src-tauri/src/
    lib.rs                     Tauri buyruqlari, holat, fon ishlari
    audio.rs                   cpal (shared) va rejim almashtirish
    wasapi_exclusive.rs        WASAPI exclusive, event-driven, MMCSS
    engine.rs                  ovozlar, sequencer, aralashtirish (real-time, lock-free)
    synth/piano/sampler/sfz.rs asboblar va SFZ yuklovchi
    orchestra.rs               VSCO torlari, baraban to'plami, MIDI yo'naltirish
    midi.rs                    MIDI parser
    transcribe.rs              audio dekodlash, resampling, ByteDance modeli
    separate.rs, stems.rs      Demucs (ONNX yadro, STFT Rust'da), qismlarni chalish
    basic_pitch.rs             Basic Pitch va nota post-processing
    pyin.rs                    pYIN (librosa'dan ko'chirilgan) va onsetlar
    drums.rs                   barabandan zarbalar (yarim-adaptiv NMF)
tools/models/                  ONNX modellarni qayta yasash skriptlari
```

UI thread va audio thread o'zaro buyruqlarni lock-free ring buffer (`rtrb`) orqali uzatadi. Audio callback ichida xotira ajratilmaydi va qulf (lock) ishlatilmaydi.

## Testlar

```sh
cd desktop/src-tauri
cargo test --lib                    # tez testlar (aktivlarsiz ham o'tadi)
cargo test --lib -- --ignored       # haqiqiy modellar va namunalar bilan (avval fetch-assets)
```

Modellarning Rust'ga ko'chirilgan qismlari asl Python kodi bilan solishtirib tekshirilgan:

| Qism | Natija |
|---|---|
| Piano transcription | 432/432 nota bir xil |
| Demucs | SDR 88–98 dB |
| Basic Pitch | 1733/1733 nota bir xil |
| pYIN | kadrlar 100% mos |

Baraban aniqligi testda ma'lum ritm chalinib o'lchanadi (F1, ±50 ms):

| Signal | Kick | Snare | Hi-hat |
|---|---|---|---|
| Sintetik ritm | 0.91 | 0.99 | 0.95 |
| Salamander Drumkit | 1.00 | 1.00 | 0.85 |

## Cheklovlar

- Tez passajlarda bir ovozli transkripsiya aniqligi tushadi. Masalan, solo skripkada F1 ~0.6.
- Katta EDM kick'larida snare ba'zan ortiqcha topiladi.
- Salamander namunalari bilan sinalganda piano modeli ba'zan bir oktava yuqorida ortiqcha nota ("arvoh") beradi.

## Litsenziya

Kod **Apache License 2.0** ostida, [LICENSE](LICENSE) faylida. Namunalar va modellar repoga kirmaydi va o'z litsenziyalarida qoladi. Batafsil ro'yxat [NOTICE](NOTICE) faylida:

| Material | Muallif | Litsenziya |
|---|---|---|
| Salamander Grand Piano V3 | Alexander Holm | CC-BY 3.0 |
| VS Chamber Orchestra 2 CE | Versilian Studios | CC0 |
| Salamander Drumkit | Alexander Holm | CC-BY-SA 3.0 |
| Piano transcription model | Qiuqiang Kong va boshq. (ByteDance) | CC-BY 4.0 |
| Demucs v4 | Meta | MIT |
| Basic Pitch | Spotify | Apache 2.0 |
| pYIN algoritmi | librosa | ISC |

---

## English

M-Instrument is an experimental desktop music app built with Tauri 2 and a custom Rust audio engine. It has only been tested on Windows 11. Other platforms should compile but are untested, and the exclusive audio mode is Windows-only.

**Features**
- Instruments:
  - A sampled grand piano (Salamander Grand Piano).
  - A physical-model piano.
  - A simple synth.
  - Sampled strings (VSCO 2 CE).
  - A drum kit (Salamander Drumkit).
- Low-latency audio: WASAPI exclusive mode with a ~3 ms buffer.
- A multi-timbral MIDI player that routes string parts to the matching orchestra instrument.
- Audio to MIDI:
  - Solo piano transcription (ByteDance model).
  - Stem separation (Demucs v4).
  - Per-stem transcription: Basic Pitch for other instruments, pYIN for vocals and bass, NMF onset detection for kick, snare and hi-hat.

All inference runs locally through ONNX Runtime from Rust. No Python is needed at runtime.

**Setup**

```sh
git clone https://github.com/ibrohim-xalilov/m-instrument
cd m-instrument/desktop
npm install
node scripts/fetch-assets.mjs     # samples + models into the app data folder (~1.2 GB download)
npm run tauri dev
```

**Licensing**
- The source code is Apache-2.0.
- Samples and models are downloaded separately and keep their own licenses (CC-BY, CC0, CC-BY-SA, MIT, Apache). See [NOTICE](NOTICE).
- [tools/models](tools/models) shows how the ONNX files were exported from the original checkpoints.
