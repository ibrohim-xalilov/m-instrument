//! SFZ fayl va WAV namunalarni o'qib, `SampleBank` yasaydi.
//!
//! SFZ — namunalar to'plamini tasvirlaydigan oddiy matn formati:
//! `<group>` va `<region>` sarlavhalari, ulardan keyin `kalit=qiymat`.
//! Bu yerda pianino uchun kerakli qismi qo'llanadi.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::sampler::{Region, SampleBank};

#[derive(Clone, Debug, Default)]
struct Opcodes(BTreeMap<String, String>);

impl Opcodes {
    fn get(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(|s| s.as_str())
    }
    fn num(&self, k: &str) -> Option<f32> {
        self.get(k).and_then(|v| v.trim().parse().ok())
    }
    fn key(&self, k: &str) -> Option<i32> {
        self.get(k).and_then(parse_key)
    }
}

/// `60`, `c4`, `C#4`, `db4` — hammasi MIDI raqamga.
fn parse_key(s: &str) -> Option<i32> {
    let s = s.trim();
    if let Ok(n) = s.parse::<i32>() {
        return Some(n);
    }
    let lower = s.to_ascii_lowercase();
    let mut chars = lower.chars();
    let base = match chars.next()? {
        'c' => 0,
        'd' => 2,
        'e' => 4,
        'f' => 5,
        'g' => 7,
        'a' => 9,
        'b' => 11,
        _ => return None,
    };
    let rest: String = chars.collect();
    let (acc, oct) = if let Some(r) = rest.strip_prefix('#') {
        (1, r)
    } else if let Some(r) = rest.strip_prefix('b') {
        (-1, r)
    } else {
        (0, rest.as_str())
    };
    let octave: i32 = oct.parse().ok()?;
    Some((octave + 1) * 12 + base + acc)
}

#[derive(Debug, Clone)]
pub struct RegionSpec {
    pub sample: PathBuf,
    pub lo: u8,
    pub hi: u8,
    pub vel_lo: u8,
    pub vel_hi: u8,
    pub root: u8,
    pub release_trigger: bool,
    pub volume_db: f32,
    pub veltrack: f32,
    pub keytrack: f32,
    pub release: f32,
    pub rt_decay: f32,
    /// `tune` (sent).
    pub tune: f32,
    /// Tasodifiy round-robin: region `lorand <= r < hirand` bo'lsa tanlanadi.
    pub lorand: f32,
    pub hirand: f32,
    /// Ketma-ket round-robin: `seq_length` ta variantdan `seq_position`-chisi.
    pub seq_length: u8,
    pub seq_position: u8,
}

/// SFZ matnini regionlarga aylantiradi. Pedal kabi klavishsiz regionlar
/// (`lokey=-1`) tashlab yuboriladi.
pub fn parse(text: &str, base: &Path) -> Vec<RegionSpec> {
    // Izohlarni olib tashlaymiz.
    let clean: String = text
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    let mut out = Vec::new();
    let mut control = Opcodes::default();
    let mut global = Opcodes::default();
    let mut group = Opcodes::default();
    let mut current: Option<(String, Opcodes)> = None;

    let mut flush = |cur: &mut Option<(String, Opcodes)>,
                     control: &mut Opcodes,
                     global: &mut Opcodes,
                     group: &mut Opcodes| {
        if let Some((kind, ops)) = cur.take() {
            match kind.as_str() {
                // <control>: masalan `default_path` — namunalar papkasi.
                "control" => *control = ops,
                "global" => *global = ops,
                "group" => *group = ops,
                "region" => {
                    let mut all = global.clone();
                    all.0.extend(group.0.clone());
                    all.0.extend(ops.0);
                    if let Some(r) = region_from(&all, control.get("default_path").unwrap_or(""), base) {
                        out.push(r);
                    }
                }
                _ => {}
            }
        }
    };

    let mut rest = clean.as_str();
    while let Some(start) = rest.find('<') {
        // Oldingi sarlavhaning opkodlari.
        if let Some((_, ops)) = current.as_mut() {
            parse_opcodes(&rest[..start], ops);
        }
        let Some(end) = rest[start..].find('>') else { break };
        let header = rest[start + 1..start + end].trim().to_ascii_lowercase();
        flush(&mut current, &mut control, &mut global, &mut group);
        if header == "group" {
            group = Opcodes::default();
        }
        current = Some((header, Opcodes::default()));
        rest = &rest[start + end + 1..];
    }
    if let Some((_, ops)) = current.as_mut() {
        parse_opcodes(rest, ops);
    }
    flush(&mut current, &mut control, &mut global, &mut group);
    out
}

/// `a=1 sample=dir\file name.wav b=2` — `sample` qiymatida bo'shliq bo'lishi mumkin,
/// shuning uchun qiymat keyingi `kalit=` gacha davom etadi.
fn parse_opcodes(s: &str, ops: &mut Opcodes) {
    let tokens: Vec<&str> = s.split_whitespace().collect();
    let mut i = 0;
    while i < tokens.len() {
        if let Some((k, v)) = tokens[i].split_once('=') {
            let mut value = v.to_string();
            let mut j = i + 1;
            while j < tokens.len() && !tokens[j].contains('=') {
                value.push(' ');
                value.push_str(tokens[j]);
                j += 1;
            }
            ops.0.insert(k.to_ascii_lowercase(), value);
            i = j;
        } else {
            i += 1;
        }
    }
}

fn region_from(o: &Opcodes, default_path: &str, base: &Path) -> Option<RegionSpec> {
    let sample = format!("{}{}", default_path.trim(), o.get("sample")?.trim());
    let (lo, hi) = match o.key("key") {
        Some(k) => (k, k),
        None => (o.key("lokey").unwrap_or(0), o.key("hikey").unwrap_or(127)),
    };
    if lo < 0 || hi < 0 || lo > 127 {
        return None; // pedal ovozlari va h.k.
    }
    // SFZ standarti: `pitch_keycenter` berilmasa — 60 (`key=` bo'lsa o'sha).
    // Salamander'da C4 regionlarida aynan shunday: lokey=59 hikey=61, markaz yozilmagan.
    let root = o.key("pitch_keycenter").or(o.key("key")).unwrap_or(60);
    let rel: PathBuf = sample.replace('\\', "/").split('/').collect();
    Some(RegionSpec {
        sample: base.join(rel),
        lo: lo.clamp(0, 127) as u8,
        hi: hi.clamp(0, 127) as u8,
        vel_lo: o.num("lovel").unwrap_or(1.0).clamp(1.0, 127.0) as u8,
        vel_hi: o.num("hivel").unwrap_or(127.0).clamp(1.0, 127.0) as u8,
        root: root.clamp(0, 127) as u8,
        release_trigger: matches!(o.get("trigger"), Some("release") | Some("release_key")),
        volume_db: o.num("volume").unwrap_or(0.0),
        veltrack: o.num("amp_veltrack").unwrap_or(100.0) / 100.0,
        keytrack: o.num("pitch_keytrack").unwrap_or(100.0) / 100.0,
        release: o.num("ampeg_release").unwrap_or(0.5),
        rt_decay: o.num("rt_decay").unwrap_or(0.0),
        tune: o.num("tune").unwrap_or(0.0),
        lorand: o.num("lorand").unwrap_or(0.0),
        hirand: o.num("hirand").unwrap_or(1.0),
        seq_length: o.num("seq_length").unwrap_or(1.0).clamp(1.0, 16.0) as u8,
        seq_position: o.num("seq_position").unwrap_or(1.0).clamp(1.0, 16.0) as u8,
    })
}

/// Xotirani tejash: har bir klavish oralig'idagi kuch qatlamlaridan har
/// `stride`-chisini qoldiradi, qolgan qatlam tashlanganining kuch oralig'ini
/// ham egallaydi — butun 1..127 oralig'i qoplanib qoladi.
pub fn thin_layers(regions: Vec<RegionSpec>, stride: usize) -> Vec<RegionSpec> {
    if stride <= 1 {
        return regions;
    }
    let (notes, others): (Vec<_>, Vec<_>) = regions.into_iter().partition(|r| !r.release_trigger);
    let mut groups: BTreeMap<(u8, u8, u8), Vec<RegionSpec>> = BTreeMap::new();
    for r in notes {
        groups.entry((r.lo, r.hi, r.root)).or_default().push(r);
    }
    let mut out = Vec::new();
    for (_, mut layers) in groups {
        layers.sort_by_key(|r| r.vel_lo);
        let n = layers.len();
        let mut next_lo = 1u8;
        for (i, mut r) in layers.into_iter().enumerate() {
            // Oxirgisidan boshlab har `stride`-chisini olamiz (eng kuchli qatlam doim qoladi).
            if (n - 1 - i) % stride == 0 {
                r.vel_lo = next_lo;
                next_lo = r.vel_hi.saturating_add(1);
                out.push(r);
            }
        }
    }
    out.extend(others);
    out
}

/// Minimal WAV o'quvchi: PCM 16/24-bit, mono yoki stereo → stereo i16.
pub fn read_wav(path: &Path) -> Result<(u32, Vec<i16>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |m: &str| format!("{}: {m}", path.display());
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("WAV fayl emas"));
    }
    let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);

    let mut pos = 12;
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // format, channels, rate, bits
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(pos + 4) as usize;
        let body = pos + 8;
        let end = (body + size).min(bytes.len());
        if id == b"fmt " && size >= 16 {
            let mut format = u16_at(body);
            if format == 0xFFFE && size >= 26 {
                format = u16_at(body + 24); // WAVE_FORMAT_EXTENSIBLE → SubFormat
            }
            fmt = Some((format, u16_at(body + 2), u32_at(body + 4), u16_at(body + 14)));
        } else if id == b"data" {
            let (format, channels, rate, bits) = fmt.ok_or_else(|| bad("fmt bo'limi yo'q"))?;
            if format != 1 {
                return Err(bad("faqat PCM qo'llanadi"));
            }
            if !(channels == 1 || channels == 2) {
                return Err(bad("faqat mono/stereo"));
            }
            let data = &bytes[body..end];
            let bps = (bits / 8) as usize;
            let frame = bps * channels as usize;
            let frames = data.len() / frame;
            let mut out = Vec::with_capacity(frames * 2);
            for f in 0..frames {
                let mut s = [0i16; 2];
                for c in 0..channels as usize {
                    let o = f * frame + c * bps;
                    s[c] = match bits {
                        16 => i16::from_le_bytes([data[o], data[o + 1]]),
                        24 => i16::from_le_bytes([data[o + 1], data[o + 2]]),
                        _ => return Err(bad("faqat 16 yoki 24-bit")),
                    };
                }
                if channels == 1 {
                    s[1] = s[0];
                }
                out.extend_from_slice(&s);
            }
            return Ok((rate, out));
        }
        pos = body + size + (size & 1);
    }
    Err(bad("data bo'limi topilmadi"))
}

/// Oxiridagi deyarli jimlikni (~ -70 dB dan past) kesib, qisqa fade qo'yadi.
pub fn trim_tail(data: &mut Vec<i16>, rate: u32) {
    const THRESH: i16 = 10;
    let frames = data.len() / 2;
    let last = (0..frames)
        .rev()
        .find(|&f| data[f * 2].unsigned_abs() > THRESH as u16 || data[f * 2 + 1].unsigned_abs() > THRESH as u16)
        .map(|f| f + 1)
        .unwrap_or(0);
    let fade = (rate as usize / 50).min(last); // 20 ms
    for k in 0..fade {
        let f = last - fade + k;
        let g = 1.0 - k as f32 / fade as f32;
        data[f * 2] = (data[f * 2] as f32 * g) as i16;
        data[f * 2 + 1] = (data[f * 2 + 1] as f32 * g) as i16;
    }
    data.truncate(last * 2);
    data.shrink_to_fit();
}

/// Cho'ziladigan namunaga (kamon) loop qo'yadi: o'rtadagi qismni takrorlash
/// uchun loop oxiri oldidagi bo'lak loop boshi oldidagi bo'lak bilan teng quvvatli
/// crossfade qilinadi — oxirdan boshga sakrash eshitilmaydi. `(start, end)`
/// kadrlarda qaytadi; namuna juda qisqa bo'lsa `None`.
pub fn bake_loop(data: &mut [i16], rate: u32) -> Option<(usize, usize)> {
    let frames = data.len() / 2;
    let sr = rate as usize;
    if frames < sr * 3 {
        return None;
    }
    // Zarba (attack) dan keyin boshlanib, oxiridagi kamon qo'yilishidan oldin tugaydi.
    let start = (frames * 3 / 10).max(sr / 2);
    let end = frames * 85 / 100;
    if end <= start + sr {
        return None;
    }
    let xfade = (sr / 4).min((end - start) / 4).min(start);
    for i in 0..xfade {
        let t = i as f32 / xfade as f32;
        let (wa, wb) = ((t * std::f32::consts::FRAC_PI_2).cos(), (t * std::f32::consts::FRAC_PI_2).sin());
        let a = end - xfade + i;
        let b = start - xfade + i;
        for ch in 0..2 {
            let v = data[a * 2 + ch] as f32 * wa + data[b * 2 + ch] as f32 * wb;
            data[a * 2 + ch] = v.clamp(-32768.0, 32767.0) as i16;
        }
    }
    Some((start, end))
}

/// Regionlar ro'yxatidan bankni yuklaydi (bir nechta thread'da).
/// Bir xil fayl bir necha regionda bo'lsa, bir marta o'qiladi.
/// `looped` — cho'ziladigan cholg'u (kamonli torlar): namunalarga loop qo'yiladi.
pub fn load_bank(specs: &[RegionSpec], looped: bool, progress: &AtomicUsize) -> Result<SampleBank, String> {
    let mut files: Vec<PathBuf> = specs.iter().map(|s| s.sample.clone()).collect();
    files.sort();
    files.dedup();

    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let next = AtomicUsize::new(0);
    type Loaded = (u32, Arc<[i16]>, Option<(usize, usize)>);
    let results: Vec<std::sync::Mutex<Option<Result<Loaded, String>>>> =
        files.iter().map(|_| std::sync::Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= files.len() {
                    break;
                }
                let r = read_wav(&files[i]).map(|(rate, mut d)| {
                    trim_tail(&mut d, rate);
                    let lp = if looped { bake_loop(&mut d, rate) } else { None };
                    (rate, Arc::<[i16]>::from(d), lp)
                });
                *results[i].lock().unwrap() = Some(r);
                progress.fetch_add(1, Ordering::Relaxed);
            });
        }
    });

    let mut loaded: BTreeMap<PathBuf, Loaded> = BTreeMap::new();
    for (path, slot) in files.into_iter().zip(results) {
        let r = slot.into_inner().unwrap().unwrap_or_else(|| Err("o'qilmadi".into()))?;
        loaded.insert(path, r);
    }

    let rate = loaded.values().next().map(|(r, _, _)| *r).ok_or("namunalar yo'q")?;
    if loaded.values().any(|(r, _, _)| *r != rate) {
        return Err("namunalar har xil chastotada".into());
    }

    let mut bank = SampleBank { sample_rate: rate as f32, notes: Vec::new(), release: Vec::new(), trim: 1.0 };
    for s in specs {
        let (_, data, lp) = &loaded[&s.sample];
        let region = Region {
            lo: s.lo,
            hi: s.hi,
            vel_lo: s.vel_lo,
            vel_hi: s.vel_hi,
            root: s.root,
            data: data.clone(),
            gain: 10f32.powf(s.volume_db / 20.0),
            veltrack: s.veltrack.clamp(0.0, 1.0),
            keytrack: s.keytrack,
            release: s.release,
            rt_decay: s.rt_decay,
            tune: s.tune,
            lorand: s.lorand,
            hirand: s.hirand,
            seq_length: s.seq_length,
            seq_position: s.seq_position,
            loop_range: *lp,
        };
        if s.release_trigger {
            bank.release.push(region);
        } else {
            bank.notes.push(region);
        }
    }
    Ok(bank)
}

/// Papka ichidan (2 daraja chuqurlikkacha) nomida `hint` bo'lgan SFZ faylni
/// topadi. "Retuned" kabi muqobil variantlardan asosiysi afzal.
/// (Hint shart: `samples` da boshqa to'plamlar ham bor — masalan VSCO
/// torlari; alifbo bo'yicha `CelloEnsPizz.sfz` Salamander'dan oldin keladi.)
pub fn find_sfz(dir: &Path, hint: &str) -> Option<PathBuf> {
    let hint = hint.to_lowercase();
    let mut found = Vec::new();
    let mut stack = vec![(dir.to_path_buf(), 0)];
    while let Some((d, depth)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() && depth < 2 {
                stack.push((p, depth + 1));
            } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("sfz"))
                && p.file_name().unwrap_or_default().to_string_lossy().to_lowercase().contains(&hint)
            {
                found.push(p);
            }
        }
    }
    found.sort_by_key(|p| {
        let name = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        (name.contains("retuned"), name)
    });
    found.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_keys() {
        assert_eq!(parse_key("60"), Some(60));
        assert_eq!(parse_key("c4"), Some(60));
        assert_eq!(parse_key("C#4"), Some(61));
        assert_eq!(parse_key("a0"), Some(21));
        assert_eq!(parse_key("-1"), Some(-1));
    }

    #[test]
    fn parses_salamander_style_sfz() {
        let text = r"
// izoh
<group> amp_veltrack=73 ampeg_release=1
<region> sample=44.1khz16bit\A0v1.wav lokey=21 hikey=22 lovel=1 hivel=26 pitch_keycenter=21
<region> sample=44.1khz16bit\A0v2.wav lokey=21 hikey=22 lovel=27 hivel=127 pitch_keycenter=21
<group> trigger=release pitch_keytrack=0 volume=-37 amp_veltrack=82 rt_decay=2
<region> sample=44.1khz16bit\rel1.wav lokey=21 hikey=21
<group> group=1 hikey=-1 lokey=-1 on_locc64=126 volume=-20
<region> sample=44.1khz16bit\pedalD1.wav
";
        let r = parse(text, Path::new("/base"));
        assert_eq!(r.len(), 3, "pedal regioni tashlanishi kerak");
        assert_eq!(r[0].sample, Path::new("/base/44.1khz16bit/A0v1.wav"));
        assert_eq!((r[0].lo, r[0].hi, r[0].vel_lo, r[0].vel_hi, r[0].root), (21, 22, 1, 26, 21));
        assert!((r[0].veltrack - 0.73).abs() < 1e-6 && (r[0].release - 1.0).abs() < 1e-6);
        assert!(!r[0].release_trigger);
        assert!(r[2].release_trigger);
        assert_eq!((r[2].volume_db, r[2].keytrack, r[2].rt_decay), (-37.0, 0.0, 2.0));
        // Guruh opkodlari keyingi guruhga o'tib ketmasligi kerak.
        assert!((r[1].veltrack - 0.73).abs() < 1e-6 && r[1].volume_db == 0.0);
    }

    #[test]
    fn missing_keycenter_defaults_to_60() {
        // Salamander C4: markaz yozilmagan — standart bo'yicha 60, `lokey` emas.
        let r = parse(r"<region> sample=C4v8.wav lokey=59 hikey=61", Path::new("/b"));
        assert_eq!(r[0].root, 60);
        let r = parse(r"<region> sample=x.wav key=72 tune=-38", Path::new("/b"));
        assert_eq!(r[0].root, 72);
        assert_eq!(r[0].tune, -38.0);
    }

    #[test]
    fn thinning_keeps_full_velocity_range() {
        let mk = |lo: u8, hi: u8| RegionSpec {
            sample: PathBuf::new(),
            lo: 60,
            hi: 62,
            vel_lo: lo,
            vel_hi: hi,
            root: 61,
            release_trigger: false,
            volume_db: 0.0,
            veltrack: 1.0,
            keytrack: 1.0,
            release: 1.0,
            rt_decay: 0.0,
            tune: 0.0,
            lorand: 0.0,
            hirand: 1.0,
            seq_length: 1,
            seq_position: 1,
        };
        let layers = vec![mk(1, 26), mk(27, 34), mk(35, 36), mk(37, 43), mk(44, 127)];
        let thin = thin_layers(layers, 2);
        let ranges: Vec<_> = thin.iter().map(|r| (r.vel_lo, r.vel_hi)).collect();
        assert_eq!(ranges, vec![(1, 26), (27, 36), (37, 127)]);
    }

    #[test]
    fn parses_vsco_style_sfz() {
        // VSCO: <control> default_path (bo'shliq bilan), har opkod alohida qatorda,
        // guruh darajasida round-robin.
        let text = "<control>\ndefault_path=Strings\\Violin Section\\susVib\\\n\n<global>\nampeg_release=0.8\n\
                    <group> //izoh\nseq_length=2\nseq_position=2\n<region>\nsample=VlnEns_A2_v1.wav\nlokey=56\nhikey=57\n\
                    pitch_keycenter=57\nlovel=0\nhivel=62\nvolume=20\n";
        let r = parse(text, Path::new("/vsco"));
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].sample, Path::new("/vsco/Strings/Violin Section/susVib/VlnEns_A2_v1.wav"));
        assert_eq!((r[0].lo, r[0].hi, r[0].root, r[0].vel_lo, r[0].vel_hi), (56, 57, 57, 1, 62));
        assert_eq!((r[0].volume_db, r[0].release), (20.0, 0.8));
        assert_eq!((r[0].seq_length, r[0].seq_position), (2, 2));
    }

    #[test]
    fn baked_loop_has_no_jump_at_seam() {
        // 5 s, 44.1 kHz, 220 Hz sinus (stereo). Loop oxiridan boshiga sakrashda
        // qo'shni namunalar orasidagi farq odatdagi qadamdan katta bo'lmasligi kerak.
        let rate = 44_100u32;
        let n = rate as usize * 5;
        let mut d: Vec<i16> = (0..n)
            .flat_map(|i| {
                let s = ((2.0 * std::f32::consts::PI * 220.0 * i as f32 / rate as f32).sin() * 20_000.0) as i16;
                [s, s]
            })
            .collect();
        let (s, e) = bake_loop(&mut d, rate).expect("loop bo'lishi kerak");
        assert!(s >= rate as usize / 2 && e < n && e - s > rate as usize);
        let max_step = (2.0 * std::f32::consts::PI * 220.0 / rate as f32 * 20_000.0) * 1.5;
        let jump = (d[(e - 1) * 2] as f32 - d[s * 2] as f32).abs();
        assert!(jump < max_step, "loop chegarasida sakrash: {jump} (ruxsat {max_step})");
        // Qisqa namunaga loop qo'yilmaydi.
        assert!(bake_loop(&mut vec![0i16; 44_100 * 2], rate).is_none());
    }

    #[test]
    fn wav_roundtrip_16bit_stereo() {
        let dir = std::env::temp_dir().join("m_instrument_wav_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.wav");
        let samples: [i16; 6] = [1, -1, 1000, -1000, i16::MAX, i16::MIN];
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36u32 + 12).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&44_100u32.to_le_bytes());
        b.extend_from_slice(&(44_100u32 * 4).to_le_bytes());
        b.extend_from_slice(&4u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&12u32.to_le_bytes());
        for s in samples {
            b.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&p, b).unwrap();
        let (rate, data) = read_wav(&p).unwrap();
        assert_eq!(rate, 44_100);
        assert_eq!(data, samples);
    }
}
