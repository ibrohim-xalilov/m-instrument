//! Torli (kamonli) cholg'ular to'plami — VSCO 2 Community Edition (CC0)
//! — va MIDI kanallarini cholg'ularga yo'naltirish.

use std::sync::Arc;

use crate::sampler::SampleBank;

/// Har bir cholg'u: SFZ fayl nomi, ko'rsatiladigan nom, cho'ziladimi (loop).
/// Indeks = bank raqami - 1 (0-bank — Grand).
pub const STRINGS: [(&str, &str, bool); 10] = [
    ("SViolinVib", "Solo skripka", true),
    ("SViolinPizz", "Solo skripka (pizz.)", false),
    ("ViolinEnsSusVib", "Skripkalar", true),
    ("ViolinEnsPizz", "Skripkalar (pizz.)", false),
    ("ViolaEnsSusVib", "Altlar", true),
    ("ViolaEnsPizz", "Altlar (pizz.)", false),
    ("CelloEnsSusVib", "Violonchellar", true),
    ("CelloEnsPizz", "Violonchellar (pizz.)", false),
    ("ContrabassSusVB", "Kontrabas", true),
    ("ContrabassPizz", "Kontrabas (pizz.)", false),
];

/// Yuklangan torli cholg'ular (bo'lmaganlari `None`) va baraban to'plami.
pub struct StringSet {
    pub banks: [Option<Arc<SampleBank>>; 10],
    /// GM 10-kanal (baraban) uchun: Salamander Drumkit (haqiqiy baraban
    /// to'plami, GM klavishlarida), bo'lmasa VSCO DrumKit.sfz (orkestr
    /// perkussiyasi GM ga moslangan — hi-hat o'rnida tamburin).
    pub drums: Option<Arc<SampleBank>>,
}

/// Dvigateldagi bank raqami: 0 — Grand, 1..=10 — torlar, 11 — baraban.
pub const DRUM_BANK: u8 = 11;

impl StringSet {
    pub fn get(&self, idx: usize) -> Option<&SampleBank> {
        self.banks.get(idx).and_then(|b| b.as_deref())
    }
}

/// GM program + partiyaning o'rtacha nota balandligi → torli cholg'u indeksi.
/// GM 48 ("String Ensemble") qaysi cholg'u ekanini aytmaydi, shuning uchun
/// registr bo'yicha tanlanadi: Vivaldi "Qish" da skripkalar ~74, altlar ~64,
/// violonchellar ~48, kontrabas ~38. Torli bo'lmagan program — `None`
/// (u kanal tanlangan asbobda, masalan Grand'da chalinadi).
pub fn route(program: u8, avg_note: f32) -> Option<usize> {
    let by_register = || {
        if avg_note >= 67.0 {
            1
        } else if avg_note >= 57.0 {
            2
        } else if avg_note >= 43.0 {
            3
        } else {
            4
        }
    };
    let family = match program {
        40 => 0,                                // Violin (solo)
        41 => 2,                                // Viola
        42 => 3,                                // Cello
        43 => 4,                                // Contrabass
        44 | 45 | 48 | 49 | 50 | 51 => by_register(), // Tremolo / Pizzicato / Ensemble / Synth strings
        _ => return None,
    };
    let pizz = program == 45;
    Some(family * 2 + pizz as usize)
}

pub fn name(idx: usize) -> &'static str {
    STRINGS.get(idx).map(|s| s.1).unwrap_or("?")
}

pub struct Loaded {
    pub set: StringSet,
    pub names: Vec<String>,
    pub errors: Vec<String>,
    pub bytes: usize,
}

/// Balandlikni o'lchash oynasi: kamonli (cho'ziladigan) ovoz — barqaror qism,
/// pizzicato — zarbaning o'zi (u 0.3 s da so'nib bo'ladi; uzun oynada "jim"
/// ko'rinib, ortiqcha kuchaytirilib ketardi).
const SUSTAIN_WINDOW: (f32, f32) = (0.1, 1.1);
const PLUCK_WINDOW: (f32, f32) = (0.02, 0.32);

/// `dir` dagi VSCO SFZ fayllaridan torli cholg'ularni yuklaydi. Kamonli
/// (cho'ziladigan) cholg'ularga loop qo'yiladi; balandlik Grand'ga nisbatan
/// xuddi shu oynada o'lchab muvozanatlanadi.
pub fn load(dir: &std::path::Path, grand: Option<&SampleBank>, on_progress: impl Fn(usize, usize)) -> Loaded {
    let progress = std::sync::atomic::AtomicUsize::new(0);
    let mut out =
        Loaded { set: StringSet { banks: Default::default(), drums: None }, names: vec![], errors: vec![], bytes: 0 };
    // Baraban to'plami (bo'lmasa — 10-kanal jim qoladi).
    let salamander = dir.parent().map(|p| p.join("SalamanderDrumkit")).filter(|d| d.join("drumkit.sfz").is_file());
    let (kit_dir, kit_file) = match &salamander {
        Some(d) => (d.as_path(), d.join("drumkit.sfz")),
        None => (dir, dir.join("DrumKit.sfz")),
    };
    if let Ok(text) = std::fs::read_to_string(&kit_file) {
        match crate::sfz::load_bank(&crate::sfz::parse(&text, kit_dir), false, &progress) {
            Ok(mut b) => {
                let level = b.reference_level(PLUCK_WINDOW);
                let grand_level = grand.map(|g| g.reference_level(PLUCK_WINDOW)).unwrap_or(0.0);
                if level > 0.0 && grand_level > 0.0 {
                    b.trim = grand_level / level * 0.8;
                }
                out.bytes += b.bytes();
                out.names.push(if salamander.is_some() { "Baraban (Salamander)" } else { "Baraban (VSCO)" }.into());
                out.set.drums = Some(Arc::new(b));
            }
            Err(e) => out.errors.push(format!("DrumKit: {e}")),
        }
    }
    for (i, (file, label, looped)) in STRINGS.iter().enumerate() {
        on_progress(i, STRINGS.len());
        let text = match std::fs::read_to_string(dir.join(format!("{file}.sfz"))) {
            Ok(t) => t,
            Err(e) => {
                out.errors.push(format!("{file}.sfz: {e}"));
                continue;
            }
        };
        match crate::sfz::load_bank(&crate::sfz::parse(&text, dir), *looped, &progress) {
            Ok(mut b) => {
                let window = if *looped { SUSTAIN_WINDOW } else { PLUCK_WINDOW };
                let level = b.reference_level(window);
                let grand_level = grand.map(|g| g.reference_level(window)).unwrap_or(0.0);
                // Har bir partiya Grand'dan ~4 dB pastroq: orkestrda bir vaqtda
                // 5–6 partiya chaladi, yig'indisi baribir balandroq bo'ladi.
                if level > 0.0 && grand_level > 0.0 {
                    b.trim = grand_level / level * 0.6;
                }
                out.bytes += b.bytes();
                out.names.push(label.to_string());
                out.set.banks[i] = Some(Arc::new(b));
            }
            Err(e) => out.errors.push(format!("{file}: {e}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_inverno_parts() {
        // Vivaldi "Qish" (inverno.mid) dagi haqiqiy qiymatlar.
        assert_eq!(route(40, 76.0).map(name), Some("Solo skripka"));
        assert_eq!(route(48, 74.0).map(name), Some("Skripkalar"));
        assert_eq!(route(45, 74.0).map(name), Some("Skripkalar (pizz.)"));
        assert_eq!(route(48, 64.0).map(name), Some("Altlar"));
        assert_eq!(route(48, 48.0).map(name), Some("Violonchellar"));
        assert_eq!(route(48, 38.0).map(name), Some("Kontrabas"));
        assert_eq!(route(6, 66.0), None, "klavesin torli emas");
        assert_eq!(route(0, 60.0), None);
    }
}
