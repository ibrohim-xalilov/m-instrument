import { invoke } from "@tauri-apps/api/core";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";

// ---------- Rust dvigatelga buyruqlar ----------

const send = (cmd: string, args: Record<string, unknown> = {}) =>
  invoke(cmd, args).catch((e) => console.error(cmd, e));

/** Bir xil nota ham klaviaturadan, ham sichqonchadan bosilishi mumkin —
 *  hisoblagich bilan faqat birinchi bosishda yoqib, oxirgisida o'chiramiz. */
const held = new Map<number, number>();

function noteOn(note: number, velocity = 0.8) {
  const n = held.get(note) ?? 0;
  held.set(note, n + 1);
  if (n === 0) {
    send("note_on", { note, velocity });
    keyEl(note)?.classList.add("down");
  }
}

function noteOff(note: number) {
  const n = held.get(note) ?? 0;
  if (n <= 1) {
    held.delete(note);
    if (n === 1) {
      send("note_off", { note });
      keyEl(note)?.classList.remove("down");
    }
  } else {
    held.set(note, n - 1);
  }
}

function allOff() {
  held.clear();
  pressedCodes.clear();
  pointers.clear();
  document.querySelectorAll(".key.down").forEach((k) => k.classList.remove("down"));
  send("all_notes_off"); // dvigatel pedalni ham qo'yib yuboradi
  showPedal(false);
}

// --- Sustain pedal ---

let pedalDown = false;
const pedalEl = document.querySelector<HTMLElement>("#pedal")!;

function showPedal(down: boolean) {
  pedalDown = down;
  pedalEl.classList.toggle("on", down);
}

function setPedal(down: boolean) {
  if (down === pedalDown) return;
  showPedal(down);
  send("pedal", { down });
}

pedalEl.addEventListener("pointerdown", () => setPedal(!pedalDown));

// ---------- Pianino klaviaturasi ----------

const KEY_COUNT = 32; // C dan 2 oktava yuqoridagi G gacha (yuqori qator `]` gacha)
const BLACK = new Set([1, 3, 6, 8, 10]);
const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

// Tracker uslubi: pastki qator bitta oktava, yuqori qator keyingisi.
const CODE_OFFSETS: Record<string, number> = {
  KeyZ: 0, KeyS: 1, KeyX: 2, KeyD: 3, KeyC: 4, KeyV: 5, KeyG: 6, KeyB: 7,
  KeyH: 8, KeyN: 9, KeyJ: 10, KeyM: 11, Comma: 12, KeyL: 13, Period: 14,
  Semicolon: 15, Slash: 16,
  KeyQ: 12, Digit2: 13, KeyW: 14, Digit3: 15, KeyE: 16, KeyR: 17, Digit5: 18,
  KeyT: 19, Digit6: 20, KeyY: 21, Digit7: 22, KeyU: 23, KeyI: 24, Digit9: 25,
  KeyO: 26, Digit0: 27, KeyP: 28, BracketLeft: 29, Equal: 30, BracketRight: 31,
};
const CODE_LABEL: Record<string, string> = {
  Comma: ",", Period: ".", Semicolon: ";", Slash: "/",
  BracketLeft: "[", Equal: "=", BracketRight: "]",
};

let octave = 4;
const baseNote = () => (octave + 1) * 12; // C4 = 60

const keyboardEl = document.querySelector<HTMLDivElement>("#keyboard")!;
const keyEl = (note: number) =>
  keyboardEl.querySelector<HTMLElement>(`[data-note="${note}"]`);

function labelFor(offset: number): string {
  // Avval yuqori qator (Q–P) belgisi, bo'lmasa pastki qator.
  const codes = Object.entries(CODE_OFFSETS).filter(([, o]) => o === offset).map(([c]) => c);
  const pick = codes.find((c) => /^(Key[QWERTYUIOP]|Digit|Bracket|Equal)/.test(c)) ?? codes[0];
  if (!pick) return "";
  return CODE_LABEL[pick] ?? pick.replace(/^Key|^Digit/, "");
}

function renderKeyboard() {
  keyboardEl.replaceChildren();
  const whites: HTMLElement[] = [];
  for (let i = 0; i < KEY_COUNT; i++) {
    const note = baseNote() + i;
    const pc = note % 12;
    const el = document.createElement("div");
    el.dataset.note = String(note);
    const isBlack = BLACK.has(pc);
    el.className = `key ${isBlack ? "black" : "white"}`;
    if (held.has(note)) el.classList.add("down");
    el.innerHTML = `<span class="kb">${labelFor(i)}</span>${
      pc === 0 ? `<span class="nn">C${Math.floor(note / 12) - 1}</span>` : ""
    }`;
    el.title = `${NAMES[pc]}${Math.floor(note / 12) - 1}`;
    if (isBlack) {
      // Qora klavish oldingi oq klavishning o'ng chetiga joylashadi.
      el.style.setProperty("--after", String(whites.length));
    } else {
      whites.push(el);
    }
    keyboardEl.appendChild(el);
  }
  keyboardEl.style.setProperty("--whites", String(whites.length));
  // Yangi klavishlar chizildi — MIDI yoritishini keyingi so'rovda qayta qo'yamiz.
  if (typeof litKeys !== "undefined") litKeys = new Set();
  document.querySelector("#oct-label")!.textContent = String(octave);
}

function setOctave(o: number) {
  octave = Math.min(7, Math.max(1, o));
  renderKeyboard();
}

// --- Sichqoncha / sensor: bosib turib klavishlar ustida surish mumkin ---

const pointers = new Map<number, number>(); // pointerId -> nota

function noteAt(x: number, y: number): { note: number; vel: number } | null {
  const el = document.elementFromPoint(x, y)?.closest<HTMLElement>(".key");
  if (!el || !keyboardEl.contains(el)) return null;
  const r = el.getBoundingClientRect();
  // Klavishning pastrog'ini bossangiz — balandroq (pianinodagidek).
  const vel = 0.35 + 0.65 * Math.min(1, Math.max(0, (y - r.top) / r.height));
  return { note: Number(el.dataset.note), vel };
}

keyboardEl.addEventListener("pointerdown", (e) => {
  const hit = noteAt(e.clientX, e.clientY);
  if (!hit) return;
  keyboardEl.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, hit.note);
  noteOn(hit.note, hit.vel);
});

keyboardEl.addEventListener("pointermove", (e) => {
  const cur = pointers.get(e.pointerId);
  if (cur === undefined) return;
  const hit = noteAt(e.clientX, e.clientY);
  if (hit?.note === cur) return;
  noteOff(cur);
  if (hit) {
    pointers.set(e.pointerId, hit.note);
    noteOn(hit.note, hit.vel);
  } else {
    pointers.set(e.pointerId, NaN);
  }
});

const endPointer = (e: PointerEvent) => {
  const cur = pointers.get(e.pointerId);
  pointers.delete(e.pointerId);
  if (cur !== undefined && !Number.isNaN(cur)) noteOff(cur);
};
keyboardEl.addEventListener("pointerup", endPointer);
keyboardEl.addEventListener("pointercancel", endPointer);

// --- Kompyuter klaviaturasi ---

const pressedCodes = new Map<string, number>(); // code -> nota (oktava o'zgarsa ham to'g'ri o'chadi)

window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement && e.target.type !== "range") return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code === "ArrowLeft") return void setOctave(octave - 1);
  if (e.code === "ArrowRight") return void setOctave(octave + 1);
  if (e.code === "Escape") return allOff();
  if (e.code === "Space") {
    e.preventDefault(); // fokusdagi tugma "bosilib" ketmasin
    return setPedal(true);
  }
  const off = CODE_OFFSETS[e.code];
  if (off === undefined) return;
  e.preventDefault();
  if (e.repeat || pressedCodes.has(e.code)) return;
  const note = baseNote() + off;
  pressedCodes.set(e.code, note);
  noteOn(note, keyboardVelocity());
});

window.addEventListener("keyup", (e) => {
  if (e.code === "Space") {
    e.preventDefault();
    return setPedal(false);
  }
  const note = pressedCodes.get(e.code);
  if (note === undefined) return;
  pressedCodes.delete(e.code);
  noteOff(note);
});

// Oyna fokusni yo'qotsa, "osilib qolgan" notalar qolmasin.
window.addEventListener("blur", allOff);

// ---------- Sozlamalar ----------

type Knob = {
  id: string;
  label: string;
  min: number;
  max: number;
  value: number;
  log?: boolean;
  fmt: (v: number) => string;
  current?: number;
  /** Faqat interfeysda ishlatiladi, dvigatelga yuborilmaydi. */
  local?: boolean;
};

const sec = (v: number) => (v < 1 ? `${Math.round(v * 1000)} ms` : `${v.toFixed(2)} s`);
const pct = (v: number) => `${Math.round(v * 100)}%`;
const hz = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)} kHz` : `${Math.round(v)} Hz`);
const times = (v: number) => `×${v.toFixed(2)}`;

// Boshlang'ich qiymatlar Rust'dagi `Engine::new` / `PianoParams::default` bilan bir xil.
const ENV: Knob[] = [
  { id: "attack", label: "Attack", min: 0.001, max: 3, value: 0.005, log: true, fmt: sec },
  { id: "decay", label: "Decay", min: 0.01, max: 3, value: 0.3, log: true, fmt: sec },
  { id: "sustain", label: "Sustain", min: 0, max: 1, value: 0.6, fmt: pct },
  { id: "release", label: "Release", min: 0.01, max: 5, value: 0.4, log: true, fmt: sec },
];
const FILTER: Knob[] = [
  { id: "cutoff", label: "Cutoff", min: 40, max: 18000, value: 6000, log: true, fmt: hz },
  { id: "resonance", label: "Rezonans", min: 0, max: 0.95, value: 0.2, fmt: pct },
];
const PIANO: Knob[] = [
  { id: "brightness", label: "Yorqinlik", min: 0, max: 1, value: 0.5, fmt: pct },
  { id: "piano_decay", label: "So'nish", min: 0.25, max: 4, value: 1, log: true, fmt: times },
  { id: "detune", label: "Torlar", min: 0, max: 1, value: 0.5, fmt: pct },
  { id: "hammer", label: "Bolg'acha", min: 0, max: 1, value: 0.5, fmt: pct },
];
const COMMON: Knob[] = [
  { id: "room", label: "Xona", min: 0, max: 1, value: 0.25, fmt: pct },
  { id: "volume", label: "Ovoz", min: 0, max: 1, value: 0.7, fmt: pct },
  { id: "kb_velocity", label: "Kuch", min: 0.1, max: 1, value: 0.75, fmt: pct, local: true },
];
const ALL_KNOBS = [...ENV, ...FILTER, ...PIANO, ...COMMON];

/** Kompyuter klaviaturasi bosish kuchini sezmaydi — "Kuch" slayderidan olinadi. */
const keyboardVelocity = () => {
  const k = COMMON.find((k) => k.id === "kb_velocity")!;
  return k.current ?? k.value;
};

const STEPS = 1000;
const toPos = (k: Knob, v: number) =>
  k.log ? (Math.log(v / k.min) / Math.log(k.max / k.min)) * STEPS : ((v - k.min) / (k.max - k.min)) * STEPS;
const fromPos = (k: Knob, p: number) =>
  k.log ? k.min * Math.pow(k.max / k.min, p / STEPS) : k.min + (k.max - k.min) * (p / STEPS);

function renderKnobs(container: string, knobs: Knob[]) {
  const root = document.querySelector(container)!;
  for (const k of knobs) {
    const wrap = document.createElement("label");
    wrap.className = "knob";
    wrap.innerHTML = `<span class="kl">${k.label}</span>
      <input type="range" min="0" max="${STEPS}" step="1" />
      <span class="kv"></span>`;
    const input = wrap.querySelector("input")!;
    const out = wrap.querySelector<HTMLElement>(".kv")!;
    input.value = String(toPos(k, k.value));
    out.textContent = k.fmt(k.value);
    k.current = k.value;
    input.addEventListener("input", () => {
      const v = fromPos(k, Number(input.value));
      k.current = v;
      out.textContent = k.fmt(v);
      if (!k.local) send("set_param", { name: k.id, value: v });
    });
    // Ikki marta bosish — standart qiymatga qaytarish.
    input.addEventListener("dblclick", () => {
      input.value = String(toPos(k, k.value));
      input.dispatchEvent(new Event("input"));
    });
    root.appendChild(wrap);
  }
}

let waveform = 2; // Saw

function setupWaveforms() {
  const buttons = document.querySelectorAll<HTMLButtonElement>("#waveforms button");
  const select = (b: HTMLButtonElement) => {
    buttons.forEach((x) => x.classList.toggle("active", x === b));
    waveform = Number(b.dataset.wave);
    send("set_param", { name: "waveform", value: waveform });
  };
  buttons.forEach((b) => b.addEventListener("click", () => select(b)));
  buttons.forEach((b) => b.classList.toggle("active", Number(b.dataset.wave) === waveform));
}

// 0 = Synth, 1 = Piano (model), 2 = Grand (Salamander namunalari)
const INST_KEY = "m-instrument.instrument";
const INST_NAMES = ["synth", "piano", "grand"];
let instrument = Math.max(0, INST_NAMES.indexOf(localStorage.getItem(INST_KEY) ?? "piano"));

function showInstrument() {
  INST_NAMES.forEach((name, i) => document.body.classList.toggle(`inst-${name}`, instrument === i));
  document
    .querySelectorAll<HTMLButtonElement>("#instruments button")
    .forEach((b) => b.classList.toggle("active", Number(b.dataset.inst) === instrument));
}

function setupInstruments() {
  document.querySelectorAll<HTMLButtonElement>("#instruments button").forEach((b) =>
    b.addEventListener("click", () => {
      instrument = Number(b.dataset.inst);
      localStorage.setItem(INST_KEY, INST_NAMES[instrument]);
      allOff();
      showInstrument();
      send("set_param", { name: "instrument", value: instrument });
      b.blur();
    }),
  );
  showInstrument();
}

// --- Salamander namunalari holati ---

type BankStatus =
  | { state: "loading"; done: number; total: number; path: string }
  | { state: "ready"; zones: number; samples: number; megabytes: number; seconds: number; path: string }
  | { state: "missing"; path: string }
  | { state: "error"; message: string; path: string };

const bankEl = document.querySelector<HTMLElement>("#bank-status")!;
const stringsEl = document.querySelector<HTMLElement>("#strings-status")!;
let stringsReady = false;

type StringsStatus =
  | { state: "waiting" }
  | { state: "loading"; done: number; total: number }
  | { state: "ready"; instruments: string[]; megabytes: number; seconds: number; errors: string[] }
  | { state: "missing"; path: string }
  | { state: "error"; message: string };

async function pollStrings() {
  const s = await invoke<StringsStatus>("strings_status").catch((e) => ({ state: "error", message: String(e) }) as StringsStatus);
  stringsEl.className = "bank-status small";
  if (s.state === "waiting" || s.state === "loading") {
    stringsEl.textContent =
      s.state === "loading" ? `Torli cholg'ular yuklanmoqda… ${s.done}/${s.total}` : "Torli cholg'ular: navbatda…";
    setTimeout(pollStrings, 300);
    return;
  }
  if (s.state === "ready") {
    stringsReady = true;
    stringsEl.textContent = `Torli cholg'ular tayyor: ${s.instruments.length} ta · ${s.megabytes} MB · ${s.seconds.toFixed(1)} s`;
    stringsEl.title = s.instruments.join(", ") + (s.errors.length ? `\nXatolar: ${s.errors.join("; ")}` : "");
    // MIDI oldin ochilgan bo'lsa — orkestr tanlovini yangilaymiz.
    const st = await invoke<MidiStatus>("midi_status").catch(() => null);
    if (st?.loaded) showMidiInfo(st.loaded);
  } else if (s.state === "missing") {
    stringsEl.className = "bank-status small err";
    stringsEl.textContent = `Torli cholg'ular topilmadi: ${s.path}`;
  } else {
    stringsEl.className = "bank-status small err";
    stringsEl.textContent = `Torli cholg'ular yuklanmadi: ${s.message}`;
  }
}

async function pollBank() {
  let s: BankStatus;
  try {
    s = await invoke<BankStatus>("bank_status");
  } catch (e) {
    bankEl.textContent = `Xato: ${e}`;
    bankEl.className = "bank-status err";
    return;
  }
  bankEl.className = "bank-status";
  if (s.state === "loading") {
    const p = s.total ? Math.round((s.done / s.total) * 100) : 0;
    bankEl.innerHTML = `Namunalar xotiraga yuklanmoqda… ${s.done}/${s.total}<div class="bar"><i style="width:${p}%"></i></div>`;
    setTimeout(pollBank, 300);
  } else if (s.state === "ready") {
    bankEl.textContent = `Tayyor: ${s.samples} ta namuna, ${s.zones} zona · ${s.megabytes} MB xotirada · ${s.seconds.toFixed(1)} s da yuklandi`;
  } else if (s.state === "missing") {
    bankEl.className = "bank-status err";
    bankEl.innerHTML = `Namunalar topilmadi. Ularni shu papkaga joylang:<br><code></code>`;
    bankEl.querySelector("code")!.textContent = s.path;
  } else {
    bankEl.className = "bank-status err";
    bankEl.textContent = `Yuklab bo'lmadi: ${s.message}`;
  }
}

/** Dvigatelni interfeysdagi joriy holat bilan tenglashtiradi
 *  (sahifa qayta yuklanganda yoki audio rejimi almashganda). */
function syncParams() {
  send("all_notes_off");
  showPedal(false);
  send("set_param", { name: "instrument", value: instrument });
  send("set_param", { name: "waveform", value: waveform });
  for (const k of ALL_KNOBS) {
    if (!k.local) send("set_param", { name: k.id, value: k.current ?? k.value });
  }
}

type AudioInfo = {
  host: string;
  mode: "exclusive" | "shared";
  device: string;
  sample_rate: number;
  channels: number;
  buffer_frames: number | null;
  format: string;
  note: string | null;
};

const statusEl = document.querySelector<HTMLElement>("#status")!;
const modeBtn = document.querySelector<HTMLButtonElement>("#mode-btn")!;
const MODE_KEY = "m-instrument.audio-mode";

function showInfo(i: AudioInfo) {
  const latency = i.buffer_frames
    ? `bufer ${i.buffer_frames} (${((i.buffer_frames / i.sample_rate) * 1000).toFixed(1)} ms)`
    : "bufer: drayver standarti";
  statusEl.textContent = `${i.device} · ${(i.sample_rate / 1000).toFixed(1)} kHz · ${latency}`;
  statusEl.title = `${i.host} ${i.mode} · ${i.format}${i.note ? `\n${i.note}` : ""}`;
  statusEl.className = `status ok${i.note ? " warn" : ""}`;
  modeBtn.textContent = i.mode === "exclusive" ? "Exclusive" : "Shared";
  modeBtn.classList.toggle("active", i.mode === "exclusive");
  modeBtn.dataset.mode = i.mode;
}

function showError(e: unknown) {
  statusEl.textContent = `Audio xatosi: ${e}`;
  statusEl.className = "status err";
  modeBtn.textContent = "Qayta urinish";
}

async function setMode(exclusive: boolean) {
  // Dvigatel qayta yaratiladi — chalinayotgan MIDI ham to'xtaydi.
  await send("midi_stop");
  allOff();
  modeBtn.disabled = true;
  statusEl.textContent = "Audio qayta ulanmoqda…";
  try {
    const info = await invoke<AudioInfo>("set_audio_mode", { exclusive });
    showInfo(info);
    syncParams();
  } catch (e) {
    showError(e);
  } finally {
    modeBtn.disabled = false;
  }
}

modeBtn.addEventListener("click", () => {
  const exclusive = modeBtn.dataset.mode !== "exclusive";
  localStorage.setItem(MODE_KEY, exclusive ? "exclusive" : "shared");
  setMode(exclusive);
});

async function initAudio() {
  try {
    const info = await invoke<AudioInfo>("audio_info");
    showInfo(info);
    // Ilova exclusive'da ochiladi; foydalanuvchi oldin shared'ni tanlagan bo'lsa — qaytaramiz.
    if (localStorage.getItem(MODE_KEY) === "shared" && info.mode === "exclusive") {
      await setMode(false);
    }
  } catch (e) {
    showError(e);
  }
}

document.querySelector("#oct-down")!.addEventListener("click", () => setOctave(octave - 1));
document.querySelector("#oct-up")!.addEventListener("click", () => setOctave(octave + 1));

// ---------- MIDI pleyer ----------

type MidiInfo = {
  name: string;
  duration: number;
  notes: number;
  channels: {
    channel: number;
    name: string;
    program: number;
    notes: number;
    piano: boolean;
    orchestra: string | null;
  }[];
  all_mask: number;
  piano_mask: number;
};
type MidiStatus = { loaded: MidiInfo | null; playing: boolean; position: number; keys: number[] };

const midiFile = document.querySelector<HTMLInputElement>("#midi-file")!;
const midiName = document.querySelector<HTMLElement>("#midi-name")!;
const midiPlay = document.querySelector<HTMLButtonElement>("#midi-play")!;
const midiBar = document.querySelector<HTMLElement>("#midi-bar")!;
const midiTime = document.querySelector<HTMLElement>("#midi-time")!;
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
let midiPlaying = false;
let litKeys = new Set<number>();

const midiChannels = document.querySelector<HTMLSelectElement>("#midi-channels")!;

function showMidiInfo(info: MidiInfo) {
  midiName.className = "midi-name";
  midiName.textContent = `${info.name} · ${info.notes} nota · ${info.channels.length} kanal`;
  midiName.title = info.channels
    .map((c) => {
      const label = c.name || `Kanal ${c.channel}`;
      const where =
        c.channel === 10
          ? stringsReady
            ? " → baraban to'plami"
            : " — baraban (to'plam hali yuklanmagan)"
          : c.orchestra && stringsReady
            ? ` → ${c.orchestra}`
            : ` → tanlangan asbob${c.piano ? " (pianino oilasi)" : ""}`;
      return `${c.channel}. ${label} (program ${c.program}, ${c.notes} nota)${where}`;
    })
    .join("\n");
  // Orkestr — torli cholg'ular yuklangan va faylda torli kanal bo'lsa.
  const canOrchestra = stringsReady && info.channels.some((c) => c.orchestra);
  const mixedPiano = !!info.piano_mask && info.piano_mask !== info.all_mask;
  midiChannels.querySelector<HTMLOptionElement>('option[value="orchestra"]')!.hidden = !canOrchestra;
  midiChannels.querySelector<HTMLOptionElement>('option[value="piano"]')!.hidden = !mixedPiano;
  midiChannels.hidden = !(canOrchestra || mixedPiano);
  midiChannels.value = canOrchestra ? "orchestra" : "all";
  send("midi_set_channels", { mode: midiChannels.value });
  renderMidiChips(info);
  midiPlay.disabled = false;
  midiTime.textContent = `0:00 / ${clock(info.duration)}`;
  midiBar.style.width = "0";
}

// Har kanal uchun yoqish/o'chirish tugmasi (2–8 kanalli fayllarda, masalan
// transkripsiya natijasi: Boshqa / Bas / Vokal).
const midiChips = document.querySelector<HTMLElement>("#midi-chips")!;

function renderMidiChips(info: MidiInfo, mask?: number) {
  const chans = info.channels;
  midiChips.replaceChildren();
  midiChips.hidden = chans.length < 2 || chans.length > 8;
  if (midiChips.hidden) return;
  const m = mask ?? info.all_mask;
  for (const c of chans) {
    const b = document.createElement("button");
    const label = (c.name || (c.channel === 10 ? "Baraban" : `Kanal ${c.channel}`)).replace(/\s*\(.*\)$/, "");
    b.textContent = label.length > 14 ? label.slice(0, 13) + "…" : label;
    b.title = `${c.name || "Kanal " + c.channel} — ${c.notes} nota. Bosish: yoqish/o'chirish`;
    b.classList.toggle("active", (m & (1 << (c.channel - 1))) !== 0);
    b.addEventListener("click", async () => {
      b.blur();
      const on = !b.classList.contains("active");
      await invoke("midi_toggle_channel", { channel: c.channel - 1, on }).catch(() => {});
      b.classList.toggle("active", on);
    });
    midiChips.appendChild(b);
  }
}

function showMidiKeys(keys: number[]) {
  const next = new Set(keys);
  for (const n of litKeys) if (!next.has(n)) keyEl(n)?.classList.remove("seq");
  for (const n of next) if (!litKeys.has(n)) keyEl(n)?.classList.add("seq");
  litKeys = next;
}

async function pollMidi() {
  const s = await invoke<MidiStatus>("midi_status").catch(() => null);
  if (s?.loaded) {
    const d = s.loaded.duration || 1;
    const pos = Math.min(s.position, d);
    midiBar.style.width = `${(pos / d) * 100}%`;
    midiTime.textContent = `${clock(pos)} / ${clock(d)}`;
    showMidiKeys(s.keys);
  }
  midiPlaying = !!s?.playing;
  midiPlay.textContent = midiPlaying ? "■ To'xtatish" : "▶ Chalish";
  // requestAnimationFrame emas: oyna boshqa oyna ostida qolsa u to'xtaydi va
  // vaqt / klavishlar qotib qoladi (ovoz esa davom etadi).
  if (midiPlaying) setTimeout(pollMidi, 33);
  else showMidiKeys([]);
}

midiFile.addEventListener("change", async () => {
  const f = midiFile.files?.[0];
  if (!f) return;
  try {
    const bytes = Array.from(new Uint8Array(await f.arrayBuffer()));
    showMidiInfo(await invoke<MidiInfo>("midi_load", { bytes, name: f.name }));
  } catch (e) {
    midiName.className = "midi-name err";
    midiName.textContent = String(e);
    midiPlay.disabled = true;
  }
  midiFile.value = "";
  pollMidi();
});

// ---------- Audio → nota (pianino transkripsiyasi) ----------

type TxStatus =
  | { state: "idle" }
  | { state: "decoding"; name: string }
  | { state: "running"; name: string; done: number; total: number }
  | { state: "done"; name: string; notes: number; pedals: number; duration: number; seconds: number }
  | { state: "error"; message: string };

const txBtn = document.querySelector<HTMLButtonElement>("#tx-btn")!;
const txSave = document.querySelector<HTMLButtonElement>("#tx-save")!;
let txRunning = false;
let txName = "";

async function pollTx() {
  const s = await invoke<TxStatus>("transcribe_status").catch((e) => ({ state: "error", message: String(e) }) as TxStatus);
  txRunning = s.state === "decoding" || s.state === "running";
  txBtn.textContent = txRunning ? "■ Bekor qilish" : "Audio → nota";
  midiPlay.disabled = txRunning || midiPlay.disabled;
  if (s.state === "decoding") {
    midiName.className = "midi-name";
    midiName.textContent = `${s.name}: audio o'qilmoqda…`;
    midiBar.style.width = "0";
  } else if (s.state === "running") {
    midiName.className = "midi-name";
    midiName.textContent = `${s.name}: notalar ajratilmoqda… ${s.done}/${s.total}`;
    midiBar.style.width = `${(s.done / Math.max(1, s.total)) * 100}%`;
    midiTime.textContent = `${Math.round((s.done / Math.max(1, s.total)) * 100)}%`;
  } else if (s.state === "done") {
    txName = s.name;
    const st = await invoke<MidiStatus>("midi_status").catch(() => null);
    if (st?.loaded) showMidiInfo(st.loaded);
    midiName.title =
      `${s.name}: ${s.duration.toFixed(1)} s audio ${s.seconds.toFixed(1)} s da → ${s.notes} nota, ${s.pedals} pedal\n` +
      midiName.title;
    txSave.hidden = false;
  } else if (s.state === "error") {
    // Foydalanuvchi o'zi bekor qilgan bo'lsa — xato emas.
    const cancelled = s.message === "To'xtatildi";
    midiName.className = cancelled ? "midi-name" : "midi-name err";
    midiName.textContent = cancelled ? "Transkripsiya bekor qilindi" : s.message;
    midiBar.style.width = "0";
    midiTime.textContent = "";
  }
  if (txRunning) setTimeout(pollTx, 250);
}

txBtn.addEventListener("click", async () => {
  txBtn.blur();
  if (txRunning) {
    await send("transcribe_cancel");
    return;
  }
  const path = await openDialog({
    multiple: false,
    directory: false,
    title: "Solo pianino yozuvini tanlang",
    filters: [{ name: "Audio", extensions: ["wav", "mp3", "flac", "ogg"] }],
  });
  if (typeof path !== "string") return;
  await send("midi_stop");
  showPedal(false);
  txSave.hidden = true;
  try {
    await invoke("transcribe_start", { path });
  } catch (e) {
    midiName.className = "midi-name err";
    midiName.textContent = String(e);
    return;
  }
  pollTx();
});

txSave.addEventListener("click", async () => {
  txSave.blur();
  const path = await saveDialog({
    title: "MIDI faylni saqlash",
    defaultPath: `${txName.replace(/\.[^.]+$/, "")}.mid`,
    filters: [{ name: "MIDI", extensions: ["mid"] }],
  });
  if (!path) return;
  try {
    await invoke("transcribe_save", { path });
    midiName.title = `Saqlandi: ${path}\n` + midiName.title;
  } catch (e) {
    midiName.className = "midi-name err";
    midiName.textContent = String(e);
  }
});

// ---------- Qo'shiqni qismlarga ajratish (Demucs) ----------

type SepStatus =
  | { state: "idle" }
  | { state: "decoding"; name: string }
  | { state: "running"; name: string; done: number; total: number }
  | { state: "done"; name: string; duration: number; seconds: number; megabytes: number }
  | { state: "error"; message: string };
type SepState = {
  status: SepStatus;
  stems: [string, boolean][];
  playing: boolean;
  position: number;
  duration: number;
};

const sepBtn = document.querySelector<HTMLButtonElement>("#sep-btn")!;
const sepName = document.querySelector<HTMLElement>("#sep-name")!;
const sepPlay = document.querySelector<HTMLButtonElement>("#sep-play")!;
const sepBar = document.querySelector<HTMLElement>("#sep-bar")!;
const sepProgress = document.querySelector<HTMLElement>("#sep-progress")!;
const sepTime = document.querySelector<HTMLElement>("#sep-time")!;
const sepSave = document.querySelector<HTMLButtonElement>("#sep-save")!;
const stemToggles = document.querySelector<HTMLElement>("#stem-toggles")!;
const stemButtons = [...stemToggles.querySelectorAll<HTMLButtonElement>("button")];
let sepBusy = false;
let sepPlaying = false;
let sepDuration = 0;

async function pollSep() {
  const s = await invoke<SepState>("separate_status").catch(() => null);
  if (!s) return;
  const st = s.status;
  sepBusy = st.state === "decoding" || st.state === "running";
  sepBtn.textContent = sepBusy ? "■ Bekor qilish" : "Qo'shiqni ajratish";
  sepPlaying = s.playing;
  sepDuration = s.duration;
  if (st.state === "decoding") {
    sepName.className = "midi-name";
    sepName.textContent = `${st.name}: audio o'qilmoqda…`;
    sepBar.style.width = "0";
  } else if (st.state === "running") {
    sepName.className = "midi-name";
    sepName.textContent = `${st.name}: ajratilmoqda… ${st.done}/${st.total}`;
    sepBar.style.width = `${(st.done / Math.max(1, st.total)) * 100}%`;
    sepTime.textContent = `${Math.round((st.done / Math.max(1, st.total)) * 100)}%`;
  } else if (st.state === "done") {
    sepName.className = "midi-name";
    sepName.textContent = st.name;
    sepName.title = `${st.duration.toFixed(1)} s audio ${st.seconds.toFixed(1)} s da ajratildi · ${st.megabytes} MB xotirada`;
  } else if (st.state === "error") {
    const cancelled = st.message === "To'xtatildi";
    sepName.className = cancelled ? "midi-name" : "midi-name err";
    sepName.textContent = cancelled ? "Ajratish bekor qilindi" : st.message;
  }
  const ready = s.stems.length > 0 && !sepBusy;
  stemToggles.hidden = !ready;
  sepSave.hidden = !ready;
  stemTx.hidden = !ready;
  sepPlay.disabled = !ready;
  s.stems.forEach(([, on], i) => stemButtons[i]?.classList.toggle("active", on));
  if (ready) {
    sepPlay.textContent = sepPlaying ? "■ To'xtatish" : "▶ Tinglash";
    sepBar.style.width = `${(Math.min(s.position, s.duration) / Math.max(0.001, s.duration)) * 100}%`;
    sepTime.textContent = `${clock(Math.min(s.position, s.duration))} / ${clock(s.duration)}`;
  }
  if (sepBusy || sepPlaying) setTimeout(pollSep, sepPlaying ? 100 : 300);
}

sepBtn.addEventListener("click", async () => {
  sepBtn.blur();
  if (sepBusy) {
    await send("separate_cancel");
    return;
  }
  const path = await openDialog({
    multiple: false,
    directory: false,
    title: "Ajratiladigan qo'shiqni tanlang",
    filters: [{ name: "Audio", extensions: ["mp3", "wav", "flac", "ogg"] }],
  });
  if (typeof path !== "string") return;
  try {
    await invoke("separate_start", { path });
  } catch (e) {
    sepName.className = "midi-name err";
    sepName.textContent = String(e);
    return;
  }
  pollSep();
});

stemButtons.forEach((b, i) => {
  // Bosish — yoqish/o'chirish; ikki marta bosish — faqat shu qism (solo).
  b.addEventListener("click", async () => {
    b.blur();
    await send("stems_set_gain", { index: i, on: !b.classList.contains("active") });
    pollSep();
  });
  b.addEventListener("dblclick", async () => {
    for (let k = 0; k < stemButtons.length; k++) await send("stems_set_gain", { index: k, on: k === i });
    pollSep();
  });
});

sepPlay.addEventListener("click", async () => {
  sepPlay.blur();
  if (sepPlaying) await send("stems_stop");
  else {
    await send("midi_stop");
    await send("stems_play", { from: 0 });
  }
  setTimeout(pollSep, 50);
});

sepProgress.addEventListener("click", async (e) => {
  if (!sepDuration) return;
  const r = sepProgress.getBoundingClientRect();
  const from = ((e.clientX - r.left) / r.width) * sepDuration;
  await send("midi_stop");
  await send("stems_play", { from });
  setTimeout(pollSep, 50);
});

const stemTx = document.querySelector<HTMLElement>("#stem-tx")!;
const stemTxSrc = document.querySelector<HTMLSelectElement>("#stem-tx-src")!;
const stemTxBtn = document.querySelector<HTMLButtonElement>("#stem-tx-btn")!;

stemTxBtn.addEventListener("click", async () => {
  stemTxBtn.blur();
  stemTxBtn.disabled = true;
  const label = stemTxSrc.selectedOptions[0]?.textContent ?? "";
  stemTxBtn.textContent = "…";
  try {
    await send("stems_stop");
    const r = await invoke<{ info: MidiInfo; notes: number; seconds: number }>("stems_transcribe", {
      index: Number(stemTxSrc.value),
    });
    showMidiInfo(r.info);
    // Usul: Boshqa — Basic Pitch; Vokal, Bas — pYIN + onsetlar.
    midiName.title = `${label}: ${r.notes} nota, ${r.seconds.toFixed(1)} s da\n` + midiName.title;
    txName = r.info.name;
    txSave.hidden = false;
    sepName.textContent = `${label} → ${r.notes} nota (MIDI pleyerda)`;
  } catch (e) {
    sepName.className = "midi-name err";
    sepName.textContent = String(e);
  } finally {
    stemTxBtn.disabled = false;
    stemTxBtn.textContent = "→ nota";
    pollSep();
  }
});

sepSave.addEventListener("click", async () => {
  sepSave.blur();
  const dir = await openDialog({ directory: true, multiple: false, title: "Qismlar saqlanadigan papka" });
  if (typeof dir !== "string") return;
  try {
    const files = await invoke<string[]>("stems_save", { dir });
    sepName.title = `Saqlandi:\n${files.join("\n")}`;
    sepName.textContent = `${files.length} ta WAV saqlandi`;
  } catch (e) {
    sepName.className = "midi-name err";
    sepName.textContent = String(e);
  }
});

midiChannels.addEventListener("change", async () => {
  midiChannels.blur(); // Space (pedal) / klaviatura tanlovni o'zgartirib yubormasin
  const mask = await invoke<number>("midi_set_channels", { mode: midiChannels.value }).catch(() => undefined);
  const st = await invoke<MidiStatus>("midi_status").catch(() => null);
  if (st?.loaded && mask !== undefined) renderMidiChips(st.loaded, mask);
});

midiPlay.addEventListener("click", async () => {
  midiPlay.blur();
  if (midiPlaying) {
    await send("midi_stop");
    showPedal(false);
  } else {
    await send("midi_play");
    setTimeout(pollMidi, 50);
  }
  pollMidi();
});

renderKnobs("#env", ENV);
renderKnobs("#filter", FILTER);
renderKnobs("#piano", PIANO);
renderKnobs("#common", COMMON);
setupInstruments();
setupWaveforms();
syncParams(); // sahifa qayta yuklangan bo'lsa ham dvigatel bilan bir xil bo'lsin
renderKeyboard();
initAudio();
pollBank();
pollStrings();
pollSep();
