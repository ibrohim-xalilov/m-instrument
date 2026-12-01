#!/usr/bin/env node
// M-Instrument uchun namunalar va modellarni yuklab, ilova papkasiga o'rnatadi.
// Downloads the sample libraries and ONNX models into the app's data folder.
//
//   node scripts/fetch-assets.mjs                 # hammasi / everything
//   node scripts/fetch-assets.mjs piano strings   # faqat tanlanganlari / only these
//   node scripts/fetch-assets.mjs --dest <dir>    # boshqa papka / custom folder
//   node scripts/fetch-assets.mjs drums --drums-archive salamanderDrumkit.tar.bz2
//
// Qismlar / parts: piano, strings, drums, models.
// Kerak / needs: Node 18+ va `tar` (Windows 10+, macOS va Linux'da bor).

import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { spawnSync } from "node:child_process";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

const APP_ID = "uz.alien.minstrument";
const REPO = "ibrohim-xalilov/m-instrument";
const MODELS_TAG = "models-v1";

const MODELS = [
  // [fayl, sha256, manba / source, litsenziya / license]
  ["piano_transcription.onnx", "addc71208ab4a6fcbb87897f78381dbbd7ba6ffe5de80904ece88292059f99bc", "ByteDance piano transcription (Kong et al.)", "CC-BY 4.0"],
  ["htdemucs.onnx", "d115d1975258d6f9371ca8344d22425e218298bb33782ae65c50c9f18b8a6405", "Demucs v4 htdemucs (Meta)", "MIT"],
  ["basic_pitch.onnx", "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec", "Basic Pitch (Spotify)", "Apache 2.0"],
];

const PIANO_URL =
  "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/SalamanderGrandPianoV3+20161209_44khz16bit.tar.xz";
const VSCO_SFZ = "https://raw.githubusercontent.com/sgossner/VSCO-2-CE/SFZ/";
const VSCO_RAW = "https://raw.githubusercontent.com/sgossner/VSCO-2-CE/master/";
// desktop/src-tauri/src/orchestra.rs dagi STRINGS bilan bir xil.
const STRINGS = [
  "SViolinVib", "SViolinPizz", "ViolinEnsSusVib", "ViolinEnsPizz", "ViolaEnsSusVib",
  "ViolaEnsPizz", "CelloEnsSusVib", "CelloEnsPizz", "ContrabassSusVB", "ContrabassPizz",
];
// Internet Archive nusxasi (.tar.bz2) — linuxaudio.org dagi .7z bilan bir xil fayllar,
// lekin istalgan `tar` ochadi.
const DRUMS_URL = "https://archive.org/download/SalamanderDrumkit/salamanderDrumkit.tar.bz2";
const DRUMS_RELEASE_FILE = "SalamanderDrumkit-m.tar.gz";
const DRUMS_RELEASE_SHA256 = "231dc74ced625d2e677fffd0c69ddf09795b6f693618d34a04ab634f6e670241";
const DRUM_ROUND_ROBINS = 4;

// ---------------------------------------------------------------------------

function defaultDest() {
  const home = os.homedir();
  let base;
  if (process.platform === "win32") base = process.env.LOCALAPPDATA ?? path.join(home, "AppData", "Local");
  else if (process.platform === "darwin") base = path.join(home, "Library", "Application Support");
  else base = process.env.XDG_DATA_HOME ?? path.join(home, ".local", "share");
  return path.join(base, APP_ID, "samples");
}

const args = process.argv.slice(2);
let dest = defaultDest();
const di = args.indexOf("--dest");
if (di >= 0) {
  dest = path.resolve(args[di + 1]);
  args.splice(di, 2);
}
// Qo'lda yuklab olingan baraban arxivi (salamanderDrumkit.tar.bz2) — internetsiz.
let drumsArchive = null;
const ai = args.indexOf("--drums-archive");
if (ai >= 0) {
  drumsArchive = path.resolve(args[ai + 1]);
  args.splice(ai, 2);
}
const parts = args.length ? args : ["piano", "strings", "drums", "models"];
for (const p of parts) {
  if (!["piano", "strings", "drums", "models"].includes(p)) {
    console.error(`Noma'lum qism / unknown part: ${p}`);
    process.exit(1);
  }
}

const mb = (n) => `${(n / 1048576).toFixed(0)} MB`;

async function download(url, file, { quiet = false } = {}) {
  const res = await fetch(url, { redirect: "follow" });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${url}`);
  const total = Number(res.headers.get("content-length")) || 0;
  await fsp.mkdir(path.dirname(file), { recursive: true });
  const tmp = file + ".part";
  let done = 0;
  let last = 0;
  const body = Readable.fromWeb(res.body);
  if (!quiet) {
    body.on("data", (c) => {
      done += c.length;
      if (Date.now() - last > 1000) {
        last = Date.now();
        process.stdout.write(`\r  ${mb(done)}${total ? " / " + mb(total) : ""}   `);
      }
    });
  }
  await pipeline(body, fs.createWriteStream(tmp));
  if (!quiet) process.stdout.write(`\r  ${mb(fs.statSync(tmp).size)} ✓          \n`);
  await fsp.rename(tmp, file);
}

function sha256(file) {
  return crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
}

// Windows'da tizimning o'z tar.exe'si (bsdtar) ishlatiladi: Git Bash'dagi GNU tar
// PATH'da oldinda bo'lishi mumkin va "C:\..." yo'lini tarmoq manzili deb tushunadi.
const TAR =
  process.platform === "win32" ? path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe") : "tar";

/** .tar.xz / .tar.bz2 arxivni ochadi. */
function extract(archive, into) {
  fs.mkdirSync(into, { recursive: true });
  const r = spawnSync(TAR, ["-xf", archive, "-C", into], { stdio: ["ignore", "ignore", "inherit"] });
  if (r.status !== 0) throw new Error(`Arxiv ochilmadi / cannot extract ${archive} (${TAR})`);
}

/** Bir nechta faylni parallel yuklash. */
async function downloadMany(jobs, parallel = 8) {
  let i = 0;
  let done = 0;
  const worker = async () => {
    while (i < jobs.length) {
      const [url, file] = jobs[i++];
      if (!fs.existsSync(file)) {
        for (let attempt = 1; ; attempt++) {
          try {
            await download(url, file, { quiet: true });
            break;
          } catch (e) {
            if (attempt >= 3) throw e;
          }
        }
      }
      done++;
      if (done % 20 === 0 || done === jobs.length) process.stdout.write(`\r  ${done} / ${jobs.length} fayl   `);
    }
  };
  await Promise.all(Array.from({ length: parallel }, worker));
  process.stdout.write("\n");
}

// ---------------------------------------------------------------------------

async function piano() {
  const dir = path.join(dest, "SalamanderGrandPianoV3_44.1khz16bit");
  if (fs.existsSync(dir)) return console.log("Piano: allaqachon bor / already installed");
  console.log("Piano: Salamander Grand Piano V3 (Alexander Holm, CC-BY 3.0) — ~410 MB");
  const tmp = path.join(dest, "_download", "salamander-piano.tar.xz");
  if (!fs.existsSync(tmp)) await download(PIANO_URL, tmp);
  extract(tmp, dest);
  if (!fs.existsSync(dir)) throw new Error(`Kutilgan papka yo'q / expected folder missing: ${dir}`);
  fs.rmSync(tmp);
}

async function strings() {
  const dir = path.join(dest, "VSCO-2-CE");
  console.log("Torli cholg'ular / strings: VS Chamber Orchestra 2 CE (Versilian Studios, CC0)");
  await fsp.mkdir(dir, { recursive: true });
  const samples = new Set();
  for (const name of STRINGS) {
    const file = path.join(dir, `${name}.sfz`);
    if (!fs.existsSync(file)) await download(VSCO_SFZ + `${name}.sfz`, file, { quiet: true });
    const text = fs.readFileSync(file, "utf8").replace(/\/\/[^\n]*/g, "");
    const def = (text.match(/default_path=([^\n]*)/) || [, ""])[1].trim().replace(/\\/g, "/");
    for (const m of text.matchAll(/sample=([^\n]*?\.wav)/gi)) samples.add(def + m[1].trim().replace(/\\/g, "/"));
  }
  const license = path.join(dir, "LICENSE.txt");
  if (!fs.existsSync(license)) await download(VSCO_RAW + "README.md", license, { quiet: true }).catch(() => {});
  const jobs = [...samples].map((p) => [VSCO_RAW + p.split("/").map(encodeURIComponent).join("/"), path.join(dir, ...p.split("/"))]);
  console.log(`  ${jobs.length} namuna / samples`);
  await downloadMany(jobs);
}

/** Salamander Drumkit: har <group> da ko'pi bilan N ta namuna (xotira uchun). */
function thinDrumkit(src, out, n) {
  const text = fs.readFileSync(path.join(src, "ALL.sfz"), "latin1").replace(/\/\/[^\n]*/g, "");
  const lines = [
    "// M-Instrument: Salamander Drumkit v1 (Alexander Holm, CC-BY-SA 3.0),",
    `// har guruhda ko'pi bilan ${n} ta namuna qoldirilgan / at most ${n} round-robins per group.`,
    "",
  ];
  const need = new Set();
  for (const part of text.split(/(?=<group>)/)) {
    if (!part.startsWith("<group>")) continue;
    const [head, ...regs0] = part.split("<region>");
    const gops = head.slice("<group>".length).trim();
    let regs = regs0.map((r) => r.trim()).filter((r) => r.includes("sample="));
    if (regs.length > n) {
      const step = regs.length / n;
      regs = Array.from({ length: n }, (_, i) => regs[Math.floor(i * step)]);
    }
    lines.push("<group> " + gops.split(/\s+/).join(" "));
    const m = regs.length;
    regs.forEach((r, i) => {
      r = r.replace(/\s*(lorand|hirand)=\S+/g, "");
      if (m > 1 && !gops.includes("lorand")) r += ` lorand=${(i / m).toFixed(4)} hirand=${((i + 1) / m).toFixed(4)}`;
      lines.push("<region> " + r.split(/\s+/).join(" "));
      need.add(r.match(/sample=(\S+)/)[1].replace(/\\/g, "/"));
    });
  }
  fs.mkdirSync(path.join(out, "OH"), { recursive: true });
  for (const s of need) fs.copyFileSync(path.join(src, ...s.split("/")), path.join(out, ...s.split("/")));
  fs.writeFileSync(path.join(out, "drumkit.sfz"), lines.join("\n") + "\n");
  const readme = ["REAMDE", "README", "readme.md"].map((f) => path.join(src, f)).find((f) => fs.existsSync(f));
  if (readme) fs.copyFileSync(readme, path.join(out, "README.txt"));
  else
    fs.writeFileSync(
      path.join(out, "README.txt"),
      "The Salamander Drumkit by Alexander Holm.\nLicence: CC-BY-SA 3.0 http://creativecommons.org/licenses/by-sa/3.0/\n",
    );
  return need.size;
}

async function drums() {
  const out = path.join(dest, "SalamanderDrumkit");
  if (fs.existsSync(path.join(out, "drumkit.sfz"))) return console.log("Baraban / drums: allaqachon bor / already installed");
  console.log("Baraban / drums: Salamander Drumkit v1 (Alexander Holm, CC-BY-SA 3.0) — ~370 MB");
  const work = path.join(dest, "_download");
  const archive = drumsArchive ?? path.join(work, "salamanderDrumkit.tar.bz2");
  if (!fs.existsSync(archive)) {
    try {
      await download(DRUMS_URL, archive);
    } catch (e) {
      // archive.org ba'zan javob bermaydi — tayyor (kichraytirilgan) nusxa shu
      // repo release'ida: xuddi shu fayllar, xuddi shu CC-BY-SA 3.0 litsenziya.
      console.log(`  archive.org ishlamadi (${e.cause?.code ?? e.message}), release nusxasi olinadi / using release copy`);
      const tgz = path.join(work, DRUMS_RELEASE_FILE);
      await download(`https://github.com/${REPO}/releases/download/${MODELS_TAG}/${DRUMS_RELEASE_FILE}`, tgz);
      if (sha256(tgz) !== DRUMS_RELEASE_SHA256) throw new Error(`${DRUMS_RELEASE_FILE}: SHA-256 mos emas / mismatch`);
      extract(tgz, dest);
      fs.rmSync(tgz);
      if (!fs.existsSync(path.join(out, "drumkit.sfz"))) throw new Error("drumkit.sfz topilmadi / not found");
      return;
    }
  }
  const unpack = path.join(work, "drumkit");
  fs.rmSync(unpack, { recursive: true, force: true });
  extract(archive, unpack);
  // Arxivda fayllar ildizda yoki bitta papka ichida bo'lishi mumkin.
  const src = [unpack, ...fs.readdirSync(unpack).map((f) => path.join(unpack, f))].find((d) =>
    fs.existsSync(path.join(d, "ALL.sfz")),
  );
  if (!src) throw new Error("ALL.sfz topilmadi / not found in the drum kit archive");
  const count = thinDrumkit(src, out, DRUM_ROUND_ROBINS);
  console.log(`  ${count} namuna / samples`);
  fs.rmSync(unpack, { recursive: true, force: true });
  if (!drumsArchive) fs.rmSync(archive);
}

async function models() {
  const dir = path.join(dest, "models");
  console.log(`Modellar / models: GitHub release ${MODELS_TAG}`);
  for (const [file, hash, what, license] of MODELS) {
    const f = path.join(dir, file);
    if (fs.existsSync(f) && sha256(f) === hash) {
      console.log(`  ${file}: bor / ok`);
      continue;
    }
    console.log(`  ${file} — ${what}, ${license}`);
    await download(`https://github.com/${REPO}/releases/download/${MODELS_TAG}/${file}`, f);
    const got = sha256(f);
    if (got !== hash) {
      fs.rmSync(f);
      throw new Error(`${file}: SHA-256 mos emas / mismatch (${got})`);
    }
  }
}

console.log(`Papka / folder: ${dest}\n`);
const steps = { piano, strings, drums, models };
for (const p of parts) await steps[p]();
fs.rmSync(path.join(dest, "_download"), { recursive: true, force: true });
console.log("\nTayyor / done.");
