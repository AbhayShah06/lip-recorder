// One place that resolves every on-disk location for the active profile.
// "default" = the original layout in ROOT (data/, dataset/, inbox/, work/). Others live in profiles/<slug>/.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = path.dirname(fileURLToPath(import.meta.url));
export const PROFILES = path.join(process.env.LIP_DATA_DIR || ROOT, 'profiles'); // installed app: per-user AppData
const ACTIVE_FILE = path.join(PROFILES, 'active.json');
// ffmpeg: FFMPEG env var, then resources/bin/ffmpeg.exe, then whatever is on PATH.
export function ffmpegPath(root = ROOT) {
  if (process.env.FFMPEG) return process.env.FFMPEG;
  const bundled = path.join(root, 'resources', 'bin', 'ffmpeg.exe');
  if (fs.existsSync(bundled)) return bundled;
  for (const d of (process.env.PATH || '').split(path.delimiter)) for (const n of ['ffmpeg.exe', 'ffmpeg']) { const f = path.join(d, n); try { if (fs.statSync(f).isFile()) return f; } catch {} }
  return bundled;
}
export const SLUG_RE = /^[a-z0-9][a-z0-9-]{0,39}$/;

export const slugify = (name) => String(name || '').toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40);

export function resolveProfile(slug) {
  if (slug !== 'default' && !SLUG_RE.test(slug)) throw new Error('bad profile slug');
  const dir = slug === 'default' ? ROOT : path.join(PROFILES, slug);
  return {
    slug, dir, data: path.join(dir, 'data'), trash: path.join(dir, 'data', '_trash'), dataset: path.join(dir, 'dataset'),
    inbox: path.join(dir, 'inbox'), transcripts: path.join(dir, 'inbox', 'transcripts'), work: path.join(dir, 'work'),
    models: path.join(dir, 'models'), hotwords: path.join(dir, 'hotwords.txt'), meta: path.join(dir, slug === 'default' ? 'profile.default.json' : 'profile.json'),
    phrases: path.join(dir, 'personal-phrases.txt')
  };
}

const readJson = (f) => { try { return JSON.parse(fs.readFileSync(f, 'utf8')); } catch { return null; } };

export function listProfiles() {
  const out = [];
  let names = []; try { names = fs.readdirSync(PROFILES, { withFileTypes: true }).filter(d => d.isDirectory() && SLUG_RE.test(d.name)).map(d => d.name); } catch {}
  for (const slug of names.sort()) {
    const m = readJson(resolveProfile(slug).meta); if (m) out.push({ slug, name: m.name || slug, mode: m.mode || 'silent', created: m.created || '' });
  }
  const d = resolveProfile('default');
  if (fs.existsSync(d.data)) { const m = readJson(d.meta) || {}; out.unshift({ slug: 'default', name: m.name || 'Default (existing data)', mode: m.mode || 'silent', created: m.created || '' }); }
  return out;
}

export function activeSlug() {
  const a = readJson(ACTIVE_FILE); // no active.json = first run (onboarding), even if legacy data/ exists
  return a && listProfiles().some(p => p.slug === a.slug) ? a.slug : null;
}
export function setActive(slug) { fs.mkdirSync(PROFILES, { recursive: true }); fs.writeFileSync(ACTIVE_FILE, JSON.stringify({ slug })); }

export const readMetaFile = (p) => readJson(p.meta) || {};
export const writeMetaFile = (p, m) => { fs.mkdirSync(p.dir, { recursive: true }); fs.writeFileSync(p.meta, JSON.stringify(m, null, 2)); };

/* ---------- personal phrases ---------- */
const clean = (s, n = 40) => String(s || '').normalize('NFKD').replace(/[^\x20-\x7E]/g, '').replace(/[#\r\n\t]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, n);
export const cleanWords = (arr) => {
  const seen = new Set(), out = [];
  for (const w of Array.isArray(arr) ? arr : []) { const c = clean(w, 40); if (c && !seen.has(c.toLowerCase())) { seen.add(c.toLowerCase()); out.push(c); } if (out.length >= 10) break; }
  return out;
};
const TEMPLATES = [w => `Open ${w}.`, w => `Search for ${w}.`, w => `Add ${w} to my notes.`, w => `Remind me about ${w} tomorrow.`, w => `What is the latest on ${w}?`,
  w => `Draft a short note about ${w}.`, w => `Ask about ${w} in the meeting.`, w => `Summarise what we said about ${w}.`];
// One short practice phrase for a word; i rotates the template (3 is coprime with 8, so neighbours differ).
export const wordPhrase = (w, i = 0) => TEMPLATES[(i * 3) % TEMPLATES.length](w);
export function buildPhrases({ name, company, role, words }) {
  name = clean(name); company = clean(company); role = clean(role); words = cleanWords(words);
  const L = [];
  if (name) L.push(`My name is ${name}.`, `Hi, this is ${name}.`, `Send this to ${name}.`, `${name} is on the call.`);
  if (company) L.push(`I work at ${company}.`, `Open the ${company} folder.`, `Email the ${company} team.`);
  if (role) L.push(`I work as ${/^[aeiou]/i.test(role) ? 'an' : 'a'} ${role}.`, `My role is ${role}.`);
  if (name && company) L.push(`${name} from ${company} will join late.`);
  // One phrase per word on purpose: these words must not dominate the training data (the model would learn to force them in).
  words.forEach((w, i) => L.push(wordPhrase(w, i)));
  if (words.length >= 2) L.push(`Compare ${words[0]} with ${words[1]}.`);
  return [...new Set(L)].slice(0, 44);
}
export function writeProfileFiles(p, prof) {
  for (const d of [p.dir, p.data, p.dataset, p.inbox, p.transcripts, p.models]) fs.mkdirSync(d, { recursive: true });
  writeMetaFile(p, prof);
  fs.writeFileSync(p.hotwords, [prof.name, prof.company, ...(prof.words || [])].map(x => clean(x)).filter(Boolean).join('\n') + '\n');
  fs.writeFileSync(p.phrases, '# Generated from your answers. Edit freely; one phrase per line.\n' + buildPhrases(prof).join('\n') + '\n');
}
export function readPhrases(p) {
  try { return fs.readFileSync(p.phrases, 'utf8').split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#')); } catch { return []; }
}

/* ---------- "My words": add/remove later, no retraining ---------- */
export const WORD_CAP = 200;
export const cleanWordList = (arr, cap = WORD_CAP) => {
  const seen = new Set(), out = [];
  for (const w of Array.isArray(arr) ? arr : []) { const c = clean(w, 60); if (c && !seen.has(c.toLowerCase())) { seen.add(c.toLowerCase()); out.push(c); } if (out.length >= cap) break; }
  return out;
};
export function writeAtomic(file, text) {
  const tmp = file + '.' + process.pid + '.tmp';
  fs.writeFileSync(tmp, text);
  try { fs.renameSync(tmp, file); } catch (e) { try { fs.rmSync(tmp, { force: true }); } catch {} throw e; }
}
export const readWords = (p) => cleanWordList(readMetaFile(p).words);
const reEsc = (s) => s.replace(/[.*+?^$(){}|\[\]\\]/g, '\\$&');
const phraseHas = (phrases, w) => { const re = new RegExp('(^|[^a-z0-9])' + reEsc(w.toLowerCase()) + '($|[^a-z0-9])'); return phrases.some(x => re.test(x.toLowerCase())); };
// add/remove are arrays of strings (caller validates types). Returns { words, added, removed, skipped, phrases_added }.
export function updateWords(p, { add = [], remove = [], makePhrases = true } = {}) {
  const meta = readMetaFile(p);
  let words = cleanWordList(meta.words);
  const rm = new Set(cleanWordList(remove, 1e6).map(w => w.toLowerCase()));
  const before = words.length; words = words.filter(w => !rm.has(w.toLowerCase()));
  const removed = before - words.length;
  const have = new Set(words.map(w => w.toLowerCase())), added = []; let skipped = 0;
  for (const w of cleanWordList(add, 1e6)) {
    if (have.has(w.toLowerCase())) continue;
    if (words.length + added.length >= WORD_CAP) { skipped++; continue; }
    added.push(w); have.add(w.toLowerCase());
  }
  words = words.concat(added);
  const hot = [meta.name, meta.company, ...words].map(x => clean(x, 60)).filter(Boolean);
  fs.mkdirSync(p.dir, { recursive: true });
  writeAtomic(p.hotwords, [...new Set(hot)].join('\n') + '\n');
  writeMetaFile(p, { ...meta, words });
  let phrases_added = 0;
  if (makePhrases && added.length) {
    const existing = readPhrases(p), lines = [];
    added.forEach(w => { if (!phraseHas(existing.concat(lines), w)) lines.push(wordPhrase(w, existing.length + lines.length)); });
    if (lines.length) {
      let cur = ''; try { cur = fs.readFileSync(p.phrases, 'utf8'); } catch { cur = '# Your phrases. Edit freely; one phrase per line.\n'; }
      writeAtomic(p.phrases, cur.replace(/\s*$/, '\n') + lines.join('\n') + '\n'); phrases_added = lines.length;
    }
  }
  return { words, added: added.length, removed, skipped, phrases_added };
}
