// Finds free models that suit Colab in Hugging Face's public list and saves them in catalogue.json. No account or key needed.
// Run: node refresh.mjs && python build.py. A GitHub Action does this every day (.github/workflows/refresh.yml).
import fs from 'node:fs';

const at = name => new URL(name, import.meta.url);
const read = name => JSON.parse(fs.readFileSync(at(name), 'utf8'));
const settings = read('models.json'), FAMILIES = settings.families, ENGINE = settings.engine_architectures;
const before = fs.existsSync(at('catalogue.json')) ? read('catalogue.json') : {models: [], own: {}};
const LIMIT = 48 - settings.models.length, PER_MAKER = 7;
const ID = /^[\w.-]+\/[\w.-]+$/;
const HF = 'https://huggingface.co/';
// Makers and well-known converters only: anyone can upload to Hugging Face, and nobody here reviews each file.
const MAKERS = ['Qwen', 'unsloth', 'bartowski', 'ggml-org', 'lmstudio-community', 'ibm-granite', 'mistralai', 'LiquidAI', 'openbmb', 'nvidia', 'ornith-ai', 'HuggingFaceTB', 'tencent', 'LGAI-EXAONE'];
// Who trained the original. Converters also pack other people's remixes, and those are left out.
const TRAINERS = new Set(['Qwen', 'google', 'meta-llama', 'microsoft', 'mistralai', 'ibm-granite', 'LiquidAI', 'openbmb', 'nvidia', 'ornith-ai', 'HuggingFaceTB',
  'deepseek-ai', 'tencent', 'allenai', 'zai-org', 'LGAI-EXAONE', 'XiaomiMiMo', 'inclusionAI', 'EssentialAI'].map(m => m.toLowerCase()));
const MAX_PARAMS = 14.5e9;   // about 9 GB at Q4_K_M, which leaves room for the chat on a free T4
const MAX_FILE = 9.5e9;
const MIN_CONTEXT = 16384;   // what the notebook asks the engine for
const MAX_AGE = 30 * 30 * 864e5;
const Q4 = /^(?!mmproj)[\w.-]*q4_k_m\.gguf$/i;
// Not chat models, or models that need pictures or sound, which this chat can't send.
const SKIP = /embed|rerank|guard|judge|classif|router|switch|image|video|flux|wan\d|ocr|whisper|asr|tts|audio|voxtral|speech|omni|vision|transcri|extract|chart2|-rag|-tool|\bbase\b|draft|mtp|medgemma|translate|hy-mt1|persona|pixtral|fara-|phone|pocketmodel|decision|[-_]jp\b|qat|[-_](vl|v|o)[-_\d]|\dv-|\/d1-/i;
// Models with their safety training removed are only offered when added to models.json by hand.
const UNREVIEWED = /ablit|uncensor|heretic|obliterat|nsfw|jailbr/i;

const tagged = (m, prefix) => ((m.tags || []).find(t => t.startsWith(prefix)) || '').slice(prefix.length);
const tidy = id => id.split('/').pop().replace(/-gguf$/i, '').replace(/^NVIDIA-/i, '')
  .replace(/[-_](instruct|it|chat)(?=[-_]|$)/ig, '').replace(/[-_](2[3-9](0[1-9]|1[0-2])|20\d{4})(?=[-_]|$)/g, '').replace(/-(bf16|fp8|fp16)$/i, '').replace(/[-_]+/g, ' ')
  .replace(/^[a-z](?=[a-z]+ \d)/, c => c.toUpperCase()).replace(/(\d)b\b/g, '$1B');

function purposeOf(names, params) {
  const family = FAMILIES.find(f => new RegExp(f.match, 'i').test(names) && !(params > (f.max || Infinity)));
  return {purpose: family.purpose, summary: family.summary};
}

function toModel(m) {
  const g = m.gguf || {}, file = (m.siblings || []).map(s => s.rfilename).find(f => Q4.test(f));
  const base = tagged(m, 'base_model:quantized:') || m.id.replace(/-gguf$/i, ''), names = m.id + ' ' + base;
  if (!file || !ID.test(m.id) || !ID.test(base) || m.gated || !g.chat_template || SKIP.test(names) || UNREVIEWED.test(names)) return null;
  if (!TRAINERS.has(base.split('/')[0].toLowerCase())) return null;
  if (!ENGINE.includes(g.architecture) || !(g.total > 1e9 && g.total <= MAX_PARAMS) || !(g.context_length >= MIN_CONTEXT)) return null;
  if (Date.now() - Date.parse(m.createdAt) > MAX_AGE) return null;
  return {repo: m.id, file, base, name: tidy(base), ...purposeOf(base, g.total), maker: base.split('/')[0], params: g.total, downloads: m.downloads, 
    license: tagged(m, 'license:'), thinking: g.chat_template.includes('enable_thinking')};
}

function choose(raw, known) {
  const kept = new Set(before.models.map(m => m.repo)), rank = m => m.downloads * (kept.has(m.repo) ? 1.5 : 1);  // so models don't come and go daily

  const best = new Map();
  for (const m of raw.map(toModel)) {
    if (!m || known.has(m.base.toLowerCase())) continue;
    const key = m.base.toLowerCase(), old = best.get(key), own = x => x.repo.split('/')[0] === x.maker;
    if (!old || own(m) > own(old) || own(m) === own(old) && m.downloads > old.downloads) best.set(key, m);
  }
  const perMaker = {}, names = new Set();
  return [...best.values()].sort((a, b) => rank(b) - rank(a))
    .filter(m => !names.has(m.name.toLowerCase()) && names.add(m.name.toLowerCase()))  // two releases of one model
    .filter(m => (perMaker[m.maker] = (perMaker[m.maker] || 0) + 1) <= PER_MAKER);
}

const wait = seconds => new Promise(done => setTimeout(done, seconds * 1000));
async function ask(path) {
  for (let tries = 1; ; tries++) {
    let problem;
    try {
      const r = await fetch(HF + 'api/' + path, {signal: AbortSignal.timeout(20000)});
      if (r.ok) return await r.json();
      problem = 'status ' + r.status;
      if (r.status === 404) tries = 9;
    } catch (e) { problem = e.message; }
    if (tries >= 7) throw new Error(`Hugging Face did not answer ${path.split('?')[0]}: ${problem}`);
    await wait(5 * tries);  // it limits how often shared machines may ask
  }
}
const fields = names => names.map(n => 'expand[]=' + n).join('&');

// Scores people can make sense of. Everything else on a model page is left out.
const TESTS = [['TIGER-Lab/MMLU-Pro', 'mmlu_pro', 'General knowledge', 'MMLU-Pro'], ['Idavidrein/gpqa', 'diamond', 'Hard science', 'GPQA Diamond'],
  ['SWE-bench/SWE-bench_Verified', '', 'Fixing real code', 'SWE-bench Verified'], ['MathArena/aime_2026', '', 'Contest maths', 'AIME 2026'], ['openai/gsm8k', '', 'School maths', 'GSM8K']];
function toScores(results) {
  return TESTS.flatMap(([id, task, label, test]) => {
    const hit = (results || []).find(r => r.data && r.data.dataset.id === id && (!task || r.data.dataset.task_id === task)
      && r.data.value > 1 && r.data.value <= 100);  // some entries use 0 to 1, so skip what can't be read safely
    if (!hit) return [];
    const s = hit.data.source || {};
    return [{label, test, value: Math.round(hit.data.value), by: s.name || '', url: /^https:\/\//.test(s.url || '') ? s.url : '', community: !!hit.pullRequest}];
  });
}
const scoresOf = async base => toScores((await ask(`models/${base}?${fields(['evalResults'])}`)).evalResults);

// An old score is better than none when one page can't be read.
async function scoresFor(base, old, purpose) {
  try {
    const found = await scoresOf(base);
    return purpose === 'Coding' ? found.sort((a, b) => (b.test === 'SWE-bench Verified') - (a.test === 'SWE-bench Verified')) : found;
  } catch (e) { console.log(e.message); return old || []; }
}

const want = fields(['downloads', 'gguf', 'gated', 'tags', 'siblings', 'createdAt']), raw = [];
// If any maker's list can't be read this stops with an error, and the website keeps yesterday's list.
for (const maker of MAKERS) raw.push(...await ask(`models?filter=gguf&author=${maker}&sort=downloads&direction=-1&limit=200&${want}`));

const models = [], names = new Set([...settings.models, ...settings.studio].map(m => m.id));
for (const m of choose(raw, new Set(settings.models.map(m => m.base.toLowerCase())))) {
  if (models.length === LIMIT) break;
  const file = (await ask(`models/${m.repo}/tree/main`)).find(f => f.path === m.file);
  if (!file || !(file.size <= MAX_FILE)) { console.log('Skipped, too big or missing:', m.repo); continue; }
  let id = m.name.toLowerCase().replace(/[^a-z0-9.]+/g, '-');
  if (names.has(id)) id += '-' + m.maker.toLowerCase();
  names.add(id);
  const old = before.models.find(b => b.repo === m.repo);
  models.push({id, ...m, size_gb: Math.round(file.size / 1e8) / 10, scores: await scoresFor(m.base, old && old.scores, m.purpose)});
}
if (models.length < 20) throw new Error(`Only ${models.length} models found, so something is wrong. Keeping the old list.`);

const own = {};
for (const m of settings.models) {
  const old = before.own[m.id] || {};
  own[m.id] = {downloads: (await ask(`models/${m.repo}?${fields(['downloads'])}`)).downloads, scores: await scoresFor(m.base, old.scores, m.purpose)};
}
// Voice and picture models are chosen by hand in models.json. Only their popularity is looked up.
for (const m of settings.studio) {
  try { own[m.id] = {downloads: (await ask(`models/${m.base}?${fields(['downloads'])}`)).downloads}; }
  catch (e) { console.log(e.message); if (before.own[m.id]) own[m.id] = before.own[m.id]; }
}
const had = new Set(before.models.map(m => m.name)), has = new Set(models.map(m => m.name));
console.log('New:', [...has].filter(n => !had.has(n)).join(', ') || 'none', '\nGone:', [...had].filter(n => !has.has(n)).join(', ') || 'none');
fs.writeFileSync(at('catalogue.json'), JSON.stringify({updated: new Date().toISOString().slice(0, 10), own, models}, null, 1) + '\n');
