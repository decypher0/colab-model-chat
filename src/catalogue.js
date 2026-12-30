// Picks the models the website offers, from Hugging Face's public list. No account or key needed.
const HF = 'https://huggingface.co/';
// Makers and well-known converters only: anyone can upload to Hugging Face, and nobody here reviews each file.
const MAKERS = ['Qwen', 'unsloth', 'bartowski', 'ggml-org', 'ibm-granite', 'mistralai', 'LiquidAI', 'openbmb', 'nvidia', 'ornith-ai', 'HuggingFaceTB'];
const MAX_PARAMS = 14.5e9;   // about 9 GB at Q4_K_M, which leaves room for the chat on a free T4
const MAX_FILE = 9.5e9;
const MIN_CONTEXT = 16384;   // what the notebook asks the engine for
const MAX_AGE = 20 * 30 * 864e5;
const Q4 = /^(?!mmproj)[\w.-]*q4_k_m\.gguf$/i;
// Not chat models, or models that need pictures or sound, which this chat can't send.
const SKIP = /embed|rerank|guard|judge|classif|router|switch|image|video|flux|wan\d|ocr|whisper|asr|tts|audio|voxtral|speech|omni|vision|transcri|extract|chart2|-rag|-tool|\bbase\b|draft|mtp|medgemma|translate|persona|[-_](vl|v|o)[-_\d]|\dv-|\/d1-/i;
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
  if (!file || m.gated || !g.chat_template || SKIP.test(names) || UNREVIEWED.test(names)) return null;
  if (!ENGINE.includes(g.architecture) || !(g.total > 1e9 && g.total <= MAX_PARAMS) || !(g.context_length >= MIN_CONTEXT)) return null;
  if (Date.now() - Date.parse(m.createdAt) > MAX_AGE) return null;
  return {repo: m.id, file, base, name: tidy(base), ...purposeOf(base, g.total), maker: base.split('/')[0], params: g.total, downloads: m.downloads, likes: m.likes,
    licence: tagged(m, 'license:'), thinks: g.chat_template.includes('enable_thinking'), size: g.total * .62, about: true};
}

function choose(raw, known, limit) {
  const best = new Map();
  for (const m of raw.map(toModel)) {
    if (!m || known.has(m.base.toLowerCase())) continue;
    const key = m.base.toLowerCase(), old = best.get(key), own = x => x.repo.split('/')[0] === x.maker;
    if (!old || own(m) > own(old) || own(m) === own(old) && m.downloads > old.downloads) best.set(key, m);
  }
  const perMaker = {};
  return [...best.values()].sort((a, b) => b.downloads - a.downloads)
    .filter(m => (perMaker[m.maker] = (perMaker[m.maker] || 0) + 1) <= 4).slice(0, limit);
}

const ask = async path => {
  const r = await fetch(HF + 'api/' + path, {signal: AbortSignal.timeout(15000)});
  if (!r.ok) throw new Error('Hugging Face answered ' + r.status);
  return r.json();
};
const fields = names => names.map(n => 'expand[]=' + n).join('&');

async function liveModels(known, limit) {
  const want = fields(['downloads', 'likes', 'gguf', 'gated', 'tags', 'siblings', 'createdAt']);
  const lists = await Promise.allSettled(MAKERS.map(a => ask(`models?filter=gguf&author=${a}&sort=downloads&direction=-1&limit=50&${want}`)));
  const ok = lists.filter(l => l.status === 'fulfilled');
  if (!ok.length) throw lists[0].reason;
  return choose(ok.flatMap(l => l.value), known, limit);
}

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
