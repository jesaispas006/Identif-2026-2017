/* Tri automatique des photos reçues de Bing / Google.
   Un petit modèle de vision (DINOv2, exécuté dans le navigateur, rien n'est envoyé à un serveur de calcul)
   transforme chaque image en « empreinte ». On compare l'empreinte de chaque photo candidate :
   - aux photos déjà connues de l'appareil visé (positives),
   - aux photos des autres appareils de la même catégorie et à des photos sans appareil (cockpits, personnes…).
   Plus une photo ressemble à l'appareil visé qu'au reste, plus elle est haut dans la liste. */
const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2';
export const MODEL = 'Xenova/dinov2-small';
let T = null, proc = null, model = null, refs = null;

/* Empreintes déjà calculées pour les photos de référence (fichier tri-refs.bin, float16) */
async function loadRefs() {
  if (refs) return refs;
  const [meta, bin] = await Promise.all([
    fetch('tri-refs.json').then(r => r.json()),
    fetch('tri-refs.bin').then(r => r.arrayBuffer())
  ]);
  const h = new Uint16Array(bin), f = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) f[i] = half(h[i]);
  refs = { dim: meta.dim, ids: meta.ids, data: f };
  return refs;
}
function half(x) {
  const s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

export async function init(onProgress) {
  if (model) return;
  T = await import(LIB);
  T.env.allowLocalModels = false;
  const files = {};
  const cb = p => {
    if (p.status === 'progress' && p.total) { files[p.file] = [p.loaded, p.total]; }
    const v = Object.values(files), l = v.reduce((a, x) => a + x[0], 0), t = v.reduce((a, x) => a + x[1], 0);
    if (t) onProgress?.(l, t);
  };
  [proc, model] = await Promise.all([
    T.AutoProcessor.from_pretrained(MODEL),
    T.AutoModel.from_pretrained(MODEL, { dtype: 'q8', progress_callback: cb })
  ]);
  await loadRefs();
}

/* Les sites d'origine n'autorisent pas la lecture des pixels : on passe par wsrv.nl (proxy d'images public),
   qui renvoie une version réduite lisible. Les images Wikimedia et les photos perso se lisent directement. */
export const readable = u => /^data:|^blob:|^https:\/\/upload\.wikimedia\.org\//.test(u) ? u
  : 'https://wsrv.nl/?url=' + encodeURIComponent(u.replace(/^https?:\/\//, '')) + '&w=320&h=320&fit=inside&output=jpg&q=80';

/* Empreintes gardées en mémoire (et dans le navigateur, pour ne pas recalculer tes photos à chaque fois) */
const cache = new Map();
const keyOf = u => u.startsWith('data:') ? 'd' + u.length + ':' + hashStr(u) : u;
function hashStr(t) { let h = 2166136261; for (let i = 0; i < t.length; i += 7) h = Math.imul(h ^ t.charCodeAt(i), 16777619); return (h >>> 0).toString(36); }
let dbp = null;
const db = () => dbp || (dbp = new Promise(r => { try { const q = indexedDB.open('identif-tri', 1); q.onupgradeneeded = () => q.result.createObjectStore('emb'); q.onsuccess = () => r(q.result); q.onerror = () => r(null); } catch { r(null); } }));
async function idbGet(k) { const d = await db(); if (!d) return null; return new Promise(r => { try { const q = d.transaction('emb').objectStore('emb').get(MODEL + '|' + k); q.onsuccess = () => r(q.result || null); q.onerror = () => r(null); } catch { r(null); } }); }
async function idbPut(k, v) { const d = await db(); if (!d) return; try { d.transaction('emb', 'readwrite').objectStore('emb').put(v, MODEL + '|' + k); } catch { } }
export async function embed(u) {
  const k = keyOf(u);
  if (cache.has(k)) return cache.get(k);
  const p = (async () => {
    const saved = await idbGet(k); if (saved) return new Float32Array(saved);
    const im = await T.RawImage.fromURL(readable(u));
    const out = await model(await proc(im));
    const h = out.last_hidden_state, d = h.dims[2], v = new Float32Array(d);
    let n = 0; for (let j = 0; j < d; j++) { v[j] = h.data[j]; n += v[j] * v[j]; }
    n = Math.sqrt(n); for (let j = 0; j < d; j++) v[j] /= n;
    idbPut(k, v.buffer.slice(0));
    return v;
  })();
  cache.set(k, p);
  try { return await p; } catch (e) { cache.delete(k); throw e; }
}
/* Nombre de photos de base (déjà dans l'appli) pour un appareil */
export const baseCount = id => refs ? refs.ids.filter(x => x === id).length : 0;

const dot = (a, data, row, d) => { let s = 0; const o = row * d; for (let j = 0; j < d; j++) s += a[j] * data[o + j]; return s; };
const dotv = (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) s += a[j] * b[j]; return s; };
const top2 = arr => { if (!arr.length) return NaN; arr.sort((a, b) => b - a); return arr.length > 1 ? (arr[0] + arr[1]) / 2 : arr[0]; };

/* Prépare les groupes de références pour un appareil donné.
   same : ids des appareils de la même catégorie ; extraPos / extraNeg : empreintes ajoutées (photos perso, choix de l'utilisateur) */
export function groups(id, same, extraPos = [], extraNeg = []) {
  const R = refs, d = R.dim, rows = { pos: [], neg: [], aucun: [] };
  R.ids.forEach((x, i) => {
    if (x === id) rows.pos.push(i);
    else if (x === '_aucun') rows.aucun.push(i);
    else if (same.includes(x)) rows.neg.push(i);
  });
  /* Si l'utilisateur confirme une photo quasi identique aux références d'un autre appareil,
     cet appareil ne sert plus de contre-exemple (c'est l'utilisateur qui a raison) */
  if (extraPos.length) {
    const drop = new Set();
    for (const e of extraPos) for (const r of rows.neg) if (dot(e, R.data, r, d) > 0.9) drop.add(R.ids[r]);
    if (drop.size) rows.neg = rows.neg.filter(r => !drop.has(R.ids[r]));
  }
  return { R, rows, extraPos, extraNeg };
}

/* Score d'une empreinte : ressemblance à l'appareil visé moins ressemblance au reste.
   Sans aucune référence de l'appareil, on classe seulement par « est-ce un aéronef » (rien n'est coché d'office). */
export function score(v, g) {
  const { R, rows, extraPos, extraNeg } = g, d = R.dim;
  const pos = rows.pos.map(r => dot(v, R.data, r, d)).concat(extraPos.map(e => dotv(v, e)));
  let best = -1, bestId = null;
  const sim = r => { const s = dot(v, R.data, r, d); if (s > best) { best = s; bestId = R.ids[r]; } return s; };
  const neg = rows.neg.map(sim), auc = rows.aucun.map(sim), xn = extraNeg.map(e => dotv(v, e));
  const pa = top2(pos);
  if (isNaN(pa)) return { s: top2(neg.slice()) - top2(auc.slice()), hasPos: false, like: bestId };
  return { s: pa - top2(neg.concat(auc, xn)), hasPos: true, like: bestId };
}
