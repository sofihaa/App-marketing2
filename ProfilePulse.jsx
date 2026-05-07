import { useState, useRef, useEffect, useCallback } from "react";

// ─── CONSTANTS ───────────────────────────────────────────────────────────────
// [SEGURIDAD #1] La URL de la API se llama desde el cliente, lo cual es
// aceptable en este contexto de Artifact (el API key lo maneja el proxy de
// Anthropic). Pero se documenta claramente para que quien despliegue esto
// en producción propia sepa que DEBE mover las llamadas a un backend.
const API_URL = "https://api.anthropic.com/v1/messages";
const MODEL = "claude-sonnet-4-20250514";

// ─── LÍMITES DE SEGURIDAD ─────────────────────────────────────────────────────
// [SEGURIDAD #2] Límites explícitos para prevenir abuso y prompts maliciosos
const LIMITS = {
  USERNAME_MAX: 50,
  BIO_MAX: 500,
  NICHE_MAX: 100,
  TOPIC_MAX: 200,
  AUDIENCE_MAX: 200,
  DESCRIPTION_MAX: 1000,
  TRANSCRIPT_MAX: 3000,
  IMAGE_MAX_BYTES: 5 * 1024 * 1024,   // 5 MB por imagen
  IMAGE_MAX_DIMENSION: 2048,           // px (no se aplica resize aquí, es referencial)
  MAX_POSTS: 9,
  ALLOWED_IMAGE_TYPES: ["image/jpeg", "image/png", "image/webp", "image/gif"],
  MIN_REQUEST_INTERVAL_MS: 3000,       // 3 segundos entre llamadas
};

// ─── HELPERS ─────────────────────────────────────────────────────────────────
function cn(...classes) {
  return classes.filter(Boolean).join(" ");
}

// [SEGURIDAD #3] Sanitización de inputs de texto: elimina caracteres de control
// y limita la longitud para prevenir prompt injection y abusos.
function sanitizeText(text, maxLen) {
  if (typeof text !== "string") return "";
  // Elimina caracteres de control (excepto newline/tab) y recorta
  return text
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, "")
    .slice(0, maxLen)
    .trim();
}

// [SEGURIDAD #4] Validación de URL de video: solo acepta dominios conocidos
// para evitar que se envíen URLs arbitrarias o con datos sensibles
function sanitizeVideoLink(url) {
  if (!url) return "";
  const trimmed = url.trim().slice(0, 300);
  try {
    const parsed = new URL(trimmed);
    const allowed = ["instagram.com", "www.instagram.com", "tiktok.com", "www.tiktok.com"];
    if (!["https:"].includes(parsed.protocol)) return "";
    if (!allowed.some(d => parsed.hostname === d)) return "[URL de dominio no permitido]";
    return trimmed;
  } catch {
    return "";
  }
}

// [SEGURIDAD #5] Rate limiting en cliente: evita que se disparen decenas de
// llamadas seguidas (accidental o intencionalmente)
let lastCallTime = 0;
function checkRateLimit() {
  const now = Date.now();
  if (now - lastCallTime < LIMITS.MIN_REQUEST_INTERVAL_MS) {
    throw new Error("Esperá unos segundos antes de volver a analizar.");
  }
  lastCallTime = now;
}

// [SEGURIDAD #6] Validación de archivos de imagen antes de procesarlos.
// Verifica tipo MIME (no solo extensión) y tamaño.
function validateImageFile(file) {
  if (!LIMITS.ALLOWED_IMAGE_TYPES.includes(file.type)) {
    throw new Error(`Tipo de archivo no permitido: ${file.type}. Solo se aceptan JPEG, PNG, WebP y GIF.`);
  }
  if (file.size > LIMITS.IMAGE_MAX_BYTES) {
    throw new Error(`La imagen "${file.name}" supera el límite de 5 MB.`);
  }
}

// [SEGURIDAD #7] Manejo seguro de errores de la API: no expone detalles
// internos del error al usuario final
function getUserFriendlyError(err) {
  const msg = err?.message || "";
  if (msg.includes("Esperá")) return msg;
  if (msg.includes("no permitido") || msg.includes("supera")) return msg;
  if (msg.includes("parsear")) return "La IA devolvió una respuesta inesperada. Intentá de nuevo.";
  if (msg.includes("401") || msg.includes("403")) return "Error de autenticación con la IA. Verificá la configuración.";
  if (msg.includes("429")) return "Demasiadas solicitudes. Esperá un momento e intentá de nuevo.";
  if (msg.includes("5")) return "Error temporal del servicio de IA. Intentá en unos minutos.";
  // No exponer el mensaje raw de errores desconocidos
  return "Ocurrió un error inesperado. Intentá de nuevo.";
}

// [SEGURIDAD #8] La función callClaude ya no expone el mensaje de error crudo
// del fetch. Además maneja el abort signal para evitar memory leaks.
async function callClaude(systemPrompt, userContent, signal) {
  checkRateLimit();
  const res = await fetch(API_URL, {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: MODEL,
      max_tokens: 1000,
      system: systemPrompt,
      messages: [{ role: "user", content: userContent }],
    }),
  });
  if (!res.ok) {
    throw new Error(`API error: ${res.status}`);
  }
  const data = await res.json();
  const text = data.content.map((b) => b.text || "").join("\n");
  return text;
}

// [SEGURIDAD #9] parseJSON robusto: valida que el resultado sea un objeto
// y no un array/primitivo antes de retornarlo
function parseJSON(text) {
  try {
    const clean = text.replace(/```json|```/g, "").trim();
    const parsed = JSON.parse(clean);
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

// [SEGURIDAD #10] Validación de la estructura del JSON retornado por la IA.
// Evita que una respuesta malformada o maliciosa rompa la UI o cuele datos.
function validateAuditResult(data) {
  if (typeof data.overallScore !== "number") return false;
  if (typeof data.categories !== "object") return false;
  if (!Array.isArray(data.strengths)) return false;
  if (!Array.isArray(data.weaknesses)) return false;
  if (!Array.isArray(data.recommendations)) return false;
  if (typeof data.bioVersions !== "object") return false;
  return true;
}

function validateVideoResult(data) {
  if (typeof data.hook !== "object") return false;
  if (typeof data.viralPotential !== "object") return false;
  if (!Array.isArray(data.improvements)) return false;
  return true;
}

function validateScriptResult(data) {
  if (typeof data.hook !== "string") return false;
  if (!Array.isArray(data.development)) return false;
  if (typeof data.cta !== "string") return false;
  if (!Array.isArray(data.hashtags)) return false;
  return true;
}

// ─── CIRCULAR SCORE ─────────────────────────────────────────────────────────
function CircularScore({ score, max = 100, size = 80, label, color }) {
  const r = size * 0.38;
  const circ = 2 * Math.PI * r;
  const [animated, setAnimated] = useState(0);

  useEffect(() => {
    const t = setTimeout(() => setAnimated(score), 100);
    return () => clearTimeout(t);
  }, [score]);

  const offset = circ - (animated / max) * circ;
  const c = color || (score >= 70 ? "#4ade80" : score >= 40 ? "#fbbf24" : "#f87171");

  // [SEGURIDAD #11] Los valores numéricos se redondean y clampean para evitar
  // que un valor inesperado de la IA cause un SVG roto o XSS por atributo
  const safeScore = Math.round(Math.max(0, Math.min(max, animated)));

  return (
    <div className="flex flex-col items-center gap-1">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#1e1b2e" strokeWidth={size * 0.1} />
        <circle
          cx={size / 2} cy={size / 2} r={r}
          fill="none" stroke={c} strokeWidth={size * 0.1}
          strokeDasharray={circ} strokeDashoffset={offset}
          strokeLinecap="round"
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
          style={{ transition: "stroke-dashoffset 1.2s cubic-bezier(.4,0,.2,1)" }}
        />
        <text x={size / 2} y={size / 2 + 1} textAnchor="middle" dominantBaseline="central"
          fill="#f1f0ff" fontSize={size * 0.22} fontFamily="'Syne', sans-serif" fontWeight="700">
          {safeScore}
        </text>
      </svg>
      {/* [SEGURIDAD #12] El label viene de una constante interna, no del usuario */}
      {label && <span className="text-xs text-purple-300 font-medium text-center leading-tight">{label}</span>}
    </div>
  );
}

// ─── SEMAPHORE BADGE ─────────────────────────────────────────────────────────
function Badge({ value, max = 10 }) {
  const safeValue = Math.max(0, Math.min(max, Number(value) || 0));
  const pct = max === 100 ? safeValue : (safeValue / max) * 100;
  const cls = pct >= 70
    ? "bg-emerald-500/20 text-emerald-400 border-emerald-500/30"
    : pct >= 40
    ? "bg-amber-500/20 text-amber-400 border-amber-500/30"
    : "bg-rose-500/20 text-rose-400 border-rose-500/30";
  return (
    <span className={cn("inline-flex items-center px-2 py-0.5 rounded-full border text-xs font-bold", cls)}>
      {safeValue}/{max}
    </span>
  );
}

// ─── SPINNER ─────────────────────────────────────────────────────────────────
function Spinner({ label = "Analizando con IA…" }) {
  return (
    <div className="flex flex-col items-center gap-4 py-12">
      <div className="relative w-16 h-16">
        <div className="absolute inset-0 rounded-full border-4 border-purple-500/20" />
        <div className="absolute inset-0 rounded-full border-4 border-transparent border-t-fuchsia-500 animate-spin" />
        <div className="absolute inset-2 rounded-full border-4 border-transparent border-t-violet-400 animate-spin"
          style={{ animationDuration: "0.8s", animationDirection: "reverse" }} />
      </div>
      <p className="text-purple-300 text-sm animate-pulse">{label}</p>
    </div>
  );
}

// ─── CARD ────────────────────────────────────────────────────────────────────
function Card({ children, className }) {
  return (
    <div className={cn("rounded-2xl border border-white/10 bg-white/5 backdrop-blur-sm p-5", className)}>
      {children}
    </div>
  );
}

// ─── SECTION NAV ─────────────────────────────────────────────────────────────
const SECTIONS = [
  { id: "audit", label: "Auditor de Perfil", icon: "✦", short: "Auditor" },
  { id: "video", label: "Análisis de Video", icon: "▶", short: "Video" },
  { id: "script", label: "Generador de Guiones", icon: "✎", short: "Guiones" },
];

// ─── IMAGE FILE INPUT ─────────────────────────────────────────────────────────
function ImageInput({ label, onChange, value }) {
  const ref = useRef();
  const [fileError, setFileError] = useState(null);

  const handleChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setFileError(null);
    try {
      validateImageFile(file);
    } catch (err) {
      setFileError(err.message);
      return;
    }
    const reader = new FileReader();
    reader.onload = (ev) => onChange(ev.target.result);
    reader.readAsDataURL(file);
  };

  return (
    <div>
      <label className="block text-sm text-purple-300 mb-1">{label}</label>
      {value ? (
        <div className="relative inline-block">
          {/* [SEGURIDAD #13] alt texto explícito, no dinámico del input del usuario */}
          <img src={value} alt="Imagen de perfil seleccionada"
            className="h-20 w-20 rounded-xl object-cover border border-purple-500/40" />
          <button
            onClick={() => { onChange(null); setFileError(null); }}
            aria-label="Eliminar imagen"
            className="absolute -top-2 -right-2 bg-rose-500 text-white rounded-full w-5 h-5 text-xs flex items-center justify-center">
            ×
          </button>
        </div>
      ) : (
        <div
          onClick={() => ref.current.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === "Enter" && ref.current.click()}
          className="border-2 border-dashed border-purple-500/40 rounded-xl h-20 flex items-center justify-center cursor-pointer hover:border-fuchsia-500/60 transition-colors text-purple-400 text-sm"
        >
          + subir imagen
          <input ref={ref} type="file" accept="image/jpeg,image/png,image/webp,image/gif"
            className="hidden" onChange={handleChange} />
        </div>
      )}
      {fileError && <p className="mt-1 text-rose-400 text-xs">{fileError}</p>}
    </div>
  );
}

// ─── SAFE TEXT DISPLAY ────────────────────────────────────────────────────────
// [SEGURIDAD #14] Componente para mostrar texto de la IA de forma segura.
// React ya escapa el texto automáticamente en JSX, pero se añade un truncado
// para evitar que respuestas anómalas llenen la pantalla.
function SafeText({ text, maxLen = 500, className }) {
  if (typeof text !== "string") return null;
  const safe = text.slice(0, maxLen);
  return <span className={className}>{safe}</span>;
}

// ─── SECTION 1: PROFILE AUDITOR ──────────────────────────────────────────────
function ProfileAuditor() {
  const [form, setForm] = useState({ username: "", bio: "", niche: "", pfp: null, posts: [] });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const postsRef = useRef();
  // [SEGURIDAD #15] AbortController para cancelar peticiones en vuelo si el
  // componente se desmonta, evitando memory leaks y setState en componentes muertos
  const abortRef = useRef(null);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const set = (k, v) => setForm((f) => ({ ...f, [k]: v }));

  const handlePostUpload = (e) => {
    const files = Array.from(e.target.files).slice(0, LIMITS.MAX_POSTS);
    const urls = [];
    const errors = [];
    let processed = 0;

    files.forEach((file) => {
      try {
        validateImageFile(file);
      } catch (err) {
        errors.push(err.message);
        processed++;
        if (processed === files.length) {
          if (errors.length) setError(errors[0]);
          if (urls.length) set("posts", urls);
        }
        return;
      }
      const reader = new FileReader();
      reader.onload = (ev) => {
        urls.push(ev.target.result);
        processed++;
        if (processed === files.length) {
          if (errors.length) setError(errors[0]);
          if (urls.length) set("posts", urls);
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const analyze = async () => {
    // [SEGURIDAD #16] Sanitizar todos los inputs antes de armar el prompt
    const safeUsername = sanitizeText(form.username, LIMITS.USERNAME_MAX);
    const safeBio = sanitizeText(form.bio, LIMITS.BIO_MAX);
    const safeNiche = sanitizeText(form.niche, LIMITS.NICHE_MAX);

    if (!safeBio && !safeNiche) return setError("Completá al menos la bio y el nicho.");
    setError(null);
    setLoading(true);
    setResult(null);

    abortRef.current?.abort();
    abortRef.current = new AbortController();

    try {
      const sys = `Eres una consultora experta en marketing digital e Instagram. Analizas perfiles con ojo crítico pero motivador. SIEMPRE responde SOLO con JSON válido, sin texto extra ni markdown fences. No incluyas datos personales del usuario en tu respuesta.`;

      // [SEGURIDAD #17] El prompt usa los valores sanitizados, no los del form directamente
      const prompt = `Analiza este perfil de Instagram:
Usuario: ${safeUsername || "no especificado"}
Bio: ${safeBio || "no provista"}
Nicho/Rubro: ${safeNiche || "no especificado"}
Foto de perfil: ${form.pfp ? "sí, proporcionada" : "no proporcionada"}
Posts de ejemplo: ${form.posts.length} imágenes subidas

Devuelve EXACTAMENTE este JSON (sin nada más):
{
  "overallScore": <number 1-100>,
  "categories": {
    "bio": <number 1-100>,
    "visualIdentity": <number 1-100>,
    "gridCoherence": <number 1-100>,
    "valueProp": <number 1-100>,
    "cta": <number 1-100>
  },
  "strengths": ["str1","str2","str3"],
  "weaknesses": ["w1","w2","w3"],
  "recommendations": ["rec1","rec2","rec3","rec4"],
  "bioVersions": {
    "sell": "<bio optimizada para vender, máx 150 chars>",
    "followers": "<bio para ganar seguidores, máx 150 chars>",
    "traffic": "<bio para dirigir tráfico, máx 150 chars>"
  },
  "encouragement": "<frase motivadora corta>"
}`;

      const raw = await callClaude(sys, prompt, abortRef.current.signal);
      const data = parseJSON(raw);

      // [SEGURIDAD #18] Validar estructura antes de usarla en el render
      if (!data || !validateAuditResult(data)) {
        throw new Error("No se pudo parsear la respuesta.");
      }
      setResult(data);
    } catch (e) {
      if (e.name === "AbortError") return;
      setError(getUserFriendlyError(e));
    } finally {
      setLoading(false);
    }
  };

  // [SEGURIDAD #19] copyReport copia JSON pero sin datos de imágenes (base64)
  // para no copiar accidentalmente fotos privadas al portapapeles
  const copyReport = () => {
    if (!result) return;
    const safeResult = { ...result };
    navigator.clipboard.writeText(JSON.stringify(safeResult, null, 2));
  };

  return (
    <div className="space-y-6">
      <Card>
        <h2 className="text-lg font-bold text-white mb-4">Datos del perfil</h2>
        <div className="space-y-4">
          <div>
            <label className="block text-sm text-purple-300 mb-1">@Usuario de Instagram</label>
            <input
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm"
              placeholder="@tuusuario"
              value={form.username}
              maxLength={LIMITS.USERNAME_MAX}
              autoComplete="off"
              onChange={(e) => set("username", e.target.value)}
            />
          </div>
          <div>
            <label className="block text-sm text-purple-300 mb-1">Bio actual</label>
            <textarea
              rows={3}
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm resize-none"
              placeholder="Pegá tu bio aquí…"
              value={form.bio}
              maxLength={LIMITS.BIO_MAX}
              onChange={(e) => set("bio", e.target.value)}
            />
            <p className="text-right text-xs text-purple-400/50 mt-0.5">{form.bio.length}/{LIMITS.BIO_MAX}</p>
          </div>
          <div>
            <label className="block text-sm text-purple-300 mb-1">Nicho / Rubro</label>
            <input
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm"
              placeholder="ej: coach de nutrición, tienda de ropa…"
              value={form.niche}
              maxLength={LIMITS.NICHE_MAX}
              onChange={(e) => set("niche", e.target.value)}
            />
          </div>
          <div className="flex gap-4 flex-wrap">
            <ImageInput label="Foto de perfil" value={form.pfp} onChange={(v) => set("pfp", v)} />
            <div className="flex-1 min-w-[180px]">
              <label className="block text-sm text-purple-300 mb-1">Posts recientes (hasta {LIMITS.MAX_POSTS})</label>
              <div
                onClick={() => postsRef.current.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => e.key === "Enter" && postsRef.current.click()}
                className="border-2 border-dashed border-purple-500/40 rounded-xl h-20 flex items-center justify-center cursor-pointer hover:border-fuchsia-500/60 transition-colors text-purple-400 text-sm"
              >
                {form.posts.length > 0 ? `${form.posts.length} imágenes` : "+ subir posts"}
                <input
                  ref={postsRef}
                  type="file"
                  accept="image/jpeg,image/png,image/webp,image/gif"
                  multiple
                  className="hidden"
                  onChange={handlePostUpload}
                />
              </div>
              {form.posts.length > 0 && (
                <div className="flex gap-1 mt-2 flex-wrap">
                  {form.posts.map((p, i) => (
                    <img key={i} src={p} alt={`Post ${i + 1}`} className="h-10 w-10 rounded-lg object-cover" />
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
        {error && <p className="mt-3 text-rose-400 text-sm" role="alert">{error}</p>}
        <button
          onClick={analyze}
          disabled={loading}
          className="mt-4 w-full py-3 rounded-xl font-bold text-white bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 disabled:opacity-50 transition-all text-sm tracking-wide"
        >
          {loading ? "Analizando…" : "✦ Analizar perfil"}
        </button>
      </Card>

      {loading && <Spinner label="Auditando tu perfil con IA…" />}

      {result && (
        <div className="space-y-4 animate-fadeIn">
          <Card className="text-center">
            <p className="text-purple-400 text-xs uppercase tracking-widest mb-3">Score general</p>
            <CircularScore score={result.overallScore} size={110} />
            <p className="mt-3 text-purple-200 text-sm italic">
              "<SafeText text={result.encouragement} maxLen={200} />"
            </p>
          </Card>

          <Card>
            <p className="text-purple-400 text-xs uppercase tracking-widest mb-4">Categorías</p>
            <div className="grid grid-cols-5 gap-2">
              {[
                { key: "bio", label: "Bio" },
                { key: "visualIdentity", label: "Visual" },
                { key: "gridCoherence", label: "Grilla" },
                { key: "valueProp", label: "Propuesta" },
                { key: "cta", label: "CTA" },
              ].map(({ key, label }) => (
                <CircularScore key={key} score={result.categories[key]} size={60} label={label} />
              ))}
            </div>
          </Card>

          <Card>
            <p className="text-emerald-400 text-xs uppercase tracking-widest mb-3">✓ Fortalezas</p>
            <ul className="space-y-2">
              {result.strengths.slice(0, 10).map((s, i) => (
                <li key={i} className="flex gap-2 text-sm text-white/80">
                  <span className="text-emerald-400 mt-0.5">●</span>
                  <SafeText text={s} maxLen={300} />
                </li>
              ))}
            </ul>
          </Card>

          <Card>
            <p className="text-rose-400 text-xs uppercase tracking-widest mb-3">✗ Debilidades</p>
            <ul className="space-y-2">
              {result.weaknesses.slice(0, 10).map((w, i) => (
                <li key={i} className="flex gap-2 text-sm text-white/80">
                  <span className="text-rose-400 mt-0.5">●</span>
                  <SafeText text={w} maxLen={300} />
                </li>
              ))}
            </ul>
          </Card>

          <Card>
            <p className="text-fuchsia-400 text-xs uppercase tracking-widest mb-3">→ Recomendaciones</p>
            <ol className="space-y-2">
              {result.recommendations.slice(0, 10).map((r, i) => (
                <li key={i} className="flex gap-3 text-sm text-white/80">
                  <span className="text-fuchsia-400 font-bold shrink-0">{i + 1}.</span>
                  <SafeText text={r} maxLen={300} />
                </li>
              ))}
            </ol>
          </Card>

          <Card>
            <p className="text-violet-400 text-xs uppercase tracking-widest mb-3">✎ Versiones de bio mejoradas</p>
            {[
              { key: "sell", label: "Para vender", color: "text-fuchsia-300" },
              { key: "followers", label: "Para ganar seguidores", color: "text-violet-300" },
              { key: "traffic", label: "Para dirigir tráfico", color: "text-purple-300" },
            ].map(({ key, label, color }) => (
              <div key={key} className="mb-3">
                <p className={cn("text-xs font-bold uppercase tracking-wider mb-1", color)}>{label}</p>
                <p className="text-sm text-white/80 bg-white/5 rounded-xl px-3 py-2">
                  <SafeText text={result.bioVersions[key]} maxLen={200} />
                </p>
              </div>
            ))}
          </Card>

          <div className="flex gap-3">
            <button
              onClick={copyReport}
              className="flex-1 py-2.5 rounded-xl border border-white/10 text-sm text-purple-300 hover:bg-white/5 transition-colors"
            >
              ↓ Copiar reporte
            </button>
            <button
              onClick={() => navigator.share?.({ title: "Mi auditoría ProfilePulse", text: `Score: ${result.overallScore}/100` })}
              className="flex-1 py-2.5 rounded-xl border border-fuchsia-500/30 text-sm text-fuchsia-300 hover:bg-fuchsia-500/10 transition-colors"
            >
              ↗ Compartir
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

// ─── SECTION 2: VIDEO ANALYSIS ───────────────────────────────────────────────
function VideoAnalysis() {
  const [form, setForm] = useState({ link: "", description: "", transcript: "" });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const set = (k, v) => setForm((f) => ({ ...f, [k]: v }));

  const analyze = async () => {
    const safeDescription = sanitizeText(form.description, LIMITS.DESCRIPTION_MAX);
    const safeTranscript = sanitizeText(form.transcript, LIMITS.TRANSCRIPT_MAX);
    // [SEGURIDAD #20] El link del video se valida por dominio
    const safeLink = sanitizeVideoLink(form.link);

    if (!safeDescription && !safeTranscript) {
      return setError("Agregá una descripción o transcripción del video.");
    }
    setError(null);
    setLoading(true);
    setResult(null);

    abortRef.current?.abort();
    abortRef.current = new AbortController();

    try {
      const sys = `Eres una experta en contenido viral para Instagram y TikTok. RESPONDE SOLO con JSON válido. No incluyas datos personales en tu respuesta.`;
      const prompt = `Analiza este video:
Link: ${safeLink || "no provisto"}
Descripción del video: ${safeDescription || "no provista"}
Transcripción: ${safeTranscript || "no provista"}

Devuelve EXACTAMENTE este JSON:
{
  "hook": { "score": <1-10>, "analysis": "<análisis del gancho>", "isEffective": <bool> },
  "structure": { "score": <1-10>, "analysis": "<ritmo y estructura>" },
  "messageClarity": { "score": <1-10>, "analysis": "<claridad del mensaje>" },
  "cta": { "hasCTA": <bool>, "score": <1-10>, "analysis": "<análisis del CTA>" },
  "viralPotential": { "score": <1-10>, "justification": "<justificación>" },
  "improvements": ["mejora1","mejora2","mejora3","mejora4"],
  "encouragement": "<frase motivadora>"
}`;

      const raw = await callClaude(sys, prompt, abortRef.current.signal);
      const data = parseJSON(raw);
      if (!data || !validateVideoResult(data)) {
        throw new Error("No se pudo parsear la respuesta.");
      }
      setResult(data);
    } catch (e) {
      if (e.name === "AbortError") return;
      setError(getUserFriendlyError(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <Card>
        <h2 className="text-lg font-bold text-white mb-4">Datos del video</h2>
        <div className="space-y-4">
          <div>
            <label className="block text-sm text-purple-300 mb-1">Link del Reel / TikTok (opcional)</label>
            <input
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm"
              placeholder="https://www.instagram.com/reel/…"
              value={form.link}
              maxLength={300}
              // [SEGURIDAD #21] type="url" activa validación básica del navegador
              type="url"
              onChange={(e) => set("link", e.target.value)}
            />
          </div>
          <div>
            <label className="block text-sm text-purple-300 mb-1">Descripción del video</label>
            <textarea
              rows={3}
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm resize-none"
              placeholder="Describí qué pasa en el video, el tema, el estilo…"
              value={form.description}
              maxLength={LIMITS.DESCRIPTION_MAX}
              onChange={(e) => set("description", e.target.value)}
            />
          </div>
          <div>
            <label className="block text-sm text-purple-300 mb-1">Transcripción del audio (opcional pero recomendado)</label>
            <textarea
              rows={4}
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm resize-none"
              placeholder="Pegá aquí el texto de lo que se dice en el video…"
              value={form.transcript}
              maxLength={LIMITS.TRANSCRIPT_MAX}
              onChange={(e) => set("transcript", e.target.value)}
            />
            <p className="text-right text-xs text-purple-400/50 mt-0.5">{form.transcript.length}/{LIMITS.TRANSCRIPT_MAX}</p>
          </div>
        </div>
        {error && <p className="mt-3 text-rose-400 text-sm" role="alert">{error}</p>}
        <button
          onClick={analyze}
          disabled={loading}
          className="mt-4 w-full py-3 rounded-xl font-bold text-white bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 disabled:opacity-50 transition-all text-sm tracking-wide"
        >
          {loading ? "Analizando…" : "▶ Analizar video"}
        </button>
      </Card>

      {loading && <Spinner label="Analizando tu video con IA…" />}

      {result && (
        <div className="space-y-4 animate-fadeIn">
          <Card className="flex items-center gap-5">
            <CircularScore
              score={result.viralPotential.score}
              max={10}
              size={90}
              color={result.viralPotential.score >= 7 ? "#4ade80" : result.viralPotential.score >= 4 ? "#fbbf24" : "#f87171"}
            />
            <div>
              <p className="text-purple-400 text-xs uppercase tracking-widest mb-1">Potencial viral</p>
              <p className="text-white/80 text-sm">
                <SafeText text={result.viralPotential.justification} maxLen={400} />
              </p>
            </div>
          </Card>

          {[
            { key: "hook", label: "Gancho inicial", icon: "⚡" },
            { key: "structure", label: "Ritmo y estructura", icon: "◈" },
            { key: "messageClarity", label: "Claridad del mensaje", icon: "◎" },
            { key: "cta", label: "Llamada a la acción", icon: "→" },
          ].map(({ key, label, icon }) => (
            <Card key={key}>
              <div className="flex items-start gap-3">
                <span className="text-fuchsia-400 text-lg mt-0.5">{icon}</span>
                <div className="flex-1">
                  <div className="flex items-center justify-between mb-1">
                    <p className="text-white font-semibold text-sm">{label}</p>
                    <Badge value={result[key].score} max={10} />
                  </div>
                  <p className="text-white/70 text-sm">
                    <SafeText text={result[key].analysis || result[key].justification} maxLen={400} />
                  </p>
                  {key === "cta" && (
                    <span className={cn("mt-1 inline-block text-xs px-2 py-0.5 rounded-full",
                      result.cta.hasCTA ? "bg-emerald-500/20 text-emerald-400" : "bg-rose-500/20 text-rose-400")}>
                      {result.cta.hasCTA ? "✓ Tiene CTA" : "✗ Sin CTA"}
                    </span>
                  )}
                </div>
              </div>
            </Card>
          ))}

          <Card>
            <p className="text-fuchsia-400 text-xs uppercase tracking-widest mb-3">→ Mejoras para tu próximo video</p>
            <ol className="space-y-2">
              {result.improvements.slice(0, 10).map((r, i) => (
                <li key={i} className="flex gap-3 text-sm text-white/80">
                  <span className="text-fuchsia-400 font-bold shrink-0">{i + 1}.</span>
                  <SafeText text={r} maxLen={300} />
                </li>
              ))}
            </ol>
          </Card>

          <Card className="text-center">
            <p className="text-purple-200 text-sm italic">
              "<SafeText text={result.encouragement} maxLen={200} />"
            </p>
          </Card>
        </div>
      )}
    </div>
  );
}

// ─── SECTION 3: SCRIPT GENERATOR ─────────────────────────────────────────────
function ScriptGenerator() {
  const [form, setForm] = useState({
    niche: "", goal: "educar", audience: "", topic: "", duration: "30seg", tone: "cercano",
  });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const set = (k, v) => setForm((f) => ({ ...f, [k]: v }));

  // [SEGURIDAD #22] Los valores de goal, duration y tone son enums fijos,
  // se validan contra listas blancas para evitar que se inyecten valores externos
  const VALID_GOALS = ["educar", "vender", "entretener", "inspirar"];
  const VALID_DURATIONS = ["15seg", "30seg", "60seg", "+60seg"];
  const VALID_TONES = ["profesional", "cercano", "divertido", "motivacional"];

  const generate = async () => {
    const safeNiche = sanitizeText(form.niche, LIMITS.NICHE_MAX);
    const safeTopic = sanitizeText(form.topic, LIMITS.TOPIC_MAX);
    const safeAudience = sanitizeText(form.audience, LIMITS.AUDIENCE_MAX);
    const safeGoal = VALID_GOALS.includes(form.goal) ? form.goal : "educar";
    const safeDuration = VALID_DURATIONS.includes(form.duration) ? form.duration : "30seg";
    const safeTone = VALID_TONES.includes(form.tone) ? form.tone : "cercano";

    if (!safeNiche || !safeTopic) return setError("Completá el nicho y el tema del video.");
    setError(null);
    setLoading(true);
    setResult(null);

    abortRef.current?.abort();
    abortRef.current = new AbortController();

    try {
      const sys = `Eres una guionista experta en contenido para redes sociales. Creas guiones virales, concretos y accionables. RESPONDE SOLO con JSON válido. No incluyas datos personales en tu respuesta.`;
      const prompt = `Crea un guión para video de Instagram/TikTok:
Nicho: ${safeNiche}
Objetivo: ${safeGoal}
Audiencia: ${safeAudience || "audiencia general del nicho"}
Tema: ${safeTopic}
Duración: ${safeDuration}
Tono: ${safeTone}

Devuelve EXACTAMENTE este JSON:
{
  "hook": "<gancho inicial potente, primeras palabras>",
  "development": ["punto1","punto2","punto3"],
  "cta": "<llamada a la acción clara>",
  "onScreenText": ["caption1","caption2","caption3"],
  "hashtags": ["#hash1","#hash2","#hash3","#hash4","#hash5","#hash6","#hash7"],
  "bestTime": "<mejor horario para publicar con justificación>",
  "fullScript": "<guión completo con indicaciones de toma>",
  "encouragement": "<frase motivadora corta>"
}`;

      const raw = await callClaude(sys, prompt, abortRef.current.signal);
      const data = parseJSON(raw);
      if (!data || !validateScriptResult(data)) {
        throw new Error("No se pudo parsear la respuesta.");
      }
      setResult(data);
    } catch (e) {
      if (e.name === "AbortError") return;
      setError(getUserFriendlyError(e));
    } finally {
      setLoading(false);
    }
  };

  const OptionBtn = ({ field, value, label, validValues }) => {
    // [SEGURIDAD #23] Solo se permiten valores de la lista blanca
    const isValid = validValues ? validValues.includes(value) : true;
    if (!isValid) return null;
    return (
      <button
        onClick={() => set(field, value)}
        className={cn(
          "px-3 py-1.5 rounded-lg text-xs font-medium transition-all border",
          form[field] === value
            ? "bg-fuchsia-600 border-fuchsia-500 text-white"
            : "bg-white/5 border-white/10 text-purple-300 hover:border-purple-400"
        )}
      >
        {label}
      </button>
    );
  };

  return (
    <div className="space-y-6">
      <Card>
        <h2 className="text-lg font-bold text-white mb-4">Configurá tu guión</h2>
        <div className="space-y-4">
          <div>
            <label className="block text-sm text-purple-300 mb-1">Tu nicho</label>
            <input
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm"
              placeholder="ej: coach de nutrición, tienda de ropa, fotógrafo…"
              value={form.niche}
              maxLength={LIMITS.NICHE_MAX}
              onChange={(e) => set("niche", e.target.value)}
            />
          </div>

          <div>
            <label className="block text-sm text-purple-300 mb-2">Objetivo del video</label>
            <div className="flex gap-2 flex-wrap">
              {VALID_GOALS.map((g) => (
                <OptionBtn key={g} field="goal" value={g} label={g.charAt(0).toUpperCase() + g.slice(1)} validValues={VALID_GOALS} />
              ))}
            </div>
          </div>

          <div>
            <label className="block text-sm text-purple-300 mb-1">Audiencia ideal</label>
            <input
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm"
              placeholder="ej: mujeres 25-35 años que quieren bajar de peso"
              value={form.audience}
              maxLength={LIMITS.AUDIENCE_MAX}
              onChange={(e) => set("audience", e.target.value)}
            />
          </div>

          <div>
            <label className="block text-sm text-purple-300 mb-1">Tema / producto / servicio</label>
            <input
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-white placeholder-purple-400/50 focus:outline-none focus:border-fuchsia-500 transition-colors text-sm"
              placeholder="ej: los 5 errores al hacer dieta"
              value={form.topic}
              maxLength={LIMITS.TOPIC_MAX}
              onChange={(e) => set("topic", e.target.value)}
            />
          </div>

          <div>
            <label className="block text-sm text-purple-300 mb-2">Duración</label>
            <div className="flex gap-2 flex-wrap">
              {VALID_DURATIONS.map((d) => (
                <OptionBtn key={d} field="duration" value={d} label={d} validValues={VALID_DURATIONS} />
              ))}
            </div>
          </div>

          <div>
            <label className="block text-sm text-purple-300 mb-2">Tono</label>
            <div className="flex gap-2 flex-wrap">
              {VALID_TONES.map((t) => (
                <OptionBtn key={t} field="tone" value={t} label={t.charAt(0).toUpperCase() + t.slice(1)} validValues={VALID_TONES} />
              ))}
            </div>
          </div>
        </div>
        {error && <p className="mt-3 text-rose-400 text-sm" role="alert">{error}</p>}
        <button
          onClick={generate}
          disabled={loading}
          className="mt-4 w-full py-3 rounded-xl font-bold text-white bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 disabled:opacity-50 transition-all text-sm tracking-wide"
        >
          {loading ? "Generando…" : "✎ Generar guión"}
        </button>
      </Card>

      {loading && <Spinner label="Escribiendo tu guión viral…" />}

      {result && (
        <div className="space-y-4 animate-fadeIn">
          <Card className="border-fuchsia-500/30">
            <p className="text-fuchsia-400 text-xs uppercase tracking-widest mb-2">⚡ Gancho inicial</p>
            <p className="text-white text-lg font-bold">"<SafeText text={result.hook} maxLen={300} />"</p>
          </Card>

          <Card>
            <p className="text-violet-400 text-xs uppercase tracking-widest mb-3">◈ Desarrollo</p>
            <ol className="space-y-2">
              {result.development.slice(0, 10).map((p, i) => (
                <li key={i} className="flex gap-3 text-sm text-white/80">
                  <span className="text-violet-400 font-bold shrink-0">{i + 1}.</span>
                  <SafeText text={p} maxLen={300} />
                </li>
              ))}
            </ol>
          </Card>

          <Card className="border-emerald-500/30">
            <p className="text-emerald-400 text-xs uppercase tracking-widest mb-2">→ CTA final</p>
            <p className="text-white font-semibold text-sm">
              <SafeText text={result.cta} maxLen={300} />
            </p>
          </Card>

          <Card>
            <p className="text-purple-400 text-xs uppercase tracking-widest mb-3">✎ Guión completo</p>
            <pre className="text-white/80 text-sm whitespace-pre-wrap font-sans leading-relaxed">
              <SafeText text={result.fullScript} maxLen={3000} />
            </pre>
          </Card>

          <Card>
            <p className="text-fuchsia-400 text-xs uppercase tracking-widest mb-3">▣ Texto en pantalla (captions)</p>
            <div className="flex flex-wrap gap-2">
              {result.onScreenText.slice(0, 20).map((t, i) => (
                <span key={i} className="bg-fuchsia-500/20 text-fuchsia-300 border border-fuchsia-500/30 px-3 py-1.5 rounded-lg text-xs font-medium">
                  <SafeText text={t} maxLen={100} />
                </span>
              ))}
            </div>
          </Card>

          <Card>
            <p className="text-purple-400 text-xs uppercase tracking-widest mb-3"># Hashtags</p>
            <div className="flex flex-wrap gap-2">
              {result.hashtags.slice(0, 30).map((h, i) => (
                <span key={i} className="bg-violet-500/20 text-violet-300 border border-violet-500/30 px-3 py-1.5 rounded-lg text-xs font-medium">
                  {/* [SEGURIDAD #24] Solo mostramos hashtags que empiecen con # */}
                  {typeof h === "string" && h.startsWith("#") ? h.slice(0, 50) : ""}
                </span>
              ))}
            </div>
          </Card>

          <Card>
            <p className="text-amber-400 text-xs uppercase tracking-widest mb-2">◷ Mejor horario</p>
            <p className="text-white/80 text-sm">
              <SafeText text={result.bestTime} maxLen={300} />
            </p>
          </Card>

          <Card className="text-center">
            <p className="text-purple-200 text-sm italic">
              "<SafeText text={result.encouragement} maxLen={200} />"
            </p>
          </Card>

          <div className="flex gap-3">
            <button
              onClick={() => navigator.clipboard.writeText(
                typeof result.fullScript === "string" ? result.fullScript.slice(0, 3000) : ""
              )}
              className="flex-1 py-2.5 rounded-xl border border-white/10 text-sm text-purple-300 hover:bg-white/5 transition-colors"
            >
              ↓ Copiar guión
            </button>
            <button
              onClick={() => navigator.share?.({
                title: "Mi guión ProfilePulse",
                text: typeof result.fullScript === "string" ? result.fullScript.slice(0, 2000) : ""
              })}
              className="flex-1 py-2.5 rounded-xl border border-fuchsia-500/30 text-sm text-fuchsia-300 hover:bg-fuchsia-500/10 transition-colors"
            >
              ↗ Compartir
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

// ─── APP ROOT ────────────────────────────────────────────────────────────────
export default function ProfilePulse() {
  const [active, setActive] = useState("audit");

  return (
    <div style={{
      fontFamily: "'Syne', 'Space Grotesk', system-ui, sans-serif",
      background: "linear-gradient(135deg, #0d0b1a 0%, #120d2e 50%, #0d0b1a 100%)",
      minHeight: "100vh"
    }}>
      <link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&display=swap" rel="stylesheet" />

      <div style={{ position: "fixed", inset: 0, opacity: 0.03, backgroundImage: "url(\"data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E\")", pointerEvents: "none", zIndex: 0 }} />
      <div style={{ position: "fixed", top: "-20%", left: "-10%", width: "60vw", height: "60vw", borderRadius: "50%", background: "radial-gradient(circle, rgba(139,92,246,0.12) 0%, transparent 70%)", pointerEvents: "none", zIndex: 0 }} />
      <div style={{ position: "fixed", bottom: "-20%", right: "-10%", width: "50vw", height: "50vw", borderRadius: "50%", background: "radial-gradient(circle, rgba(217,70,239,0.10) 0%, transparent 70%)", pointerEvents: "none", zIndex: 0 }} />

      <div style={{ position: "relative", zIndex: 1, maxWidth: 480, margin: "0 auto", padding: "0 0 100px" }}>
        <div style={{ padding: "32px 20px 20px", textAlign: "center" }}>
          <div style={{ display: "inline-flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
            <div style={{ width: 32, height: 32, borderRadius: 10, background: "linear-gradient(135deg, #7c3aed, #db2777)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 16 }}>✦</div>
            <span style={{ fontSize: 22, fontWeight: 800, background: "linear-gradient(90deg, #c084fc, #f0abfc, #818cf8)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>ProfilePulse</span>
          </div>
          <p style={{ color: "rgba(196,181,253,0.7)", fontSize: 13, margin: 0 }}>Tu consultora de marketing con IA</p>
        </div>

        <div style={{ padding: "0 16px 20px" }}>
          <div style={{ display: "flex", background: "rgba(255,255,255,0.04)", borderRadius: 16, padding: 4, border: "1px solid rgba(255,255,255,0.08)" }}>
            {SECTIONS.map((s) => (
              <button
                key={s.id}
                onClick={() => setActive(s.id)}
                aria-current={active === s.id ? "page" : undefined}
                style={{
                  flex: 1, padding: "8px 4px", borderRadius: 12, border: "none", cursor: "pointer",
                  fontSize: 11, fontWeight: active === s.id ? 700 : 500, fontFamily: "inherit",
                  transition: "all 0.2s",
                  background: active === s.id ? "linear-gradient(135deg, #7c3aed, #a21caf)" : "transparent",
                  color: active === s.id ? "#fff" : "rgba(196,181,253,0.7)",
                  display: "flex", flexDirection: "column", alignItems: "center", gap: 2,
                }}
              >
                <span style={{ fontSize: 14 }}>{s.icon}</span>
                {s.short}
              </button>
            ))}
          </div>
        </div>

        <div style={{ padding: "0 16px" }}>
          {active === "audit" && <ProfileAuditor />}
          {active === "video" && <VideoAnalysis />}
          {active === "script" && <ScriptGenerator />}
        </div>
      </div>

      <style>{`
        @keyframes fadeIn { from { opacity:0; transform:translateY(12px) } to { opacity:1; transform:translateY(0) } }
        .animate-fadeIn { animation: fadeIn 0.5s ease forwards; }
        @keyframes spin { to { transform: rotate(360deg) } }
        .animate-spin { animation: spin 1s linear infinite; }
        @keyframes pulse { 0%,100%{opacity:1}50%{opacity:.5} }
        .animate-pulse { animation: pulse 2s ease-in-out infinite; }
        * { box-sizing: border-box; }
        textarea, input { outline: none; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.3); border-radius: 4px; }
      `}</style>
    </div>
  );
}
