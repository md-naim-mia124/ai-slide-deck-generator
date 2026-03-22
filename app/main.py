# app/main.py

import os, io, time, zipfile, base64, logging, warnings, re, random, pathlib
from typing import List, Dict, Tuple, Optional, Set

# Suppress parallelism warnings for tokenizers to prevent thread contention
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_WARNINGS", "0")
logging.getLogger().setLevel(logging.WARNING)
logging.getLogger("torch").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*torch.classes.*")

import requests
from PIL import Image
import streamlit as st

import trafilatura
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse
import yaml

# Initialize Streamlit UI configuration
st.set_page_config(page_title="AI Slide Deck Generator — RAG + SDXL", page_icon="🧠", layout="wide")

# ---------- config.yaml loader ----------
def _load_config_yaml() -> dict:
    """Safely loads and parses the local YAML configuration file."""
    here = pathlib.Path(__file__).resolve().parent
    cfg_path = here / "config.yaml"
    if cfg_path.is_file():
        try:
            data = yaml.safe_load(cfg_path.read_text())
            return data or {}
        except Exception:
            return {}
    return {}

_CFG = _load_config_yaml()

def _cfg(path: str, default=None):
    """Utility to extract nested configuration values using dotted path notation."""
    cur = _CFG
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur

# ---------- small helpers ----------
def ss_get(key, default):
    """Retrieves or initializes a variable in Streamlit's session state."""
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]

def persist_bytes(name: str, data: bytes):
    """Stores binary blob data (like PPTX or ZIP) into session state."""
    st.session_state.setdefault("blobs", {})
    st.session_state["blobs"][name] = data

def get_bytes(name: str) -> Optional[bytes]:
    """Retrieves stored binary blob data from session state."""
    return st.session_state.get("blobs", {}).get(name)

def _post_with_retries(url, headers, json, timeout=240, attempts=3, base_delay=1.0):
    """Executes a POST request with exponential backoff for transient network errors."""
    last = None
    for i in range(attempts):
        try:
            r = requests.post(url, headers=headers, json=json, timeout=timeout)
            if r.status_code == 200:
                return r
            # Target common server-side or rate-limiting HTTP errors for retry
            if r.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Retryable status {r.status_code}")
            return r
        except Exception as e:
            last = e
            # Exponential backoff with jitter
            time.sleep(base_delay * (2 ** i) + random.uniform(0, 0.5))
    if last:
        raise last
    raise RuntimeError("request_failed")

# ---------- SIDEBAR ----------
st.sidebar.subheader("Settings")

# NEW: Bullet Mode (wired to deterministic generation)
bullet_mode = st.sidebar.selectbox(
    "Bullet Mode",
    ["LLM + fallback", "Deterministic (no LLM)"],
    index=0
)

# Prefill from config.yaml
img_mode = st.sidebar.selectbox(
    "Image Mode", ["ai", "stock", "none"],
    index=["ai","stock","none"].index(str(_cfg("image_mode", "ai")).lower())
)

img_service_url = st.sidebar.text_input(
    "Image Service URL",
    value=_cfg("image_service_url", os.environ.get("IMG_SERVICE_URL", "")),
    help="Paste the EXACT https://…trycloudflare.com from Colab/Server"
)
img_auth = st.sidebar.text_input(
    "Auth Token",
    value=_cfg("auth_token", os.environ.get("AI_IMAGE_AUTH_TOKEN","")),
    type="password"
)

img_w = st.sidebar.number_input("AI Image Width", 256, 2048, int(_cfg("slides.ai.width", 1280)), 8)
img_h = st.sidebar.number_input("AI Image Height", 256, 2048, int(_cfg("slides.ai.height", 720)), 8)
guidance = st.sidebar.number_input("Guidance", 1.0, 20.0, float(_cfg("slides.ai.guidance", 7.5)), 0.5)
steps = st.sidebar.number_input("Steps", 10, 100, int(_cfg("slides.ai.steps", 28)), 1)

with st.sidebar.expander("Advanced (quality controls)", expanded=True):
    candidates = st.slider("Candidates per prompt", 1, 6, int(_cfg("slides.ai.candidates", 3)))
    use_clip = st.checkbox("CLIP re-rank", bool(_cfg("slides.ai.rerank", True)))
    use_upscale = st.checkbox("x2 Latent Upscale", bool(_cfg("slides.ai.upscale", True)))
    use_refiner = st.checkbox("SDXL Refiner", False, help="Sharper details; slower & uses more VRAM.")
    seed_opt = st.text_input("Seed (optional)")

perf_profile = st.sidebar.selectbox("Performance profile", ["Balanced","Speed","Quality"], index=0)
if perf_profile == "Speed":
    candidates = 1; use_clip = False; use_upscale = False; use_refiner = False
    steps = min(int(steps), 18); img_w = min(int(img_w), 1024); img_h = min(int(img_h), 576)
elif perf_profile == "Quality":
    candidates = max(int(candidates), 2); use_clip = True; use_upscale = True; use_refiner = True
    steps = max(int(steps), 28)

st.sidebar.subheader("Retrieval")
use_google_text = st.sidebar.checkbox("Use Google CSE for text search (recommended)", True)
g_key_text = st.sidebar.text_input("Google CSE API Key", value=os.environ.get("GOOGLE_CSE_API_KEY",""), type="password")
g_cx_text = st.sidebar.text_input("Google CSE CX", value=os.environ.get("GOOGLE_CSE_CX",""), type="password")
use_ddg = st.sidebar.checkbox("Fallback to DuckDuckGo", True)

st.sidebar.subheader("Stock images (Google CSE)")
g_key_img = st.sidebar.text_input("Google CSE (Images) API Key", value=os.environ.get("GOOGLE_CSE_IMG_KEY",""), type="password")
g_cx_img = st.sidebar.text_input("Google CSE (Images) CX", value=os.environ.get("GOOGLE_CSE_IMG_CX",""), type="password")

# YAML-driven retrieval defaults
topk_chunks = st.sidebar.slider("Top-k chunks per slide", 3, 12, int(_cfg("retrieval.k_chunks", 7)))
mmr_lambda = st.sidebar.slider("MMR λ (0=diverse,1=closest)", 0.0, 1.0, float(_cfg("retrieval.mmr_lambda", 0.5)), 0.05)
min_gate = st.sidebar.slider("Min relevance gate", 0.0, 1.0, float(_cfg("retrieval.min_relevance", 0.35)), 0.05)

show_ctx = st.sidebar.checkbox("Debug: show per-slide context", False)
manual_urls = st.sidebar.text_area("Manual URLs (optional, one per line)", "")

st.sidebar.subheader("Diagnostics")
diag_ollama = st.sidebar.button("Check LLM (Ollama)")
diag_img = st.sidebar.button("Check Image Service")
diag_cse = st.sidebar.button("Check Google CSE")

# Optional: honor search.engine preference (`auto` | `serpapi` | `ddg`)
engine_pref = str(_cfg("search.engine", "auto")).lower()
if engine_pref == "ddg":
    use_google_text = False; use_ddg = True
elif engine_pref == "serpapi":
    use_google_text = bool(g_key_text and g_cx_text); use_ddg = not use_google_text

# ---------- HEADER ----------
st.title("AI Slide Deck Generator — RAG + SDXL")
st.caption("Per-slide retrieval → grounded bullets + citations • Slide-aware AI images (AI or stock)")

topic = st.text_input("Enter a topic", value="")
n_sections = st.slider("Number of sections (besides title)", 2, 50, 4)
bullets_per = st.slider("Bullets per slide", 3, 7, 4)

# ---------- MODELS ----------
@st.cache_resource(show_spinner=False)
def load_sbert():
    """Loads and caches the SentenceTransformer model to prevent re-instantiation."""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
sbert = load_sbert()

# Hardcoded domain authority scoring for source credibility evaluation
GOOD_DOMAINS_HARD = {
    "ipcc.ch","un.org","who.int","worldbank.org","oecd.org","noaa.gov","nasa.gov",
    "nature.com","sciencedirect.com","openknowledge.worldbank.org","data.un.org",
    "eia.gov","epa.gov","eea.europa.eu","undp.org","unesco.org","unep.org","imf.org"
}
GOOD_TLDS = {"gov","edu"}
NOISE_PATTERNS = [r"^\s*here\s+(are|is)\b", r"^\s*this\s+slide\b", r"^\s*slide\b", r"^\s*title\b", r"^\s*conclusion\b", r"^\s*summary:\b", r"^\s*key\s+points?\b"]

def domain_score(u: str) -> int:
    """Evaluates the credibility of a URL based on its Top-Level Domain and netloc."""
    try:
        d = urlparse(u).netloc.lower()
        if d in GOOD_DOMAINS_HARD: return 5
        if d.split(".")[-1] in GOOD_TLDS: return 4
        if d.endswith(".org"): return 3
    except Exception:
        pass
    return 1

def google_cse_search(api_key: str, cx: str, q: str, num: int = 8) -> List[Dict]:
    """Performs a Google Custom Search to retrieve relevant links and snippets."""
    if not api_key or not cx: return []
    try:
        r = requests.get("https://www.googleapis.com/customsearch/v1",
                         params={"key": api_key, "cx": cx, "q": q, "num": num, "safe":"active"},
                         timeout=15)
        js = r.json(); out = []
        for it in js.get("items", []):
            out.append({"title": it.get("title"), "url": it.get("link"), "snippet": it.get("snippet")})
        # Rank by domain authority
        out.sort(key=lambda x: domain_score(x.get("url","")), reverse=True)
        return out
    except Exception:
        return []

def google_cse_image(api_key: str, cx: str, q: str) -> Optional[bytes]:
    """Fetches a high-resolution stock image using Google CSE Image Search."""
    if not api_key or not cx: return None
    try:
        r = requests.get("https://www.googleapis.com/customsearch/v1",
                         params={"key": api_key, "cx": cx, "q": q, "num": 2, "searchType": "image",
                                 "safe": "active", "imgSize": "xlarge"},
                         timeout=15)
        js = r.json(); items = js.get("items", [])
        if not items: return None
        link = items[0].get("link"); 
        if not link: return None
        ir = requests.get(link, timeout=20, headers={"User-Agent":"Mozilla/5.0"})
        ir.raise_for_status()
        return ir.content
    except Exception:
        return None

def ddg_search(q: str, num: int = 6) -> List[Dict]:
    """Fallback search using DuckDuckGo HTML parsing if CSE is unavailable."""
    try:
        out = []
        with DDGS() as ddgs:
            for r in ddgs.text(q, max_results=num, safesearch="moderate"):
                out.append({"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body")})
        out.sort(key=lambda x: domain_score(x.get("url","")), reverse=True)
        return out
    except Exception:
        return []

def fetch_and_extract(url: str, timeout: int = 20) -> Optional[str]:
    """Downloads webpage content and extracts main article text using Trafilatura or BS4."""
    try:
        r = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=timeout)
        r.raise_for_status()
        extracted = trafilatura.extract(r.text, url=url, include_comments=False, include_tables=False)
        if extracted and len(extracted.split()) > 60: return extracted
        soup = BeautifulSoup(r.text, "html.parser")
        return soup.get_text(separator=" ", strip=True)
    except Exception:
        return None

def fetch_many(urls: List[str]) -> List[Tuple[str,str]]:
    """Concurrently fetches multiple URLs to speed up the retrieval phase."""
    urls = urls[:18]; out: List[Tuple[str,str]] = []
    if not urls: return out
    with ThreadPoolExecutor(max_workers=min(8, len(urls))) as ex:
        futs = {ex.submit(fetch_and_extract, u): u for u in urls}
        for fut in as_completed(futs):
            u = futs[fut]
            try:
                txt = fut.result()
                if txt and len(txt.split()) > 80: out.append((u, txt))
            except Exception:
                pass
    return out

def chunk_text(t: str, max_tokens: int = 180) -> List[str]:
    """Splits long text into smaller token chunks for better embedding granularity."""
    words = t.split(); out, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max_tokens: out.append(" ".join(cur)); cur = []
    if cur: out.append(" ".join(cur))
    return out

def build_index(passages: List[str]):
    """Constructs a FAISS Inner Product index from raw text passages using SBERT embeddings."""
    if not passages: return None, None
    embs = sbert.encode(passages, normalize_embeddings=True, convert_to_numpy=True)
    dim = embs.shape[1]; idx = faiss.IndexFlatIP(dim); idx.add(embs.astype(np.float32))
    return idx, embs

def mmr_select(query: str, passages: List[str], embs: np.ndarray, k: int, lamb: float = 0.5, gate: float = 0.0, ban: Optional[Set[int]] = None):
    """
    Implements Maximal Marginal Relevance (MMR) to select passages that are both
    highly relevant to the query and highly diverse from each other.
    """
    if not passages: return []
    ban = ban or set()
    q = sbert.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = (embs @ q).tolist()
    selected, selected_vecs = [], []
    
    for _ in range(min(k, len(passages))):
        mmr_scores = []
        for i, _p in enumerate(passages):
            if i in selected or i in ban: continue
            if sims[i] < gate: continue
            diversity = max([float(np.dot(embs[i], v)) for v in selected_vecs], default=0.0)
            mmr = lamb * sims[i] - (1 - lamb) * diversity
            mmr_scores.append((mmr, i))
            
        if not mmr_scores: break
        _, pick = max(mmr_scores, key=lambda x: x[0])
        selected.append(pick); selected_vecs.append(embs[pick])
        
    return selected

# YAML-driven Ollama defaults
OLLAMA_URL = _cfg("ollama.base_url", os.environ.get("OLLAMA_URL", "http://localhost:11434"))
def ollama_chat(messages: List[Dict],
                model: str = _cfg("ollama.model", "llama3.1:8b-instruct-q4_K_M"),
                temperature: float = float(_cfg("ollama.temperature", 0.2)),
                num_predict: int = int(_cfg("ollama.num_predict", 512))) -> str:
    """Wrapper function to interact with the local Ollama LLM endpoint."""
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat",
                          json={"model": model, "messages": messages,
                                "options":{"temperature":temperature, "repeat_penalty":1.1, "num_predict":num_predict},
                                "stream":False},
                          timeout=120)
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "").strip()
    except Exception:
        return ""

def _fallback_titles(n: int) -> List[str]:
    """Provides generic slide titles if LLM generation fails."""
    bank = ["Why It Matters","Current Landscape","Key Drivers","Pain Points","Opportunities","Strategy Snapshot","Execution Plan","Case Study",
            "Metrics That Matter","Risks & Mitigation","Budget & ROI","Roadmap","Toolkit","Best Practices","Do’s & Don’ts","FAQ","Next Steps","Call to Action","Closing Thoughts"]
    return (bank * ((n // len(bank)) + 1))[:n]

def generate_outline(topic: str, n: int, *_):
    """Uses LLM to generate punchy, relevant slide titles based on the main topic."""
    txt = ollama_chat(
        [{"role":"system","content":"You write punchy slide titles for professional decks. Each title ≤ 5 words."},
         {"role":"user","content":f"Give {n} distinct, punchy slide titles for a deck on '{topic}'. No numbering, no emojis, ≤5 words each, one per line."}],
        temperature=0.1, num_predict=160)
    lines = [l.strip("-• ").strip() for l in txt.splitlines() if l.strip()] or _fallback_titles(n)
    seen, cleaned = set(), []
    for l in lines:
        l2 = " ".join(l.split()[:5]); k = l2.lower()
        if k in seen: continue
        seen.add(k); cleaned.append(l2)
        if len(cleaned) >= n: break
    if len(cleaned) < n: cleaned += _fallback_titles(n - len(cleaned))
    return cleaned[:n]

STOPWORDS = {"the","a","an","to","of","and","or","for","with","that","this","is","are","be"}

def shrink_bullet(text: str, max_words: int = 12) -> str:
    """Cleans up and shortens a bullet point text string."""
    t = text.strip().lstrip("-•").strip()
    if t.endswith("]") and "[" in t:
        t = t[:t.rfind("[")].strip()
    words = t.split()
    if len(words) > max_words:
        words = words[:max_words]
        while words and words[-1].lower() in STOPWORDS: words = words[:-1]
    t = " ".join(words)
    if t: t = t[0].upper() + t[1:]
    return t.rstrip(".:;–— ")

def tighten_lines(lines: List[str], max_words=12) -> List[str]:
    """Filters out noisy lines and applies length constraints to an array of text lines."""
    cleaned = []
    for l in lines:
        if not l.strip(): continue
        if any(re.match(p, l.strip().lower()) for p in NOISE_PATTERNS): continue
        cleaned.append(shrink_bullet(l, max_words=max_words))
    uniq, seen = [], set()
    for t in cleaned:
        if not t: continue
        k = t.lower()
        if k in seen: continue
        seen.add(k); uniq.append(t)
    return uniq

def extract_bullets_without_llM(title: str, passages: List[Tuple[str,int]], bullets: int):
    """Fallback method: Extracts key sentences directly from retrieved chunks without LLM rewriting."""
    ctx_preview = []
    if not passages:
        base = [f"Key fact on {title.lower()} [1]"] * bullets
        return tighten_lines(base), [0], ctx_preview
    title_vec = sbert.encode([title], normalize_embeddings=True, convert_to_numpy=True)[0]
    sentences, owners = [], []
    for text, cidx in passages:
        ctx_preview.append(f"[{cidx+1}] {text[:180]}…")
        for s in re.split(r"(?<=[.!?])\s+", text):
            s = s.strip()
            if len(s.split()) < 6: continue
            sentences.append(s); owners.append(cidx)
    if not sentences:
        base = [f"Key fact on {title.lower()} [1]"] * bullets
        return tighten_lines(base), [0], ctx_preview
        
    # Rank sentences by cosine similarity to the slide title
    sent_vecs = sbert.encode(sentences, normalize_embeddings=True, convert_to_numpy=True)
    sims = (sent_vecs @ title_vec).tolist()
    idxs = sorted(range(len(sentences)), key=lambda i: sims[i], reverse=True)
    out, cites, used = [], [], set()
    for i in idxs:
        s = shrink_bullet(sentences[i], max_words=12)
        k = s.lower()
        if k in used or not s: continue
        used.add(k)
        out.append(f"{s} [{owners[i]+1}]"); cites.append(owners[i])
        if len(out) >= bullets: break
    if not out:
        out = [f"Key fact on {title.lower()} [1]"] * bullets; cites = [0]*bullets
    return tighten_lines(out), sorted(set(cites)) or [0], ctx_preview

def write_bullets(title: str, passages: List[Tuple[str,int]], bullets: int, deterministic=False, already_covered: str = ""):
    """Uses LLM (or deterministic fallback) to generate concise slide bullets grounded in retrieved context."""
    if deterministic or not passages:
        return extract_bullets_without_llM(title, passages, bullets)
    context_lines, cite_ids = [], []
    for p, cidx in passages[:6]:
        context_lines.append(f"[{cidx+1}] {p[:600]}"); cite_ids.append(cidx)
    ctx = "\n".join(context_lines)
    
    out = ollama_chat(
        [{"role":"system","content":"You write concise, factual slide bullets. Each bullet ≤ 12 words. No meta text."},
         {"role":"user","content":f"""Write **{bullets} bullets** for slide:
Title: "{title}"

Rules:
- Each bullet ≤ 12 words, one sentence.
- End with [source-id] from SOURCES only (e.g., [1]).
- Avoid repeating: {already_covered[:200]}
- No prefaces like 'Here are', 'Slide', 'Title'.

SOURCES:
{ctx}"""}], temperature=0.1, num_predict=180)
    
    if not out or len(out.strip()) < 8:
        return extract_bullets_without_llM(title, passages, bullets)
        
    bl = tighten_lines(out.splitlines(), max_words=12)
    final = []
    for s in bl:
        if "[" not in s or "]" not in s: s = s.rstrip(". ") + " [1]"
        final.append(s)
        if len(final) >= bullets: break
    if not final:
        return extract_bullets_without_llM(title, passages, bullets)
        
    used = sorted(set(cite_ids)) if cite_ids else [1]
    ctx_prev = [c for c in context_lines[:4]]
    return final, used, ctx_prev

def img_prompt_from(title: str, bullets: List[str]) -> str:
    """Constructs an AI image generation prompt from the slide title and key bullets."""
    summary = "; ".join([b.split("[")[0].strip() for b in bullets])[:260]
    return (f"{title} — corporate editorial visual, 16:9, clean composition, "
            f"natural color, cinematic lighting, realistic, no text/watermarks. "
            f"Context: {summary}")

def base64_to_bytes(b64: str) -> bytes: return base64.b64decode(b64)

def img_service_ok() -> Tuple[bool, str, Dict]:
    """Validates connectivity and authentication with the external AI Image generation API."""
    if not img_service_url or not img_auth: return False, "Missing Image Service URL or Auth Token.", {}
    if not img_service_url.startswith("http"): return False, "Image Service URL must start with https://", {}
    try:
        r = requests.get(f"{img_service_url.rstrip('/')}/health", headers={"X-Auth-Token": img_auth}, timeout=12)
        try_json = {}
        try:
            try_json = r.json()
        except Exception:
            pass
        return (r.status_code == 200, f"Health status {r.status_code}" if r.status_code != 200 else "", try_json)
    except Exception as e:
        return False, f"Health error: {e}", {}

def gen_image_ai(title: str, bullets: List[str], seed: Optional[int]) -> Optional[bytes]:
    """Invokes the external image service API to generate a slide-specific image."""
    ok, msg, _ = img_service_ok()
    if not ok:
        st.warning(f"Image service unavailable → {msg}")
        return None
        
    payload = {
        "prompt": img_prompt_from(title, bullets),
        "negative_prompt": "text, caption, watermark, logo, artifacts, lowres, distorted",
        "width": int(img_w), "height": int(img_h),
        "guidance": float(guidance), "steps": int(steps),
        "num_images": int(candidates), "rerank": bool(use_clip),
        "upscale": bool(use_upscale), "model": "sdxl", "use_refiner": bool(use_refiner),
    }
    if seed is not None and str(seed).strip():
        try: payload["seed"] = int(seed)
        except Exception: pass
        
    try:
        r = _post_with_retries(f"{img_service_url.rstrip('/')}/generate",
                               headers={"X-Auth-Token": img_auth}, json=payload, timeout=300, attempts=3)
        if r.status_code != 200:
            st.warning(f"Image API error: {r.status_code} — {r.text[:200]}")
            return None
        b64 = r.json().get("image_b64")
        return base64_to_bytes(b64) if b64 else None
    except Exception as e:
        st.warning(f"Image API exception: {e}")
        return None

# ---------- PPTX builder ----------
def make_pptx(topic: str, slides: List[Dict], references: List[str]) -> bytes:
    """
    Programmatically constructs the PowerPoint file using python-pptx.
    Handles slide layouts, font scaling, image positioning, and reference linking.
    """
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
    from pptx.dml.color import RGBColor

    prs = Presentation()
    # Force 16:9 widescreen aspect ratio
    prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)

    # Build Title Slide
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tx = slide.shapes.add_textbox(Inches(1), Inches(2.6), Inches(11.3), Inches(1.8)).text_frame
    p = tx.paragraphs[0]; p.text = topic; p.font.size = Pt(46); p.alignment = PP_ALIGN.CENTER

    # Iterate through structured data and construct content slides
    for s in slides:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        margin_l, margin_r = Inches(0.8), Inches(0.8)
        top_title = Inches(0.6); top_body = Inches(1.6)
        img_gap = Inches(0.4); img_w_in = Inches(4.6)
        has_img = bool(s.get("image_bytes"))
        
        # Calculate dynamic text width based on image presence
        text_w = prs.slide_width - margin_l - margin_r - (img_w_in + img_gap if has_img else 0)

        tf_title = slide.shapes.add_textbox(margin_l, top_title, prs.slide_width - margin_l - margin_r, Inches(0.9)).text_frame
        tp = tf_title.paragraphs[0]; tp.text = s["title"]; tp.font.size = Pt(34); tp.alignment = PP_ALIGN.CENTER

        body_h = Inches(5.8 if not has_img else 4.9)
        tf = slide.shapes.add_textbox(margin_l, top_body, text_w, body_h).text_frame
        tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE

        # Insert Bullets
        for i, b in enumerate(s["bullets"]):
            par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            par.text = b; par.level = 0; par.font.size = Pt(22 if not has_img else 20); par.space_after = Pt(4); par.alignment = PP_ALIGN.LEFT

        # Render Image Blob to Slide
        if has_img:
            im_stream = io.BytesIO(s["image_bytes"])
            slide.shapes.add_picture(im_stream, margin_l + text_w + img_gap, top_body, width=img_w_in)

    # Compile References Slide
    if references:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        tf_title = slide.shapes.add_textbox(Inches(0.8), Inches(0.6), Inches(11.7), Inches(0.9)).text_frame
        p = tf_title.paragraphs[0]; p.text = "References"; p.font.size = Pt(34); p.alignment = PP_ALIGN.CENTER

        max_per_col = 14; col_w = Inches(6.0); x_positions = [Inches(0.8), Inches(6.8)]; y = Inches(1.6)
        col = 0
        box = slide.shapes.add_textbox(x_positions[col], y, col_w, Inches(5.4)).text_frame; box.word_wrap = True

        for i, ref in enumerate(references[:28], start=1):
            par = box.paragraphs[0] if i == 1 else box.add_paragraph()
            run1 = par.add_run(); run1.text = f"[{i}] "; run1.font.size = Pt(12)
            run2 = par.add_run(); run2.text = ref; run2.font.size = Pt(12)
            try: run2.hyperlink.address = ref; run2.font.color.rgb = RGBColor(0x00,0x55,0xCC)
            except Exception: pass
            if i % max_per_col == 0 and i < len(references[:28]):
                col += 1
                box = slide.shapes.add_textbox(x_positions[col], y, col_w, Inches(5.4)).text_frame; box.word_wrap = True

    # Closing Slide
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tf_title = slide.shapes.add_textbox(Inches(1.2), Inches(2.6), Inches(11.0), Inches(1.8)).text_frame
    p = tf_title.paragraphs[0]; p.text = "Thank You"; p.font.size = Pt(54); p.alignment = PP_ALIGN.CENTER
    tf_sub = slide.shapes.add_textbox(Inches(1.2), Inches(4.0), Inches(11.0), Inches(1.2)).text_frame
    q = tf_sub.paragraphs[0]; q.text = "Any Questions?"; q.font.size = Pt(28); q.alignment = PP_ALIGN.CENTER

    bio = io.BytesIO(); prs.save(bio); bio.seek(0)
    return bio.getvalue()

# ---------- UI controls ----------
col1, col2 = st.columns([1,3])
with col1:
    generate_btn = st.button("Generate Slide Deck", type="primary")
    progress = st.empty()
    info_box = st.empty()

ss_get("deck", {}); ss_get("images_zip", b""); ss_get("citations_pool", [])

def unique_citations(urls: List[str]) -> List[str]:
    """Helper to deduplicate citation URLs while preserving order."""
    seen = set(); out = []
    for u in urls:
        if not u: continue
        if u in seen: continue
        seen.add(u); out.append(u)
    return out

# Diagnostics triggers
if diag_ollama:
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/chat",
            json={"model":_cfg("ollama.model","llama3.1:8b-instruct-q4_K_M"),
                  "messages":[{"role":"user","content":"Say OK"}],
                  "options":{"temperature":0},"stream":False}, timeout=60).json()
        st.sidebar.success("Ollama OK"); st.sidebar.code(resp)
    except Exception as e:
        st.sidebar.error(f"Ollama error: {e}")

if diag_img:
    ok, msg, health_json = img_service_ok()
    if ok:
        st.sidebar.success("Image service OK")
        if health_json: st.sidebar.code(health_json)
    else:
        st.sidebar.error(f"Image service error: {msg}")

if diag_cse:
    try:
        sample = google_cse_search(g_key_text, g_cx_text, "Sundarbans climate change site:gov OR site:edu OR site:un.org", 2)
        st.sidebar.success("Google CSE (text) OK"); st.sidebar.code(sample)
    except Exception as e:
        st.sidebar.error(f"CSE error: {e}")

# ---------- PIPELINE ----------
if generate_btn and topic.strip():
    # Application State Reset
    st.session_state["deck"] = {}; st.session_state["images_zip"] = b""; st.session_state["citations_pool"] = []

    t0 = time.time(); progress.info("Gathering sources (web) & building index…")

    # Generate Structural Outline
    titles = generate_outline(topic, n_sections)

    # Search and Web Fetching Phase
    all_results = []
    q_for_sources = f"{topic} overview site:gov OR site:edu OR site:un.org OR site:worldbank.org OR site:ipcc.ch"
    if use_google_text and g_key_text and g_cx_text: all_results += google_cse_search(g_key_text, g_cx_text, q_for_sources, num=8)
    if use_ddg and not all_results: all_results += ddg_search(q_for_sources, num=8)

    for u in [u.strip() for u in manual_urls.splitlines() if u.strip()]:
        all_results.append({"title": u, "url": u, "snippet": ""})

    fetched_urls = unique_citations([r.get("url") for r in all_results if r.get("url")])[:18]
    fetched = fetch_many(fetched_urls)

    if not fetched:
        progress.error("No sources fetched. Check topic or API keys/network.")
    else:
        # Embedding and Indexing Phase
        passages, url_of_chunk = [], []
        for url, text in fetched:
            for ch in chunk_text(text, max_tokens=180):
                passages.append(ch); url_of_chunk.append(url)
        idx, embs = build_index(passages)
        citations_pool = fetched_urls; st.session_state["citations_pool"] = citations_pool

        slides_meta = []
        seed_val = int(seed_opt) if seed_opt.strip() else None
        used_chunk_ids: Set[int] = set()
        seen_bullets: Set[str] = set()
        covered_text = ""

        # Slide Content Generation Loop
        for i, title in enumerate(titles):
            progress.info(f"Retrieving context for slide {i+1}/{len(titles)}… ({time.time()-t0:.1f}s)")
            q = f"{topic} — {title}"
            chosen = []
            
            # Retrieve relevant chunks using MMR
            if idx is not None and passages:
                sel_idx = mmr_select(q, passages, embs, k=topk_chunks, lamb=mmr_lambda, gate=min_gate, ban=used_chunk_ids)
                for j in sel_idx:
                    used_chunk_ids.add(j)
                    c_url = url_of_chunk[j]; c_idx = citations_pool.index(c_url) if c_url in citations_pool else 0
                    chosen.append((passages[j], c_idx))

            # Generate Bullets via LLM/Fallback
            deterministic = (bullet_mode == "Deterministic (no LLM)")
            bullets, cite_idxs, ctx_prev = write_bullets(
                title, chosen, bullets_per,
                deterministic=deterministic,
                already_covered=covered_text
            )
            covered_text += " " + " ".join(bullets)

            uniq_bullets = []
            for b in bullets:
                k = b.lower()
                if k in seen_bullets: continue
                seen_bullets.add(k); uniq_bullets.append(b)
                if len(uniq_bullets) >= bullets_per: break
            if not uniq_bullets: uniq_bullets = bullets[:bullets_per]

            cited_urls = [citations_pool[c] for c in sorted(set(cite_idxs)) if c < len(citations_pool)]

            slides_meta.append({
                "title": title,
                "bullets": uniq_bullets,
                "citations": cited_urls,
                "image_bytes": None,
                "ctx_preview": ctx_prev
            })

        # Concurrent Image Generation Phase
        progress.info(f"Generating images… ({time.time()-t0:.1f}s)")
        images_to_zip: List[Tuple[str, bytes]] = []
        
        def _gen_one(i, _title, _bullets):
            """Worker function for concurrent execution."""
            if img_mode == "ai":
                data = gen_image_ai(_title, _bullets, seed_val)
                if not data and g_key_img and g_cx_img:
                    data = google_cse_image(g_key_img, g_cx_img, f"{_title} {topic}")
                return i, data
            elif img_mode == "stock":
                return i, google_cse_image(g_key_img, g_cx_img, f"{_title} {topic}")
            else:
                return i, None

        if img_mode in ("ai","stock"):
            # Parallel execution setup
            max_workers = 3 if img_mode == "ai" else 6
            jobs = [(i, s["title"], s["bullets"]) for i, s in enumerate(slides_meta, start=1)]
            results = [None] * len(jobs)
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(_gen_one, *job): job[0] for job in jobs}
                for fut in as_completed(futs):
                    idx_i = futs[fut]
                    try: i, img_bytes = fut.result(); results[i-1] = img_bytes
                    except Exception: results[idx_i-1] = None
                    
            # Stitch results back to metadata
            for i, s in enumerate(slides_meta, start=1):
                s["image_bytes"] = results[i-1]
                if s["image_bytes"]: images_to_zip.append((f"slide_{i}.png", s["image_bytes"]))

        # Collate unique references
        references = []
        for s in slides_meta:
            for u in s.get("citations", []):
                if u and u not in references: references.append(u)
        references = references[:28]

        # Final Presentation Construction
        progress.info(f"Composing PowerPoint… ({time.time()-t0:.1f}s)")
        pptx_bytes = make_pptx(topic, slides_meta, references)
        persist_bytes("deck_pptx", pptx_bytes)

        if images_to_zip:
            zbio = io.BytesIO()
            with zipfile.ZipFile(zbio, "w", zipfile.ZIP_DEFLATED) as zf:
                for name, data in images_to_zip: zf.writestr(name, data)
            zbio.seek(0); persist_bytes("images_zip", zbio.getvalue())

        st.session_state["deck"] = {"topic": topic, "slides": slides_meta, "references": references}
        progress.success("Deck ready! 🎉")

# ---------- Downloads & preview ----------
deck = st.session_state.get("deck")
if deck:
    st.success("Deck ready!")
    c1, c2 = st.columns([1,1])
    with c1:
        data = get_bytes("deck_pptx")
        if data:
            st.download_button("📥 Download PPTX", data=data,
                               file_name=f"{deck['topic']}.pptx",
                               mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                               use_container_width=True, key="dl_pptx")
    with c2:
        z = get_bytes("images_zip")
        if z:
            st.download_button("📦 Download all images (.zip)", data=z,
                               file_name="images.zip", mime="application/zip",
                               use_container_width=True, key="dl_zip")

    st.markdown("### Images used:")
    imgs = [s for s in deck["slides"] if s.get("image_bytes")]
    if not imgs:
        st.info("No images were attached. Use **Diagnostics → Check Image Service** and verify URL/token. If AI fails, we fall back to stock images when CSE keys are set.")
    
    cols = st.columns(3)
    for idx, s in enumerate(deck["slides"], start=1):
        if s.get("image_bytes"):
            with cols[(idx-1) % 3]:
                st.image(s["image_bytes"], caption=f"slide_{idx}.png")
                st.download_button(f"⬇️ Download slide_{idx}.png",
                                   data=s["image_bytes"], file_name=f"slide_{idx}.png",
                                   mime="image/png", use_container_width=True, key=f"dl_img_{idx}")
        if show_ctx and s.get("ctx_preview"):
            with st.expander(f"Context used for slide {idx}"):
                for line in s["ctx_preview"]:
                    st.write(line)

