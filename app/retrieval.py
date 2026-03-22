# app/retrieval.py

from __future__ import annotations
import os, re, time, hashlib, json, tldextract, pathlib
from typing import List, Tuple, Dict
import requests
from bs4 import BeautifulSoup
import trafilatura
from sentence_transformers import SentenceTransformer, util
import faiss
from pathlib import Path

# ---- config defaults ----
# Standard user agent to prevent basic bot blocking when scraping web pages
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome Safari"

def slugify(s: str) -> str:
    """
    Converts a string into a URL-friendly slug.
    Strips special characters, spaces, and limits length to 80 characters.
    Used for creating safe directory names for caching.
    """
    s = re.sub(r"[^\w\s-]", "", s).strip().lower()
    s = re.sub(r"[\s-]+", "_", s)
    return s[:80] if s else "topic"

def _cache_dir(base: str, topic: str) -> Path:
    """
    Constructs and ensures the existence of a local cache directory
    specific to the current search topic.
    """
    d = Path(base) / slugify(topic)
    d.mkdir(parents=True, exist_ok=True)
    return d

# ---- Search (SERPAPI optional, else DuckDuckGo fallback) ----
def search_web(topic: str, topn: int = 3) -> List[str]:
    """
    Executes a web search to find source URLs for RAG content.
    Attempts to use SERPAPI if an API key is present in the environment;
    otherwise, falls back to parsing DuckDuckGo HTML results.
    """
    key = os.environ.get("SERPAPI_KEY", "")
    if key:
        try:
            r = requests.get("https://serpapi.com/search.json",
                             params={"engine":"google","q":topic,"num":topn,"api_key":key},
                             timeout=20)
            r.raise_for_status()
            links = []
            for item in r.json().get("organic_results", [])[:topn]:
                url = item.get("link")
                if url: links.append(url)
            if links: return links
        except Exception:
            pass # Silently fallback to DuckDuckGo on SERPAPI failure
            
    # DuckDuckGo HTML fallback scraping
    r = requests.get("https://duckduckgo.com/html", params={"q":topic}, headers={"User-Agent":USER_AGENT}, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")
    links = []
    # Extract href attributes from the parsed search result anchors
    for a in soup.select("a.result__a")[:topn*2]:
        href = a.get("href")
        if not href: continue
        if href.startswith("/"): continue # Skip relative links
        links.append(href)
        if len(links) >= topn: break
    return links

# ---- Fetch & clean ----
def fetch_url(url: str) -> Tuple[str, str]:
    """
    Downloads webpage content and extracts meaningful text while stripping HTML boilerplate.
    Prioritizes the 'trafilatura' library for clean article extraction, falling back to bs4.
    Returns a tuple of (extracted_text, page_title).
    """
    r = requests.get(url, headers={"User-Agent":USER_AGENT}, timeout=30, allow_redirects=True)
    r.raise_for_status()
    html = r.text
    
    # Try high-quality extraction with trafilatura
    extracted = trafilatura.extract(html, include_tables=False, include_images=False, favor_recall=True) or ""
    
    if not extracted:
        # Fallback mechanism using BeautifulSoup if trafilatura yields no results
        soup = BeautifulSoup(html, "lxml")
        extracted = soup.get_text(" ", strip=True)
        
    title = ""
    try:
        # Attempt to extract the <title> tag content via regex
        if "<title>" in html:
            title = re.search(r"<title>(.*?)</title>", html, re.I|re.S).group(1).strip()
    except Exception:
        pass
        
    return (extracted or ""), (title or url)

def chunk_text(text: str, chunk_chars: int = 1000, overlap: int = 150) -> List[str]:
    """
    Splits long continuous text into smaller, overlapping chunks.
    This is required to fit the token limits of embedding models (like SBERT)
    and ensures context is preserved across chunk boundaries via the 'overlap'.
    """
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    i = 0
    while i < len(text):
        j = min(i + chunk_chars, len(text))
        chunks.append(text[i:j])
        i = j - overlap # Step back by the overlap amount for the next chunk
        if i < 0: i = 0
        if i >= len(text): break
    return chunks

# ---- Embedding index (FAISS) ----
class RagIndex:
    """
    Manages the Retrieval-Augmented Generation (RAG) document index.
    Handles embedding generation using SentenceTransformers and
    fast vector similarity search using FAISS (Facebook AI Similarity Search).
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.chunks: List[str] = []
        self.metas: List[Dict] = []
        self.index = None

    def add_docs(self, docs: List[Tuple[str, str]] , chunk_chars: int, overlap: int):
        """
        Processes raw documents: chunks the text, tracks metadata (source URL/domain),
        generates embeddings, and builds the FAISS Inner Product index.
        """
        for url, text in docs:
            domain = tldextract.extract(url)
            src = f"{domain.domain}.{domain.suffix}" if domain.suffix else url
            
            for c in chunk_text(text, chunk_chars, overlap):
                self.chunks.append(c)
                self.metas.append({"source": url, "site": src})
                
        if self.chunks:
            # Generate normalized embeddings for cosine similarity equivalence
            embs = self.model.encode(self.chunks, convert_to_numpy=True, normalize_embeddings=True)
            d = embs.shape[1]
            # Initialize FAISS Flat Inner Product index
            self.index = faiss.IndexFlatIP(d)
            self.index.add(embs)

    def topk(self, query: str, k: int = 7, mmr_lambda: float = 0.5) -> List[Tuple[float, str, Dict]]:
        """
        Retrieves the top-k most relevant chunks for a given query.
        Uses a two-step process: broad search via FAISS, followed by 
        Maximal Marginal Relevance (MMR) filtering to ensure diversity.
        """
        if not self.chunks: return []
        
        # Encode the search query
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        
        # Search FAISS for a larger pool (k*4) to give MMR enough candidates to filter
        D, I = self.index.search(q, min(k*4, len(self.chunks)))  # grab extra, then MMR
        
        cands = [(float(D[0][i]), self.chunks[I[0][i]], self.metas[I[0][i]]) for i in range(len(I[0]))]
        
        # Apply MMR algorithm to the retrieved candidates
        return self._mmr_select(query, cands, k, mmr_lambda)

    def _mmr_select(self, query: str, cands: List[Tuple[float, str, Dict]], k: int, lam: float):
        """
        Internal implementation of the Maximal Marginal Relevance algorithm.
        Balances between Relevance to the query (lam) and Diversity among selected chunks (1-lam).
        """
        if not cands: return []
        qs = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        chosen: List[int] = []
        
        # Pre-compute embeddings for all candidate strings to avoid re-encoding
        cand_vecs = self.model.encode([c for _, c, _ in cands], convert_to_numpy=True, normalize_embeddings=True)
        
        # Baseline similarity scores (candidate vs query)
        scores = cand_vecs @ qs
        selected = []
        
        while len(selected) < min(k, len(cands)):
            mmr_score = -1e9
            mmr_idx = None
            
            for i in range(len(cands)):
                if i in chosen: continue
                
                # Calculate diversity penalty: maximum similarity to any ALREADY selected chunk
                if chosen:
                    sim_to_selected = max((cand_vecs[i] @ cand_vecs[j]) for j in chosen)
                else:
                    sim_to_selected = 0.0
                    
                # The core MMR calculation
                s = lam * scores[i] - (1-lam) * sim_to_selected
                
                if s > mmr_score:
                    mmr_score, mmr_idx = s, i
                    
            chosen.append(mmr_idx)
            selected.append((float(scores[mmr_idx]), cands[mmr_idx][1], cands[mmr_idx][2]))
            
        return selected

# ---- High-level build/load cache ----
def build_or_load_index(topic: str, cfg: dict) -> Tuple[RagIndex, List[Tuple[str, str]]]:
    """
    Orchestrates the entire document ingestion process.
    Checks local cache first. If cache is empty or incomplete, it fetches from the web,
    saves the raw texts to disk, and builds the FAISS index in memory.
    """
    cache = _cache_dir(cfg["retrieval"]["cache_dir"], topic)
    meta_path = cache / "sources.json"
    index_flag = cache / "built.flag"

    docs: List[Tuple[str, str]] = []
    
    # Attempt to load from local cache to save network requests and API calls
    if meta_path.exists():
        sources = json.loads(meta_path.read_text(encoding="utf-8"))
        for item in sources:
            txt_path = cache / item["hash"] / "page.txt"
            if txt_path.exists():
                docs.append((item["url"], txt_path.read_text(encoding="utf-8")))
    else:
        # Cache miss: Execute web search to find relevant sources
        urls = search_web(topic, topn=cfg["retrieval"]["topn_search"])
        sources = []
        for url in urls:
            try:
                # Scrape text from URL
                text, title = fetch_url(url)
                
                # Create a stable short hash of the URL for folder naming
                h = hashlib.sha1(url.encode()).hexdigest()[:12]
                d = cache / h
                d.mkdir(parents=True, exist_ok=True)
                
                # Persist raw text and title to disk
                (d / "page.txt").write_text(text, encoding="utf-8")
                (d / "title.txt").write_text(title, encoding="utf-8")
                
                sources.append({"url": url, "title": title, "hash": h})
                docs.append((url, text))
            except Exception:
                continue
                
        # Save metadata ledger tracking URLs to their hashes
        meta_path.write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")

    # Instantiate the embedding index manager
    idx = RagIndex()
    
    # Build or Rebuild the FAISS index in memory
    if not index_flag.exists():
        idx.add_docs(docs, cfg["retrieval"]["chunk_chars"], cfg["retrieval"]["chunk_overlap"])
        (cache / "index.info").write_text("ok", encoding="utf-8")
        index_flag.write_text(str(time.time()), encoding="utf-8")
        # (For brevity we don't persist FAISS directly to disk here; it is re-created from cached docs quickly.)
    else:
        idx.add_docs(docs, cfg["retrieval"]["chunk_chars"], cfg["retrieval"]["chunk_overlap"])
        
    return idx, docs
