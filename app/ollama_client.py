# app/ollama_client.py
from __future__ import annotations
import json, requests

class OllamaClient:
    """
    Handles local communication with the Ollama model execution environment.
    Configured for explicit JSON responses to guarantee structured parsing.
    """
    def __init__(self, base_url: str, model: str, temperature: float = 0.2, num_predict: int = 512):
        self.base = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_predict = num_predict

    def generate_json(self, prompt: str, system: str | None = None) -> dict:
        """
        Calls /api/generate with format=json and returns a parsed dict.
        Contains fallback logic to extract valid JSON blocks in case the LLM 
        hallucinates surrounding conversational text.
        """
        payload = {
            "model": self.model,
            "prompt": prompt if not system else f"<|system|>\n{system}\n<|user|>\n{prompt}",
            "options": {"temperature": self.temperature, "num_predict": self.num_predict},
            "format": "json",
            "stream": False,
        }
        r = requests.post(f"{self.base}/api/generate", json=payload, timeout=60)
        r.raise_for_status()
        out = r.json().get("response", "").strip()
        
        # Robust parsing mechanism
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            # Fallback: Scrape the string to isolate the first valid JSON object block
            start = out.find("{")
            end = out.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(out[start:end+1])
                except Exception:
                    pass
            raise