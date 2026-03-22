# app/clients/image_service.py

from __future__ import annotations
import base64, requests

class AiImageClient:
    """
    Client interface for communicating with the external AI Image Generation Service.
    Handles HTTP requests, authentication, and base64 image decoding.
    """
    def __init__(self, api_url: str, auth_token: str, timeout: int = 180):
        # Normalize the base URL and initialize connection parameters
        self.api_url = api_url.rstrip("/")
        self.headers = {"X-Auth-Token": auth_token}
        self.timeout = timeout

    def health(self) -> dict:
        """Checks the operational status of the image service."""
        r = requests.get(f"{self.api_url}/health", headers=self.headers, timeout=10)
        r.raise_for_status()
        return r.json()

    def generate_image(self, *, prompt: str, negative_prompt: str | None,
                       width: int, height: int, guidance: float, steps: int,
                       num_images: int, rerank: bool, upscale: bool,
                       seed: int | None, model: str = "sdxl") -> bytes:
        """
        Sends a generation request to the AI model and decodes the resulting base64 image.
        """
        # Construct the payload matching the remote API's expected schema
        payload = {
            "prompt": prompt, "negative_prompt": negative_prompt or "",
            "width": width, "height": height, "guidance": guidance, "steps": steps,
            "num_images": num_images, "rerank": rerank, "upscale": upscale,
            "seed": seed, "model": model,
        }
        
        # Execute the POST request with the specified timeout
        r = requests.post(f"{self.api_url}/generate", headers=self.headers, json=payload, timeout=self.timeout)
        r.raise_for_status()
        
        # Extract the base64 string from the response and decode it into raw bytes
        b64 = r.json()["image_b64"]
        return base64.b64decode(b64)
