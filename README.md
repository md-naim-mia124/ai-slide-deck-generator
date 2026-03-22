# README.md

# AI Slide Deck Generator (Local CPU app + Colab GPU image service)

This project lets you generate PowerPoint decks from a topic. It runs in two parts:

1. **Local CPU App (Streamlit)** — generates outline, bullet points, and builds slides with `python-pptx`.
2. **Colab GPU Image Service (FastAPI + Stable Diffusion)** — optional add-on to generate custom AI images on demand.
   - The local app calls this service via HTTP when `image_mode: ai`.

> You can use the local app alone (text + stock images), or toggle AI images by pointing to your Colab URL.

---

## ⚙️ Project Structure
```
ai-slide-deck/
  app/                     # Local CPU app
    main.py                # Streamlit UI
    generator.py           # outline/bullets + prompts
    slide_maker.py         # python-pptx builder
    clients/
      image_service.py     # HTTP client for Colab API
    config.yaml            # feature toggles + branding
  colab_service/           # GPU image service (run in Colab)
    server.py              # FastAPI + Diffusers (Stable Diffusion)
  requirements.txt         # Local CPU deps
  requirements-gpu.txt     # Colab GPU deps
  .env.example             # Example for auth token
  README.md
```

---

## 🖥️ Run the Local CPU App

1) Create & activate venv (Python 3.10+ recommended):
```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install --upgrade pip
```

2) Install local dependencies:
```bash
pip install -r requirements.txt
```

3) Configure `app/config.yaml`:
- `image_mode: stock` (default) uses placeholder stock images.
- Set `image_mode: ai` and `image_service_url` when your Colab API is online.
- Set `auth_token` to match your Colab server token.

4) Run:
```bash
streamlit run app/main.py
```

Generated files will appear under `exports/`.

---

## 🚀 Run the Colab GPU Image Service

Open a fresh Colab notebook (A100 preferred) and do:

```python
!pip install -q -U fastapi uvicorn diffusers transformers accelerate torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip install -q -U safetensors xformers==0.0.27.post2
!pip install -q -U python-multipart
```

> If `xformers` fails, you can skip it. It just speeds up attention.

Upload `colab_service/server.py` to Colab (or copy its contents into a new cell as a file).

Set an auth token (must match local `config.yaml`):
```python
import os
os.environ["AI_IMAGE_AUTH_TOKEN"] = "change-me-please-123"  # same token in local config.yaml
```

Start the server:
```python
import uvicorn, nest_asyncio, threading
nest_asyncio.apply()
def run():
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
threading.Thread(target=run, daemon=True).start()
```

Expose the server publicly (choose one):

**Option A: Cloudflare (recommended)**
```python
!pip install -q -U pyngrok cloudflared
!cloudflared tunnel --url http://localhost:8000 --no-autoupdate
```
Copy the HTTPS URL shown in output to `image_service_url` in `app/config.yaml`.

**Option B: ngrok**
```python
from pyngrok import ngrok
public_url = ngrok.connect(8000, "http")
public_url
```

Test health:
```bash
curl -H "X-Auth-Token: change-me-please-123" https://YOUR_PUBLIC_URL/health
```

---

## 🔐 Security
- Every request must send `X-Auth-Token` matching `AI_IMAGE_AUTH_TOKEN` in Colab.
- Change tokens frequently. Avoid exposing your tunnel URL publicly.

---

## 🧪 Quick Local Test (without Colab)
Keep `image_mode: stock` in `config.yaml` and run the Streamlit app. It will insert placeholder images from `https://picsum.photos` and build PPTX without GPU.

---

## 🧾 Licensing Notes
- This template uses Stable Diffusion 1.5 as an example. Check model licenses and the terms of any stock image providers you plug in.

---

## 🛠️ Troubleshooting
- If PPTX fonts look odd on Windows, install the specified font or change in `config.yaml`.
- If Colab RAM errors occur, reduce image size (e.g., 640x384) or steps.
- If tunnel URL changes, update `image_service_url` in `config.yaml`.

Happy building!
