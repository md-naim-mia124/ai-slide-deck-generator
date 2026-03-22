# colab_service/server.py
# SDXL base + Refiner + optional x2 latent upscale + CLIP rerank
# Run: uvicorn colab_service.server:app --host 0.0.0.0 --port 8000 --app-dir /content/drive/MyDrive

import os, math, base64, asyncio
from io import BytesIO
from typing import Optional, List, Tuple

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, validator
from PIL import Image, ImageOps

from diffusers import (
    StableDiffusionXLPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionPipeline,
    StableDiffusionLatentUpscalePipeline,
    DPMSolverMultistepScheduler,
)
from transformers import CLIPModel, CLIPImageProcessor  # switched to fast image processor

# ----- CUDA / allocator prefs -----
# Configures PyTorch memory management to reduce fragmentation during large tensor allocations
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
torch.backends.cuda.matmul.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

AUTH_TOKEN = os.environ.get("AI_IMAGE_AUTH_TOKEN", "")
app = FastAPI(title="AI Image Service", version="2.2.0")

def _check_auth(x_auth_token: Optional[str]):
    """Validates the incoming HTTP request against the configured authentication token."""
    if not AUTH_TOKEN or (x_auth_token or "") != AUTH_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")

class GenReq(BaseModel):
    """
    Pydantic schema defining the expected payload for image generation requests.
    Includes sanitization and upper-bound limits to prevent malicious payloads or memory crashes.
    """
    prompt: str = Field(min_length=3, max_length=1500)
    negative_prompt: Optional[str] = None
    width: int = 1280
    height: int = 720
    guidance: float = 7.5
    steps: int = 28
    seed: Optional[int] = None
    num_images: int = 2
    rerank: bool = True
    upscale: bool = True
    model: str = "sdxl"       # "sdxl" | "sd15"
    use_refiner: bool = True  # SDXL refiner pass

    @validator("width", "height")
    def _multiple_of_8(cls, v):
        """Stable Diffusion requires dimensions to be multiples of 8."""
        v = int(v)
        if v < 256: v = 256
        if v > 1536: v = 1536
        return (v // 8) * 8

    @validator("num_images")
    def _cap_images(cls, v): return max(1, min(6, int(v)))

    @validator("steps")
    def _cap_steps(cls, v): return max(12, min(80, int(v)))

# Dynamically determine hardware acceleration availability
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = (torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported())
         else (torch.float16 if device == "cuda" else torch.float32))

# Pipelines (lazy) - Kept in memory only when utilized to prevent VRAM exhaustion
pipe_sdxl = None
pipe_sdxl_refiner = None
pipe_sd15 = None
up2 = None
clip_model = None
clip_proc = None

# Async lock to ensure single-threaded execution on the GPU to prevent OOM errors
gen_lock = asyncio.Lock()

def _to_b64(img: Image.Image) -> str:
    """Converts a PIL Image to a Base64 encoded PNG string for HTTP transmission."""
    buf = BytesIO(); img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def _pil_lanczos_x2(img: Image.Image) -> Image.Image:
    """Fallback standard spatial upscaler if latent upscaler fails or is disabled."""
    w, h = img.size
    return ImageOps.contain(img, (w * 2, h * 2), method=Image.LANCZOS)

def _apply_memory_savers(p):
    """Applies a suite of Diffusers optimizations to minimize VRAM footprint during inference."""
    try: p.enable_xformers_memory_efficient_attention()
    except Exception: pass
    try: p.enable_vae_tiling()
    except Exception: pass
    try: p.enable_attention_slicing()
    except Exception: pass
    p.set_progress_bar_config(disable=True)

def _schedulerize(p):
    """Overrides the default scheduler with DPMSolver for faster convergence."""
    try: p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config)
    except Exception: pass

def _warmup():
    """Executes a tiny dummy generation to load models into active memory and compile kernels."""
    try:
        _ = pipe_sdxl("warmup", num_inference_steps=2, width=512, height=384).images[0]
        if device == "cuda": torch.cuda.synchronize()
    except Exception:
        pass

# ---------- lazy getters to avoid VRAM spikes ----------

def _get_refiner():
    """Initializes and returns the SDXL Refiner model only when explicitly requested."""
    global pipe_sdxl_refiner
    if pipe_sdxl_refiner is None:
        pipe_sdxl_refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-refiner-1.0", dtype=dtype, use_safetensors=True
        )
        _schedulerize(pipe_sdxl_refiner); _apply_memory_savers(pipe_sdxl_refiner)
        pipe_sdxl_refiner.enable_model_cpu_offload()
    return pipe_sdxl_refiner

def _get_sd15():
    """Initializes and returns the legacy SD 1.5 pipeline if requested by the client."""
    global pipe_sd15
    if pipe_sd15 is None:
        pipe_sd15 = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5", dtype=dtype, safety_checker=None, use_safetensors=True
        )
        _schedulerize(pipe_sd15); _apply_memory_savers(pipe_sd15)
        pipe_sd15.enable_model_cpu_offload()
    return pipe_sd15

def _get_up2():
    """Initializes and returns the Latent Upscaler model."""
    global up2
    if up2 is None:
        up2 = StableDiffusionLatentUpscalePipeline.from_pretrained(
            "stabilityai/sd-x2-latent-upscaler", dtype=dtype, use_safetensors=True
        )
        _apply_memory_savers(up2)
        up2.enable_model_cpu_offload()
    return up2

@app.on_event("startup")
def _load():
    """
    Application startup lifecycle hook.
    Eagerly loads the primary SDXL base model and CLIP to reduce cold-start latency.
    """
    global pipe_sdxl, clip_model, clip_proc
    
    # --- SDXL base only at startup (others are lazy) ---
    pipe_sdxl = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", dtype=dtype, use_safetensors=True
    )
    _schedulerize(pipe_sdxl); _apply_memory_savers(pipe_sdxl)
    # enable_model_cpu_offload orchestrates moving active weights to GPU and idle weights to CPU RAM
    pipe_sdxl.enable_model_cpu_offload()  

    # Load CLIP reranker (small memory footprint, kept safely offloaded/CPU)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_proc  = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)

    _warmup()

def _build_generators(base_seed: Optional[int], n: int) -> List[torch.Generator]:
    """Creates individual seeded PyTorch generators for reproducible variation across multiple outputs."""
    gs: List[torch.Generator] = []
    if base_seed is None: base_seed = int(torch.seed() % (2**31 - 1))
    for k in range(n):
        gs.append(torch.Generator(device=device if device=="cuda" else "cpu").manual_seed(int(base_seed) + k))
    return gs

def _clip_pick(prompt: str, images: List[Image.Image]) -> int:
    """
    Evaluates generated candidates against the prompt text using OpenAI's CLIP model.
    Returns the index of the image that holds the highest semantic similarity to the prompt.
    """
    if len(images) == 1: return 0
    with torch.no_grad():
        dev = next(clip_model.parameters()).device
        inputs = clip_proc(text=[prompt], images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        out = clip_model(**inputs)
        # Identify the candidate with the highest logit score
        idx = int(torch.argmax(out.logits_per_image[:, 0]).item())
    return idx

def _downscale_once(width: int, height: int) -> Tuple[int, int]:
    """Dynamically scales down requested dimensions if the GPU hits an Out-Of-Memory limit."""
    scale = 896.0 / max(width, height)
    if scale >= 1.0: return width, height
    new_w = max(int((width * scale) // 8 * 8), 256)
    new_h = max(int((height * scale) // 8 * 8), 256)
    return new_w, new_h

@app.get("/health")
def health(x_auth_token: Optional[str] = Header(default=None)):
    """Diagnostic endpoint to verify service uptime and pipeline instantiation status."""
    _check_auth(x_auth_token)
    return {
        "status": "ok",
        "device": device,
        "dtype": str(dtype).split(".")[-1],
        "sdxl": pipe_sdxl is not None,
        "sdxl_refiner": pipe_sdxl_refiner is not None,
        "sd15": pipe_sd15 is not None,
        "upscaler": up2 is not None,
        "clip": clip_model is not None,
    }

@app.post("/generate")
async def generate(req: GenReq, x_auth_token: Optional[str] = Header(default=None)):
    """
    Primary image generation orchestration endpoint.
    Executes a multi-stage pipeline: Generation -> Reranking -> Refining -> Upscaling.
    Protected by an async lock to serialize GPU tensor access.
    """
    _check_auth(x_auth_token)

    async with gen_lock:
        if device == "cuda": torch.cuda.empty_cache()

        use_sdxl = (req.model or "sdxl").lower() == "sdxl"
        pipe = pipe_sdxl if use_sdxl else _get_sd15()
        gens = _build_generators(req.seed, req.num_images)

        # Step 1: Base Generation (Create N candidates)
        try:
            out = pipe(
                req.prompt,
                negative_prompt=req.negative_prompt or "",
                width=req.width, height=req.height,
                guidance_scale=float(req.guidance),
                num_inference_steps=int(req.steps),
                num_images_per_prompt=req.num_images,
                generator=gens if len(gens) > 1 else gens[0],
                output_type="pil",
            )
            pil_candidates: List[Image.Image] = out.images
            
        except torch.cuda.OutOfMemoryError:
            # Fallback strategy: If GPU VRAM is exceeded, aggressively clear cache, 
            # reduce resolution, reduce step count, and re-attempt generation.
            if device == "cuda": torch.cuda.empty_cache()
            dw, dh = _downscale_once(req.width, req.height)
            out = pipe(
                req.prompt, negative_prompt=req.negative_prompt or "",
                width=dw, height=dh, guidance_scale=float(req.guidance),
                num_inference_steps=max(18, int(req.steps) - 6),
                num_images_per_prompt=req.num_images,
                generator=gens if len(gens) > 1 else gens[0],
                output_type="pil",
            )
            pil_candidates = out.images
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"base_generation_failed: {e}")

        # Step 2: CLIP Rerank Assessment
        pick = 0
        if req.rerank and len(pil_candidates) > 1:
            try: pick = _clip_pick(req.prompt, pil_candidates)
            except Exception: pick = 0
        best_pil = pil_candidates[pick]

        # Step 3: Img2Img Refiner Pass (Specific to SDXL architecture)
        refined = False
        final_img = best_pil
        latents_for_upscale = None
        
        if use_sdxl and req.use_refiner:
            try:
                total = int(req.steps); den_end = 0.8
                # Calculate the step-handoff ratio between base and refiner models
                base_steps = max(14, int(total * 0.6)); ref_steps = max(8, total - base_steps)
                
                # Retrieve the exact seed used for the winning candidate
                chosen_seed = (int(req.seed) if req.seed is not None else int(torch.seed() % (2**31 - 1))) + int(pick)
                gen_one = torch.Generator(device=device if device=="cuda" else "cpu").manual_seed(chosen_seed)
                
                # Regenerate the exact latent space representation of the winning image
                out_lat = pipe_sdxl(
                    req.prompt, negative_prompt=req.negative_prompt or "",
                    width=best_pil.size[0], height=best_pil.size[1], guidance_scale=float(req.guidance),
                    num_inference_steps=base_steps, denoising_end=den_end,
                    generator=gen_one, output_type="latent",
                )
                latents_for_upscale = out_lat.images
                
                # Process latents through the refiner pipeline for sharp detail enhancement
                ref = _get_refiner()
                out_ref = ref(
                    req.prompt, negative_prompt=req.negative_prompt or "",
                    image=latents_for_upscale, num_inference_steps=ref_steps,
                    denoising_start=den_end, generator=gen_one,
                )
                final_img = out_ref.images[0]; refined = True
                
            except torch.cuda.OutOfMemoryError:
                if device == "cuda": torch.cuda.empty_cache()
                refined = False; final_img = best_pil
            except Exception:
                refined = False; final_img = best_pil

        # Step 4: Final Image Upscale Process
        upscaled = False
        if req.upscale:
            try:
                # Prioritize Latent Upscaler if latent tensors are available from the refiner stage
                if latents_for_upscale is not None:
                    final_img = _get_up2()(prompt=req.prompt, image=latents_for_upscale).images[0]; upscaled = True
                else:
                    # Fallback to standard algorithmic spatial upscaler
                    final_img = _pil_lanczos_x2(final_img); upscaled = True
            except torch.cuda.OutOfMemoryError:
                if device == "cuda": torch.cuda.empty_cache()
                final_img = _pil_lanczos_x2(final_img); upscaled = True
            except Exception:
                upscaled = False

        # Construct and return final response payload mapping
        return {
            "image_b64": _to_b64(final_img),
            "meta": {
                "model": (req.model or "sdxl").lower(),
                "width": final_img.size[0], "height": final_img.size[1],
                "steps": int(req.steps), "guidance": float(req.guidance),
                "seed": None if req.seed is None else int(req.seed) + int(pick),
                "rerank_index": int(pick), "refined": bool(refined), "upscaled": bool(upscaled),
            },
        }
