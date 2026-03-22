# app/generator.py
from __future__ import annotations
from urllib.parse import quote

def generate_outline(topic: str, num_sections: int = 4, bullets_per_section: int = 4):
    """
    Creates a deterministic base outline for the slide deck.
    Note: Actual bullet content is synthesized dynamically via the RAG pipeline later.
    """
    sections = []
    # Standard corporate presentation structure sequence
    base = [
        "Introduction",
        "Current Landscape",
        "Key Challenges",
        "Strategies & Solutions",
        "Case Examples",
        "Roadmap / Next Steps",
        "Conclusion"
    ]
    
    # Iterate and assign sections cyclically based on the requested count
    for i in range(num_sections):
        sections.append(base[i % len(base)])
        
    return {"topic": topic, "sections": sections, "bullets_per_section": bullets_per_section}

def section_prompts(topic: str, outline: dict) -> list[str]:
    """
    Generates preliminary baseline prompts for AI image generation 
    based on the overarching topic and section titles.
    """
    prompts = []
    for title in outline["sections"]:
        # Append stylistic keywords to ensure professional output composition
        prompts.append(f"{topic}, {title.lower()}, professional editorial photo, 16:9, no text, minimal, documentary")
    return prompts

def negative_preset() -> str:
    """Returns the standard negative prompt string to avoid artifacts in generation."""
    return "text, watermark, logo, captions, words, letters, lowres, artifacts, deformed, extra limbs, bad composition"

def image_search_terms(topic: str, outline: dict) -> list[str]:
    """Formats search queries for fetching stock images when AI generation is bypassed."""
    terms = []
    for title in outline["sections"]:
        terms.append(f"{topic} {title}")
    return terms
