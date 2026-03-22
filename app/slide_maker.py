# app/slide_maker.py

from __future__ import annotations
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pathlib import Path
from typing import List, Dict

def _add_title_content_slide(prs, title_text: str, bullets: List[str], use_masters: bool):
    """
    Creates a standard 'Title and Content' slide and populates it with bullets.
    Attempts to match layout names from the master template, falling back to absolute indices if not found.
    """
    layout = None
    if use_masters:
        # Scan through template layouts to find the appropriate content slide
        for l in prs.slide_layouts:
            if l.name.lower() in ("title and content", "title and content layout", "title slide"):
                layout = l; break
                
    # Fallback to layout index 5 (usually 'Title and Content' in default PPTX)
    slide = prs.slides.add_slide(layout if layout else prs.slide_layouts[5]) 
    
    # Render Title
    title = slide.shapes.title
    if title is None:
        # Create manual bounding box if template lacks a title placeholder
        title = slide.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(10), Inches(1)).text_frame
    else:
        title = title.text_frame
        
    title.clear(); p = title.paragraphs[0]; p.text = title_text; p.font.size = Pt(36)

    # Render Bullets Content
    body = None
    for ph in slide.placeholders:
        if "content" in ph.name.lower():
            body = ph.text_frame; break
            
    if body is None:
        # Create manual bounding box if template lacks a body placeholder
        body = slide.shapes.add_textbox(Inches(0.9), Inches(1.7), Inches(10.4), Inches(4.5)).text_frame
        
    body.clear()
    for b in bullets:
        p = body.add_paragraph() if body.text else body.paragraphs[0]
        p.text = b
        p.level = 0
        p.font.size = Pt(20)

    return slide

def _add_title_only_slide(prs, title_text: str):
    """
    Creates the opening cover slide with just the presentation topic.
    """
    layout = None
    for l in prs.slide_layouts:
        if l.name.lower() in ("title slide", "title only"):
            layout = l; break
            
    # Fallback to layout index 0 (usually 'Title Slide')
    slide = prs.slides.add_slide(layout if layout else prs.slide_layouts[0])
    
    # Safely apply the main title
    title = slide.shapes.title
    if title is None:
        tf = slide.shapes.add_textbox(Inches(0.7), Inches(0.8), Inches(10), Inches(1.2)).text_frame
    else:
        tf = title.text_frame
        
    tf.clear(); p = tf.paragraphs[0]; p.text = title_text; p.font.size = Pt(44)
    return slide

def _add_full_image(slide, image_path: Path):
    """
    Inserts an image into the slide with a near full-bleed width configuration.
    """
    slide.shapes.add_picture(str(image_path), Inches(0.3), Inches(1.5), width=Inches(12.4))

def build_pptx(*, topic: str, outline: dict, per_slide: List[Dict], image_paths: List[Path],
               pptx_path: Path, template_path: str | None = None, use_masters: bool = True):
    """
    Orchestrates the creation of the PowerPoint file structure.
    Iterates over the generated outline, adding text, attaching images, 
    and inserting reference citations into the presenter notes.
    """
    # Initialize presentation with optional master template
    prs = Presentation(template_path) if template_path else Presentation()

    # Step 1: Create presentation cover
    _add_title_only_slide(prs, topic)

    # Step 2: Iterate through sections and generate core slides
    for i, sec in enumerate(outline["sections"]):
        info = per_slide[i]
        
        # Add slide text content
        slide = _add_title_content_slide(prs, info["title"], info["bullets"], use_masters=use_masters)
        
        # Insert generated or stock image if available for this index
        if i < len(image_paths) and image_paths[i]:
            _add_full_image(slide, image_paths[i])
            
        # Append retrieved source URLs into the PowerPoint Presenter Notes section
        try:
            notes = slide.notes_slide.notes_text_frame
        except Exception:
            notes = slide.notes_slide.notes_text_frame  # Ensures the notes slide object is created
            
        src_lines = []
        for s in info.get("sources", []):
            src_lines.append(f'[{s["id"]}] {s.get("url","")}')
            
        if src_lines:
            notes.text = "Sources:\n" + "\n".join(src_lines)

    # Finalize and write the presentation file to disk
    prs.save(str(pptx_path))
