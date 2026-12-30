#!/usr/bin/env python3
"""Generate 3D black/white + green-glimpse MONO FUTURIST art for the Marlin article."""
import subprocess, sys
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
PHOTOS = HERE / "photos"; PHOTOS.mkdir(exist_ok=True)
MAKE = Path.home() / "image-studio" / "make_qwen.py"

ACCENT = (", black and white monochrome base with exactly one small vivid emerald green (#16C47F) accent: "
          "a single glowing emerald green edge or one small emerald green geometric solid, everything else pure black, white and silver")
BASE = (", high-end 3D render, sculptural three-dimensional geometric and mathematical forms, glossy black obsidian "
        "and matte white ceramic volumes, brushed steel, dramatic soft studio lighting, shallow depth of field, "
        "soft out-of-focus blur, faint dot matrix grid in the dark background, pure black background, generous "
        "negative space, very few elements, minimal, futuristic, high contrast, clean, no text, no letters, "
        "no numbers, no watermark, no people")
LEFT = ", all forms concentrated on the right half of the frame, the left half left as clean empty black"

SPECS = [
    ("hero_marlin", 6411,
     "a compact three-dimensional loop of eight matte white ceramic slabs circling a dense obsidian core with four small pearl-like white memory slots arranged beside it, one thin glowing emerald green edge along the loop and one tiny green cube orbiting the core" + LEFT + ACCENT + BASE),
    ("recurrent_kv", 6412,
     "a three-dimensional cluster of small black glass beads representing embeddings, four white ceramic slots standing in a row behind them connected by fine steel threads, one slot glowing emerald green, a soft luminous beam selecting a top-k subset of beads" + LEFT + ACCENT + BASE),
    ("speed_4b", 6413,
     "a small dense black obsidian sphere breaking forward through a thin white ceramic ring, a narrow emerald green motion needle trailing behind it, a much larger slow steel sphere far behind in soft blur" + LEFT + ACCENT + BASE),
    ("context_ladder", 6414,
     "a three-dimensional staircase of six tall black glass slabs rising from left to right, the top slab edge glowing emerald green, one small white ceramic sphere hovering above the steps, thin white hairline rails" + LEFT + ACCENT + BASE),
    ("codebench", 6415,
     "a three-dimensional lattice of forty-six small white and black ceramic cubes arranged like a wall of code blocks, four cubes glowing emerald green, a narrow floating glass ruler across the front" + LEFT + ACCENT + BASE),
    ("agentic_tools", 6416,
     "a white ceramic hub sphere with six slender articulated rectangular arms ending in faceted lens-prisms and small metallic tool heads, one arm glowing emerald green, dark glass brackets" + LEFT + ACCENT + BASE),
    ("budget_dial", 6417,
     "a three-dimensional circular dial made of tiny stacked obsidian and white ceramic tiles, a narrow glowing emerald green wedge marking a bounded segment, one white ceramic marker hovering over the dial" + LEFT + ACCENT + BASE),
    ("limits", 6418,
     "a three-dimensional wall of stacked white and black cubes with a narrow vertical glowing emerald green gap and one small green cube sliding out of the gap, deep shadow and soft blur" + LEFT + ACCENT + BASE),
]

def main():
    only = set(sys.argv[1:])
    for name, seed, prompt in SPECS:
        if only and name not in only: continue
        dest = PHOTOS / f"{name}.jpg"
        if dest.exists():
            print("skip", dest.name, flush=True); continue
        cmd = [sys.executable, str(MAKE), prompt, "--width", "1568", "--turbo", "--seed", str(seed)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL", name, r.stderr[-600:], flush=True); continue
        out = None
        for line in r.stdout.splitlines():
            if line.startswith("/") and "qwen21_" in line:
                out = Path(line.split()[0])
        if not out or not out.is_file():
            print("NO OUTPUT", name, r.stdout[-400:], r.stderr[-400:], flush=True); continue
        Image.open(out).convert("RGB").save(dest, quality=93)
        print("ok", dest.name, r.stdout.strip().splitlines()[-1], flush=True)

if __name__ == "__main__":
    main()
