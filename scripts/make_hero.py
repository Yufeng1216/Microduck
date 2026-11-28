"""Compose the README cover (assets/hero.webp) from a rendered duck cut-out.

    python scripts/make_hero.py DUCK_RGBA.png assets/hero.webp

DUCK_RGBA.png comes from `render_motion.py still` (transparent background). Fonts are
Windows' Segoe UI; on other systems pass font paths through the FONT_* variables below.
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 2000, 750
FONT_DIR = Path("C:/Windows/Fonts")
FONT_BOLD = FONT_DIR / "segoeuib.ttf"
FONT_SEMI = FONT_DIR / "seguisb.ttf"
FONT_REG = FONT_DIR / "segoeui.ttf"
INK, BLUE, GREY = (15, 23, 42), (37, 99, 235), (100, 116, 139)


def spaced(draw, xy, text, font, fill, spacing):
  x, y = xy
  for ch in text:
    draw.text((x, y), ch, font=font, fill=fill)
    x += draw.textlength(ch, font=font) + spacing


def main() -> None:
  duck_path, out = Path(sys.argv[1]), Path(sys.argv[2])

  # Background: soft vertical gradient + faint grid, rounded corners.
  bg = Image.new("RGBA", (W, H))
  top, bottom = (238, 243, 250), (246, 248, 252)
  for y in range(H):
    t = y / (H - 1)
    ImageDraw.Draw(bg).line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)) + (255,))
  grid = ImageDraw.Draw(bg)
  for x in range(0, W, 40):
    grid.line([(x, 0), (x, H)], fill=(220, 228, 240, 255))
  for y in range(0, H, 40):
    grid.line([(0, y), (W, y)], fill=(220, 228, 240, 255))
  veil = Image.new("RGBA", (W, H), (244, 247, 251, 150))
  bg = Image.alpha_composite(bg, veil)

  # Right: dashed circle with a lighter fill.
  cx, cy, r = 1610, 385, 345
  circle = Image.new("RGBA", (W, H), (0, 0, 0, 0))
  cd = ImageDraw.Draw(circle)
  cd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 252, 255, 235))
  import math

  for k in range(0, 360, 4):
    a0, a1 = math.radians(k), math.radians(k + 2)
    cd.line([(cx + r * math.cos(a0), cy + r * math.sin(a0)), (cx + r * math.cos(a1), cy + r * math.sin(a1))], fill=(170, 182, 200, 255), width=3)
  bg = Image.alpha_composite(bg, circle)

  # Duck: crop to its outline, scale, stand it on a ground line with a soft shadow.
  duck = Image.open(duck_path).convert("RGBA")
  duck = duck.crop(duck.split()[3].getbbox())
  scale = 515 / duck.height
  duck = duck.resize((int(duck.width * scale), int(duck.height * scale)), Image.LANCZOS)
  ground = cy + 255
  shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
  ImageDraw.Draw(shadow).ellipse([cx - 190, ground - 22, cx + 190, ground + 22], fill=(30, 41, 59, 60))
  bg = Image.alpha_composite(bg, shadow.filter(ImageFilter.GaussianBlur(14)))
  ImageDraw.Draw(bg).line([(cx - 300, ground + 2), (cx + 300, ground + 2)], fill=(203, 213, 225, 255), width=3)
  bg.alpha_composite(duck, (cx - duck.width // 2, ground - duck.height + 6))

  # Left: tagline, title, subtitle.
  d = ImageDraw.Draw(bg)
  spaced(d, (122, 238), "REINFORCEMENT LEARNING · MJLAB · MICRODUCK", ImageFont.truetype(str(FONT_SEMI), 28), BLUE, 7)
  title = ImageFont.truetype(str(FONT_BOLD), 112)
  d.text((114, 288), "Microduck", font=title, fill=INK)
  d.text((114, 410), "PPO vs SuperMimic", font=title, fill=BLUE)
  d.text((122, 560), "Model-free RL vs a differentiable world model, on BAM servo models", font=ImageFont.truetype(str(FONT_REG), 32), fill=GREY)

  # Rounded corners.
  mask = Image.new("L", (W, H), 0)
  ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=28, fill=255)
  bg.putalpha(mask)
  out.parent.mkdir(parents=True, exist_ok=True)
  bg.save(out, quality=92)
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
