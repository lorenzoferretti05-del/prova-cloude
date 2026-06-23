#!/usr/bin/env python3
"""
Immersive studio walkthrough video generator.

Simulates a realistic human walk through the studio using still photos as
stages. Each photo is animated with an eased forward "dolly" (zoom) and pan,
overlaid with a procedural walking gait (head bob, lateral sway, breathing
scale and a touch of roll). Rooms are joined with crossfades to read as
stepping from one space into the next.

No external services are used: frames are synthesised with Pillow/numpy and
encoded with the ffmpeg binary bundled by imageio-ffmpeg.
"""

import math
import numpy as np
from PIL import Image
import imageio.v2 as imageio

UP = "/root/.claude/uploads/817d64ee-53bc-5943-8066-a2396c89b5c8"
ENTRANCE = f"{UP}/d817058d-Screenshot_20260623_alle_13.16.59.png"
MEETING  = f"{UP}/25d576d0-unnamed2.jpg"
OFFICE   = f"{UP}/59a77a45-unnamed.jpg"
OUT      = "/home/user/prova-cloude/studio_walkthrough.mp4"

FPS = 30
OW, OH = 720, 1280            # output resolution (9:16)
SCALE = 1.6                   # base canvas is larger than output -> room to pan/bob
CW, CH = int(OW * SCALE), int(OH * SCALE)
ASPECT = OH / OW             # window height = width * ASPECT
CROSSFADE = 14               # frames blended between scenes


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def cover(path):
    """Resize+crop an image to fill the CWxCH base canvas (cover)."""
    im = Image.open(path).convert("RGB")
    iw, ih = im.size
    s = max(CW / iw, CH / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    im = im.resize((nw, nh), Image.LANCZOS)
    left = (nw - CW) // 2
    top = (nh - CH) // 2
    return im.crop((left, top, left + CW, top + CH))


def render_window(base, cx, cy, w, roll):
    """Crop a window centred at (cx,cy) of width w (height w*ASPECT) from the
    base canvas, apply a small roll, and resize to output."""
    h = w * ASPECT
    pad = 1.10                       # extra margin so roll never shows corners
    pw, ph = w * pad, h * pad
    # keep the padded window inside the canvas
    cx = min(max(cx, pw / 2), CW - pw / 2)
    cy = min(max(cy, ph / 2), CH - ph / 2)
    box = (cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2)
    crop = base.resize((int(round(pw)), int(round(ph))),
                       Image.LANCZOS, box=box)
    if abs(roll) > 0.01:
        crop = crop.rotate(roll, resample=Image.BICUBIC, expand=False)
    # center-crop away the padding, then scale to output
    iw, ih = crop.size
    l = (iw - iw / pad) / 2
    t = (ih - ih / pad) / 2
    crop = crop.crop((int(l), int(t), int(iw - l), int(ih - t)))
    crop = crop.resize((OW, OH), Image.LANCZOS)
    return np.asarray(crop, dtype=np.uint8)


def gait(t, energy):
    """Procedural walking offsets at time t (s). energy 0..1 scales motion
    (0 = standing, 1 = walking) so starts/stops feel natural."""
    cad = 1.9                                   # steps per second
    bob = 9.0 * energy * math.sin(2 * math.pi * cad * t)          # vertical
    sway = 7.0 * energy * math.sin(math.pi * cad * t + 0.4)       # lateral
    roll = 0.55 * energy * math.sin(math.pi * cad * t)            # head roll
    breathe = 1.0 + 0.012 * energy * math.sin(2 * math.pi * cad * t)
    return sway, bob, roll, breathe


def scene_frames(base, kf, dur, t0):
    """Generate frames for one scene.
    kf: dict with start/end center fractions and window-width fractions.
    Eased progress drives a dolly+pan; gait energy follows the speed so the
    walk accelerates from rest and settles at the end."""
    n = int(dur * FPS)
    cx0, cy0 = kf["c0"][0] * CW, kf["c0"][1] * CH
    cx1, cy1 = kf["c1"][0] * CW, kf["c1"][1] * CH
    w0, w1 = kf["w0"] * OW, kf["w1"] * OW
    frames = []
    prev_p = 0.0
    for i in range(n):
        u = i / max(1, n - 1)
        p = smoothstep(u)
        # gait energy proportional to instantaneous forward speed (eased)
        speed = (p - prev_p) * FPS if i else 0.0
        prev_p = p
        energy = min(1.0, speed / 1.4)
        # ease energy up at the very start so we "begin walking"
        energy *= smoothstep(min(1.0, u * 4))
        t = t0 + i / FPS
        sway, bob, roll, breathe = gait(t, energy)
        cx = cx0 + (cx1 - cx0) * p + sway
        cy = cy0 + (cy1 - cy0) * p + bob
        w = (w0 + (w1 - w0) * p) * breathe
        frames.append(render_window(base, cx, cy, w, roll))
    return frames


def main():
    print("Loading & preparing stages...")
    e_base = cover(ENTRANCE)
    m_base = cover(MEETING)
    o_base = cover(OFFICE)

    scenes = [
        # Entrance: approach the front door and step inside (dolly in to the
        # bright open doorway).
        (e_base, dict(c0=(0.50, 0.46), c1=(0.52, 0.42), w0=1.00, w1=0.42), 4.2),
        # Meeting room: enter and look across the room toward the round table.
        (m_base, dict(c0=(0.40, 0.40), c1=(0.55, 0.60), w0=0.95, w1=0.62), 5.2),
        # Office: walk in and approach the desk with the blue lamp.
        (o_base, dict(c0=(0.45, 0.42), c1=(0.55, 0.58), w0=0.98, w1=0.60), 5.0),
    ]

    writer = imageio.get_writer(
        OUT, fps=FPS, codec="libx264", quality=8,
        macro_block_size=None, ffmpeg_log_level="error",
        output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )

    prev_tail = None
    t0 = 0.0
    for idx, (base, kf, dur) in enumerate(scenes):
        print(f"Rendering scene {idx + 1}/{len(scenes)} ({dur:.1f}s)...")
        frames = scene_frames(base, kf, dur, t0)
        t0 += dur
        cf = CROSSFADE if prev_tail is not None else 0
        # crossfade the head of this scene with the held tail of the previous
        for j in range(cf):
            a = j / cf
            blended = (prev_tail[j].astype(np.float32) * (1 - a) +
                       frames[j].astype(np.float32) * a).astype(np.uint8)
            writer.append_data(blended)
        # write the middle, hold the last CROSSFADE frames for the next blend
        body_end = len(frames) - CROSSFADE
        for j in range(cf, body_end):
            writer.append_data(frames[j])
        prev_tail = frames[body_end:]

    for f in prev_tail:                 # flush the final tail
        writer.append_data(f)
    writer.close()
    print("Done ->", OUT)


if __name__ == "__main__":
    main()
