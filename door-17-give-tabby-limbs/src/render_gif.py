#!/usr/bin/env python3
"""Render Door 17's side-by-side control GIF from the live cache.

Left  : Unadapted dry-trained MLP slipping on icy gusts.
Right : TabPFN-4 few-shot adapted controller + live calibrated P_fall warning
        gauge (gate threshold 0.55, recovery crouch for 0.5 s on trigger).

The GIF is replayed from the exact actions stored in results/live_cache.npz by
re-stepping MuJoCo Ant-v5 (or the deterministic planar-quadruped fallback when
MuJoCo rendering is unavailable on a headless CI).

Output: results/tabby_quadruped_control.gif (~7 s, < 8 MB).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from live_client import LIVE_CACHE_NAME, load_live_cache, load_live_cache_meta  # noqa: E402
from sim_env import CONTROL_DT, SimEnv  # noqa: E402

GATE_THRESHOLD = 0.55
MAX_STEPS = 100

CANVAS_W = 960
CANVAS_H = 600
PANEL_W = 438
PANEL_H = 282
LEFT_X = 22
RIGHT_X = 500
PANEL_Y = 104
LOWER_Y = 430
LOWER_H = 148

BG = (4, 8, 12)
PANEL = (10, 18, 24)
PANEL2 = (14, 24, 32)
BORDER = (22, 36, 46)
TEXT = (200, 214, 220)
MUTED = (90, 114, 128)
CYAN = (0, 229, 255)
GREEN = (0, 255, 187)
RED = (255, 0, 85)
GOLD = (212, 175, 55)
VIOLET = (139, 92, 246)
AMBER = (245, 158, 11)


def _font(size: int, bold: bool = False) -> Any:
    candidates = []
    if bold:
        candidates += [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    candidates += [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, int(size))
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


def _text_w(draw: ImageDraw.ImageDraw, text: str, font: Any) -> float:
    try:
        return float(draw.textlength(text, font=font))
    except Exception:
        bbox = draw.textbbox((0, 0), text, font=font)
        return float(bbox[2] - bbox[0])


def _paste_rgb(canvas: Image.Image, frame: np.ndarray, x: int, y: int) -> None:
    img = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    if img.size != (PANEL_W, PANEL_H):
        img = img.resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)
    canvas.paste(img, (x, y))


def _replay_frames(
    scenario: str,
    seed: int,
    actions: np.ndarray,
    n_frames: int,
    width: int,
    height: int,
    backend: str,
) -> List[np.ndarray]:
    env = SimEnv(scenario, backend=backend, max_steps=MAX_STEPS)
    frames: List[np.ndarray] = []
    try:
        env.reset(int(seed))
        frames.append(env.render_rgb(width, height))
        for action in np.asarray(actions, dtype=float):
            if getattr(env, "_done", False):
                break
            env.step(action)
            frames.append(env.render_rgb(width, height))
    finally:
        env.close()
    if not frames:
        frames = [np.zeros((height, width, 3), dtype=np.uint8)]
    last = frames[-1]
    while len(frames) < n_frames:
        frames.append(last.copy())
    return frames[:n_frames]


def _build_base(meta: Dict[str, Any]) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), BG)
    draw = ImageDraw.Draw(canvas)
    f_title = _font(21, bold=True)
    f_sub = _font(10)
    f_brand = _font(9, bold=True)
    f_head = _font(11, bold=True)
    f_small = _font(9)
    f_box_head = _font(9, bold=True)
    # Header
    draw.rectangle([22, 16, 24, 54], fill=CYAN)
    draw.text((34, 15), "DOOR 17 · GIVE TABBY LIMBS — ICE CONTROL LOOP", font=f_title, fill=TEXT)
    draw.text(
        (34, 43),
        "MuJoCo Ant-v5 replay · 20 Hz · unadapted MLP on ice vs TabPFN-4 few-shot + live 0.5 s fall-warning gate",
        font=f_sub,
        fill=MUTED,
    )
    brand = "KRUPP CAPITAL · ADVENT OF TABPFN-4"
    draw.text((CANVAS_W - 22 - _text_w(draw, brand, f_brand), 20), brand, font=f_brand, fill=MUTED)
    draw.line([(22, 64), (CANVAS_W - 22, 64)], fill=BORDER, width=1)

    # Panel headings
    draw.text((LEFT_X, 78), "UNADAPTED MLP · DRY-TRAINED", font=f_head, fill=RED)
    left_tag = "SLIP ON ICE"
    draw.text((LEFT_X + PANEL_W - _text_w(draw, left_tag, f_small), 80), left_tag, font=f_small, fill=RED)
    draw.text((RIGHT_X, 78), "TABPFN-4 FEW-SHOT · ADAPTED", font=f_head, fill=CYAN)
    right_tag = "LIVE P_FALL GATE"
    draw.text((RIGHT_X + PANEL_W - _text_w(draw, right_tag, f_small), 80), right_tag, font=f_small, fill=CYAN)

    # Panel frames / placeholders
    draw.rounded_rectangle(
        [LEFT_X - 2, PANEL_Y - 2, LEFT_X + PANEL_W + 2, PANEL_Y + PANEL_H + 2],
        radius=4,
        fill=PANEL,
        outline=BORDER,
        width=1,
    )
    draw.rounded_rectangle(
        [RIGHT_X - 2, PANEL_Y - 2, RIGHT_X + PANEL_W + 2, PANEL_Y + PANEL_H + 2],
        radius=4,
        fill=PANEL,
        outline=BORDER,
        width=1,
    )

    # Lower info cards
    for x, accent in ((LEFT_X, RED), (RIGHT_X, CYAN)):
        draw.rounded_rectangle(
            [x, LOWER_Y, x + PANEL_W, LOWER_Y + LOWER_H],
            radius=5,
            fill=PANEL,
            outline=BORDER,
            width=1,
        )
        draw.rectangle([x, LOWER_Y, x + 3, LOWER_Y + LOWER_H], fill=accent)
    draw.text((LEFT_X + 14, LOWER_Y + 11), "UNADAPTED POLICY OUTCOME", font=f_box_head, fill=MUTED)
    draw.text((RIGHT_X + 14, LOWER_Y + 11), "LIVE FALL-WARNING GATE · ISOTONIC CALIBRATED", font=f_box_head, fill=MUTED)

    # Footer provenance
    episode_id = str(meta.get("selected_gif_episode", "test episode"))
    scene = str(meta.get("selected_gif_scenario", "icy_gust_perturbation"))
    verified = bool(meta.get("verified_live"))
    fits = meta.get("live_fit_calls")
    predicts = meta.get("live_predict_calls")
    label = "Verified live cache" if verified else "Live cache"
    counts = ""
    if verified and fits is not None and predicts is not None:
        counts = " · %d fits / %d predicts" % (int(fits), int(predicts))
    footer = (
        "%s: results/%s · %s · scenario %s%s · source: metrics.json"
        % (label, LIVE_CACHE_NAME, episode_id, scene, counts)
    )
    draw.text((22, CANVAS_H - 16), footer, font=f_small, fill=MUTED)
    return canvas


def _draw_gate_panel(
    draw: ImageDraw.ImageDraw,
    p_fall: float,
    crouch: bool,
    triggered: bool,
    trigger_count: int,
) -> None:
    x0 = RIGHT_X + 14
    f_big = _font(25, bold=True)
    f_val = _font(11, bold=True)
    f_small = _font(9)
    color = AMBER if crouch else CYAN
    draw.text((x0, LOWER_Y + 30), "P_fall = %.3f" % float(p_fall), font=f_big, fill=color)
    # Threshold status at right of P_fall label.
    status_txt = "ABOVE 0.55 · TRIGGER" if triggered else ("CROUCH ACTIVE" if crouch else "BELOW 0.55")
    draw.text(
        (RIGHT_X + PANEL_W - 14 - _text_w(draw, status_txt, f_val), LOWER_Y + 42),
        status_txt,
        font=f_val,
        fill=AMBER if (crouch or triggered) else MUTED,
    )
    # Gauge bar.
    bar_x0 = x0
    bar_x1 = RIGHT_X + PANEL_W - 14
    bar_y0 = LOWER_Y + 66
    bar_h = 18
    bar_w = bar_x1 - bar_x0
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y0 + bar_h], radius=3, fill=PANEL2, outline=BORDER, width=1)
    p = float(np.clip(p_fall, 0.0, 1.0))
    fill_w = int(round(bar_w * p))
    if fill_w > 0:
        fill_color = AMBER if (crouch or triggered) else CYAN
        draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y0 + bar_h], radius=3, fill=fill_color)
    # Gold dashed threshold at 0.55.
    tx = bar_x0 + int(round(bar_w * GATE_THRESHOLD))
    for yy in range(bar_y0 - 3, bar_y0 + bar_h + 4, 4):
        draw.line([(tx, yy), (tx, min(yy + 2, bar_y0 + bar_h + 3))], fill=GOLD, width=2)
    gate_label = "GATE 0.55"
    draw.text((tx - _text_w(draw, gate_label, f_small) / 2, bar_y0 - 15), gate_label, font=f_small, fill=GOLD)
    # Axis ticks.
    draw.text((bar_x0, bar_y0 + bar_h + 3), "0.0", font=f_small, fill=MUTED)
    mid = "0.50"
    draw.text((bar_x0 + bar_w / 2 - _text_w(draw, mid, f_small) / 2, bar_y0 + bar_h + 3), mid, font=f_small, fill=MUTED)
    one = "1.0"
    draw.text((bar_x1 - _text_w(draw, one, f_small), bar_y0 + bar_h + 3), one, font=f_small, fill=MUTED)
    # Action / trigger summary.
    action_txt = "ACTION: RECOVERY CROUCH (0.5 s)" if crouch else "ACTION: TABPFN-4 FEW-SHOT GAIT"
    draw.text((x0, LOWER_Y + 116), action_txt, font=f_val, fill=AMBER if crouch else GREEN)
    trig_txt = "triggers: %d" % int(trigger_count)
    draw.text(
        (RIGHT_X + PANEL_W - 14 - _text_w(draw, trig_txt, f_small), LOWER_Y + 117),
        trig_txt,
        font=f_small,
        fill=MUTED,
    )


def _draw_left_panel(
    draw: ImageDraw.ImageDraw,
    steps: int,
    fell: bool,
    fall_step: int,
    reward: float,
    reward_now: float,
    frame_index: int,
    reward_steps: np.ndarray,
    episode_id: str,
    seed: int,
) -> None:
    x0 = LEFT_X + 14
    f_big = _font(23, bold=True)
    f_val = _font(11, bold=True)
    f_small = _font(9)
    fallen_now = bool(fell and frame_index >= int(fall_step))
    if fallen_now:
        headline = "FELL AT STEP %d / %d" % (int(fall_step), MAX_STEPS)
        color = RED
        detail = "Reward %.1f  ·  %.2f s completed" % (float(reward), int(fall_step) * CONTROL_DT)
    elif (not fell) and frame_index >= int(steps) - 1:
        headline = "SURVIVED %d / %d STEPS" % (int(steps), MAX_STEPS)
        color = GREEN
        detail = "Reward %.1f  ·  %.2f s completed" % (float(reward), int(steps) * CONTROL_DT)
    else:
        shown = min(int(frame_index), MAX_STEPS)
        headline = "ALIVE · STEP %d / %d" % (shown, MAX_STEPS)
        color = GREEN
        detail = "Reward %.1f so far  ·  %.2f s elapsed" % (float(reward_now), shown * CONTROL_DT)
    draw.text((x0, LOWER_Y + 31), headline, font=f_big, fill=color)
    draw.text((x0, LOWER_Y + 72), detail, font=f_val, fill=TEXT)
    draw.text((x0, LOWER_Y + 94), "Episode %s  ·  seed %d" % (episode_id, int(seed)), font=f_small, fill=MUTED)
    draw.text((x0, LOWER_Y + 112), "Slip on low-friction ice (friction 0.25, +25%% parcel, lateral gusts)", font=f_small, fill=MUTED)


def render_control_gif(
    cache_dir: Optional[Path] = None,
    out_path: Optional[Path] = None,
    frame_ms: int = 70,
    n_frames: int = 100,
    colors: int = 128,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Render the side-by-side control GIF from the live cache."""
    directory = Path(cache_dir) if cache_dir is not None else DOOR_DIR / "results"
    target = Path(out_path) if out_path is not None else directory / "tabby_quadruped_control.gif"
    cache = load_live_cache(directory)
    meta = load_live_cache_meta(directory)
    if "gif_adapted_actions" not in cache or "gif_unadapted_actions" not in cache:
        raise RuntimeError("live cache has no gif trajectories; run control_loop.py --live first")

    scenario = str(cache["gif_scenario"][0])
    seed = int(cache["gif_seed"][0])
    episode_id = str(cache["gif_episode_id"][0])
    actions_u = np.asarray(cache["gif_unadapted_actions"], dtype=float)
    actions_a = np.asarray(cache["gif_adapted_actions"], dtype=float)
    u_steps = int(cache["gif_unadapted_steps"][0])
    a_steps = int(cache["gif_adapted_steps"][0])
    u_fell = bool(cache["gif_unadapted_fell"][0])
    a_fell = bool(cache["gif_adapted_fell"][0])
    u_reward = float(cache["gif_unadapted_reward"][0])
    a_reward = float(cache["gif_adapted_reward"][0])
    u_reward_steps = np.asarray(
        cache.get("gif_unadapted_reward_steps", np.full(max(u_steps, 1), u_reward)), dtype=float
    )
    a_reward_steps = np.asarray(
        cache.get("gif_adapted_reward_steps", np.full(max(a_steps, 1), a_reward)), dtype=float
    )
    pfall = np.asarray(cache.get("gif_pfall_steps", np.zeros(a_steps)), dtype=float)
    crouch_steps = np.asarray(
        cache.get("gif_gate_crouch_steps", np.zeros(a_steps, dtype=bool)), dtype=bool
    )
    trigger_steps = np.asarray(
        cache.get("gif_gate_trigger_steps", np.zeros(a_steps, dtype=bool)), dtype=bool
    )
    if pfall.size == 0:
        pfall = np.zeros(max(a_steps, 1), dtype=float)

    frames_left = _replay_frames(
        scenario, seed, actions_u, int(n_frames), PANEL_W, PANEL_H, backend
    )
    frames_right = _replay_frames(
        scenario, seed, actions_a, int(n_frames), PANEL_W, PANEL_H, backend
    )

    base = _build_base(meta)
    f_status = _font(10)
    f_status_b = _font(10, bold=True)
    f_fall = _font(15, bold=True)
    composed: List[Image.Image] = []
    for i in range(int(n_frames)):
        img = base.copy()
        draw = ImageDraw.Draw(img)
        _paste_rgb(img, frames_left[i], LEFT_X, PANEL_Y)
        _paste_rgb(img, frames_right[i], RIGHT_X, PANEL_Y)
        draw.rectangle([LEFT_X, PANEL_Y, LEFT_X + PANEL_W, PANEL_Y + PANEL_H], outline=BORDER)
        draw.rectangle([RIGHT_X, PANEL_Y, RIGHT_X + PANEL_W, PANEL_Y + PANEL_H], outline=BORDER)

        # Left replay status.
        if u_fell and i >= u_steps:
            draw.rectangle([LEFT_X, PANEL_Y + PANEL_H - 42, LEFT_X + PANEL_W, PANEL_Y + PANEL_H], fill=(90, 0, 28))
            txt = "FELL · SLIP ON ICE · STEP %d" % u_steps
            draw.text(
                (LEFT_X + PANEL_W / 2 - _text_w(draw, txt, f_fall) / 2, PANEL_Y + PANEL_H - 32),
                txt,
                font=f_fall,
                fill=(255, 225, 232),
            )
            left_status = "FELL · %.2f s survival · reward %.1f" % (u_steps * CONTROL_DT, u_reward)
            left_color = RED
        else:
            left_status = "t = %.2f s · alive · reward %.1f" % (i * CONTROL_DT, u_reward)
            left_color = MUTED
        draw.text((LEFT_X, PANEL_Y + PANEL_H + 8), left_status, font=f_status, fill=left_color)

        # Right replay status + gate state.
        idx_a = min(i, max(a_steps - 1, 0))
        p_now = float(pfall[min(i, len(pfall) - 1)])
        crouch_now = bool(crouch_steps[idx_a]) if crouch_steps.size else False
        trig_now = bool(trigger_steps[idx_a]) if trigger_steps.size else False
        triggers_so_far = int(trigger_steps[: idx_a + 1].sum()) if trigger_steps.size else 0
        if a_fell and i >= a_steps:
            draw.rectangle([RIGHT_X, PANEL_Y + PANEL_H - 42, RIGHT_X + PANEL_W, PANEL_Y + PANEL_H], fill=(70, 0, 24))
            txt = "FELL · STEP %d" % a_steps
            draw.text(
                (RIGHT_X + PANEL_W / 2 - _text_w(draw, txt, f_fall) / 2, PANEL_Y + PANEL_H - 32),
                txt,
                font=f_fall,
                fill=(255, 225, 232),
            )
        if crouch_now:
            draw.rectangle([RIGHT_X, PANEL_Y, RIGHT_X + PANEL_W, PANEL_Y + PANEL_H], outline=AMBER, width=2)
        a_reward_now = float(a_reward_steps[min(max(i - 1, 0), len(a_reward_steps) - 1)]) if a_reward_steps.size else a_reward
        right_status = "t = %.2f s · P_fall %.3f · %s · reward %.1f" % (
            i * CONTROL_DT,
            p_now,
            "CROUCH" if crouch_now else "GAIT",
            a_reward_now,
        )
        draw.text((RIGHT_X, PANEL_Y + PANEL_H + 8), right_status, font=f_status_b, fill=AMBER if crouch_now else CYAN)

        u_reward_now = float(u_reward_steps[min(max(i - 1, 0), len(u_reward_steps) - 1)]) if u_reward_steps.size else u_reward
        _draw_left_panel(
            draw,
            steps=u_steps,
            fell=u_fell,
            fall_step=u_steps,
            reward=u_reward,
            reward_now=u_reward_now,
            frame_index=i,
            reward_steps=u_reward_steps,
            episode_id=episode_id,
            seed=seed,
        )
        _draw_gate_panel(draw, p_now, crouch_now, trig_now, triggers_so_far)
        composed.append(img)

    # Shared 128-colour palette for compact, flicker-free GIF output.
    palette_sheet = Image.new("RGB", (CANVAS_W, CANVAS_H * 3))
    for k, idx in enumerate((0, len(composed) // 2, len(composed) - 1)):
        palette_sheet.paste(composed[idx], (0, k * CANVAS_H))
    palette = palette_sheet.quantize(
        colors=int(colors), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    pal_frames = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in composed
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    pal_frames[0].save(
        tmp,
        format="GIF",
        save_all=True,
        append_images=pal_frames[1:],
        duration=int(frame_ms),
        loop=0,
        optimize=True,
        disposal=2,
    )
    tmp.replace(target)
    size_bytes = target.stat().st_size
    duration_ms = int(n_frames) * int(frame_ms)
    return {
        "path": str(target),
        "frames": int(n_frames),
        "frame_ms": int(frame_ms),
        "duration_seconds": round(duration_ms / 1000.0, 3),
        "size_bytes": int(size_bytes),
        "width": CANVAS_W,
        "height": CANVAS_H,
        "gif_episode_id": episode_id,
        "gif_scenario": scenario,
        "gif_seed": seed,
        "unadapted_steps": u_steps,
        "unadapted_fell": u_fell,
        "adapted_steps": a_steps,
        "adapted_fell": a_fell,
        "gate_triggers": int(trigger_steps.sum()),
        "gate_max_pfall": float(np.max(pfall)) if pfall.size else 0.0,
        "backend": frames_left[0].shape,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render Door 17 control-loop GIF from live cache.")
    parser.add_argument("--cache-dir", default=str(DOOR_DIR / "results"))
    parser.add_argument("--out", default=str(DOOR_DIR / "results" / "tabby_quadruped_control.gif"))
    parser.add_argument("--frame-ms", type=int, default=70)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--colors", type=int, default=128)
    parser.add_argument("--backend", choices=("auto", "mujoco_ant", "fallback"), default="auto")
    args = parser.parse_args(argv)
    try:
        info = render_control_gif(
            cache_dir=Path(args.cache_dir),
            out_path=Path(args.out),
            frame_ms=int(args.frame_ms),
            n_frames=int(args.frames),
            colors=int(args.colors),
            backend=args.backend,
        )
    except Exception as exc:
        print("[door17 render_gif] FAILED: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1
    print(
        "[door17] GIF: %s · %d frames · %.2f s · %.2f MB · episode %s · triggers %d · P_fall max %.3f"
        % (
            info["path"],
            info["frames"],
            info["duration_seconds"],
            info["size_bytes"] / (1024.0 * 1024.0),
            info["gif_episode_id"],
            info["gate_triggers"],
            info["gate_max_pfall"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
