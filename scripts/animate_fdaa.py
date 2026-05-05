from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


BASE_WIDTH = 1384
BASE_HEIGHT = 856

# Hand-tuned regions and symbol anchors for the provided schematic.
TOP_PROBE = {
    "head": (760.0, 190.3),
    "tail": (761.0, 269.5),
}

FREE_PROBE = {
    "head": (451.0, 583.0),
    "tail": (452.0, 661.5),
    "bbox": (436, 567, 466, 666),
}

MID_INSERTS = [
    {
        "bbox": (612, 618, 660, 662),
        "head": (618.3, 627.9),
        "tail": (655.5, 658.1),
    },
    {
        "bbox": (704, 539, 735, 596),
        "head": (712.4, 545.6),
        "tail": (732.8, 592.2),
    },
    {
        "bbox": (793, 519, 827, 574),
        "head": (819.9, 526.2),
        "tail": (795.5, 569.9),
    },
    {
        "bbox": (797, 631, 850, 667),
        "head": (843.9, 658.7),
        "tail": (800.4, 634.3),
    },
    {
        "bbox": (748, 684, 794, 729),
        "head": (786.1, 722.6),
        "tail": (751.0, 686.8),
    },
]

FINAL_GREEN_BBOXES = [
    (1075, 606, 1118, 648),
    (1154, 522, 1196, 567),
    (1241, 698, 1283, 744),
    (1277, 502, 1319, 546),
    (1294, 624, 1341, 667),
]

HIDE_REGIONS = {
    "free_probe": (396, 522, 506, 694),
    "arrow_1": (352, 606, 570, 706),
    "middle": (500, 458, 955, 844),
    "arrow_2": (886, 606, 1084, 706),
    "right": (978, 474, 1384, 844),
}

RED = (242, 24, 16)
GREEN = (75, 255, 178)
MID_BACTERIUM_CENTER = (730.0, 630.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an animated GIF from the FDAA mechanism figure."
    )
    parser.add_argument("input", type=Path, help="Source PNG path")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/fdaa_mechanism.gif"),
        help="Animated GIF output path",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=Path("output/fdaa_mechanism_preview.png"),
        help="Preview strip output path",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1100,
        help="Final width of the GIF",
    )
    return parser.parse_args()


def ease(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def scale_bbox(bbox: tuple[int, int, int, int], sx: float, sy: float) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (
        round(x0 * sx),
        round(y0 * sy),
        round(x1 * sx),
        round(y1 * sy),
    )


def scale_point(point: tuple[float, float], sx: float, sy: float) -> tuple[float, float]:
    return point[0] * sx, point[1] * sy


def circle_center_from_bbox(
    bbox: tuple[int, int, int, int], sx: float, sy: float
) -> tuple[float, float]:
    x0, y0, x1, _ = bbox
    width = x1 - x0
    return (sx * (x0 + x1) / 2.0, sy * (y0 + width / 2.0))


def angle_from_points(tail: tuple[float, float], head: tuple[float, float]) -> float:
    return math.degrees(math.atan2(head[1] - tail[1], head[0] - tail[0]))


def insertion_control_point(
    start: tuple[float, float],
    end: tuple[float, float],
    body_center: tuple[float, float],
) -> tuple[float, float]:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    segment_length = math.hypot(dx, dy) or 1.0
    nx = -dy / segment_length
    ny = dx / segment_length

    outward_x = end[0] - body_center[0]
    outward_y = end[1] - body_center[1]
    if (nx * outward_x) + (ny * outward_y) < 0:
        nx *= -1
        ny *= -1

    midpoint = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    bend = segment_length * 0.18
    return midpoint[0] + nx * bend, midpoint[1] + ny * bend


def hide_region(
    frame: Image.Image,
    bbox: tuple[int, int, int, int],
    alpha: float,
    blur: int = 18,
    radius: int = 26,
) -> Image.Image:
    strength = max(0.0, min(1.0, alpha))
    if strength <= 0.0:
        return frame

    mask = Image.new("L", frame.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle(bbox, radius=radius, fill=round(255 * strength))
    if blur:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))

    overlay = Image.new("RGBA", frame.size, (255, 255, 255, 255))
    overlay.putalpha(mask)
    return Image.alpha_composite(frame, overlay)


def add_glow(
    frame: Image.Image,
    center: tuple[float, float],
    color: tuple[int, int, int],
    radius: float,
    intensity: float = 1.0,
) -> Image.Image:
    strength = max(0.0, min(1.0, intensity))
    if strength <= 0.0:
        return frame

    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = center

    for scale, alpha in (
        (3.4, 28),
        (2.4, 48),
        (1.6, 78),
    ):
        r = radius * scale
        draw.ellipse(
            (cx - r, cy - r, cx + r, cy + r),
            fill=(*color, round(alpha * strength)),
        )

    layer = layer.filter(ImageFilter.GaussianBlur(max(2, round(radius * 0.6))))
    frame = Image.alpha_composite(frame, layer)

    core = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    core_draw = ImageDraw.Draw(core)
    core_r = radius * 0.72
    core_draw.ellipse(
        (cx - core_r, cy - core_r, cx + core_r, cy + core_r),
        fill=(*color, round(185 * strength)),
    )
    return Image.alpha_composite(frame, core)


def draw_probe_symbol(
    frame: Image.Image,
    head_center: tuple[float, float],
    scale: float,
    angle_deg: float = -90.0,
    stem_length: float | None = None,
    head_radius: float | None = None,
    alpha: float = 1.0,
) -> Image.Image:
    strength = max(0.0, min(1.0, alpha))
    if strength <= 0.0:
        return frame

    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = head_center
    circle_r = head_radius if head_radius is not None else 17 * scale
    line_w = max(2, round(6 * scale))
    line_length = stem_length if stem_length is not None else 64 * scale
    angle = math.radians(angle_deg)
    ux = math.cos(angle)
    uy = math.sin(angle)

    line_start = (cx - ux * circle_r * 0.84, cy - uy * circle_r * 0.84)
    line_end = (cx - ux * line_length, cy - uy * line_length)

    draw.line(
        (*line_start, *line_end),
        fill=(*RED, round(255 * strength)),
        width=line_w,
    )
    draw.ellipse(
        (cx - circle_r, cy - circle_r, cx + circle_r, cy + circle_r),
        fill=(*RED, round(255 * strength)),
    )
    return Image.alpha_composite(frame, layer)


def bezier_point(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    u = 1.0 - t
    x = (u * u * p0[0]) + (2 * u * t * p1[0]) + (t * t * p2[0])
    y = (u * u * p0[1]) + (2 * u * t * p1[1]) + (t * t * p2[1])
    return x, y


def scaled_frame(
    frame: Image.Image,
    out_width: int,
    resample: int = Image.Resampling.LANCZOS,
) -> Image.Image:
    if frame.width == out_width:
        return frame
    out_height = round(frame.height * out_width / frame.width)
    return frame.resize((out_width, out_height), resample)


def build_frames(source: Image.Image, out_width: int) -> tuple[list[Image.Image], list[int]]:
    sx = source.width / BASE_WIDTH
    sy = source.height / BASE_HEIGHT

    top_probe_center = scale_point(TOP_PROBE["head"], sx, sy)
    free_probe_head = scale_point(FREE_PROBE["head"], sx, sy)
    free_probe_tail = scale_point(FREE_PROBE["tail"], sx, sy)
    free_probe_angle = angle_from_points(free_probe_tail, free_probe_head)
    free_probe_stem = distance(free_probe_tail, free_probe_head)
    free_probe_radius = 15 * sx
    body_center = scale_point(MID_BACTERIUM_CENTER, sx, sy)

    mid_targets = []
    for item in MID_INSERTS:
        head = scale_point(item["head"], sx, sy)
        tail = scale_point(item["tail"], sx, sy)
        mid_targets.append(
            {
                "bbox": scale_bbox(item["bbox"], sx, sy),
                "head": head,
                "tail": tail,
                "angle": angle_from_points(tail, head),
                "stem": distance(tail, head),
                "radius": 12.5 * sx,
            }
        )

    final_centers = [circle_center_from_bbox(bbox, sx, sy) for bbox in FINAL_GREEN_BBOXES]

    frames: list[Image.Image] = []
    durations: list[int] = []

    scene_plan = [
        ("intro", 8, 85),
        ("free_probe", 8, 80),
        ("arrow_1", 6, 80),
        ("insert", 30, 75),
        ("middle_hold", 6, 85),
        ("middle", 14, 80),
        ("right", 14, 80),
        ("hold", 10, 100),
    ]

    for scene_name, count, duration in scene_plan:
        for index in range(count):
            p = 1.0 if count == 1 else index / (count - 1)
            t = ease(p)
            frame = source.copy()

            # Default hidden regions for the step-by-step reveal.
            hide_free_probe = 1.0
            hide_arrow_1 = 1.0
            hide_middle = 1.0
            hide_arrow_2 = 1.0
            hide_right = 1.0
            hide_mid_dots = [1.0] * len(mid_targets)
            hide_green = [1.0] * len(FINAL_GREEN_BBOXES)
            top_pulse = 0.0
            moving_probe: dict[str, float | tuple[float, float]] | None = None
            mid_glow_strengths: list[float] = [0.0] * len(mid_targets)
            green_glow_strengths: list[float] = [0.0] * len(FINAL_GREEN_BBOXES)

            if scene_name == "intro":
                top_pulse = 0.82 + 0.18 * math.sin(math.tau * p)

            elif scene_name == "free_probe":
                hide_free_probe = 1.0 - t
                top_pulse = 0.8 + 0.18 * math.sin(math.tau * (p + 0.1))

            elif scene_name == "arrow_1":
                hide_free_probe = 0.0
                hide_arrow_1 = 1.0 - t
                top_pulse = 0.78 + 0.18 * math.sin(math.tau * (p + 0.14))

            elif scene_name == "insert":
                hide_arrow_1 = 0.0
                hide_free_probe = 0.0
                hide_middle = 1.0 - min(1.0, t * 3.2)
                top_pulse = 0.72 + 0.14 * math.sin(math.tau * (p + 0.18))

                insertion_phase = max(0.0, min(1.0, (p - 0.12) / 0.88))
                segment = insertion_phase * len(mid_targets)
                completed = min(len(mid_targets), int(segment))

                for i in range(completed):
                    hide_mid_dots[i] = 0.0
                    mid_glow_strengths[i] = 0.45

                if completed < len(mid_targets):
                    local = segment - completed
                    local_t = ease(local)
                    target = mid_targets[completed]
                    outward_x = target["head"][0] - body_center[0]
                    outward_y = target["head"][1] - body_center[1]
                    outward_length = math.hypot(outward_x, outward_y) or 1.0
                    outward_unit = (outward_x / outward_length, outward_y / outward_length)
                    staging = (
                        target["head"][0] + outward_unit[0] * 58 * sx,
                        target["head"][1] + outward_unit[1] * 58 * sx,
                    )
                    control = insertion_control_point(free_probe_head, staging, body_center)

                    if local_t < 0.72:
                        travel_t = ease(local_t / 0.72)
                        moving_head = bezier_point(free_probe_head, control, staging, travel_t)
                    else:
                        approach_t = ease((local_t - 0.72) / 0.28)
                        moving_head = (
                            lerp(staging[0], target["head"][0], approach_t),
                            lerp(staging[1], target["head"][1], approach_t),
                        )

                    moving_probe = {
                        "head_x": moving_head[0],
                        "head_y": moving_head[1],
                        "angle": lerp(free_probe_angle, target["angle"], local_t),
                        "stem": lerp(free_probe_stem, target["stem"], local_t),
                        "radius": lerp(free_probe_radius, target["radius"], local_t),
                        "alpha": min(1.0, max(0.0, local_t * 1.25)),
                    }
                    if local < 0.72:
                        hide_mid_dots[completed] = 1.0
                    else:
                        hide_mid_dots[completed] = 1.0 - ease((local - 0.72) / 0.28)
                    mid_glow_strengths[completed] = max(0.0, (local_t - 0.3) * 0.7)

            elif scene_name == "middle_hold":
                hide_arrow_1 = 0.0
                hide_free_probe = 0.0
                hide_middle = 0.0
                hide_mid_dots = [0.0] * len(mid_targets)
                top_pulse = 0.72 + 0.12 * math.sin(math.tau * p)
                for i in range(len(mid_targets)):
                    mid_glow_strengths[i] = 0.48 + 0.16 * math.sin(math.tau * (p + i * 0.13))

            elif scene_name == "middle":
                hide_arrow_1 = 0.0
                hide_free_probe = 0.0
                hide_middle = 0.0
                hide_mid_dots = [0.0] * len(mid_targets)
                top_pulse = 0.7 + 0.14 * math.sin(math.tau * p)
                for i in range(len(mid_targets)):
                    mid_glow_strengths[i] = 0.5 + 0.18 * math.sin(math.tau * (p + i * 0.11))

            elif scene_name == "right":
                hide_arrow_1 = 0.0
                hide_free_probe = 0.0
                hide_middle = 0.0
                hide_mid_dots = [0.0] * len(mid_targets)
                hide_arrow_2 = 1.0 - min(1.0, t * 1.25)
                hide_right = 1.0 - min(1.0, t * 1.2)
                top_pulse = 0.68 + 0.12 * math.sin(math.tau * (p + 0.08))
                for i in range(len(mid_targets)):
                    mid_glow_strengths[i] = 0.42
                for i in range(len(hide_green)):
                    start = 0.08 + i * 0.14
                    end = start + 0.2
                    if p <= start:
                        hide_green[i] = 1.0
                    elif p >= end:
                        hide_green[i] = 0.0
                    else:
                        hide_green[i] = 1.0 - ease((p - start) / (end - start))
                    reveal_strength = 1.0 - hide_green[i]
                    if reveal_strength > 0.0:
                        pulse = 0.55 + 0.45 * math.sin(math.tau * (p + i * 0.17))
                        green_glow_strengths[i] = max(reveal_strength, pulse * 0.7)

            elif scene_name == "hold":
                hide_arrow_1 = 0.0
                hide_free_probe = 0.0
                hide_middle = 0.0
                hide_arrow_2 = 0.0
                hide_right = 0.0
                hide_mid_dots = [0.0] * len(mid_targets)
                hide_green = [0.0] * len(hide_green)
                top_pulse = 0.7
                for i in range(len(mid_targets)):
                    mid_glow_strengths[i] = 0.42 + 0.18 * math.sin(math.tau * (p + i * 0.12))
                for i in range(len(final_centers)):
                    green_glow_strengths[i] = 0.72 + 0.28 * math.sin(math.tau * (p + i * 0.18))

            frame = hide_region(frame, scale_bbox(HIDE_REGIONS["free_probe"], sx, sy), hide_free_probe)
            frame = hide_region(frame, scale_bbox(HIDE_REGIONS["arrow_1"], sx, sy), hide_arrow_1, blur=14, radius=18)
            frame = hide_region(frame, scale_bbox(HIDE_REGIONS["middle"], sx, sy), hide_middle, blur=20, radius=34)
            frame = hide_region(frame, scale_bbox(HIDE_REGIONS["arrow_2"], sx, sy), hide_arrow_2, blur=14, radius=18)
            frame = hide_region(frame, scale_bbox(HIDE_REGIONS["right"], sx, sy), hide_right, blur=20, radius=34)

            for target, alpha in zip(mid_targets, hide_mid_dots):
                bbox = target["bbox"]
                padded = (
                    bbox[0] - 14,
                    bbox[1] - 14,
                    bbox[2] + 14,
                    bbox[3] + 14,
                )
                frame = hide_region(frame, padded, alpha, blur=10, radius=22)

            for bbox, alpha in zip(FINAL_GREEN_BBOXES, hide_green):
                padded = (
                    bbox[0] - 8,
                    bbox[1] - 8,
                    bbox[2] + 8,
                    bbox[3] + 8,
                )
                frame = hide_region(frame, scale_bbox(padded, sx, sy), alpha, blur=12, radius=26)

            if top_pulse > 0.0:
                frame = add_glow(frame, top_probe_center, RED, 18 * sx, top_pulse)

            for target, glow_strength in zip(mid_targets, mid_glow_strengths):
                if glow_strength > 0.0:
                    frame = add_glow(frame, target["head"], RED, 15 * sx, glow_strength)

            if moving_probe is not None:
                head = (float(moving_probe["head_x"]), float(moving_probe["head_y"]))
                frame = draw_probe_symbol(
                    frame,
                    head,
                    scale=sx,
                    angle_deg=float(moving_probe["angle"]),
                    stem_length=float(moving_probe["stem"]),
                    head_radius=float(moving_probe["radius"]),
                    alpha=float(moving_probe["alpha"]),
                )
                frame = add_glow(frame, head, RED, 14 * sx, 0.34 + 0.26 * float(moving_probe["alpha"]))

            for center, glow_strength in zip(final_centers, green_glow_strengths):
                if glow_strength > 0.0:
                    frame = add_glow(frame, center, GREEN, 19 * sx, glow_strength)

            frame = scaled_frame(frame, out_width)
            frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=255))
            durations.append(duration)

    return frames, durations


def save_preview(frames: list[Image.Image], destination: Path) -> None:
    picks = [frames[0].convert("RGBA"), frames[len(frames) // 2].convert("RGBA"), frames[-1].convert("RGBA")]
    gap = 20
    width = sum(frame.width for frame in picks) + gap * (len(picks) - 1)
    height = max(frame.height for frame in picks)
    strip = Image.new("RGBA", (width, height), (255, 255, 255, 255))

    offset = 0
    for frame in picks:
        strip.alpha_composite(frame, (offset, (height - frame.height) // 2))
        offset += frame.width + gap

    destination.parent.mkdir(parents=True, exist_ok=True)
    strip.save(destination)


def main() -> None:
    args = parse_args()
    source = Image.open(args.input).convert("RGBA")
    frames, durations = build_frames(source, out_width=args.width)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        optimize=True,
        duration=durations,
        loop=0,
        disposal=2,
    )
    save_preview(frames, args.preview)

    print(f"GIF: {args.output.resolve()}")
    print(f"Preview: {args.preview.resolve()}")


if __name__ == "__main__":
    main()
