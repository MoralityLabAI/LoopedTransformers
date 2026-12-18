"""Generate crisp SVG + PNG publication figures for LT-RLENS-01 without external plotting deps."""
from __future__ import annotations

import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PALETTE = {
    "R": "#d62728",
    "terminal_R": "#d62728",
    "J": "#1f77b4",
    "terminal_J": "#1f77b4",
    "core_only_R": "#ff7f0e",
    "coda_only_R": "#9467bd",
    "next_rec_R": "#2ca02c",
    "next_rec_J": "#8c564b",
    "logit": "#17becf",
    "ctx_vjp": "#2ca02c",
    "ctx_relp": "#e377c2",
    "sham0": "#7f7f7f",
    "sham1": "#bcbd22",
    "wrong_donor_R": "#8c564b",
    "full_cursor": "#111111",
    "full_residual": "#444444",
    "R_shuf": "#aaaaaa",
}


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _load_font(size: int):
    for cand in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_grouped_bar_chart(
    out_stem: Path,
    title: str,
    subtitle: str,
    groups: list[str],
    series: list[tuple[str, str, list[float]]],  # (label, color_hex, values)
    y_label: str,
    hlines: list[tuple[float, str, str]] | None = None,
    width: int = 1200,
    height: int = 560,
):
    """Render both crisp SVG and high-DPI PNG grouped bar chart."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    ml, mr, mt, mb = 90, 40, 85, 130
    pw, ph = width - ml - mr, height - mt - mb

    all_vals = [v for _, _, vs in series for v in vs if v is not None and math.isfinite(v)]
    if hlines:
        all_vals.extend(y for y, _, _ in hlines)
    if not all_vals:
        all_vals = [0.0, 1.0]
    ymin = min(0.0, min(all_vals))
    ymax = max(0.05, max(all_vals))
    pad = 0.12 * max(ymax - ymin, 1e-6)
    ymin = ymin - pad if ymin < 0 else 0.0
    ymax = ymax + pad

    def y_px(v: float) -> float:
        return mt + ph * (1.0 - (v - ymin) / max(ymax - ymin, 1e-12))

    # --- SVG ---
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{ml}" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="bold" fill="#111">{_esc(title)}</text>',
        f'<text x="{ml}" y="56" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#555">{_esc(subtitle)}</text>',
    ]
    # Gridlines
    n_ticks = 5
    for i in range(n_ticks + 1):
        val = ymin + (ymax - ymin) * i / n_ticks
        yp = y_px(val)
        svg.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#333">{val:.3g}</text>')

    y0 = y_px(0.0)
    svg.append(f'<line x1="{ml}" y1="{y0:.1f}" x2="{ml+pw}" y2="{y0:.1f}" stroke="#333" stroke-width="1.2"/>')
    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#333" stroke-width="1.2"/>')
    svg.append(f'<text x="24" y="{mt+ph/2:.1f}" transform="rotate(-90 24 {mt+ph/2:.1f})" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#222">{_esc(y_label)}</text>')

    if hlines:
        for yv, col, lbl in hlines:
            yp = y_px(yv)
            svg.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{col}" stroke-width="1.5" stroke-dasharray="6,4"/>')
            svg.append(f'<text x="{ml+pw-4}" y="{yp-5:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="{col}">{_esc(lbl)}</text>')

    n_g = max(1, len(groups))
    n_s = max(1, len(series))
    gw = pw / n_g
    bw = min(38.0, (gw * 0.78) / n_s)
    total_bw = bw * n_s

    for gi, gname in enumerate(groups):
        gx = ml + gi * gw + (gw - total_bw) / 2.0
        for si, (slbl, scol, svals) in enumerate(series):
            val = svals[gi] if gi < len(svals) else None
            if val is None or not math.isfinite(val):
                continue
            bx = gx + si * bw
            yp = y_px(val)
            top = min(yp, y0)
            h = max(1.0, abs(y0 - yp))
            svg.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bw-2:.1f}" height="{h:.1f}" fill="{scol}" opacity="0.9"/>')
            if bw >= 18:
                ty = top - 4 if val >= 0 else top + h + 12
                svg.append(f'<text x="{bx+(bw-2)/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="9.5" fill="#222">{val:.2f}</text>')
        cx = ml + (gi + 0.5) * gw
        svg.append(f'<text x="{cx:.1f}" y="{mt+ph+22}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" fill="#111">{_esc(gname)}</text>')

    # Legend at bottom
    lx = ml
    ly = height - 42
    for slbl, scol, _ in series:
        svg.append(f'<rect x="{lx}" y="{ly-11}" width="14" height="12" fill="{scol}"/>')
        svg.append(f'<text x="{lx+19}" y="{ly-1}" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#222">{_esc(slbl)}</text>')
        lx += max(95, 28 + 7 * len(slbl))
        if lx > width - 140:
            lx = ml
            ly += 20

    svg.append("</svg>")
    out_stem.with_suffix(".svg").write_text("\n".join(svg) + "\n", encoding="utf-8")

    # --- PNG (Pillow) ---
    img = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_sub = _load_font(13)
    f_lbl = _load_font(12)
    f_sm = _load_font(10)

    dr.text((ml, 14), title, fill=(17, 17, 17), font=f_title)
    dr.text((ml, 42), subtitle, fill=(85, 85, 85), font=f_sub)
    for i in range(n_ticks + 1):
        val = ymin + (ymax - ymin) * i / n_ticks
        yp = int(round(y_px(val)))
        dr.line([(ml, yp), (ml + pw, yp)], fill=(229, 231, 235), width=1)
        dr.text((12, yp - 7), f"{val:.3g}", fill=(51, 51, 51), font=f_lbl)
    dr.line([(ml, int(y0)), (ml + pw, int(y0))], fill=(51, 51, 51), width=2)
    dr.line([(ml, mt), (ml, mt + ph)], fill=(51, 51, 51), width=2)

    if hlines:
        for yv, col, lbl in hlines:
            yp = int(round(y_px(yv)))
            rgb = _hex_to_rgb(col)
            for xx in range(ml, ml + pw, 10):
                dr.line([(xx, yp), (min(xx + 6, ml + pw), yp)], fill=rgb, width=2)
            dr.text((ml + pw - 220, yp - 16), lbl, fill=rgb, font=f_sm)

    for gi, gname in enumerate(groups):
        gx = ml + gi * gw + (gw - total_bw) / 2.0
        for si, (slbl, scol, svals) in enumerate(series):
            val = svals[gi] if gi < len(svals) else None
            if val is None or not math.isfinite(val):
                continue
            bx = int(round(gx + si * bw))
            yp = int(round(y_px(val)))
            top = min(yp, int(round(y0)))
            bot = max(yp, int(round(y0)))
            dr.rectangle([bx, top, max(bx + 1, int(round(bx + bw - 2))), max(top + 1, bot)], fill=_hex_to_rgb(scol))
        cx = int(round(ml + (gi + 0.5) * gw))
        dr.text((max(ml, cx - 45), mt + ph + 12), gname, fill=(17, 17, 17), font=f_lbl)

    lx, ly = ml, height - 52
    for slbl, scol, _ in series:
        dr.rectangle([lx, ly, lx + 14, ly + 12], fill=_hex_to_rgb(scol))
        dr.text((lx + 19, ly - 1), slbl, fill=(34, 34, 34), font=f_lbl)
        lx += max(105, 30 + 7 * len(slbl))
        if lx > width - 150:
            lx = ml
            ly += 20
    img.save(out_stem.with_suffix(".png"))


def render_line_chart(
    out_stem: Path,
    title: str,
    subtitle: str,
    x_labels: list[str],
    series: list[tuple[str, str, list[float]]],
    y_label: str,
    hlines: list[tuple[float, str, str]] | None = None,
    width: int = 1100,
    height: int = 520,
):
    """Render both crisp SVG and PNG multi-series line chart."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    ml, mr, mt, mb = 90, 85, 85, 115
    pw, ph = width - ml - mr, height - mt - mb

    all_vals = [v for _, _, vs in series for v in vs if v is not None and math.isfinite(v)]
    if hlines:
        all_vals.extend(y for y, _, _ in hlines)
    if not all_vals:
        all_vals = [0.0, 1.0]
    ymin = min(0.0, min(all_vals))
    ymax = max(0.05, max(all_vals))
    pad = 0.12 * max(ymax - ymin, 1e-6)
    ymin = ymin - pad if ymin < 0 else 0.0
    ymax = ymax + pad

    n_x = max(2, len(x_labels))
    x_px = lambda i: ml + pw * (i / max(1, n_x - 1))
    y_px = lambda v: mt + ph * (1.0 - (v - ymin) / max(ymax - ymin, 1e-12))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{ml}" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="bold" fill="#111">{_esc(title)}</text>',
        f'<text x="{ml}" y="56" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#555">{_esc(subtitle)}</text>',
    ]
    for i in range(6):
        val = ymin + (ymax - ymin) * i / 5.0
        yp = y_px(val)
        svg.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#333">{val:.3g}</text>')
    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#333" stroke-width="1.2"/>')
    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#333" stroke-width="1.2"/>')
    svg.append(f'<text x="24" y="{mt+ph/2:.1f}" transform="rotate(-90 24 {mt+ph/2:.1f})" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#222">{_esc(y_label)}</text>')

    for xi, xl in enumerate(x_labels):
        xp = x_px(xi)
        svg.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="#f3f4f6" stroke-width="1"/>')
        svg.append(f'<text x="{xp:.1f}" y="{mt+ph+22}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#111">{_esc(xl)}</text>')

    if hlines:
        for yv, col, lbl in hlines:
            yp = y_px(yv)
            svg.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{col}" stroke-width="1.5" stroke-dasharray="6,4"/>')
            svg.append(f'<text x="{ml+pw-4}" y="{yp-5:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="{col}">{_esc(lbl)}</text>')

    img = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    f_title, f_sub, f_lbl, f_sm = _load_font(20), _load_font(13), _load_font(12), _load_font(10)
    dr.text((ml, 14), title, fill=(17, 17, 17), font=f_title)
    dr.text((ml, 42), subtitle, fill=(85, 85, 85), font=f_sub)
    for i in range(6):
        val = ymin + (ymax - ymin) * i / 5.0
        yp = int(round(y_px(val)))
        dr.line([(ml, yp), (ml + pw, yp)], fill=(229, 231, 235), width=1)
        dr.text((12, yp - 7), f"{val:.3g}", fill=(51, 51, 51), font=f_lbl)
    dr.line([(ml, mt + ph), (ml + pw, mt + ph)], fill=(51, 51, 51), width=2)
    dr.line([(ml, mt), (ml, mt + ph)], fill=(51, 51, 51), width=2)
    for xi, xl in enumerate(x_labels):
        xp = int(round(x_px(xi)))
        half_w = int(round(3.4 * len(xl)))
        dr.text((min(width - 2 * half_w - 8, max(ml, xp - half_w)), mt + ph + 12), xl, fill=(17, 17, 17), font=f_lbl)
    if hlines:
        for yv, col, lbl in hlines:
            yp = int(round(y_px(yv)))
            rgb = _hex_to_rgb(col)
            for xx in range(ml, ml + pw, 10):
                dr.line([(xx, yp), (min(xx + 6, ml + pw), yp)], fill=rgb, width=2)
            dr.text((ml + pw - 220, yp - 16), lbl, fill=rgb, font=f_sm)

    for slbl, scol, svals in series:
        pts = [(x_px(i), y_px(v)) for i, v in enumerate(svals) if v is not None and math.isfinite(v)]
        if len(pts) >= 2:
            p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            svg.append(f'<polyline fill="none" stroke="{scol}" stroke-width="2.6" points="{p_str}"/>')
            rgb = _hex_to_rgb(scol)
            dr.line([(int(round(x)), int(round(y))) for x, y in pts], fill=rgb, width=3)
        for x, y in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{scol}"/>')
            rgb = _hex_to_rgb(scol)
            dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=rgb)

    lx, ly = ml, height - 42
    for slbl, scol, _ in series:
        svg.append(f'<line x1="{lx}" y1="{ly-5}" x2="{lx+18}" y2="{ly-5}" stroke="{scol}" stroke-width="3"/>')
        svg.append(f'<text x="{lx+24}" y="{ly-1}" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#222">{_esc(slbl)}</text>')
        dr.line([(lx, ly), (lx + 18, ly)], fill=_hex_to_rgb(scol), width=3)
        dr.text((lx + 24, ly - 7), slbl, fill=(34, 34, 34), font=f_lbl)
        lx += max(110, 34 + 7 * len(slbl))
        if lx > width - 150:
            lx = ml
            ly += 20

    svg.append("</svg>")
    out_stem.with_suffix(".svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
    img.save(out_stem.with_suffix(".png"))
