"""Render native editable .drawio XML diagrams directly into crisp publication-grade PDF & 300-DPI PNG.

Reads mxCell vertices (containers & boxes) and edges (arrows + labels) from any .drawio file
and exports exact vector PDFs for LaTeX + high-DPI PNGs for visual inspection and GitHub READMEs!
"""
import html
import os
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def parse_style(style_str):
    d = {}
    for tok in (style_str or "").split(";"):
        if "=" in tok:
            k, v = tok.split("=", 1)
            d[k.strip()] = v.strip()
        elif tok.strip():
            d[tok.strip()] = "1"
    return d


def box_edge_point(src, dst):
    """Compute crisp border intersection point along segment from center of src to center of dst."""
    sx, sy, sw, sh = src
    dx, dy, dw, dh = dst
    cx1, cy1 = sx + sw / 2.0, sy + sh / 2.0
    cx2, cy2 = dx + dw / 2.0, dy + dh / 2.0
    vx, vy = cx2 - cx1, cy2 - cy1
    if abs(vx) < 1e-9 and abs(vy) < 1e-9:
        return (cx1, cy1), (cx2, cy2)

    def clip_box(cx, cy, w, h, dvx, dvy):
        tx = (w / 2.0) / abs(dvx) if abs(dvx) > 1e-9 else 1e9
        ty = (h / 2.0) / abs(dvy) if abs(dvy) > 1e-9 else 1e9
        t = min(tx, ty)
        return cx + dvx * t, cy + dvy * t

    p1 = clip_box(cx1, cy1, sw, sh, vx, vy)
    p2 = clip_box(cx2, cy2, dw, dh, -vx, -vy)
    return p1, p2


def render_drawio(drawio_path, out_prefix, scale=0.0112):
    tree = ET.parse(drawio_path)
    root = tree.getroot()
    model = root.find(".//mxGraphModel")
    W = float(model.attrib.get("pageWidth", 1120))
    H = float(model.attrib.get("pageHeight", 430))

    fig, ax = plt.subplots(figsize=(W * scale, H * scale))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)  # Draw.io uses top-down Y!
    ax.axis("off")

    boxes = {}
    vertices = []
    edges = []
    for cell in model.findall(".//mxCell"):
        cid = cell.attrib.get("id")
        if cid in ("0", "1"):
            continue
        if cell.attrib.get("vertex") == "1":
            geo = cell.find("mxGeometry")
            x = float(geo.attrib.get("x", 0))
            y = float(geo.attrib.get("y", 0))
            w = float(geo.attrib.get("width", 100))
            h = float(geo.attrib.get("height", 50))
            boxes[cid] = (x, y, w, h)
            vertices.append((cid, cell.attrib.get("value", ""), parse_style(cell.attrib.get("style", "")), (x, y, w, h)))
        elif cell.attrib.get("edge") == "1":
            edges.append((cid, cell.attrib.get("value", ""), parse_style(cell.attrib.get("style", "")),
                          cell.attrib.get("source"), cell.attrib.get("target")))

    # Draw containers first (verticalAlign=top), then inner boxes
    vertices.sort(key=lambda v: 0 if v[2].get("verticalAlign") == "top" else 1)

    for cid, val, st, (x, y, w, h) in vertices:
        fc = st.get("fillColor", "#FFFFFF")
        sc = st.get("strokeColor", "#333333")
        lw = float(st.get("strokeWidth", 1.2))
        ls = "--" if st.get("dashed") == "1" else "-"
        rad = 8.0 if st.get("rounded") == "1" else 0.0
        z = 1 if st.get("verticalAlign") == "top" else 3
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rad}",
            facecolor=fc, edgecolor=sc, linewidth=lw, linestyle=ls, zorder=z
        )
        ax.add_patch(patch)

        txt = html.unescape(val).replace("<br>", "\n").replace("<br/>", "\n")
        fsize = float(st.get("fontSize", 10.5)) * 0.86
        fcolor = st.get("fontColor", "#111111")
        fweight = "bold" if st.get("fontStyle") == "1" else "normal"
        if st.get("verticalAlign") == "top":
            ax.text(x + w / 2.0, y + 12.0, txt, ha="center", va="top",
                    fontsize=fsize, color=fcolor, fontweight=fweight, family="sans-serif", zorder=z + 1)
        else:
            ax.text(x + w / 2.0, y + h / 2.0, txt, ha="center", va="center",
                    fontsize=fsize, color=fcolor, fontweight=fweight, family="sans-serif",
                    linespacing=1.22, zorder=z + 1)

    for cid, val, st, src_id, dst_id in edges:
        if src_id not in boxes or dst_id not in boxes:
            continue
        p1, p2 = box_edge_point(boxes[src_id], boxes[dst_id])
        sc = st.get("strokeColor", "#333333")
        lw = float(st.get("strokeWidth", 1.4))
        ls = "--" if st.get("dashed") == "1" else "-"
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=5.5,head_width=3.5",
            color=sc, linewidth=lw, linestyle=ls, zorder=5
        )
        ax.add_patch(arr)
        if val:
            txt = html.unescape(val)
            mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
            fsize = float(st.get("fontSize", 9.5)) * 0.84
            fcolor = st.get("fontColor", sc)
            fweight = "bold" if st.get("fontStyle") == "1" else "normal"
            ax.text(mx, my, txt, ha="center", va="center", fontsize=fsize,
                    color=fcolor, fontweight=fweight, family="sans-serif",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.88),
                    zorder=6)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Rendered {os.path.basename(drawio_path)} -> {os.path.basename(out_prefix)}.pdf & .png")


if __name__ == "__main__":
    fdir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(fdir, "..", "figures"))
    os.makedirs(out_dir, exist_ok=True)
    render_drawio(os.path.join(fdir, "fig_arch.drawio"), os.path.join(out_dir, "fig_arch"))
    render_drawio(os.path.join(fdir, "fig_disambig.drawio"), os.path.join(out_dir, "fig_disambig"))
