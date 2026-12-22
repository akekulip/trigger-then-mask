"""Render native editable Draw.io (.drawio XML) diagrams to vector PDF and 300-DPI PNG.
Supports FANcY (SIGCOMM '22) clean diagram primitives: sharp & rounded rectangles,
borderless pastel planes/bands, circles/ellipses (FSM nodes), italic/bold sans-serif
typography, explicit point-to-point timeline arrows, curved FSM arcs, and segmented arrays.
"""
import math
import os
import html
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Ellipse, FancyArrowPatch


def parse_style(style_str):
    d = {}
    if not style_str:
        return d
    for part in style_str.split(";"):
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            d[k.strip()] = v.strip()
        else:
            d[part.strip()] = "1"
    return d


def clean_label(val):
    if not val:
        return ""
    s = html.unescape(val)
    for tag in ("<br/>", "<br>", "<br />"):
        s = s.replace(tag, "\n")
    s = s.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", "")
    return s


def font_props(st):
    fs_code = int(st.get("fontStyle", "0")) if st.get("fontStyle", "0").isdigit() else 0
    weight = "bold" if (fs_code & 1) else "normal"
    style = "italic" if (fs_code & 2) else "normal"
    return weight, style


def clip_to_node(x1, y1, x2, y2, node, pad=2.0):
    cx = node["x"] + node["w"] / 2.0
    cy = node["y"] + node["h"] / 2.0
    dx, dy = x2 - x1, y2 - y1
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return x1, y1
    if node.get("is_ellipse"):
        rx = node["w"] / 2.0 + pad
        ry = node["h"] / 2.0 + pad
        ang = math.atan2(dy, dx)
        return cx + rx * math.cos(ang), cy + ry * math.sin(ang)
    hw = node["w"] / 2.0 + pad
    hh = node["h"] / 2.0 + pad
    tx = hw / abs(dx) if abs(dx) > 1e-6 else 1e9
    ty = hh / abs(dy) if abs(dy) > 1e-6 else 1e9
    t = min(tx, ty)
    return cx + dx * t, cy + dy * t


def render_drawio(drawio_path, out_prefix):
    tree = ET.parse(drawio_path)
    root = tree.getroot()
    model = root.find(".//mxGraphModel")
    pw = float(model.attrib.get("pageWidth", 1000))
    ph = float(model.attrib.get("pageHeight", 460))

    fig_w = pw / 96.0
    fig_h = ph / 96.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, pw)
    ax.set_ylim(ph, 0)  # y=0 at top, matching Draw.io coordinates
    ax.axis("off")

    nodes = {}
    vertices = []
    edges = []

    for idx, cell in enumerate(model.findall(".//mxCell")):
        cid = cell.attrib.get("id")
        if cid in ("0", "1"):
            continue
        st = parse_style(cell.attrib.get("style", ""))
        val = clean_label(cell.attrib.get("value", ""))
        geom = cell.find("mxGeometry")
        if cell.attrib.get("vertex") == "1" and geom is not None:
            x = float(geom.attrib.get("x", 0))
            y = float(geom.attrib.get("y", 0))
            w = float(geom.attrib.get("width", 100))
            h = float(geom.attrib.get("height", 40))
            is_ellipse = (st.get("ellipse") == "1" or st.get("shape") == "ellipse")
            item = dict(id=cid, x=x, y=y, w=w, h=h, st=st, val=val, idx=idx, is_ellipse=is_ellipse)
            nodes[cid] = item
            vertices.append(item)
        elif cell.attrib.get("edge") == "1":
            src = cell.attrib.get("source")
            tgt = cell.attrib.get("target")
            pts = {}
            if geom is not None:
                for pt in geom.findall("mxPoint"):
                    role = pt.attrib.get("as")
                    if role in ("sourcePoint", "targetPoint"):
                        pts[role] = (float(pt.attrib.get("x", 0)), float(pt.attrib.get("y", 0)))
            edges.append(dict(id=cid, src=src, tgt=tgt, st=st, val=val, pts=pts, idx=idx))

    # Draw vertices in exact XML document order (so background planes draw first!)
    for order_i, n in enumerate(vertices):
        st = n["st"]
        fill = st.get("fillColor", "#FFFFFF")
        stroke = st.get("strokeColor", "#222222")
        lw = float(st.get("strokeWidth", "0.95"))
        dashed = st.get("dashed") == "1"
        rounded = st.get("rounded") == "1"
        is_text = st.get("text") == "1"
        alpha = float(st.get("opacity", "100")) / 100.0
        z = 1.0 + order_i * 0.02

        fc = "none" if fill == "none" else fill
        ec = "none" if (stroke == "none" or is_text) else stroke
        ls = (0, (4, 3)) if dashed else "-"

        if not is_text:
            if n["is_ellipse"]:
                patch = Ellipse(
                    (n["x"] + n["w"] / 2.0, n["y"] + n["h"] / 2.0),
                    n["w"], n["h"],
                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
                    alpha=alpha, zorder=z,
                )
            elif rounded:
                arc = float(st.get("arcSize", "12"))
                rad = min(n["w"], n["h"]) * (arc / 100.0) * 0.45
                rad = max(2.0, min(rad, 9.0))
                patch = FancyBboxPatch(
                    (n["x"], n["y"]), n["w"], n["h"],
                    boxstyle=f"round,pad=0,rounding_size={rad}",
                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
                    alpha=alpha, zorder=z,
                )
            else:
                patch = Rectangle(
                    (n["x"], n["y"]), n["w"], n["h"],
                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
                    alpha=alpha, zorder=z,
                )
            ax.add_patch(patch)

        if n["val"]:
            fsize = float(st.get("fontSize", "9.5")) * 0.78
            fcolor = st.get("fontColor", "#1A1A1A")
            fweight, fstyle = font_props(st)
            ffamily = "monospace" if st.get("fontFamily") == "Courier New" else "sans-serif"
            valign = st.get("verticalAlign", "middle")
            halign = st.get("align", "center")

            if halign == "left":
                tx = n["x"] + float(st.get("spacingLeft", "6"))
                ha = "left"
            elif halign == "right":
                tx = n["x"] + n["w"] - float(st.get("spacingRight", "6"))
                ha = "right"
            else:
                tx = n["x"] + n["w"] / 2.0
                ha = "center"

            if valign == "top":
                ty = n["y"] + float(st.get("spacingTop", "6"))
                va = "top"
            elif valign == "bottom":
                ty = n["y"] + n["h"] - float(st.get("spacingBottom", "5"))
                va = "bottom"
            else:
                ty = n["y"] + n["h"] / 2.0
                va = "center"

            ax.text(
                tx, ty, n["val"],
                ha=ha, va=va, fontsize=fsize, color=fcolor,
                fontweight=fweight, fontstyle=fstyle, family=ffamily,
                linespacing=1.22, zorder=z + 5.0,
            )

    # Draw edges on top
    for e in edges:
        st = e["st"]
        pts = e["pts"]
        if "sourcePoint" in pts and "targetPoint" in pts:
            x1, y1 = pts["sourcePoint"]
            x2, y2 = pts["targetPoint"]
        elif e["src"] in nodes and e["tgt"] in nodes:
            s_node, t_node = nodes[e["src"]], nodes[e["tgt"]]
            sx0, sy0 = s_node["x"] + s_node["w"] / 2.0, s_node["y"] + s_node["h"] / 2.0
            tx0, ty0 = t_node["x"] + t_node["w"] / 2.0, t_node["y"] + t_node["h"] / 2.0
            x1, y1 = clip_to_node(sx0, sy0, tx0, ty0, s_node, pad=1.5)
            x2, y2 = clip_to_node(tx0, ty0, sx0, sy0, t_node, pad=2.0)
        else:
            continue

        scolor = st.get("strokeColor", "#222222")
        lw = float(st.get("strokeWidth", "1.0"))
        dashed = st.get("dashed") == "1"
        end_arrow = st.get("endArrow", "classic")
        start_arrow = st.get("startArrow", "none")
        rad = float(st.get("curveRad", "0.0"))

        if end_arrow == "none" and start_arrow == "none":
            astyle = "-"
        elif start_arrow != "none" and end_arrow != "none":
            astyle = "<|-|>"
        elif end_arrow == "open":
            astyle = "->"
        else:
            astyle = "-|>"

        conn = f"arc3,rad={rad}" if abs(rad) > 1e-4 else "arc3,rad=0"
        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=astyle,
            mutation_scale=8.5 + lw * 1.4,
            connectionstyle=conn,
            color=scolor,
            linewidth=lw,
            linestyle=(0, (3.5, 2.5)) if dashed else "-",
            zorder=8.0,
        )
        ax.add_patch(arrow)

        if e["val"]:
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dx_off = float(st.get("labelOffsetX", "0"))
            dy_off = float(st.get("labelOffsetY", "-7"))
            fsize = float(st.get("fontSize", "8.8")) * 0.78
            fcolor = st.get("fontColor", "#222222")
            fweight, fstyle = font_props(st)
            bg = st.get("labelBackgroundColor", "none")
            bbox_kw = dict(boxstyle="round,pad=0.14", fc=bg, ec="none", alpha=0.92) if bg != "none" else None
            ax.text(
                mx + dx_off, my + dy_off, e["val"],
                ha="center", va="center", fontsize=fsize, color=fcolor,
                fontweight=fweight, fontstyle=fstyle, family="sans-serif",
                linespacing=1.15, bbox=bbox_kw, zorder=10.0,
            )

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Rendered {os.path.basename(drawio_path)} -> {os.path.basename(out_prefix)}.pdf & .png")


if __name__ == "__main__":
    fdir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(fdir, "..", "figures"))
    os.makedirs(out_dir, exist_ok=True)
    for name in ("fig_arch", "fig_process", "fig_disambig"):
        p = os.path.join(fdir, f"{name}.drawio")
        if os.path.exists(p):
            render_drawio(p, os.path.join(out_dir, name))
