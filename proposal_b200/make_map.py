#!/usr/bin/env python3
"""Render a vector map of the Philippines from geoBoundaries ADM0 data.

Reads ph.geojson (downloaded separately), simplifies the geometry, and
draws a clean map with reportlab's vector drawing backend. The map is
saved as Philippines_map.pdf for embedding in the proposal PDF.
"""

import json
from reportlab.graphics.shapes import Drawing, Rect, Path, String
from reportlab.lib.colors import Color
from reportlab.graphics import renderPDF

GEOJSON = "ph.geojson"
OUT_PDF = "Philippines_map.pdf"


def perpendicular_dist_sq(p, a, b):
    px, py = p; ax, ay = a; bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    cx, cy = ax + t * dx, ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def simplify_ring(ring, tol_sq):
    if len(ring) <= 4:
        return ring
    keep = [False] * len(ring)
    keep[0] = keep[-1] = True
    stack = [(0, len(ring) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        dmax, idx = -1.0, -1
        for k in range(i + 1, j):
            dd = perpendicular_dist_sq(ring[k], ring[i], ring[j])
            if dd > dmax:
                dmax, idx = dd, k
        if dmax > tol_sq and idx != -1:
            keep[idx] = True
            stack.append((i, idx))
            stack.append((idx, j))
    return [p for p, k in zip(ring, keep) if k]


def polygons_from_geojson(geom):
    """Yield polygons (list of rings) from a Polygon or MultiPolygon geometry."""
    t = geom["type"]
    c = geom["coordinates"]
    if t == "Polygon":
        yield c
    elif t == "MultiPolygon":
        yield from c


def simplify_geometry(geom, tol=0.004):
    tol_sq = tol * tol
    out = []
    for poly in polygons_from_geojson(geom):
        rings = []
        for ring in poly:
            r = simplify_ring(ring, tol_sq)
            if len(r) >= 4:
                rings.append(r)
        if rings:
            out.append(rings)
    return out


def main():
    with open(GEOJSON) as f:
        data = json.load(f)
    polys = simplify_geometry(data["features"][0]["geometry"])
    print("simplified polygons:", len(polys))

    lon0, lon1, lat0, lat1 = 116.5, 127.0, 4.2, 21.8
    W, H = 480.0, 620.0
    pad = 6
    sx = (W - 2 * pad) / (lon1 - lon0)
    sy = (H - 2 * pad) / (lat1 - lat0)
    s = min(sx, sy)
    ox = pad + ((W - 2 * pad) - s * (lon1 - lon0)) / 2
    oy = pad + ((H - 2 * pad) - s * (lat1 - lat0)) / 2

    def pt(lon, lat):
        return (ox + (lon - lon0) * s, oy + (lat - lat0) * s)

    d = Drawing(W, H)
    d.add(Rect(0, 0, W, H, fillColor=Color(0.87, 0.92, 0.96), strokeColor=None))

    land = Path(strokeColor=Color(0.10, 0.25, 0.42),
                fillColor=Color(0.93, 0.90, 0.80),
                strokeWidth=0.5)
    for rings in polys:
        for ring in rings:
            for i, (lon, lat) in enumerate(ring):
                x, y = pt(lon, lat)
                if i == 0:
                    land.moveTo(x, y)
                else:
                    land.lineTo(x, y)
            land.closePath()
    d.add(land)

    def label(text, lon, lat, size=10):
        x, y = pt(lon, lat)
        d.add(String(x, y, text, fontName="Helvetica-BoldOblique",
                     fontSize=size, fillColor=Color(0.20, 0.35, 0.50),
                     textAnchor="middle"))

    label("South China Sea", 117.4, 13.5)
    label("Philippine Sea", 126.3, 16.8)
    label("Sulu Sea", 121.0, 8.6, size=9)
    label("Sulawesi Sea", 123.4, 5.6, size=9)

    def island_label(text, lon, lat, size=11):
        x, y = pt(lon, lat)
        d.add(String(x, y, text, fontName="Helvetica-Bold",
                     fontSize=size, fillColor=Color(0.30, 0.24, 0.10),
                     textAnchor="middle"))

    island_label("Luzon", 121.0, 17.3)
    island_label("Visayas", 123.7, 11.1, size=10)
    island_label("Mindanao", 125.2, 7.4, size=10)

    mx, my = pt(120.98, 14.6)
    d.add(Rect(mx - 2.4, my - 2.4, 4.8, 4.8,
               fillColor=Color(0.75, 0.15, 0.15), strokeColor=None))
    d.add(String(mx + 6, my - 2, "Manila", fontName="Helvetica-Bold",
                 fontSize=9, fillColor=Color(0.55, 0.10, 0.10),
                 textAnchor="start"))

    d.add(String(W / 2, 12, "The Republic of the Philippines",
                 fontName="Helvetica-Bold", fontSize=11,
                 fillColor=Color(0.10, 0.25, 0.42), textAnchor="middle"))

    renderPDF.drawToFile(d, OUT_PDF)
    print("wrote", OUT_PDF)


if __name__ == "__main__":
    main()