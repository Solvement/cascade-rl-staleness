"""Vector plots with shared axes. Inputs are the numerical archives in scores/."""
from pathlib import Path
import numpy as np
import reportlab
from reportlab.pdfgen import canvas
from reportlab.pdfbase.pdfmetrics import registerFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

for face, name in (("Sans", "Vera.ttf"), ("Bold", "VeraBd.ttf")):
    registerFont(TTFont(face, str(Path(reportlab.__file__).parent / "fonts" / name)))

INK, BLUE, RED = "#202933", "#126491", "#BD4D18"
GRID, BAND, TEXT = "#D3DADF", "#DAF0E9", "#3A4E5A"


def plot(path, height):
    return canvas.Canvas(str(path), pagesize=(396, height), invariant=1,
                         initialFontName="Sans", initialFontSize=8)


def label(c, x, y, value, size=8, bold=False, align="left", color=INK):
    c.setFont("Bold" if bold else "Sans", size)
    c.setFillColor(HexColor(color))
    {"left": c.drawString, "center": c.drawCentredString,
     "right": c.drawRightString}[align](x, y, str(value))


def line(c, a, b, d, e, color=GRID, width=.45):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(a, b, d, e)


def draw_loss(path, panels):
    c = plot(path, 92)
    methods = (("plain", "Plain"), ("shield", "Shield"), ("hard", "Hard"), ("binary", "Binary"))
    for j, (mode, title) in enumerate((("visible", "Product named"), ("hidden", "Product hidden"))):
        x0 = 42 + j * 185
        x = lambda v: x0 + 1.94 * v
        label(c, x0, 82, title, 8.6, True)
        for t in (0, 10, 20, 30, 40, 50, 60, 70):
            line(c, x(t), 15, x(t), 75)
            label(c, x(t), 4, t, 7.6, align="center", color=TEXT)
        for i, (key, title) in enumerate(methods):
            y = 68 - 15 * i
            if not j:
                label(c, 0, y - 2.6, title, 8.2)
            info = panels[mode]["arms"][key]["measures"]["g_loss"]
            a, b = [x(100 * u) for u in info["ci"]]
            z = 100 * info["effect"]
            color = RED if key == "shield" else BLUE if key == "binary" else INK
            line(c, a, y, b, y, color, 1.25)
            for tick in [a, b]:
                line(c, tick, y - 2.4, tick, y + 2.4, color, .9)
            c.setFillColor(HexColor(color))
            c.circle(x(z), y, 2.5, stroke=0, fill=1)
            label(c, x(70) + 32, y - 2.6, f"{z:.2f}", 8, align="right", color=color)
    c.save()


def draw_frontier(path, folder):
    c = plot(path, 148)
    for j, (mode, title) in enumerate((("visible", "Product named"), ("hidden", "Product hidden"))):
        data = np.loadtxt(folder / f"{mode}_frontier.csv", delimiter=",", skiprows=1)
        gaps = data[:, 4:6]
        count = np.sum((gaps <= 3).all(axis=1))
        assert (len(gaps), count) == [(6330, 677), (7337, 0)][j]
        x0 = 35 + j * 190
        x = lambda z: x0 + z * 12.4
        y = lambda z: 28 + z * 8.0
        label(c, x0, 138, title, 8.6, True)
        label(c, x0, 127, f"{count:,} of {len(gaps):,} settings meet both limits", 7.6, color=TEXT)
        c.setFillColor(HexColor(BAND))
        c.rect(x(0), y(0), 12.4 * 3, 24, fill=1, stroke=0)
        for v in range(0, 13, 3):
            line(c, x(v), y(0), x(v), y(12))
            line(c, x(0), y(v), x(12), y(v))
            label(c, x(v), 17, v, 7.5, align="center", color=TEXT)
            label(c, x0 - 5, y(v) - 2.5, v, 7.5, align="right", color=TEXT)
        c.saveState()
        clip = c.beginPath()
        clip.rect(x(0) - 1, y(0) - 1, 12.4 * 12 + 2, 98)
        c.clipPath(clip, stroke=0)
        # Join consecutive distinct states in threshold order, preserving reversals.
        p = c.beginPath()
        for i, (a, b) in enumerate(gaps[np.r_[True, (np.diff(gaps, axis=0) != 0).any(axis=1)]]):
            (p.moveTo if i == 0 else p.lineTo)(x(a), y(b))
        c.setStrokeColor(HexColor(BLUE))
        c.setLineWidth(1.15)
        c.setLineJoin(1)
        c.drawPath(p)
        c.restoreState()
        a, b = gaps[gaps.sum(1).argmin()]
        if j:
            assert np.isclose(a + b, 8.25)
            c.setDash(2.2, 1.6)
            line(c, x(0), y(8.25), x(8.25), y(0), RED, .9)
            c.setDash()
            label(c, x(6.4), y(9), "Minimum sum", 7.9, color=RED)
            label(c, x(6.4), y(7.55), "8.25 pp", 8.3, True, color=RED)
        c.setFillColor(HexColor(RED))
        c.circle(x(a), y(b), 2.4, stroke=0, fill=1)
        label(c, x(6), 3, "Account accuracy drop (pp)", 8, align="center")
    c.saveState()
    c.translate(9, 76)
    c.rotate(90)
    label(c, 0, 0, "Card accuracy drop (pp)", 7.8, align="center")
    c.restoreState()
    c.save()
