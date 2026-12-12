"""Figure for the toy demo (synthetic data only).

Toy illustration on synthetic data. Inspired by Ortega-Fernandez et al.,
Anytime-valid detection of LLM weight exfiltration (arXiv:2610.11843).

matplotlib (Agg backend) is used when it is installed. When it is not, a small
standard library renderer writes a plainer black and white PNG of the same two
panels, so the demo never needs a package install.
"""

import math
import struct
import zlib

WIDTH, HEIGHT = 900, 600
XLABEL = "payload bits per response (log)"

_MPL_STYLES = {
    "sa_split": dict(marker="o", linestyle="-", color="black", markerfacecolor="black"),
    "sa_count": dict(marker="o", linestyle="--", color="black", markerfacecolor="white"),
    "sb_split": dict(marker="s", linestyle="-", color="0.5", markerfacecolor="0.5"),
    "sb_count": dict(marker="s", linestyle="--", color="0.5", markerfacecolor="white"),
}
_PNG_STYLES = {"sa_split": ("fs", 0), "sa_count": ("hs", 6),
               "sb_split": ("x", 0), "sb_count": ("+", 6)}

# 3x5 bitmap font, rows top to bottom, used only by the fallback renderer.
_GLYPHS = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111", "0": "111101101101111",
    "1": "010110010010111", "2": "110001010100111", "3": "110001010001110",
    "4": "101101111001001", "5": "111100110001110", "6": "011100111101111",
    "7": "111001010010010", "8": "111101111101111", "9": "111101111001110",
    " ": "000000000000000", ".": "000000000000010", "-": "000000111000000",
    "=": "000111000111000", "(": "001010010010001", ")": "100010010010100",
    ",": "000000000010100", "/": "001001010100100", ":": "000010000010000",
    "+": "000010111010000",
}


def _clean(s):
    """Points of one series that can go on log axes."""
    return [(x, r, l, t) for x, r, l, t in zip(s["x"], s["resp"], s["leak"], s["tags"])
            if x > 0 and r > 0 and l > 0]


def save_figure(path, series, floor_resp, title):
    """Write the two panel log-log figure. Returns the renderer name used."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        _matplotlib(plt, path, series, floor_resp, title)
        return "matplotlib"
    except Exception:
        _fallback(path, series, floor_resp, title)
        return "built-in png writer"


def _matplotlib(plt, path, series, floor_resp, title):
    """Figure with matplotlib, 900x600 px at dpi 120."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 5.0), dpi=120)
    for s in series:
        pts = _clean(s)
        if not pts:
            continue
        st = _MPL_STYLES.get(s["style"], {})
        xs = [p[0] for p in pts]
        axes[0].plot(xs, [p[1] for p in pts], label=s["label"], markersize=4, **st)
        axes[1].plot(xs, [p[2] for p in pts], markersize=4, **st)
        if s["annotate"]:
            for p in pts:
                axes[0].annotate(p[3], (p[0], p[1]), textcoords="offset points",
                                 xytext=(3, 3), fontsize=6)
    if floor_resp and floor_resp > 0:
        axes[0].axhline(floor_resp, color="0.3", linestyle=":", linewidth=1.0,
                        label="estimation noise floor")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("payload bits per response", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, which="major", color="0.88", linewidth=0.5)
    axes[0].set_ylabel("approx. responses to reach e = 100 (oracle)", fontsize=8)
    axes[1].set_ylabel("payload bits leaked by then", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6, frameon=False)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


class _Canvas:
    """Minimal grayscale pixel canvas for the fallback renderer."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.pix = bytearray(b"\xff" * (w * h))

    def dot(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.pix[y * self.w + x] = v

    def line(self, x0, y0, x1, y1, dash=0, width=1):
        """Bresenham line, optionally dashed and two pixels thick."""
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err, n = dx + dy, 0
        while True:
            if dash == 0 or (n // dash) % 2 == 0:
                for w in range(width):
                    self.dot(x0, y0 + w)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            n += 1

    def rect(self, x0, y0, x1, y1):
        self.line(x0, y0, x1, y0)
        self.line(x1, y0, x1, y1)
        self.line(x1, y1, x0, y1)
        self.line(x0, y1, x0, y0)

    def marker(self, x, y, kind):
        if kind == "fs":
            for a in range(-3, 4):
                for b in range(-3, 4):
                    self.dot(x + a, y + b)
        elif kind == "hs":
            self.rect(x - 4, y - 4, x + 4, y + 4)
        elif kind == "x":
            self.line(x - 4, y - 4, x + 4, y + 4, width=2)
            self.line(x - 4, y + 4, x + 4, y - 4, width=2)
        else:
            self.line(x - 5, y, x + 5, y, width=2)
            self.line(x, y - 5, x, y + 5)

    def text(self, x, y, s, scale=2):
        for ch in s.upper():
            g = _GLYPHS.get(ch, _GLYPHS[" "])
            for r in range(5):
                for c in range(3):
                    if g[r * 3 + c] == "1":
                        for a in range(scale):
                            for b in range(scale):
                                self.dot(x + c * scale + a, y + r * scale + b)
            x += 4 * scale


def _fmt(e):
    """Tick label for 10**e."""
    if 0 <= e <= 6:
        return str(10 ** e)
    if -3 <= e < 0:
        return "0." + "0" * (-e - 1) + "1"
    return "1E" + str(e)


def _log_range(vals):
    lo = math.floor(math.log10(min(vals)))
    hi = math.ceil(math.log10(max(vals)))
    return lo, (hi if hi > lo else lo + 1)


def _panel(cv, box, series, idx, ylabel, floor):
    """One log-log panel. idx 1 = responses, idx 2 = bits leaked."""
    x0, y0, x1, y1 = box
    pts_all = [_clean(s) for s in series]
    xs = [p[0] for pts in pts_all for p in pts]
    ys = [p[idx] for pts in pts_all for p in pts]
    if floor:
        ys.append(floor)
    if not xs:
        return
    lx0, lx1 = _log_range(xs)
    ly0, ly1 = _log_range(ys)

    def px(v):
        return int(round(x0 + (math.log10(v) - lx0) / (lx1 - lx0) * (x1 - x0)))

    def py(v):
        return int(round(y1 - (math.log10(v) - ly0) / (ly1 - ly0) * (y1 - y0)))

    cv.rect(x0, y0, x1, y1)
    for e in range(lx0, lx1 + 1):
        X, lab = px(10.0 ** e), _fmt(e)
        cv.line(X, y1, X, y1 + 6)
        cv.text(X - len(lab) * 4, y1 + 10, lab)
    for e in range(ly0, ly1 + 1):
        Y, lab = py(10.0 ** e), _fmt(e)
        cv.line(x0 - 6, Y, x0, Y)
        cv.text(x0 - 10 - len(lab) * 8, Y - 5, lab)
    cv.text(x0, y0 - 18, ylabel)
    cv.text((x0 + x1) // 2 - len(XLABEL) * 4, y1 + 30, XLABEL)
    if floor:
        Yf = py(floor)
        cv.line(x0, Yf, x1, Yf, dash=2)
    for s, pts in zip(series, pts_all):
        mk, dash = _PNG_STYLES.get(s["style"], ("fs", 0))
        prev = None
        for p in pts:
            X, Y = px(p[0]), py(p[idx])
            if prev:
                cv.line(prev[0], prev[1], X, Y, dash=dash, width=2)
            cv.marker(X, Y, mk)
            prev = (X, Y)


def _write_png(path, pix, w, h):
    """Write an 8-bit grayscale PNG with zlib and struct only."""
    raw = b"".join(b"\x00" + bytes(pix[y * w:(y + 1) * w]) for y in range(h))

    def chunk(tag, data):
        body = struct.pack(">I", len(data)) + tag + data
        return body + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def _fallback(path, series, floor_resp, title):
    """Plain black and white figure without any third party package."""
    cv = _Canvas(WIDTH, HEIGHT)
    cv.text(20, 10, title)
    _panel(cv, (90, 60, 430, 450), series, 1, "approx responses to reach e=100", floor_resp)
    _panel(cv, (530, 60, 870, 450), series, 2, "payload bits leaked by then", None)
    for i, s in enumerate(series):
        x, y = 40 + (i % 2) * 440, 505 + (i // 2) * 18
        mk, dash = _PNG_STYLES.get(s["style"], ("fs", 0))
        cv.line(x - 14, y + 5, x + 14, y + 5, dash=dash)
        cv.marker(x, y + 5, mk)
        cv.text(x + 24, y, s["label"])
    cv.text(20, 550, "dotted line in left panel: estimation noise floor")
    cv.text(20, 568, "matplotlib not found, plain built-in renderer used")
    _write_png(path, cv.pix, WIDTH, HEIGHT)
