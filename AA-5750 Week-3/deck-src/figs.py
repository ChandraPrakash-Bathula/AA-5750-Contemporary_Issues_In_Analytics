"""Figures for the Week-3 CNN deck (AA-5750 palette). Writes PNGs to ./fig and numbers to ./numbers.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import correlate2d, convolve2d

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fig"); os.makedirs(OUT, exist_ok=True)
INK, AMBER, TEAL, RED, GREY, LIGHT = "#1B1F24", "#E09F3E", "#335C67", "#9E2A2B", "#6B7280", "#EEF1F4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GREY, "axes.labelcolor": INK,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False})
NUM = {}

def save(fig, name, pad=0.05):
    fig.savefig(os.path.join(OUT, name), dpi=220, bbox_inches="tight", pad_inches=pad, facecolor="white")
    plt.close(fig)

def grid(ax, M, title=None, hl=None, hlc=AMBER, cmap="Greys_r", vmin=None, vmax=None, fmt="{:g}", fs=15, txt=True, tint=None):
    """Matrix as a numbered grid. hl = (r0, c0, h, w) highlight box."""
    M = np.asarray(M, float)
    if tint is not None:
        ax.imshow(np.ones_like(M), cmap="Greys", vmin=0, vmax=1)
        ax.imshow(M, cmap=tint, vmin=M.min() if vmin is None else vmin, vmax=M.max() if vmax is None else vmax, alpha=0.85)
    else:
        ax.imshow(M, cmap=cmap, vmin=M.min() if vmin is None else vmin, vmax=M.max() if vmax is None else vmax)
    h, w = M.shape
    lo = np.nanmin(M) if vmin is None else vmin; hi = np.nanmax(M) if vmax is None else vmax
    cm = plt.get_cmap(tint if tint is not None else cmap)
    for r in range(h):
        for c in range(w):
            ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fill=False, ec="#9AA3AD", lw=0.8))
            v = M[r, c]
            if txt and not np.isnan(v):
                frac = 0.5 if hi == lo else float(min(1.0, max(0.0, (v - lo) / (hi - lo))))
                rr, gg, bb, _ = cm(frac)
                if tint is not None: rr, gg, bb = [1 - 0.85 * (1 - x) for x in (rr, gg, bb)]
                lum = 0.299 * rr + 0.587 * gg + 0.114 * bb
                ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=fs, color=INK if lum > 0.55 else "white", fontweight="bold")
    if hl is not None:
        r0, c0, hh, ww = hl
        ax.add_patch(Rectangle((c0 - .5, r0 - .5), ww, hh, fill=False, ec=hlc, lw=4))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=15, color=INK, pad=8, fontweight="bold")


def row(items, name, height=4.4, unit=1.0, opw=0.9):
    """items: dicts {M, kw} for grids or strings for operators."""
    wr = [(it["M"].shape[1] * unit if isinstance(it, dict) else opw) for it in items]
    fig, axs = plt.subplots(1, len(items), figsize=(sum(wr) * 0.95 + 0.4, height), gridspec_kw={"width_ratios": wr})
    for a, it in zip(axs, items):
        if isinstance(it, dict): grid(a, it["M"], **it.get("kw", {}))
        else:
            a.axis("off"); a.text(0.5, 0.45, it, fontsize=30, ha="center", va="center", color=INK, transform=a.transAxes)
    save(fig, name)

# ---------------------------------------------------------------- the running image: a golden retriever
dog = Image.open(os.path.join(HERE, "oldmedia/image13.jpeg")).convert("RGB")
W0, H0 = dog.size
dog = dog.crop((int(W0 * .08), int(H0 * .02), int(W0 * .98), int(H0 * .98)))
dog_s = dog.resize((560, int(560 * dog.size[1] / dog.size[0])), Image.LANCZOS)
rgb = np.asarray(dog_s).astype(float)
gray = np.asarray(dog_s.convert("L")).astype(float)
NUM["dog_shape"] = list(rgb.shape)

# 1. grayscale + pixel patch
fig = plt.figure(figsize=(12, 5.4))
a1 = fig.add_axes([0.0, 0.0, 0.42, 1]); a1.imshow(gray, cmap="gray", vmin=0, vmax=255); a1.axis("off")
# patch around the eye
er, ec = 83, 122   # left eye of the dog (560-px-wide image)
P = gray[er:er + 8, ec:ec + 8]
pr, pc = er, ec
scale = 8
a1.add_patch(Rectangle((pc - 0.5, pr - 0.5), 8, 8, fill=False, ec=AMBER, lw=2.5))
small = gray[er - 24:er + 32, ec - 24:ec + 32]
a2 = fig.add_axes([0.45, 0.1, 0.18, 0.8]); a2.imshow(small, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); a2.axis("off")
a2.add_patch(Rectangle((23.5, 23.5), 8, 8, fill=False, ec=AMBER, lw=2.5)); a2.set_title("zoom", color=GREY, fontsize=12)
a3 = fig.add_axes([0.66, 0.02, 0.34, 0.96]); grid(a3, P.astype(int), fmt="{:.0f}", fs=11, vmin=0, vmax=255)
a3.set_title("8×8 patch = numbers 0–255", fontsize=14, color=INK, fontweight="bold")
save(fig, "gray_pixels.png")
NUM["gray_shape"] = list(gray.shape)

# 2. RGB channels of the same image
fig, axs = plt.subplots(1, 4, figsize=(14, 4.2))
axs[0].imshow(rgb.astype(np.uint8)); axs[0].set_title("RGB image  H×W×3", fontweight="bold", color=INK)
for i, (nm, cm) in enumerate([("Red", "Reds_r"), ("Green", "Greens_r"), ("Blue", "Blues_r")]):
    axs[i + 1].imshow(rgb[..., i], cmap=cm, vmin=0, vmax=255); axs[i + 1].set_title(f"{nm} channel  H×W", fontweight="bold", color=INK)
for a in axs: a.axis("off")
save(fig, "rgb_channels.png")
px = rgb[int(rgb.shape[0] * .45), int(rgb.shape[1] * .45)].astype(int); NUM["rgb_pixel"] = px.tolist()

# 3. Sobel-style edge maps on the real image
Kv = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], float)   # responds to vertical edges
Kh = Kv.T                                                     # responds to horizontal edges
g01 = gray / 255.0
Ev = correlate2d(g01, Kv, mode="valid"); Eh = correlate2d(g01, Kh, mode="valid")
fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
axs[0].imshow(g01, cmap="gray"); axs[0].set_title("input (grayscale)", fontweight="bold", color=INK)
lim = np.percentile(np.abs(Ev), 99.5)
axs[1].imshow(Ev, cmap="RdBu_r", vmin=-lim, vmax=lim); axs[1].set_title("vertical-edge filter", fontweight="bold", color=INK)
axs[2].imshow(Eh, cmap="RdBu_r", vmin=-lim, vmax=lim); axs[2].set_title("horizontal-edge filter", fontweight="bold", color=INK)
for a in axs: a.axis("off")
save(fig, "dog_edges.png")

# other classic hand-made filters
blur = np.ones((3, 3)) / 9; sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float)
lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
crop = g01[30:200, 60:260]   # the head
fig, axs = plt.subplots(2, 4, figsize=(14, 6.2), gridspec_kw={"height_ratios": [1, 2.6]})
for j, (nm, K) in enumerate([("identity", np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], float)), ("blur (box)", blur), ("sharpen", sharp), ("edges (Laplacian)", lap)]):
    grid(axs[0, j], K, fmt="{:.2g}", fs=10, cmap="Greys_r", vmin=K.min() - 1e-9, vmax=K.max() + 1e-9, title=nm)
    out = correlate2d(crop, K, mode="same", boundary="symm")
    if nm.startswith("edges"): axs[1, j].imshow(out, cmap="gray", vmin=-0.25, vmax=0.25)
    else: axs[1, j].imshow(np.clip(out, 0, 1), cmap="gray", vmin=0, vmax=1)
    axs[1, j].axis("off")
save(fig, "classic_filters.png")

# ---------------------------------------------------------------- hand calculation on a 6x6 image
X6 = np.array([[0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0],
               [0, 0, 9, 9, 9, 9],
               [0, 0, 9, 9, 9, 9],
               [0, 0, 9, 9, 9, 9],
               [0, 0, 9, 9, 9, 9]], float)
X6 = X6 / 9  # normalised 0/1 (dark background, bright square)
Yv = correlate2d(X6, Kv, mode="valid"); Yh = correlate2d(X6, Kh, mode="valid")
NUM["X6"] = X6.astype(int).tolist(); NUM["Yv"] = Yv.astype(int).tolist(); NUM["Yh"] = Yh.astype(int).tolist()

def conv_panel(name, X, K, Y, r, c, ktitle):
    row([{"M": X, "kw": dict(title="input image (6×6)", hl=(r, c, 3, 3), fs=15, vmin=0, vmax=1)}, "⋆",
         {"M": K, "kw": dict(title=ktitle, cmap="RdBu_r", vmin=-1.6, vmax=1.6, fs=17)}, "=",
         {"M": Y, "kw": dict(title="feature map (4×4)", hl=(r, c, 1, 1), cmap="RdBu_r", vmin=-3.5, vmax=3.5, fs=17)}], name, height=4.6)

conv_panel("conv_step1.png", X6, Kv, np.where(np.arange(16).reshape(4, 4) == 0, Yv, np.nan), 0, 0, "vertical filter")
conv_panel("conv_step2.png", X6, Kv, np.where(np.arange(16).reshape(4, 4) <= 5, Yv, np.nan), 1, 1, "vertical filter")
conv_panel("conv_vertical.png", X6, Kv, Yv, 2, 1, "vertical filter")
conv_panel("conv_horizontal.png", X6, Kh, Yh, 1, 2, "horizontal filter")
NUM["step2_window"] = X6[1:4, 1:4].astype(int).tolist(); NUM["step2_value"] = float(Yv[1, 1])
NUM["vert_window"] = X6[2:5, 1:4].astype(int).tolist(); NUM["vert_value"] = float(Yv[2, 1])

# ---------------------------------------------------------------- backprop by hand: 4x4 input, 3x3 kernel, 2x2 output
X4 = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1]], float)
T = correlate2d(X4, Kv, mode="valid")                 # target: what a vertical-edge detector would output
K0 = np.array([[0.2, -0.1, 0.0], [0.1, 0.3, -0.2], [0.0, 0.1, 0.2]])
b0 = 0.0
Y0 = correlate2d(X4, K0, mode="valid") + b0
L0 = 0.5 * np.sum((Y0 - T) ** 2)
dY = Y0 - T
dK = correlate2d(X4, dY, mode="valid")                # dL/dK = X ⋆ dY
db = dY.sum()
dX = convolve2d(dY, K0, mode="full")                  # dL/dX = full convolution of dY with K (= correlation with rot180 K)
eta = 0.05
K1 = K0 - eta * dK; b1 = b0 - eta * db
Y1 = correlate2d(X4, K1, mode="valid") + b1; L1 = 0.5 * np.sum((Y1 - T) ** 2)
r2 = lambda a: np.round(a, 2).tolist()
NUM.update(X4=X4.astype(int).tolist(), T=T.astype(int).tolist(), K0=r2(K0), Y0=r2(Y0), L0=round(L0, 3), dY=r2(dY), dK=r2(dK),
           db=round(db, 2), dX=r2(dX), K1=r2(K1), b1=round(b1, 3), Y1=r2(Y1), L1=round(L1, 3))
# a worked dK entry
NUM["dK00_terms"] = [[X4[i, j], dY[i, j]] for i in range(2) for j in range(2)]

def bp_panel(name, mats, titles, cmaps, rngs, ops):
    items = []
    for i, (M, t, cm, rg) in enumerate(zip(mats, titles, cmaps, rngs)):
        items.append({"M": M, "kw": dict(title=t, cmap=cm, vmin=rg[0], vmax=rg[1], fmt="{:.2g}", fs=14)})
        if i < len(ops): items.append(ops[i])
    row(items, name, height=4.0)

bp_panel("bp_forward.png", [X4, K0, Y0, T], ["input X", "random kernel K", "output Y", "target T"],
         ["Greys_r", "RdBu_r", "RdBu_r", "RdBu_r"], [(0, 1), (-0.4, 0.4), (-3.2, 3.2), (-3.2, 3.2)], ["⋆", "=", "vs"])
bp_panel("bp_dK.png", [X4, dY, dK], ["input X", "dL/dY = Y − T", "dL/dK"],
         ["Greys_r", "PuOr", "PuOr"], [(0, 1), (-3.2, 3.2), (-9, 9)], ["⋆", "="])
bp_panel("bp_dX.png", [np.pad(dY, 2), np.rot90(K0, 2), dX], ["dL/dY (zero-padded)", "K rotated 180°", "dL/dX"],
         ["PuOr", "RdBu_r", "PuOr"], [(-3.2, 3.2), (-0.4, 0.4), (-1, 1)], ["⋆", "="])

# ---------------------------------------------------------------- random init learns an edge detector on the real image
rng = np.random.default_rng(3)
src = np.asarray(dog_s.convert("L").resize((96, int(96 * dog_s.size[1] / dog_s.size[0])), Image.LANCZOS)).astype(float) / 255
src = src - src.mean()                                  # centred inputs, as in Week 2
tgt = correlate2d(src, Kv, mode="valid")
K = rng.normal(0, 0.3, (3, 3)); m = np.zeros_like(K); v = np.zeros_like(K)
snaps, losses = {}, []
for it in range(0, 401):
    Y = correlate2d(src, K, mode="valid")
    d = Y - tgt
    losses.append(0.5 * np.mean(d ** 2))
    if it in (0, 25, 100, 400): snaps[it] = (K.copy(), Y.copy())
    g = correlate2d(src, d, mode="valid") / d.size          # dL/dK = X ⋆ dY
    t = it + 1; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
    K -= 0.05 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)   # Adam, lr 0.05
K = snaps[400][0]
NUM["learn_final_K"] = r2(K); NUM["learn_loss0"] = float(losses[0]); NUM["learn_lossN"] = float(losses[-1])
fig = plt.figure(figsize=(14, 6.4))
for j, it in enumerate([0, 25, 100, 400]):
    Kk, Yk = snaps[it]
    ak = fig.add_axes([0.02 + j * 0.205, 0.55, 0.12, 0.38]); grid(ak, Kk, fmt="{:.1f}", fs=11, cmap="RdBu_r", vmin=-1.3, vmax=1.3)
    ak.set_title(f"step {it}", fontweight="bold", color=INK)
    ay = fig.add_axes([0.0 + j * 0.205, 0.04, 0.19, 0.46]); lim = np.percentile(np.abs(tgt), 99.5)
    ay.imshow(Yk, cmap="RdBu_r", vmin=-lim, vmax=lim); ay.axis("off")
al = fig.add_axes([0.86, 0.14, 0.14, 0.7]); al.plot(losses, color=TEAL, lw=2.5); al.set_yscale("log")
al.set_title("loss", fontweight="bold", color=INK); al.set_xlabel("step")
save(fig, "learn_filter.png")

# ---------------------------------------------------------------- padding and stride
def cover(n, k, p, s):
    C = np.zeros((n + 2 * p, n + 2 * p))
    for r in range(0, n + 2 * p - k + 1, s):
        for c in range(0, n + 2 * p - k + 1, s): C[r:r + k, c:c + k] += 1
    return C[p:p + n, p:p + n]
fig, axs = plt.subplots(1, 2, figsize=(11, 5))
grid(axs[0], cover(6, 3, 0, 1), title="no padding: times each pixel is used", cmap="YlOrBr", vmin=0, vmax=9, fs=16, fmt="{:.0f}")
grid(axs[1], cover(6, 3, 1, 1), title="padding = 1", cmap="YlOrBr", vmin=0, vmax=9, fs=16, fmt="{:.0f}")
save(fig, "padding_coverage.png")

Xp = np.pad(X6, 1)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [8, 6]})
grid(axs[0], Xp, title="6×6 image + 1 ring of zeros = 8×8", hl=(0, 0, 3, 3), fs=13, vmin=0, vmax=1)
for i in range(8):
    for j in range(8):
        if i in (0, 7) or j in (0, 7): axs[0].add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=True, fc=AMBER, alpha=0.25, ec="none"))
grid(axs[1], correlate2d(Xp, Kv, mode="valid"), title="output stays 6×6 ('same')", cmap="RdBu_r", vmin=-3.5, vmax=3.5, fs=14, fmt="{:.0f}")
save(fig, "padding_same.png")

# stride on a 7x7 grid: where the window lands
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
for a, s, t in [(axs[0], 1, "stride 1 → 5×5 output"), (axs[1], 2, "stride 2 → 3×3 output")]:
    grid(a, np.zeros((7, 7)), txt=False, cmap="Greys", vmin=0, vmax=1)
    cols = [AMBER, TEAL, RED]
    for k, c0 in enumerate([0, s, 2 * s]):
        a.add_patch(Rectangle((c0 - .5 + 0.06 * k, -.5 + 0.06 * k), 3 - 0.12 * k, 3 - 0.12 * k, fill=False, ec=cols[k], lw=3.5))
        a.text(c0 + 1, 3.25, f"pos {k + 1}", color=cols[k], ha="center", fontsize=12, fontweight="bold")
    a.set_title(t, fontweight="bold", color=INK, fontsize=16)
save(fig, "stride.png")

# shrinking without padding across layers
fig, ax = plt.subplots(figsize=(7.5, 4.4))
layers = np.arange(0, 11)
ax.plot(layers, 32 - 2 * layers, "o-", color=RED, lw=2.5, label="no padding: −2 per 3×3 layer")
ax.plot(layers, np.full_like(layers, 32), "o-", color=TEAL, lw=2.5, label="padding = 1 ('same')")
ax.set_xlabel("number of 3×3 conv layers"); ax.set_ylabel("feature-map width"); ax.set_ylim(0, 36); ax.legend(frameon=False, loc="lower left")
ax.set_title("32×32 input", color=INK, fontweight="bold")
save(fig, "shrink.png")

# ---------------------------------------------------------------- RGB convolution: 3x3x3 patch, 2x2x3 kernel
P3 = np.round(rgb[er + 4:er + 7, ec - 62:ec - 59] / 255, 1)   # 3x3 patch from the dog (fur)
P3 = np.array([[[0.9, 0.7, 0.4], [0.8, 0.6, 0.3], [0.6, 0.4, 0.2]],
               [[0.9, 0.7, 0.4], [0.7, 0.5, 0.3], [0.5, 0.3, 0.2]],
               [[0.8, 0.6, 0.3], [0.6, 0.4, 0.2], [0.4, 0.3, 0.1]]])   # rows × cols × (R,G,B), golden fur getting darker
KR = np.array([[1, 0], [0, -1]], float); KG = np.array([[0.5, 0], [0, -0.5]]); KB = np.array([[0, 1], [-1, 0]], float); bias = 0.1
YR = correlate2d(P3[..., 0], KR, mode="valid"); YG = correlate2d(P3[..., 1], KG, mode="valid"); YB = correlate2d(P3[..., 2], KB, mode="valid")
Yrgb = YR + YG + YB + bias
NUM.update(P3R=P3[..., 0].tolist(), P3G=P3[..., 1].tolist(), P3B=P3[..., 2].tolist(), KR=KR.tolist(), KG=KG.tolist(), KB=KB.tolist(), bias=bias,
           YR=r2(YR), YG=r2(YG), YB=r2(YB), Yrgb=r2(Yrgb))
fig, axs = plt.subplots(3, 7, figsize=(14, 8.6), gridspec_kw={"width_ratios": [3, 0.7, 2, 0.7, 2, 0.9, 2]})
for i, (nm, cm, Kc, Yc) in enumerate([("R", "Reds", KR, YR), ("G", "Greens", KG, YG), ("B", "Blues", KB, YB)]):
    grid(axs[i, 0], P3[..., i], title=f"{nm} channel", tint=cm, vmin=0, vmax=1.2, fmt="{:.1f}", fs=15, hl=(0, 0, 2, 2))
    grid(axs[i, 2], Kc, title=f"kernel slice $K_{nm}$", cmap="RdBu_r", vmin=-1.5, vmax=1.5, fmt="{:g}", fs=15)
    grid(axs[i, 4], Yc, title=f"{nm} ⋆ $K_{nm}$", cmap="RdBu_r", vmin=-1, vmax=1, fmt="{:.2f}", fs=14)
    for j, op in [(1, "⋆"), (3, "=")]:
        axs[i, j].axis("off"); axs[i, j].text(0.5, 0.42, op, fontsize=28, ha="center", va="center", transform=axs[i, j].transAxes)
    axs[i, 5].axis("off"); axs[i, 6].axis("off")
axs[1, 5].text(0.5, 0.42, "Σ", fontsize=34, ha="center", va="center", color=AMBER, fontweight="bold", transform=axs[1, 5].transAxes)
grid(axs[1, 6], Yrgb, title="sum + bias 0.1", cmap="RdBu_r", vmin=-1, vmax=1, fmt="{:.2f}", fs=15, hl=(0, 0, 1, 1))
save(fig, "rgb_conv.png")

# RGB backward: dY given, dK_c = X_c ⋆ dY, db = sum dY
dYr = np.array([[0.5, -0.2], [0.1, 0.3]])
dKR = correlate2d(P3[..., 0], dYr, mode="valid"); dKG = correlate2d(P3[..., 1], dYr, mode="valid"); dKB = correlate2d(P3[..., 2], dYr, mode="valid")
dXR = convolve2d(dYr, KR, mode="full"); dXG = convolve2d(dYr, KG, mode="full"); dXB = convolve2d(dYr, KB, mode="full")
NUM.update(dYr=dYr.tolist(), dKR=r2(dKR), dKG=r2(dKG), dKB=r2(dKB), dbr=round(dYr.sum(), 2), dXR=r2(dXR), dXG=r2(dXG), dXB=r2(dXB))
fig, axs = plt.subplots(3, 4, figsize=(13, 8.4), gridspec_kw={"width_ratios": [3, 2, 2, 3]})
for i, (nm, cm, dKc, dXc) in enumerate([("R", "Reds", dKR, dXR), ("G", "Greens", dKG, dXG), ("B", "Blues", dKB, dXB)]):
    grid(axs[i, 0], P3[..., i], title=f"{nm} channel $X_{nm}$", tint=cm, vmin=0, vmax=1.2, fmt="{:.1f}", fs=14)
    grid(axs[i, 1], dYr, title="dL/dY (shared)", cmap="PuOr", vmin=-0.6, vmax=0.6, fmt="{:g}", fs=14)
    grid(axs[i, 2], dKc, title=f"dL/d$K_{nm}$", cmap="PuOr", vmin=-0.8, vmax=0.8, fmt="{:.2f}", fs=14)
    grid(axs[i, 3], dXc, title=f"dL/d$X_{nm}$", cmap="PuOr", vmin=-0.6, vmax=0.6, fmt="{:.2f}", fs=13)
save(fig, "rgb_backward.png")

# ---------------------------------------------------------------- max pooling forward / backward
F4 = np.array([[1, 3, 2, 1], [4, 6, 5, 0], [3, 1, 1, 2], [0, 2, 7, 4]], float)
Pm = F4.reshape(2, 2, 2, 2).max(axis=(1, 3))
G = np.array([[0.5, -0.3], [0.2, 0.8]])
dF = np.zeros_like(F4)
for i in range(2):
    for j in range(2):
        blk = F4[2 * i:2 * i + 2, 2 * j:2 * j + 2]; r, c = np.unravel_index(blk.argmax(), blk.shape); dF[2 * i + r, 2 * j + c] = G[i, j]
NUM.update(F4=F4.astype(int).tolist(), Pm=Pm.astype(int).tolist(), G=G.tolist(), dF=dF.tolist())
row([{"M": F4, "kw": dict(title="feature map 4×4", cmap="YlOrBr", vmin=0, vmax=9, fs=17, fmt="{:.0f}")}, "→",
     {"M": Pm, "kw": dict(title="max pool 2×2", cmap="YlOrBr", vmin=0, vmax=9, fs=17, fmt="{:.0f}")}], "pool_fwd.png", height=4.0)
row([{"M": G, "kw": dict(title="gradient from above", cmap="PuOr", vmin=-1, vmax=1, fs=16, fmt="{:g}")}, "→",
     {"M": dF, "kw": dict(title="routed to the max positions", cmap="PuOr", vmin=-1, vmax=1, fs=16, fmt="{:g}")}], "pool_bwd.png", height=4.0)

# ---------------------------------------------------------------- why an MLP fails: shift a digit by 3 pixels
def digit(dx):
    im = Image.new("L", (28, 28), 0); d = ImageDraw.Draw(im)
    d.line([(6 + dx, 6), (20 + dx, 6)], fill=255, width=3); d.line([(20 + dx, 6), (11 + dx, 23)], fill=255, width=3)
    return np.asarray(im).astype(float) / 255
A, B = digit(-3), digit(3)
corr = float(np.corrcoef(A.ravel(), B.ravel())[0, 1]); NUM["shift_corr"] = round(corr, 2)
fig = plt.figure(figsize=(14, 5))
for k, (M, t) in enumerate([(A, "a '7'"), (B, "same '7', moved 6 pixels right")]):
    ax = fig.add_axes([0.0 + k * 0.17, 0.3, 0.15, 0.62]); ax.imshow(M, cmap="gray"); ax.axis("off"); ax.set_title(t, fontsize=12, color=INK, fontweight="bold")
    ax2 = fig.add_axes([0.37, 0.62 - k * 0.32, 0.62, 0.18]); ax2.imshow(M.ravel()[None, :], cmap="gray", aspect="auto"); ax2.set_yticks([])
    ax2.set_xticks([0, 196, 392, 588, 783]); ax2.set_title(f"flattened to 784 inputs (MLP view)", fontsize=12, color=GREY, loc="left")
fig.text(0.37, 0.08, f"Pixel-by-pixel correlation between the two vectors: {corr:.2f}.  To an MLP these are almost unrelated inputs.", fontsize=14, color=RED, fontweight="bold")
save(fig, "mlp_shift.png")

# parameter explosion
fig, ax = plt.subplots(figsize=(8.5, 4.6))
labels = ["MLP layer\n224×224×3 → 1,000", "Conv layer\n64 filters 3×3×3"]
vals = [224 * 224 * 3 * 1000 + 1000, 64 * 27 + 64]
bars = ax.bar(labels, vals, color=[RED, TEAL], width=0.55); ax.set_yscale("log"); ax.set_ylabel("trainable parameters (log scale)")
for bb, v in zip(bars, vals): ax.text(bb.get_x() + bb.get_width() / 2, v * 1.4, f"{v:,}", ha="center", fontsize=15, fontweight="bold", color=INK)
ax.set_ylim(100, 1e10)
save(fig, "param_compare.png")
NUM["mlp_params"] = vals[0]; NUM["conv_params"] = vals[1]

# ---------------------------------------------------------------- Hubel & Wiesel orientation tuning (schematic)
fig = plt.figure(figsize=(12, 4.6))
angles = [0, 30, 60, 90, 120, 150]
resp = np.exp(-0.5 * ((np.array(angles) - 90) / 22) ** 2)
for k, ang in enumerate(angles):
    ax = fig.add_axes([0.02 + k * 0.105, 0.55, 0.09, 0.38]); ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((-1, -1), 2, 2, fc="#111", ec="none"))
    t = np.deg2rad(ang); ax.plot([-0.8 * np.cos(t), 0.8 * np.cos(t)], [-0.8 * np.sin(t), 0.8 * np.sin(t)], color="white", lw=6, solid_capstyle="round")
    ax.text(0, -1.35, f"{ang}°", ha="center", color=INK, fontsize=12)
    ax2 = fig.add_axes([0.02 + k * 0.105, 0.08, 0.09, 0.3]); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    rr = np.random.default_rng(k); n = int(2 + 26 * resp[k]); xs = np.sort(rr.uniform(0, 1, n))
    for x in xs: ax2.plot([x, x], [0.15, 0.85], color=AMBER if resp[k] > 0.5 else GREY, lw=1.5)
ax3 = fig.add_axes([0.7, 0.18, 0.28, 0.7]); th = np.linspace(0, 180, 200)
ax3.plot(th, np.exp(-0.5 * ((th - 90) / 22) ** 2), color=TEAL, lw=3); ax3.set_xlabel("bar orientation (°)"); ax3.set_ylabel("firing rate"); ax3.set_xticks([0, 45, 90, 135, 180]); ax3.set_yticks([])
ax3.set_title("one 'simple cell'", color=INK, fontweight="bold")
fig.text(0.02, 0.45, "neuron spikes →", color=GREY, fontsize=11)
save(fig, "hubel.png")

json.dump(NUM, open(os.path.join(HERE, "numbers.json"), "w"), indent=1)
print(json.dumps({k: NUM[k] for k in ["Yv", "Yh", "Y0", "L0", "dK", "db", "K1", "L1", "learn_final_K", "learn_loss0", "learn_lossN", "Yrgb", "shift_corr", "dKR", "rgb_pixel"]}))

# ---------------------------------------------------------------- CV tasks on the same dog
mask = (np.asarray(dog_s.convert("L")) < 235)
from scipy import ndimage
mask = ndimage.binary_opening(ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=3)), iterations=2)
lab, n = ndimage.label(mask); sizes = ndimage.sum(mask, lab, range(1, n + 1)); mask = lab == (np.argmax(sizes) + 1)
ys, xs = np.where(mask)
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
base = rgb.astype(np.uint8)
axs[0].imshow(base); axs[0].set_title("Classification: what is it?", fontweight="bold", color=INK)
axs[0].text(20, 40, "dog  0.97", fontsize=18, color="white", fontweight="bold", bbox=dict(fc=TEAL, ec="none", pad=6))
axs[1].imshow(base); axs[1].set_title("Detection: what and where?", fontweight="bold", color=INK)
axs[1].add_patch(Rectangle((xs.min(), ys.min()), xs.max() - xs.min(), ys.max() - ys.min(), fill=False, ec=AMBER, lw=4))
axs[1].text(xs.min(), ys.min() - 10, "dog", fontsize=16, color="white", fontweight="bold", bbox=dict(fc=AMBER, ec="none", pad=4))
ov = base.copy().astype(float); ov[mask] = 0.45 * ov[mask] + 0.55 * np.array([158, 42, 43]); ov[~mask] = 0.6 * ov[~mask] + 0.4 * 255
axs[2].imshow(ov.astype(np.uint8)); axs[2].set_title("Segmentation: which pixels?", fontweight="bold", color=INK)
for a in axs: a.axis("off")
save(fig, "cv_tasks.png")
NUM["mask_frac"] = round(float(mask.mean()), 3)

# ---------------------------------------------------------------- ImageNet top-5 error by year (ILSVRC winners)
yrs = ["2010", "2011", "2012\nAlexNet", "2013", "2014\nGoogLeNet", "2015\nResNet", "2016", "2017\nSENet"]
err = [28.2, 25.8, 16.4, 11.7, 6.7, 3.57, 2.99, 2.25]
fig, ax = plt.subplots(figsize=(10, 4.8))
cols = [GREY, GREY, AMBER, TEAL, TEAL, TEAL, TEAL, TEAL]
bars = ax.bar(yrs, err, color=cols, width=0.62)
for bb, v in zip(bars, err): ax.text(bb.get_x() + bb.get_width() / 2, v + 0.6, f"{v:g}%", ha="center", fontsize=13, fontweight="bold", color=INK)
ax.axhline(5.1, color=RED, ls="--", lw=2); ax.text(7.45, 5.8, "human ≈ 5.1%", color=RED, ha="right", fontsize=12, fontweight="bold")
ax.set_ylabel("top-5 error (%)"); ax.set_ylim(0, 36)
ax.text(-0.3, 33.5, "hand-crafted features", color=GREY, fontsize=12); ax.text(2.6, 33.5, "deep CNNs (learned features)", color=TEAL, fontsize=12, fontweight="bold")
save(fig, "imagenet.png")

# ---------------------------------------------------------------- one gradient step on the 3x3 kernel
row([{"M": K0, "kw": dict(title="K (random)", cmap="RdBu_r", vmin=-1, vmax=1, fmt="{:.2g}", fs=15)}, "− 0.05 ×",
     {"M": dK, "kw": dict(title="dL/dK", cmap="PuOr", vmin=-9, vmax=9, fmt="{:.2g}", fs=15)}, "=",
     {"M": K1, "kw": dict(title="K after 1 step", cmap="RdBu_r", vmin=-1, vmax=1, fmt="{:.2f}", fs=15)}], "bp_update.png", height=3.9, opw=2.3)
json.dump(NUM, open(os.path.join(HERE, "numbers.json"), "w"), indent=1)
