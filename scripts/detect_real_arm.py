"""Classical landmark detection on a real forearm photo (2-D, no depth camera).

Same steps as the project's vision pipeline:
skin segmentation -> largest region -> arm axis (PCA) -> width profile ->
wrist crease (narrowest section between hand and forearm) -> thumb side ->
anatomical rules for the NCS sites.

Without a depth camera or checkerboard, the pixel scale is estimated from the
wrist width at the crease, assumed to be 6.0 cm (adult average). That makes the
8 cm wrist-site distance approximate.
"""
import sys
import cv2
import numpy as np

HAND_LENGTH_CM = float(sys.argv[3]) if len(sys.argv) > 3 else 18.5
# hand length = wrist crease to middle fingertip. 18.5 cm is the adult male average;
# pass your own measured value as the 3rd argument for an exact scale.
WRIST_WIDTH_CM = 6.0          # only used as a cross-check now
APB_FROM_CREASE_CM = (2.5, 3.0)   # belly of APB: midpoint of crease centre and thumb MCP (measured on this photo)
WRIST_SITE_LATERAL_CM = 0.4   # median nerve, slightly radial of the midline
APB_TO_WRIST_SITE_CM = 8.0    # standard distal distance
FOREARM_LENGTH_CM = 25.0      # wrist crease to elbow crease, for the elbow estimate

src, out = sys.argv[1], sys.argv[2]
img = cv2.imread(src)
H, W = img.shape[:2]

# 1. skin segmentation
ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
# adaptive thresholds: Otsu on red-chroma (Cr) and saturation, never below the old fixed values
cr_t, _ = cv2.threshold(ycc[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
s_t, _ = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cr_t, s_t = max(139, cr_t), max(50, 0.9 * s_t)
print(f"skin thresholds: Cr > {cr_t:.0f}, S > {s_t:.0f}")
mask = ((ycc[..., 1] > cr_t) & (hsv[..., 1] > s_t)).astype(np.uint8) * 255
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
c = max(cnts, key=cv2.contourArea)
blob = np.zeros_like(mask)
cv2.drawContours(blob, [c], -1, 255, -1)

# 2. arm axis
ys, xs = np.nonzero(blob)
P = np.stack([xs, ys], 1).astype(float)
mean = P.mean(0)
ax = np.linalg.svd(P - mean, full_matrices=False)[2][0]
# proximal end = the end where the arm leaves the image
s = (P - mean) @ ax
edge = (xs <= 2) | (xs >= W - 3) | (ys <= 2) | (ys >= H - 3)
if edge.any() and np.mean(s[edge]) < 0:
    ax = -ax                      # make +axis point towards the edge (proximal)
ax = -ax                          # final: +axis points from elbow side to the hand
perp = np.array([-ax[1], ax[0]])
s = (P - mean) @ ax
t = (P - mean) @ perp
s0, s1 = s.min(), s.max()          # s0 proximal (image edge), s1 fingertips
nb = int(s1 - s0) + 1
bins = np.clip((s - s0).astype(int), 0, nb - 1)
lo = np.full(nb, np.inf); hi = np.full(nb, -np.inf)
np.minimum.at(lo, bins, t); np.maximum.at(hi, bins, t)
width = np.where(np.isfinite(lo), hi - lo, 0)
width = np.convolve(width, np.ones(15) / 15, "same")
centre = np.where(np.isfinite(lo), (hi + lo) / 2, 0)

# 3. wrist crease: narrowest section 35-75 % of the way from the image edge to the fingertips
a, b = int(0.30 * nb), int(0.85 * nb)
# the distal forearm is almost parallel-sided: the crease is the DISTAL end of the
# narrow zone, just before the palm widens (a plain argmin drifts towards the elbow)
w_min = float(np.min(width[a:b]))
narrow = np.flatnonzero(width[a:b] <= w_min * 1.06)
i_w = a + int(narrow[-1])
# refine: the skin crease itself is a thin dark line -> a peak of fine texture (high-pass)
# between the end of the narrow zone and the point where the palm has clearly widened
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
hp = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 3))
j_end = i_w
while j_end < nb - 1 and width[j_end] < 1.30 * w_min:
    j_end += 1
tex = np.zeros(nb)
for i in range(max(0, i_w - 5), min(nb, j_end + 1)):
    q = [mean + ax * (s0 + i) + perp * (centre[i] + f * width[i] / 4) for f in np.linspace(-1, 1, 15)]
    v = [hp[int(y), int(x)] for x, y in q if 0 <= int(x) < W and 0 <= int(y) < H]
    tex[i] = np.mean(v) if v else 0
tex_s = np.convolve(tex, np.ones(3) / 3, "same")
i_old = i_w
i_w = i_w + int(np.argmax(tex_s[i_w:j_end + 1]))
print(f"crease refined by {i_w - i_old} px (texture peak {tex_s[i_w]:.2f})")
wrist_px = width[i_w]
hand_px = s1 - (s0 + i_w)                  # crease -> fingertip along the arm axis
px_per_cm = hand_px / HAND_LENGTH_CM
print(f"scale from hand length: {px_per_cm:.1f} px/cm; wrist-width scale would be {wrist_px / WRIST_WIDTH_CM:.1f}")

# 4. thumb side: more hand pixels on that side of the forearm centreline
# the thenar bulge (and the thumb) stick out on the thumb side just past the crease:
# compare how far each edge reaches from the wrist centreline 1-5 cm distal of the crease
band = slice(i_w + int(1.0 * px_per_cm), min(nb, i_w + int(5.0 * px_per_cm)))
ext_pos = np.nanmax(hi[band]) - centre[i_w]
ext_neg = centre[i_w] - np.nanmin(lo[band])
if max(ext_pos, ext_neg) / max(1, min(ext_pos, ext_neg)) < 1.2:
    # ambiguous (thumb lying alongside the hand): use the thumb tip, the furthest-reaching point up to 10 cm
    band = slice(i_w + int(1.0 * px_per_cm), min(nb, i_w + int(10.0 * px_per_cm)))
    ext_pos = np.nanmax(hi[band]) - centre[i_w]
    ext_neg = centre[i_w] - np.nanmin(lo[band])
side = 1 if ext_pos > ext_neg else -1
print(f"thumb side test: +side reach {ext_pos:.0f} px, -side reach {ext_neg:.0f} px")

def pt(cm_from_crease, lateral_cm):
    i = int(np.clip(i_w + cm_from_crease * px_per_cm, 0, nb - 1))
    ci = centre[min(i, i_w)]
    return mean + ax * (s0 + i) + perp * (ci + side * lateral_cm * px_per_cm)

crease_pt = mean + ax * (s0 + i_w) + perp * centre[i_w]
apb = pt(*APB_FROM_CREASE_CM)
wrist_site = pt(APB_FROM_CREASE_CM[0] - APB_TO_WRIST_SITE_CM, WRIST_SITE_LATERAL_CM)

# 5. elbow fold: the forearm skin darkens where it enters the cubital fossa.
#    Sample brightness along the axis (central half of the arm) and take the steepest drop
L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(float)
prof = np.full(nb, np.nan)
for i in range(nb):
    if width[i] <= 0: continue
    q = [mean + ax * (s0 + i) + perp * (centre[i] + f * width[i] / 4) for f in np.linspace(-1, 1, 9)]
    v = [L[int(y), int(x)] for x, y in q if 0 <= int(x) < W and 0 <= int(y) < H]
    prof[i] = np.mean(v) if v else np.nan
lo_i = max(int(i_w - 34 * px_per_cm), 15); hi_i = int(i_w - 18 * px_per_cm)   # 18-34 cm proximal
ps = np.convolve(np.nan_to_num(prof, nan=np.nanmean(prof)), np.ones(21) / 21, "same")
d = np.gradient(ps)                                   # skin darkens entering the cubital fossa
i_e = lo_i + int(np.argmax(d[lo_i:hi_i]))
forearm_px = i_w - i_e
# two independent references for the scale: hand length and forearm length (adult male averages)
FOREARM_CM = 26.5
scale_hand = hand_px / HAND_LENGTH_CM
scale_fore = forearm_px / FOREARM_CM
print(f"scale check: hand {scale_hand:.1f} px/cm, forearm {scale_fore:.1f} px/cm, "
      f"difference {100*abs(scale_hand-scale_fore)/scale_hand:.0f}%")
px_per_cm = (scale_hand + scale_fore) / 2
crease_pt = mean + ax * (s0 + i_w) + perp * centre[i_w]
# APB lateral position: 60 % of the way from the wrist centreline to the thumb-side outline
# at that level (max 3 cm), so it stays on the thenar whether the thumb is spread or not
i_a = int(np.clip(i_w + APB_FROM_CREASE_CM[0] * px_per_cm, 0, nb - 1))
reach = (hi[i_a] - centre[i_w]) if side > 0 else (centre[i_w] - lo[i_a])
apb_lat_cm = min(APB_FROM_CREASE_CM[1], 0.6 * reach / px_per_cm)
apb = pt(APB_FROM_CREASE_CM[0], apb_lat_cm)
_along = (APB_TO_WRIST_SITE_CM**2 - (apb_lat_cm - WRIST_SITE_LATERAL_CM)**2) ** 0.5  # straight-line 8 cm
wrist_site = pt(APB_FROM_CREASE_CM[0] - _along, WRIST_SITE_LATERAL_CM)
print(f"APB lateral {apb_lat_cm:.1f} cm (thumb-side reach {reach / px_per_cm:.1f} cm)")
elbow_fold = mean + ax * (s0 + i_e) + perp * centre[i_e]
elbow = elbow_fold - perp * side * 1.0 * px_per_cm     # median nerve: ~1 cm ulnar of the centre, at the fold
elbow_in = True

print(f"image {W}x{H}, wrist width {wrist_px:.0f} px -> {px_per_cm:.1f} px/cm (assumed {WRIST_WIDTH_CM} cm)")
print("thumb side:", "image right" if (perp * side)[0] > 0 else "image left")
print("final scale", round(px_per_cm,1), "crease", crease_pt.round(), "APB", apb.round(), "wrist site", wrist_site.round(),
      "elbow", elbow.round(), "inside image" if elbow_in else "OUTSIDE image")


from PIL import Image, ImageDraw, ImageFont
S = 2
vis = cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
ov = vis.copy()
cv2.drawContours(ov, [c * S], -1, (90, 200, 90), 3, cv2.LINE_AA)
vis = cv2.addWeighted(ov, 0.85, vis, 0.15, 0)
def axial(p): return int(np.clip(round((p - mean) @ ax - s0), 0, nb - 1))
def line_across(p, col):
    hw = width[axial(p)] / 2 + 6
    a_ = ((p + perp * hw) * S).astype(int); b_ = ((p - perp * hw) * S).astype(int)
    cv2.line(vis, tuple(a_), tuple(b_), (255, 255, 255), 7, cv2.LINE_AA)
    cv2.line(vis, tuple(a_), tuple(b_), col, 3, cv2.LINE_AA)
line_across(crease_pt, (200, 60, 200))
line_across(elbow_fold, (200, 60, 200))
im = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(im)
import os
FS = float(os.environ.get("FONT_SCALE", "1"))
fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(34 * FS))
fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", int(26 * FS))
def rgb(b): return (b[2], b[1], b[0])

# labels go on the side of the arm with more free image space; the 8 cm bracket on the other
def room(d):
    q = mean + perp * centre[i_w]
    k = []
    for comp, lim in ((0, W), (1, H)):
        if abs(d[comp]) > 1e-6:
            k.append(((lim - q[comp]) if d[comp] > 0 else q[comp]) / abs(d[comp]))
    return min(k)
ldir = perp if room(perp) >= room(-perp) else -perp

def edge_offset(p, d):
    """distance from p to the arm outline along direction d, plus a margin"""
    for r in range(0, 400):
        q = p + d * r
        x, y = int(q[0]), int(q[1])
        if not (0 <= x < W and 0 <= y < H) or blob[y, x] == 0:
            return r
    return 400

def label(p, title, sub, col):
    q = p * S
    r = (edge_offset(p, ldir) + 34) * S
    A = q + ldir * r
    w = max(dr.textlength(title, font=fb), dr.textlength(sub, font=fs)) + 28; h = 82 * FS
    if abs(ldir[0]) >= abs(ldir[1]):          # labels to the left/right
        x0 = A[0] if ldir[0] > 0 else A[0] - w; y0 = A[1] - h / 2
    else:                                     # labels above/below
        x0 = A[0] - w / 2; y0 = A[1] if ldir[1] > 0 else A[1] - h
    x0 = float(np.clip(x0, 6, im.width - w - 6)); y0 = float(np.clip(y0, 6, im.height - h - 6))
    cx, cy = np.clip(A[0], x0, x0 + w), np.clip(A[1], y0, y0 + h)
    dr.line([tuple(q), (cx, cy)], fill=(255, 255, 255), width=8)
    dr.line([tuple(q), (cx, cy)], fill=rgb(col), width=4)
    dr.rounded_rectangle([x0, y0, x0 + w, y0 + h], 10, fill=(255, 255, 255), outline=rgb(col), width=3)
    dr.text((x0 + 14, y0 + 6), title, font=fb, fill=rgb(col))
    dr.text((x0 + 14, y0 + 46 * FS), sub, font=fs, fill=(70, 70, 70))

def marker(p, col):
    q = tuple(p * S)
    for rad, wd, cl in ((22, 8, (255, 255, 255)), (20, 5, rgb(col))):
        dr.ellipse([q[0] - rad, q[1] - rad, q[0] + rad, q[1] + rad], outline=cl, width=wd)
    dr.ellipse([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=rgb(col))

# 8 cm bracket on the opposite side, parallel to the arm axis
bd = -ldir
off = max(edge_offset(apb, bd), edge_offset(wrist_site, bd), edge_offset(crease_pt, bd)) + 22
pa = (mean + ax * ((apb - mean) @ ax)) + perp * ((apb - mean) @ perp)
def on_rail(p):   # same distance from the wrist centreline for both ends -> bracket parallel to the arm
    return mean + ax * ((p - mean) @ ax) + perp * (centre[i_w] + (bd @ perp) * (width[i_w] / 2 + off * 0 + max(edge_offset(apb, bd), edge_offset(wrist_site, bd)) * 0 + rail))
rail = max(abs((apb + bd * edge_offset(apb, bd) - mean - perp * centre[i_w]) @ perp),
           abs((wrist_site + bd * edge_offset(wrist_site, bd) - mean - perp * centre[i_w]) @ perp)) + 22 - width[i_w] / 2
ba, bw = on_rail(apb) * S, on_rail(wrist_site) * S
dr.line([tuple(ba), tuple(bw)], fill=(40, 40, 40), width=4)
for e in (ba, bw):
    dr.line([tuple(e - perp * 12), tuple(e + perp * 12)], fill=(40, 40, 40), width=4)
dr.line([tuple(apb * S + bd * 26), tuple(ba)], fill=(120, 120, 120), width=2)
dr.line([tuple(wrist_site * S + bd * 26), tuple(bw)], fill=(120, 120, 120), width=2)
m = (ba + bw) / 2 + bd * 40 * FS; t = "8 cm"; tw = dr.textlength(t, font=fb)
dr.rectangle([m[0] - tw / 2 - 8, m[1] - 24 * FS, m[0] + tw / 2 + 8, m[1] + 22 * FS], fill=(255, 255, 255))
dr.text((m[0] - tw / 2, m[1] - 21 * FS), t, font=fb, fill=(40, 40, 40))

for p, col in ((apb, (40, 40, 220)), (wrist_site, (0, 140, 255)), (elbow, (210, 110, 30))):
    marker(p, col)
label(apb, "APB", "recording", (40, 40, 220))
label(wrist_site, "Wrist  S1", "stimulation", (0, 140, 255))
label(elbow, "Elbow  S2", "stimulation", (210, 110, 30))

# legend for the two detected skin lines
lg = "detected wrist crease / elbow fold"
lw = dr.textlength(lg, font=fs) + 76
dr.rounded_rectangle([14, im.height - 62, 14 + lw, im.height - 14], 8, fill=(255, 255, 255))
dr.line([(28, im.height - 38), (72, im.height - 38)], fill=(200, 60, 200), width=5)
dr.text((84, im.height - 53), lg, font=fs, fill=(70, 70, 70))
im.save(out)
print("saved", out, "APB-wrist cm", round(np.linalg.norm(apb - wrist_site) / px_per_cm, 2),
      "forearm cm", round(forearm_px / px_per_cm, 1), "APB", apb.round(), "elbow", elbow.round())
