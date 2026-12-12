#!/usr/bin/env python3
"""Find and label every instance of a new item from ONE example each (classical CV only).

Scenario: a new product shows up tomorrow. No labelled data, no detector. An operator draws one
box around one instance of each item, and the system finds all the others.

  python find_items.py photo.jpg --pick apple orange          # draw one box per label
  python find_items.py photo.jpg --exemplars exemplars.json   # re-run with saved boxes

No neural networks and no pre-trained models. Steps:
  1. Learn    Inside each example box, GrabCut separates the item from its background. From
              the item pixels we keep: a hue-saturation colour histogram, its size (radius),
              and a description of a disc at its centre (colour + LBP texture histograms).
  2. Search   Every pixel gets a soft score "how much does this colour look like the item"
              (item histogram vs whole-image histogram, so colours that are everywhere, like
              the table, score low). Averaging that score over a disc of the item's size is a
              sliding-window search done in one filter. Peaks of that map are item centres:
              touching items still give one peak each.
  3. Match    Describe a disc at each peak the same way as the example (colour + texture +
              how much of the disc looks like the item), compare with every example, keep the
              best label if it scores high enough, and drop duplicates (non-maximum suppression).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np

MAX_SIDE = 1000  # work at this resolution (keeps it fast on small devices)
H_BINS, S_BINS = 30, 32  # colour model for the pixel scores
H_COARSE, S_COARSE = 18, 8  # coarser histogram for comparing regions (tolerant to shading)
WEIGHTS = dict(color=0.4, texture=0.15, support=0.15, fill=0.3)
ACCEPT_SCORE = 0.65
MIN_COLOR_SIM = 0.5
MIN_SUPPORT = 0.5  # at least half as much "looks like the item" inside the disc as for the example
MIN_FILL = 0.5  # at least half as solid as the example
PALETTE = [(0, 140, 255), (60, 200, 60), (255, 120, 0), (200, 0, 200), (0, 220, 220), (90, 90, 255)]


def disc(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def local_disc(shape, cx, cy, r):
    """A disc mask on just the square around it (fast): returns (slices, mask)."""
    r = max(1.0, r)
    y0, y1 = max(0, int(cy - r) - 1), min(shape[0], int(cy + r) + 2)
    x0, x1 = max(0, int(cx - r) - 1), min(shape[1], int(cx + r) + 2)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.circle(m, (int(round(cx - x0)), int(round(cy - y0))), int(round(r)), 255, -1)
    return (slice(y0, y1), slice(x0, x1)), m


# ---------------- description ----------------
def lbp_codes(gray):
    """Rotation-invariant uniform LBP code per pixel (8 neighbours, radius 1): values 0..9.
    Computed once per image; each region's texture is then a 10-bin histogram of codes."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.stack([g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c for dy, dx in offsets])
    ones = bits.sum(axis=0)
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(axis=0)
    codes = np.full(gray.shape, 10, np.uint8)  # 10 = border, ignored
    codes[1:-1, 1:-1] = np.where(transitions <= 2, ones, 9)
    return codes


def color_hist(hsv, mask, bins):
    h = cv2.calcHist([hsv], [0, 1], mask, list(bins), [0, 180, 0, 256])
    return h / max(h.sum(), 1e-6)


def solid_fill(lik, cx, cy, r, level):
    """Fraction of the disc covered by ONE connected patch of item-coloured pixels.
    A real item is one solid patch; a pile of small look-alike things (nuts, wood grain) is not."""
    sl, m = local_disc(lik.shape, cx, cy, r)
    binary = ((lik[sl] >= level) & (m > 0)).astype(np.uint8)
    n, labels = cv2.connectedComponents(binary)
    if n <= 1:
        return 0.0
    _, core = local_disc(lik.shape, cx, cy, 0.3 * r)  # the patch that holds the centre
    cy0, cx0 = int(cy) - sl[0].start - core.shape[0] // 2, int(cx) - sl[1].start - core.shape[1] // 2
    centre = labels[max(0, cy0):cy0 + core.shape[0], max(0, cx0):cx0 + core.shape[1]]
    ids = centre[centre > 0]
    if ids.size == 0:
        return 0.0
    return float((labels == np.bincount(ids).argmax()).sum() / max((m > 0).sum(), 1))


def describe_disc(hsv, codes, lik, cx, cy, r, level):
    """Same description for the example and for every candidate: a disc at the centre."""
    sl, m = local_disc(hsv.shape, cx, cy, 0.85 * r)
    lbp = np.bincount(codes[sl][m > 0], minlength=11)[:10].astype(np.float32)
    return dict(hist=color_hist(np.ascontiguousarray(hsv[sl]), m, (H_COARSE, S_COARSE)),
                lbp=lbp / max(lbp.sum(), 1), support=float(lik[sl][m > 0].mean()),
                fill=solid_fill(lik, cx, cy, r, level))


def similarity(cand, ex):
    color = 1 - cv2.compareHist(cand["hist"], ex["hist"], cv2.HISTCMP_BHATTACHARYYA)
    texture = 1 - cv2.compareHist(cand["lbp"], ex["lbp"], cv2.HISTCMP_BHATTACHARYYA)
    support = min(1.0, cand["support"] / max(ex["support"], 1e-6))
    fill = min(1.0, cand["fill"] / max(ex["fill"], 1e-6))
    parts = dict(color=color, texture=texture, support=support, fill=fill)
    return sum(WEIGHTS[k] * v for k, v in parts.items()), parts


def mean_shift(lik, cx, cy, r, iters=20):
    """Move a peak to the centre of its blob: repeatedly jump to the score-weighted centroid."""
    for _ in range(iters):
        sl, m = local_disc(lik.shape, cx, cy, 0.8 * r)
        w = lik[sl] * (m > 0)
        total = w.sum()
        if total < 1e-6:
            break
        ys, xs = np.mgrid[sl[0], sl[1]]
        nx, ny = float((w * xs).sum() / total), float((w * ys).sum() / total)
        moved = np.hypot(nx - cx, ny - cy)
        cx, cy = nx, ny
        if moved < 0.5:
            break
    return cx, cy


# ---------------- learning from examples ----------------
def item_mask_in_box(img, box):
    """Separate the item from the background inside its box (GrabCut: colour models + graph cut)."""
    x, y, w, h = box
    px, py = w // 4 + 5, h // 4 + 5  # work on a crop around the box: much faster
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(img.shape[1], x + w + px), min(img.shape[0], y + h + py)
    f = min(1.0, 128.0 / max(x1 - x0, y1 - y0))  # and at most 128 px: plenty for a mask
    crop = cv2.resize(img[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cmask = np.zeros(crop.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    out = np.zeros(img.shape[:2], np.uint8)
    rect = (int((x - x0) * f), int((y - y0) * f), max(2, int(w * f)), max(2, int(h * f)))
    try:
        cv2.grabCut(crop, cmask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg = np.where((cmask == cv2.GC_FGD) | (cmask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        out[y0:y1, x0:x1] = cv2.resize(fg, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    except cv2.error:
        pass
    if out.sum() / 255 < 0.25 * w * h:  # GrabCut failed: fall back to the inscribed ellipse
        out[:] = 0
        cv2.ellipse(out, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, 255, -1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(out)
    if n > 1:  # keep the biggest piece
        out = np.where(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]), 255, 0).astype(np.uint8)
    return out


def likelihood(hsv, item_hist, image_hist):
    """Per-pixel score in [0, 1): item colour frequency vs whole-image colour frequency.
    Colours common everywhere (table, bowl, wall) get a low score."""
    ratio = item_hist / (item_hist + image_hist + 1e-4)
    hb = np.minimum((hsv[..., 0].astype(np.int32) * H_BINS) // 180, H_BINS - 1)
    sb = (hsv[..., 1].astype(np.int32) * S_BINS) // 256
    return ratio[hb, sb].astype(np.float32)


# ---------------- search ----------------
def find_centres(lik, radius, ex_support):
    """Sliding disc window via one filter: mean pixel score inside a disc at every position.
    Local maxima of that map are candidate item centres (one per item, even when touching)."""
    # a tight window (half the item radius) keeps touching items as separate peaks; extra
    # peaks on one item are merged later by non-maximum suppression
    k = disc(0.5 * radius).astype(np.float32)
    window = cv2.filter2D(lik, -1, k / k.sum(), borderType=cv2.BORDER_CONSTANT)
    side = 2 * int(0.4 * radius) + 1  # square neighbourhood: same peaks, much faster than a disc
    peaks = (window >= cv2.dilate(window, np.ones((side, side), np.uint8))) & (window > 0.4 * ex_support)
    n, _, _, centroids = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    return [(float(x), float(y), float(window[int(y), int(x)])) for x, y in centroids[1:]], window


def refine_radius(lik, cx, cy, radius):
    """Pick the item's size: the largest disc that still looks as much like the item as its core."""
    def mean_in(f):
        sl, m = local_disc(lik.shape, cx, cy, f * radius)
        return lik[sl][m > 0].mean()

    core = mean_in(0.6)
    best = 0.8 * radius
    for f in (0.9, 1.0, 1.1, 1.2):  # stop growing as soon as the disc spills over the item edge
        if mean_in(f) < 0.85 * core:
            break
        best = f * radius
    return best


# ---------------- main ----------------
def pick_examples(img, labels, max_side=1000):
    s = min(1.0, max_side / max(img.shape[:2]))
    view = cv2.resize(img, None, fx=s, fy=s)
    out = []
    for lab in labels:
        r = cv2.selectROI(f"Draw a box around ONE {lab}, then press ENTER", view, showCrosshair=False)
        cv2.destroyAllWindows()
        if r[2] > 0 and r[3] > 0:
            out.append(dict(label=lab, box=[int(round(v / s)) for v in r]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--pick", nargs="+", metavar="LABEL", help="draw one example box per label")
    ap.add_argument("--exemplars", help='JSON list: [{"label": "apple", "box": [x, y, w, h]}, ...]')
    ap.add_argument("--out", default="result.png")
    ap.add_argument("--json", help="write detections here")
    ap.add_argument("--debug", help="folder for intermediate images (score maps, example cut-outs)")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    if args.pick:
        exemplars = pick_examples(img, args.pick)
        path = os.path.splitext(args.out)[0] + "_exemplars.json"
        with open(path, "w") as f:
            json.dump(exemplars, f, indent=2)
        print(f"saved example boxes to {path}")
    elif args.exemplars:
        exemplars = json.load(open(args.exemplars))
    else:
        raise SystemExit("give --pick LABEL ... or --exemplars FILE")
    kept = []  # clip each example box to the image; drop boxes that end up (almost) empty
    for ex in exemplars:
        x, y, w, h = ex["box"]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(img.shape[1], x + w), min(img.shape[0], y + h)
        if x1 - x0 < 8 or y1 - y0 < 8:
            print(f"skipping example '{ex['label']}': box {ex['box']} is outside the image")
            continue
        kept.append(dict(label=ex["label"], box=[x0, y0, x1 - x0, y1 - y0]))
    exemplars = kept
    if not exemplars:
        raise SystemExit("no usable example boxes")

    tic = time.perf_counter()
    s = min(1.0, MAX_SIDE / max(img.shape[:2]))
    img_s = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(img_s, (5, 5), 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    codes = lbp_codes(cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY))
    image_hist = color_hist(hsv, None, (H_BINS, S_BINS))

    # 1. learn: colour model per label, then describe each example as a disc at its centre
    masks = {}
    for i, ex in enumerate(exemplars):
        masks[i] = item_mask_in_box(smooth, [int(round(v * s)) for v in ex["box"]])
    labels = list(dict.fromkeys(ex["label"] for ex in exemplars))
    lik, level, models = {}, {}, {lab: [] for lab in labels}
    for lab in labels:
        idx = [i for i, ex in enumerate(exemplars) if ex["label"] == lab]
        item_hist = sum(color_hist(hsv, masks[i], (H_BINS, S_BINS)) for i in idx) / len(idx)
        lik[lab] = likelihood(hsv, item_hist, image_hist)
        # "item-coloured" pixel level for the solidity check: half the example's typical score
        level[lab] = 0.5 * float(np.median(np.concatenate([lik[lab][masks[i] > 0] for i in idx])))
        for i in idx:
            m = cv2.moments(masks[i], True)
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            r = float(np.sqrt(m["m00"] / np.pi))
            d = describe_disc(hsv, codes, lik[lab], cx, cy, r, level[lab])
            d.update(radius=r, centre=(cx, cy))
            models[lab].append(d)

    # 2. search: candidate centres from every label's score map
    candidates, windows = [], {}
    for lab in labels:
        radius = float(np.median([e["radius"] for e in models[lab]]))
        ex_support = float(np.median([e["support"] for e in models[lab]]))
        found, windows[lab] = find_centres(lik[lab], radius, ex_support)
        candidates += [(x, y, radius, lab) for x, y, _ in found]

    # 3. match: describe each candidate under every label, keep the best label
    dets = []
    for x, y, radius, found_by in candidates:
        x, y = mean_shift(lik[found_by], x, y, radius)
        r = refine_radius(lik[found_by], x, y, radius)
        best = None
        for lab in labels:
            d = describe_disc(hsv, codes, lik[lab], x, y, r, level[lab])
            score, parts = max((similarity(d, e) for e in models[lab]), key=lambda t: t[0])
            if best is None or score > best[0]:
                best = (score, lab, parts)
        score, lab, parts = best
        if (score >= ACCEPT_SCORE and parts["color"] >= MIN_COLOR_SIM
                and parts["support"] >= MIN_SUPPORT and parts["fill"] >= MIN_FILL):
            dets.append(dict(label=lab, score=float(score), parts=parts, x=x, y=y, r=r))
    dets.sort(key=lambda d: -d["score"])
    kept = []
    for d in dets:  # non-maximum suppression: centres closer than ~1 radius are the same item
        if all(np.hypot(d["x"] - k["x"], d["y"] - k["y"]) > 1.3 * min(d["r"], k["r"]) for k in kept):
            kept.append(d)
    ms = (time.perf_counter() - tic) * 1000

    # draw
    vis = img_s.copy()
    colors = {lab: PALETTE[i % len(PALETTE)] for i, lab in enumerate(labels)}
    counts = {lab: 0 for lab in labels}
    for d in kept:
        counts[d["label"]] += 1
        col = colors[d["label"]]
        x, y, r = int(d["x"]), int(d["y"]), int(d["r"])
        cv2.circle(vis, (x, y), r, col, 2, cv2.LINE_AA)
        cv2.rectangle(vis, (x - r, y - r), (x + r, y + r), col, 1)
        txt = f"{d['label']} {d['score']:.2f}"
        cv2.putText(vis, txt, (x - r + 3, y - r + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, txt, (x - r + 3, y - r + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    for ex in exemplars:  # dashed-looking white boxes: the examples the operator gave
        x, y, w, h = [int(round(v * s)) for v in ex["box"]]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 255, 255), 1, cv2.LINE_4)
    summary = "  ".join(f"{lab}: {n}" for lab, n in counts.items()) + f"   ({ms:.0f} ms, CPU)"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(vis, summary, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(args.out, vis)
    print(summary)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(counts=counts, ms=round(ms, 1), detections=[
                dict(label=d["label"], score=round(d["score"], 3),
                     box=[int((d["x"] - d["r"]) / s), int((d["y"] - d["r"]) / s), int(2 * d["r"] / s), int(2 * d["r"] / s)],
                     parts={k: round(float(v), 3) for k, v in d["parts"].items()}) for d in kept]), f, indent=2)
    if args.debug:
        os.makedirs(args.debug, exist_ok=True)
        for lab in labels:
            cv2.imwrite(os.path.join(args.debug, f"{lab}_1_pixel_score.png"), np.uint8(lik[lab] * 255))
            w = windows[lab]
            cv2.imwrite(os.path.join(args.debug, f"{lab}_2_disc_window_score.png"),
                        np.uint8(255 * w / max(float(w.max()), 1e-6)))
        for i, ex in enumerate(exemplars):
            cv2.imwrite(os.path.join(args.debug, f"example{i}_{ex['label']}_cutout.png"),
                        cv2.bitwise_and(img_s, img_s, mask=masks[i]))


if __name__ == "__main__":
    main()
