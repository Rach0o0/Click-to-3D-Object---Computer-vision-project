"""
Algorithm functions, copied from the notebooks so the demo can import them.
 
Nothing here was rewritten: each block is the notebook code (some long comments trimmed).
The only changes are marked "# DEMO:" and just turn a notebook global into an argument.
 
    video_to_masks.ipynb  -> small, add_click / propagate logic (used in pipeline.py)
    removal.ipynb         -> background_plate ... remove_object_from_video, match_light
    recolor.ipynb         -> recolor ... glow
    move.ipynb            -> get_person_layer ... warp_layer
"""
import numpy as np
import cv2
from scipy.sparse import lil_matrix, csr_matrix, diags
from scipy.sparse.linalg import spsolve, cg  # solve Ax = b
 
 
# ---------------------------------------------------------------- utils.py
def red_overlay(frame_rgb, mask, alpha=0.5):
    """Blend the mask pixels with red (frame in RGB)."""
    out = frame_rgb.copy()
    out[mask] = ((1 - alpha) * out[mask] + alpha * np.array([255, 0, 0])).astype(np.uint8)
    return out
 
 
def dilate_mask(mask, size=10):
    #size = how much bigger in pixels
    kernel = np.ones((size, size), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0
 
 
# ---------------------------------------------------------------- removal.ipynb
def background_plate(frames, masks):
    #median of each pixel over time (ignore pixels hidden by the object)
    all_frames = frames.astype(np.float32)
    all_frames[masks] = np.nan
    median_frame = np.nanmedian(all_frames, axis=0, overwrite_input=True)
    hole_mask = np.isnan(median_frame).any(axis=2).astype(np.uint8)
    uint8_frame = np.nan_to_num(median_frame).astype(np.uint8)
    filled = cv2.inpaint(uint8_frame, hole_mask, 3, cv2.INPAINT_TELEA)
    return filled
 
 
def remove_object(frame, mask, bg):
    #replace the object pixels with the background plate pixels
    res = frame.copy()
    res[mask] = bg[mask]
    return res
 
 
def background_plate_2pass(frames, masks, threshold=30):
    #pass 1
    bg_1 = background_plate(frames, masks)
    #b. find what is moving
    diff = np.stack([cv2.absdiff(f, bg_1) for f in frames])
    diff = diff.max(axis=3)
    moving = diff > threshold
    moving = np.stack([dilate_mask(m, 5) for m in moving])
    #pass 2
    all_masks = masks | moving
    bg_2 = background_plate(frames, all_masks)
    return bg_2, all_masks
 
 
def remove_poisson(frame, mask, guide=None):
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    n = len(ys)
    nb = np.full((height, width), -1)
    nb[ys, xs] = np.arange(n)
    if guide is None:
        guide_changes = np.zeros((height, width, 3))
    else:
        kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float64)
        guide_changes = cv2.filter2D(guide.astype(np.float64), -1, kernel, borderType=cv2.BORDER_REPLICATE)
    A = lil_matrix((n, n))
    b = guide_changes[ys, xs]
    for k in range(n):
        y, x = ys[k], xs[k]
        for yn, xn in [(y-1, x), (y+1, x), (y, x-1), (y, x+1)]:
            if 0 <= yn < height and 0 <= xn < width:
                A[k, k] += 1
                if mask[yn, xn]:
                    A[k, nb[yn, xn]] = -1
                else:
                    b[k] += frame[yn, xn]
    x = spsolve(A.tocsr(), b)
    res = frame.copy()
    res[ys, xs] = np.clip(x, 0, 255).astype(np.uint8)
    return res
 
 
def background_smooth(frames, masks, min_visible=15):
    all_frames = frames.astype(np.float32)
    all_frames[masks] = np.nan
    median_frame = np.nanmedian(all_frames, axis=0)
    visible_count = (~masks).sum(axis=0)
    not_trusted = visible_count < min_visible
    bg_smooth = np.nan_to_num(median_frame).astype(np.uint8)
    bg_smooth = remove_poisson(bg_smooth, not_trusted)
    return bg_smooth, not_trusted
 
 
def detect_shadow(frame, bg, mask, max_ratio=0.92):
    if not mask.any(): return np.zeros_like(mask) # if there's no one, there's no shadow
    ys, xs = np.nonzero(mask)
    height = ys.max() - ys.min()
    #brightness ratio : (r+g+b) of the frame / (r+g+b) of the bg
    F = cv2.GaussianBlur(frame, (5, 5), 0).astype(np.float32) + 1
    B = cv2.GaussianBlur(bg, (5, 5), 0).astype(np.float32) + 1
    ratio = F.sum(axis=2) / B.sum(axis=2)
    #color without brightness : each channel / (r+g+b)
    color_diff = np.abs(F / F.sum(axis=2, keepdims=True) - B / B.sum(axis=2, keepdims=True)).max(axis=2)
    band = dilate_mask(mask, size=2*height) & ~mask
    shadow = (ratio > 0.3) & (ratio < max_ratio) & (color_diff < 0.08) & band
    shadow = shadow.astype(np.uint8)
    shadow = cv2.morphologyEx(shadow, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    shadow = cv2.morphologyEx(shadow, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return shadow > 0
 
 
def remove_poisson_st(frames, holes, guide, strength=0.3, time_weight=1.0, moving=None):
    nb_frames, height, width = holes.shape
    guide = guide.astype(np.float64) #no overflow
    if guide.ndim == 3:
        guide = np.stack([guide] * nb_frames)
    ts, ys, xs = np.nonzero(holes)
    n = len(ts)
    if n == 0:  # DEMO: nothing to fill in this chunk
        return frames.copy()
    nb = np.full(holes.shape, -1)
    nb[ts, ys, xs] = np.arange(n)
    diag = np.zeros(n)
    b = np.zeros((n, 3))
    rows = []
    cols = []
    vals = []
    neighbors = [(0, -1, 0, 1.0), (0, 1, 0, 1.0), (0, 0, -1, 1.0), (0, 0, 1, 1.0), (-1, 0, 0, time_weight), (1, 0, 0, time_weight)]
    for dt, dy, dx, w in neighbors:
        if w == 0:
            continue
        tn, yn, xn = ts + dt, ys + dy, xs + dx
        inside = (tn >= 0) & (tn < nb_frames) & (yn >= 0) & (yn < height) & (xn >= 0) & (xn < width)
        k = np.nonzero(inside)[0]
        tn, yn, xn = tn[k], yn[k], xn[k]
        in_hole = holes[tn, yn, xn]
        if dt != 0 and moving is not None:
            ok = in_hole | ~moving[tn, yn, xn]
            k, tn, yn, xn, in_hole = k[ok], tn[ok], yn[ok], xn[ok], in_hole[ok]
        diag[k] += w
        rows.append(k[in_hole])
        cols.append(nb[tn[in_hole], yn[in_hole], xn[in_hole]])
        vals.append(np.full(len(k[in_hole]), -w))
        known = ~in_hole
        b[k[known]] += w * frames[tn[known], yn[known], xn[known]]
        if dt == 0:
            b[k] += w * (guide[ts[k], ys[k], xs[k]] - guide[tn, yn, xn])
    diag += strength
    b += strength * guide[ts, ys, xs]
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    A = csr_matrix((vals, (rows, cols)), shape=(n, n)) + diags(diag)
    res = frames.copy()
    for c in range(3):
        x, cache = cg(A, b[:, c], x0=guide[ts, ys, xs, c], maxiter=1000)
        res[ts, ys, xs, c] = np.clip(x, 0, 255).astype(np.uint8)
    return res
 
 
def flow_masks(frames, min_speed=1.0):
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    moving = []
    for t in range(len(frames)):
        t2 = t + 1 if t + 1 < len(frames) else t-1
        flow = cv2.calcOpticalFlowFarneback(gray[t], gray[t2], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        speed = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
        moving.append(dilate_mask(speed > min_speed, 10))
    return np.stack(moving)
 
 
def background_flow(frames, masks, half=45, chunk=30, min_visible=10):
    #one bg per chunk of frames
    nb = len(frames)
    bgs = np.zeros_like(frames)
    for start in range(0, nb, chunk):
        end = min(start + chunk, nb)
        #window around the chunk in time
        a = max(0, start-half)
        b = min(nb, end+half)
        #median of the window + smooth fill of rare pixels
        bg_window, cache = background_smooth(frames[a:b], masks[a:b], min_visible=min_visible)
        bgs[start:end] = bg_window
    return bgs
 
 
def match_light(frame, mask, bg, moving):
    ring = dilate_mask(mask, 25) & ~moving
    if ring.sum() < 50:
        return bg
    gain = frame[ring].mean(axis=0) / (bg[ring].mean(axis=0)+1)
    return np.clip(bg*gain, 0, 255).astype(np.uint8)
 
 
def nearest_clean(frames, hidden, bg, i, max_d=60):
    res = bg[i].copy()
    to_fill = np.ones(hidden.shape[1:], dtype=bool)
    n = len(frames)
    for d in range(0, max_d + 1):
        for j in (i - d, i + d):
            if 0 <= j < n:
                ok = to_fill & ~hidden[j]
                res[ok] = frames[j][ok]
                to_fill = to_fill & ~ok
        if not to_fill.any():
            break
    return res
 
 
def remove_inpaint(frame, mask):
    hole = mask.astype(np.uint8)
    return cv2.inpaint(frame, hole, 3, cv2.INPAINT_TELEA)
 
def remove_nearest(frames, masks, i):
    res = frames[i].copy()
 
    #pixels still to fill
    to_fill = masks[i].copy()
    n = len(frames)
 
    #moving progressively further 
    for d in range(1,n):
        for j in (i-d, i+d) : 
            if 0 <= j < n : #existing frame
                #pixels that are still to fill & not hidden anymore
                ok = to_fill & ~masks[j]
                
                res[ok] = frames[j][ok]
                #remove it from the list
                to_fill = to_fill & ~ok 
        if not to_fill.any():
            break 
 
    if to_fill.any(): 
        res = remove_inpaint(res, to_fill)
    return res 
 
def remove_poisson_bg(frame, mask, guide=None, strength=0):
    #strength = strength of the elastic towards background
 
    height, width = mask.shape
 
    #a. give a nb to each hole pixel
    ys, xs = np.nonzero(mask)
    n = len(ys)
    nb = np.full((height, width), -1)
    nb[ys,xs] = np.arange(n)
 
    #b. variations of the background that we want to copy
    if guide is None : 
        guide_changes = np.zeros((height, width, 3))
 
    else: 
        #compute variations 
        kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float64)
 
        #slide the kernel
        #float : 4*me - neigbors can be negative, impo in uint8
        guide_changes = cv2.filter2D(guide.astype(np.float64), -1, kernel, borderType=cv2.BORDER_REPLICATE)
 
    #c. equation Ax = b
    #lil : easy to fill one value at a time
    A = lil_matrix((n,n))
    b = guide_changes[ys, xs]
 
    for k in range(n): 
        y, x = ys[k], xs[k]
 
        #4 neighbors
        for yn, xn in [(y-1, x), (y+1, x), (y, x-1), (y,x+1)]:
            #ignore neighbors outside 
            if 0 <= yn < height and 0 <= xn < width : 
                A[k,k] += 1
 
                if mask[yn, xn] : 
                    #neighbor also in the hole 
                    A[k, nb[yn, xn]] = -1
 
                else : 
                    b[k] += frame[yn, xn]
 
        #elastic : pull the pixel towards the bg color
        if guide is not None and strength > 0 : 
            A[k,k] += strength 
            b[k] += strength * guide[y,x]
 
 
    #d. solve + fill 
    #csr -> fast to solve
    x = spsolve(A.tocsr(), b)
    res = frame.copy()
    
    res[ys, xs] = np.clip(x, 0, 255).astype(np.uint8)
    return res
 
 
def remove_object_from_video(frames, masks, bg, method="poisson", moving_masks=None,  # DEMO: moving_masks was a global
                             on_progress=None):  # DEMO: progress callback for the interface
    removed_frames = []
    if bg.ndim == 3:
        bg = np.stack([bg] * len(frames))
    if method == "poisson_st":
        for start in range(0, len(frames), 30):
            end = min(start + 30, len(frames))
            guides = np.stack([match_light(frames[i], masks[i], bg[i], moving_masks[i]) for i in range(start, end)])
            res = remove_poisson_st(frames[start:end], masks[start:end], guides, strength=0.3, time_weight=1.0, moving=moving_masks[start:end])
            removed_frames.extend(res)
            if on_progress: on_progress(end / len(frames))
        return removed_frames
    for i in range(len(frames)):
        mask = masks[i]
        if method == "median":
            res = remove_object(frames[i], mask, bg[i])
        elif method == "nearest":
            res = remove_nearest(frames, masks, i)
        elif method == "poisson":
            res = remove_poisson(frames[i], mask, guide=bg[i])
        elif method == "poisson_bg":
            res = remove_poisson_bg(frames[i], mask, guide=bg[i], strength=0.3)
        else:
            raise ValueError("unknown method")
        removed_frames.append(res)
    return removed_frames
 
 
# ---------------------------------------------------------------- recolor.ipynb
def recolor(frame, mask, hue=None, hue_shift=0, satur_add=0, val_mult=1.0):
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    if hue is not None:
        h[mask] = hue
    h[mask] = (h[mask] + hue_shift) % 180
    s[mask] = np.clip(s[mask] + satur_add, 0, 255)
    v[mask] = np.clip(v[mask]*val_mult, 0, 255)
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
 
 
def soft_alpha(mask, blur=7):
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (blur, blur), 0)
    return alpha[:, :, None]
 
 
def blend(original, new, alpha):
    return (alpha * new + (1-alpha) * original).astype(np.uint8)
 
 
def recolor_soft(frame, mask, hue=None, hue_shift=0, satur_add=0, val_mult=1.0):
    new = recolor(frame, dilate_mask(mask, 5), hue, hue_shift, satur_add, val_mult)
    return blend(frame, new, soft_alpha(mask))
 
 
def hex_to_rgb(color):
    return tuple(int(color[k:k + 2], 16) for k in (1, 3, 5))
 
 
def hue_of(rgb):
    pixel = np.uint8([[rgb]])
    return int(cv2.cvtColor(pixel, cv2.COLOR_RGB2HSV)[0, 0, 0])
 
 
def color_splash(frame, mask):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    gray = np.stack([gray] * 3, axis=2)
    return blend(gray, frame, soft_alpha(mask))
 
 
def glow(frame, mask, color=(0, 255, 255), width=8, strength=1.0):
    ring = dilate_mask(mask, width) & ~mask
    halo = cv2.GaussianBlur(ring.astype(np.float32), (21, 21), 0)[:, :, None]
    res = frame.astype(np.float32) + strength * halo * np.array(color)
    return np.clip(res, 0, 255).astype(np.uint8)
 
 
# ---------------------------------------------------------------- move.ipynb
def feet_point(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return x + w // 2, y + h
 
 
def get_person_layer(frame, mask, blur=5):
    core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(core.astype(np.float32), (blur, blur), 0)
    return frame.astype(np.float32), alpha
 
 
def get_shadow_ratio(frame, bg, shadow_mask, person_mask, blur=15):
    nb, labels = cv2.connectedComponents(shadow_mask.astype(np.uint8))
    near = dilate_mask(person_mask, 15)
    keep = np.unique(labels[near & (labels > 0)])
    shadow_mask = np.isin(labels, keep)
    x0, y0, w0, h0 = cv2.boundingRect(person_mask.astype(np.uint8))
    shadow_mask[: y0 + int(0.7 * h0)] = False
    raw = (frame.astype(np.float32).sum(axis=2) + 1) / (bg.astype(np.float32).sum(axis=2) + 1)
    raw[person_mask] = 1
    raw = cv2.GaussianBlur(raw, (15, 15), 0)
    raw = np.clip(raw, 0, 1)
    raw[~shadow_mask] = 1
    soft = cv2.GaussianBlur(shadow_mask.astype(np.float32), (blur, blur), 0)
    ratio = 1 - soft * (1 - raw)
    return np.repeat(ratio[..., None], 3, axis=2)
 
 
def composite(removed, person, alpha, ratio):
    shadowed = removed.astype(np.float32) * ratio
    a = alpha[..., None]
    out = a * person + (1 - a) * shadowed
    return np.clip(out, 0, 255).astype(np.uint8)
 
 
def touches_border(mask):
    h, w = mask.shape
    return mask[0, :].any() or mask[h-1, :].any() or mask[:, 0].any() or mask[:, w-1].any()
 
 
def measure_person(masks):
    valid = []
    height = []
    feet = []
    for mask in masks:
        if touches_border(mask) or not mask.any():
            height.append(np.nan)
            feet.append((np.nan, np.nan))
            valid.append(False)
        else:
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            valid.append(True)
            height.append(h)
            feet.append((x+w/2, y+h))
    return np.array(feet, float), np.array(height), np.array(valid)
 
 
def fit_perspective(feet, height, valid):
    a, b = np.polyfit(feet[valid, 1], height[valid], 1)
    horizon = -b/a
    return a, b, horizon
 
 
def to_ground(x, y, horizon, cx):
    d = y - horizon
    X = (x - cx) / d
    Z = 1 / d
    return X, Z
 
 
def to_image(X, Z, horizon, cx):
    d = 1/Z
    x = cx + X/Z
    y = horizon + 1/Z
    return x, y
 
 
def plan_path(feet, valid, dX, dZ, horizon, cx):
    new_feet = np.full_like(feet, np.nan)
    scales = np.full(len(feet), np.nan)
    ok = valid.copy()
    for i in np.nonzero(valid)[0]:
        X, Z = to_ground(feet[i, 0], feet[i, 1], horizon, cx)
        X2, Z2 = X + dX, Z + dZ
        if Z2 <= 0:
            ok[i] = False
            continue
        nx, ny = to_image(X2, Z2, horizon, cx)
        new_feet[i] = (nx, ny)
        scales[i] = (ny - horizon) / (feet[i, 1] - horizon)
    return new_feet, scales, ok
 
 
def move_matrix(old, new, s):
    return np.float32([[s, 0, new[0] - s * old[0]],
                       [0, s, new[1] - s * old[1]]])
 
 
def warp_layer(img, M, fill=0.0):
    h, w = img.shape[:2]
    if img.ndim == 3:
        fill = (fill, fill, fill)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
 
 
# ---------------------------------------------------------------- stay in sync with the notebooks
# DEMO: functions that are still being changed in the notebooks are re-read from the .ipynb at import,
# so the demo always uses the latest version. Only the `def` blocks are taken (no other cell code runs).
# If a notebook or function is missing, the copy above is kept.
import os as _os
import ast as _ast
import json as _json
 
SYNC = {
    "removal.ipynb": ["detect_shadow", "background_flow"],
    "move.ipynb": ["get_person_layer", "get_shadow_ratio"],
}
SYNCED = []
SYNC_SOURCE = {}  # name -> source text read from the notebook (used by the demo cache)
 
 
def _sync_from_notebooks(nb_dir):
    for nb_name, names in SYNC.items():
        path = _os.path.join(nb_dir, nb_name)
        if not _os.path.exists(path):
            continue
        try:
            cells = _json.load(open(path))["cells"]
        except Exception:
            continue
        for cell in cells:
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell["source"])
            src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
            try:
                tree = _ast.parse(src)
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, _ast.FunctionDef) and node.name in names:
                    try:
                        code = compile(_ast.Module(body=[node], type_ignores=[]), path, "exec")
                        exec(code, globals())  # later cells win, like in the notebook
                        SYNC_SOURCE[node.name] = _ast.unparse(node)
                        if node.name not in SYNCED:
                            SYNCED.append(node.name)
                    except Exception as e:
                        print(f"[demo] could not load {node.name} from {nb_name}: {e}")
 
 
def _find_notebooks(d=_os.path.dirname(_os.path.abspath(__file__))):
    # works for project/demo/ and project/notebooks/Demo/
    for _ in range(5):
        if _os.path.exists(_os.path.join(d, "removal.ipynb")):
            return d
        if _os.path.exists(_os.path.join(d, "notebooks", "removal.ipynb")):
            return _os.path.join(d, "notebooks")
        d = _os.path.dirname(d)
    return d
 
 
_sync_from_notebooks(_os.environ.get("DEMO_NOTEBOOKS", _find_notebooks()))
if SYNCED:
    print("[demo] using the notebook version of:", ", ".join(SYNCED))
 