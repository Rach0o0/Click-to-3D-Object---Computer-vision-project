"""
Glue for the demo: loads a clip, runs SAM 2 and calls the notebook functions (functions.py) in order.
All the computer-vision logic lives in functions.py (copied from the notebooks).
Every heavy stage is cached in data/<scene>/demo_cache/ so a second run (for recording) is instant.
"""
import os
import json
import shutil
import numpy as np
import cv2
from skimage import io
 
import functions as F
 
def find_root(start=os.path.dirname(os.path.abspath(__file__))):
    """Go up from this folder until one has data/ (works for project/demo/ and project/notebooks/Demo/)."""
    d = start
    for _ in range(5):
        if os.path.isdir(os.path.join(d, "data")) and (os.path.isdir(os.path.join(d, "notebooks")) or os.path.isdir(os.path.join(d, "checkpoints"))):
            return d
        d = os.path.dirname(d)
    return os.path.abspath(os.path.join(start, ".."))
 
 
ROOT_DEFAULT = find_root()
 
 
# ------------------------------------------------------------------ paths and frames
class Scene:
    def __init__(self, name, root=ROOT_DEFAULT):
        self.name = name
        self.root = root
        self.data = os.path.join(root, "data", name)
        self.frames_dir = os.path.join(self.data, "frames")
        self.masks_dir = os.path.join(self.data, "masks")
        self.cache = os.path.join(self.data, "demo_cache")
        self.out = os.path.join(root, "outputs", name, "demo")
        os.makedirs(self.cache, exist_ok=True)
        os.makedirs(self.out, exist_ok=True)
 
    # ---- frames
    def has_frames(self):
        return os.path.isdir(self.frames_dir) and len(os.listdir(self.frames_dir)) > 0
 
    def extract(self, src, first=0, count=300, step=1, max_width=640):
        """Same as the EXTRACT FRAMES cell of video_to_masks.ipynb (src = video file or folder of images)."""
        def small(frame):
            height, width = frame.shape[:2]
            if width > max_width:
                frame = cv2.resize(frame, (max_width, int(height * max_width / width)))
            return frame
 
        shutil.rmtree(self.frames_dir, ignore_errors=True)
        os.makedirs(self.frames_dir)
        self.clear_cache()
        saved = 0
        if src.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".m4v")):
            video = cv2.VideoCapture(src)
            k = 0
            while saved < count:
                ok, frame = video.read()
                if not ok:
                    break
                if k >= first and (k - first) % step == 0:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    cv2.imwrite(f"{self.frames_dir}/{saved}.jpg", cv2.cvtColor(small(frame), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                    saved += 1
                k += 1
            video.release()
        else:
            names = sorted(n for n in os.listdir(src) if n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
            for k in range(first, len(names), step):
                if saved == count:
                    break
                img = io.imread(f"{src}/{names[k]}")
                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=2)
                cv2.imwrite(f"{self.frames_dir}/{saved}.jpg", cv2.cvtColor(small(img[..., :3]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
        return saved
 
    def load_frames(self):
        names = sorted((n for n in os.listdir(self.frames_dir) if n.endswith(".jpg")), key=lambda n: int(n.split(".")[0]))
        return np.stack([io.imread(f"{self.frames_dir}/{n}") for n in names])
 
    def has_saved_masks(self, n):
        return all(os.path.exists(f"{self.masks_dir}/{i}.npy") for i in range(n))
 
    def load_saved_masks(self, n):
        return np.stack([np.load(f"{self.masks_dir}/{i}.npy") for i in range(n)])
 
    def save_masks(self, masks):
        shutil.rmtree(self.masks_dir, ignore_errors=True)
        os.makedirs(self.masks_dir)
        for i, m in enumerate(masks):
            np.save(f"{self.masks_dir}/{i}.npy", m)
 
    # ---- cache
    def cache_path(self, key):
        return os.path.join(self.cache, f"{key}.npz")
 
    def cached(self, key):
        p = self.cache_path(key)
        return dict(np.load(p)) if os.path.exists(p) else None
 
    def save_cache(self, key, **arrays):
        np.savez_compressed(self.cache_path(key), **arrays)
 
    def clear_cache(self, *keys):
        for f in os.listdir(self.cache):
            if not keys or f.split(".")[0] in keys:
                os.remove(os.path.join(self.cache, f))
 
    def save_json(self, name, obj):
        with open(os.path.join(self.data, name), "w") as f:
            json.dump(obj, f)
 
    def load_json(self, name):
        p = os.path.join(self.data, name)
        return json.load(open(p)) if os.path.exists(p) else None
 
 
def list_scenes(root=ROOT_DEFAULT):
    d = os.path.join(root, "data")
    if not os.path.isdir(d):
        return []
    return sorted(s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s, "frames")))
 
 
# ------------------------------------------------------------------ SAM 2 (video_to_masks.ipynb)
class Tracker:
    def __init__(self, frames_dir, checkpoint, config="configs/sam2.1/sam2.1_hiera_s.yaml"):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        self.device = device
        self.predictor = build_sam2_video_predictor(config, checkpoint, device=device)
        self.state = self.predictor.init_state(video_path=str(frames_dir), offload_video_to_cpu=True)
 
    def click(self, frame_idx, points, labels):
        """points = [(x, y), ...], labels = [1 object / 0 not object]. Returns the mask on frame_idx."""
        self.predictor.reset_state(self.state)
        _, _, mask_scores = self.predictor.add_new_points_or_box(
            self.state, frame_idx=frame_idx, obj_id=1,
            points=np.array(points, dtype=np.float32),
            labels=np.array(labels, dtype=np.int32))
        return (mask_scores[0, 0] > 0).cpu().numpy()
 
    def propagate(self, n, on_progress=None):
        masks = np.zeros((n, self.state["video_height"], self.state["video_width"]), bool)
        done = 0
        # forward from the click, then backward (so a click on a middle frame also works)
        for reverse in (False, True):
            for frame_idx, obj_ids, mask_scores in self.predictor.propagate_in_video(self.state, reverse=reverse):
                masks[frame_idx] = (mask_scores[0, 0] > 0).cpu().numpy()
                done += 1
                if on_progress and done % 5 == 0:
                    on_progress(min(done / n, 1.0))
        return masks
 
 
# ------------------------------------------------------------------ stages (removal.ipynb / recolor.ipynb / move.ipynb)
def _source(f):
    import inspect
    if f.__name__ in getattr(F, "SYNC_SOURCE", {}):
        return F.SYNC_SOURCE[f.__name__]
    return inspect.getsource(f)
 
 
def run_removal(scene, frames, masks, method="poisson_st", on_progress=None, log=print):
    """removal.ipynb in order: bigger mask -> bg2 -> shadow -> optical flow -> bg5 -> Poisson -> bg_light."""
    import hashlib, inspect
    # recompute when any of these notebook functions changes
    used = [F.detect_shadow, F.background_flow, F.remove_poisson_st, F.remove_object_from_video]
    version = hashlib.md5(("".join(_source(f) for f in used) + method).encode()).hexdigest()
    c = scene.cached("removal")
    if c is not None and c["removed"].shape == frames.shape and str(c.get("version", "")) == version:
        log("removal: loaded from cache")
        return c
    n = len(frames)
    log("removal: background plate (2 passes)")
    masks_big = np.stack([F.dilate_mask(m) for m in masks])
    bg2, all_masks = F.background_plate_2pass(frames, masks_big)
    if on_progress: on_progress(0.1)
    log("removal: shadow detection")
    shadow_masks = np.stack([F.detect_shadow(frames[i], bg2, masks[i]) for i in range(n)])
    object_masks = np.stack([F.dilate_mask(m | s) for m, s in zip(masks, shadow_masks)])
    if on_progress: on_progress(0.2)
    log("removal: optical flow")
    flow_big = F.flow_masks(frames)
    bg_masks = object_masks | flow_big
    if on_progress: on_progress(0.3)
    log("removal: local background (bg5)")
    bg5 = F.background_flow(frames, bg_masks)
    if on_progress: on_progress(0.45)
    log(f"removal: filling the hole ({method})")
    removed = np.stack(F.remove_object_from_video(
        frames, object_masks, bg5, method=method, moving_masks=bg_masks,
        on_progress=(lambda p: on_progress(0.45 + 0.5 * p)) if on_progress else None))
    bg_light = np.stack([F.match_light(frames[i], object_masks[i], bg5[i], bg_masks[i]) for i in range(n)])
    out = dict(removed=removed, shadow_masks=shadow_masks, object_masks=object_masks, bg_light=bg_light)
    scene.save_cache("removal", version=np.array(version), **out)
    if on_progress: on_progress(1.0)
    return out
 
 
def run_recolor(frames, masks, tool="recolor", color="#00ff00"):
    """apply_tool from recolor.ipynb, on every frame."""
    out = []
    for i in range(len(frames)):
        frame, mask = frames[i], masks[i]
        if tool == "recolor":
            out.append(F.recolor_soft(frame, mask, hue=F.hue_of(F.hex_to_rgb(color)), satur_add=100))
        elif tool == "splash":
            out.append(F.color_splash(frame, mask))
        elif tool == "glow":
            out.append(F.glow(frame, mask, color=F.hex_to_rgb(color)))
        else:
            raise ValueError("unknown tool")
    return np.stack(out)
 
 
def move_reference(masks):
    """Frame where the object is biggest and not cut by the border (move.ipynb picks the biggest)."""
    area = masks.sum(axis=(1, 2)).astype(float)
    for i in range(len(masks)):
        if F.touches_border(masks[i]):
            area[i] = 0
    ref = int(np.argmax(area)) if area.max() > 0 else int(np.argmax(masks.sum(axis=(1, 2))))
    return ref, F.feet_point(masks[ref])
 
 
def run_move(frames, masks, removal, target, log=print):
    """move.ipynb 'Perspective offset' section; falls back to the constant shift if the fit is impossible."""
    removed, shadow_masks, bg_light = removal["removed"], removal["shadow_masks"], removal["bg_light"]
    ref, (fx, fy) = move_reference(masks)
    feet, height, valid = F.measure_person(masks)
    cx = frames.shape[2] / 2
    # the height-vs-feet-y fit only means something if the person really walks towards / away from the camera
    use_persp = valid.sum() >= 5 and valid[ref]
    why = "not enough frames where the person is fully visible"
    if use_persp:
        fy_valid, h_valid = feet[valid, 1], height[valid]
        spread = fy_valid.max() - fy_valid.min()
        if spread < 0.15 * frames.shape[1]:
            use_persp, why = False, f"the person walks almost horizontally (feet y only moves {spread:.0f} px)"
        else:
            r = np.corrcoef(fy_valid, h_valid)[0, 1]
            a, b, horizon = F.fit_perspective(feet, height, valid)
        if use_persp and not (r > 0.7 and a > 0 and horizon < fy_valid.min() - 0.2 * h_valid.mean()):
            use_persp, why = False, f"height vs feet y fit is unreliable (r = {r:.2f}, horizon y = {horizon:.0f})"
    out = []
    if use_persp:
        log(f"move: perspective (horizon y = {horizon:.1f})")
        X_feet, Z_feet = F.to_ground(feet[ref, 0], feet[ref, 1], horizon, cx)
        X_t, Z_t = F.to_ground(target[0], target[1], horizon, cx)
        new_feet, scales, ok = F.plan_path(feet, valid, X_t - X_feet, Z_t - Z_feet, horizon, cx)
        for i in range(len(frames)):
            if not ok[i]:
                out.append(removed[i])
                continue
            M = F.move_matrix(feet[i], new_feet[i], scales[i])
            person, alpha = F.get_person_layer(frames[i], masks[i])
            ratio = F.get_shadow_ratio(frames[i], bg_light[i], shadow_masks[i], masks[i])
            out.append(F.composite(removed[i], F.warp_layer(person, M, 0.0), F.warp_layer(alpha, M, 0.0), F.warp_layer(ratio, M, 1.0)))
    else:
        log(f"move: constant shift, no perspective ({why})")
        M = np.float32([[1, 0, target[0] - fx], [0, 1, target[1] - fy]])
        for i in range(len(frames)):
            person, alpha = F.get_person_layer(frames[i], masks[i])
            ratio = F.get_shadow_ratio(frames[i], bg_light[i], shadow_masks[i], masks[i])
            out.append(F.composite(removed[i], F.warp_layer(person, M, 0.0), F.warp_layer(alpha, M, 0.0), F.warp_layer(ratio, M, 1.0)))
    return np.stack(out)
 
 
# ------------------------------------------------------------------ video helpers
def write_mp4(frames, path, fps=30):
    """H.264 mp4 that plays in browsers / QuickTime (imageio-ffmpeg). Falls back to utils.save_video style."""
    frames = [np.asarray(f) for f in frames]
    h, w = frames[0].shape[:2]
    ph, pw = h % 2, w % 2
    if ph or pw:
        frames = [np.pad(f, ((0, ph), (0, pw), (0, 0)), mode="edge") for f in frames]
    try:
        import imageio.v2 as imageio
        imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=1)
    except Exception as e:
        print(f"[demo] H.264 writer failed ({e}); falling back to mp4v (may not play in the browser). Fix: pip install imageio imageio-ffmpeg")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w + pw, h + ph))
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
    return path
 
 
def label(img, text, scale=None):
    """Title bar on top of a frame (for the side-by-side / teaser videos)."""
    img = img.copy()
    h, w = img.shape[:2]
    scale = scale or max(w / 640, 0.45)
    bar = int(28 * scale)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar), (15, 15, 20), -1)
    img = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)
    cv2.putText(img, text, (int(10 * scale), int(20 * scale)), cv2.FONT_HERSHEY_DUPLEX, 0.6 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img
 
 
def upscale(frames, width=960):
    h, w = frames.shape[1:3]
    if w >= width:
        return frames
    s = width / w
    return np.stack([cv2.resize(f, (int(w * s) // 2 * 2, int(h * s) // 2 * 2), interpolation=cv2.INTER_CUBIC) for f in frames])
 
 
def side_by_side(videos, titles, width=640):
    vids = [upscale(v, width) for v in videos]
    return np.stack([np.concatenate([label(v[i], t) for v, t in zip(vids, titles)], axis=1) for i in range(len(vids[0]))])
 
 
def grid(videos, titles, width=640):
    """2x2 grid (original / tracked / removed / moved...) for the teaser."""
    vids = [upscale(v, width) for v in videos]
    while len(vids) < 4:
        vids.append(np.zeros_like(vids[0])); titles = list(titles) + [""]
    out = []
    for i in range(len(vids[0])):
        f = [label(v[i], t) for v, t in zip(vids, titles)]
        top = np.concatenate([f[0], np.full((f[0].shape[0], 4, 3), 10, np.uint8), f[1]], axis=1)
        bot = np.concatenate([f[2], np.full((f[2].shape[0], 4, 3), 10, np.uint8), f[3]], axis=1)
        out.append(np.concatenate([top, np.full((4, top.shape[1], 3), 10, np.uint8), bot], axis=0))
    return np.stack(out)
 