"""
Web interface for the demo (Gradio). Same steps as run_demo.py, in a browser tab.

    python app.py                       # opens http://127.0.0.1:7860 in dark mode
    python app.py --root /path/to/project

Flow: pick a scene (or upload a video) -> click the object -> Track -> Erase / Recolor / Move -> Teaser.
"""
import os
import sys
import argparse
import inspect
import numpy as np
import cv2
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import functions as F

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=P.ROOT_DEFAULT)
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--port", type=int, default=7860)
ARGS, _ = ap.parse_known_args()
CKPT = ARGS.checkpoint or os.path.join(ARGS.root, "checkpoints", "sam2.1_hiera_small.pt")
TRACKERS = {}  # scene name -> SAM 2 tracker (loading it is slow, keep it)


def get_tracker(scene):
    if scene.name not in TRACKERS:
        TRACKERS[scene.name] = P.Tracker(scene.frames_dir, CKPT)
    return TRACKERS[scene.name]


def draw_points(img, points, labels):
    img = img.copy()
    r = max(img.shape[1] // 60, 6)
    for (x, y), lb in zip(points, labels):
        col = (60, 255, 120) if lb else (255, 60, 60)
        cv2.drawMarker(img, (int(x), int(y)), (0, 0, 0), cv2.MARKER_STAR if lb else cv2.MARKER_TILTED_CROSS, r * 2 + 3, 4, cv2.LINE_AA)
        cv2.drawMarker(img, (int(x), int(y)), col, cv2.MARKER_STAR if lb else cv2.MARKER_TILTED_CROSS, r * 2, 2, cv2.LINE_AA)
    return img


def big(img, width=720):
    h, w = img.shape[:2]
    return img if w >= width else cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_CUBIC)


def mp4(scene, name, frames):
    return P.write_mp4(P.upscale(np.asarray(frames), 720), os.path.join(scene.out, name))


# ------------------------------------------------------------------ callbacks
import functools
import traceback


def show_errors(fn):
    """Print the full error in the terminal and show it in the page (instead of a bare 'Error')."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except gr.Error:
            raise
        except Exception as e:
            traceback.print_exc()
            raise gr.Error(f"{type(e).__name__}: {e}")
    return wrapper

@show_errors
def load_scene(name, video, first, count, progress=gr.Progress()):
    if video:
        name = os.path.splitext(os.path.basename(video))[0].replace(" ", "_")
        progress(0, desc="extracting frames")
        P.Scene(name, ARGS.root).extract(video, int(first), int(count))
    if not name:
        raise gr.Error("Pick a scene or upload a video")
    scene = P.Scene(name, ARGS.root)
    frames = scene.load_frames()
    st = {"scene": name, "frames": frames, "points": [], "labels": []}
    info = f"**{name}** · {len(frames)} frames · {frames.shape[2]}×{frames.shape[1]}"
    return st, frames[0], info, gr.update(choices=P.list_scenes(ARGS.root), value=name)


@show_errors
def click_object(st, kind, evt: gr.SelectData):
    if not st:
        raise gr.Error("Load a scene first")
    x, y = evt.index
    st["points"].append((int(x), int(y)))
    st["labels"].append(1 if kind == "object" else 0)
    scene = P.Scene(st["scene"], ARGS.root)
    try:
        mask = get_tracker(scene).click(0, st["points"], st["labels"])
        img = F.red_overlay(st["frames"][0], mask)
    except Exception as e:  # SAM 2 not available -> just show the clicks
        gr.Warning(f"SAM 2 unavailable ({type(e).__name__}); tick 'use saved masks'")
        img = st["frames"][0]
    return st, draw_points(img, st["points"], st["labels"])


def reset_clicks(st):
    if not st:
        return st, None
    st["points"], st["labels"] = [], []
    return st, st["frames"][0]


@show_errors
def track(st, use_saved, progress=gr.Progress()):
    if not st:
        raise gr.Error("Load a scene first")
    scene = P.Scene(st["scene"], ARGS.root)
    frames = st["frames"]
    n = len(frames)
    if use_saved:
        if not scene.has_saved_masks(n):
            raise gr.Error(f"No saved masks in data/{scene.name}/masks")
        masks = scene.load_saved_masks(n)
    else:
        if not st["points"]:
            raise gr.Error("Click on the object first")
        t = get_tracker(scene)
        t.click(0, st["points"], st["labels"])
        progress(0, desc="SAM 2 tracking")
        masks = t.propagate(n, on_progress=lambda p: progress(p, desc="SAM 2 tracking"))
        scene.save_masks(masks)
        scene.save_json("click.json", {"frame": 0, "x": st["points"][0][0], "y": st["points"][0][1]})
        scene.clear_cache()
    st["masks"] = masks
    for k in ("removal", "recolored", "moved"):
        st.pop(k, None)
    red = np.stack([F.red_overlay(frames[i], masks[i]) for i in range(n)])
    return st, mp4(scene, "1_tracked.mp4", red)


def need(st, key, msg):
    if not st or key not in st:
        raise gr.Error(msg)


@show_errors
def erase(st, fast, progress=gr.Progress()):
    need(st, "masks", "Track the object first")
    scene = P.Scene(st["scene"], ARGS.root)
    frames, masks = st["frames"], st["masks"]
    progress(0, desc="background plate · shadow · Poisson fill")
    rem = P.run_removal(scene, frames, masks, method="median" if fast else "poisson_st",
                        on_progress=lambda p: progress(p, desc="background plate · shadow · Poisson fill"))
    st["removal"] = rem
    view = []
    for i in range(len(frames)):
        v = F.red_overlay(frames[i], masks[i])
        s = rem["shadow_masks"][i] & ~masks[i]
        v[s] = (0.55 * v[s] + 0.45 * np.array([40, 120, 255])).astype(np.uint8)
        view.append(v)
    sbs = P.side_by_side([np.stack(view), rem["removed"]], ["object + shadow", "erased"], 480)
    ref, (fx, fy) = P.move_reference(masks)
    st["ref"] = ref
    target_img = rem["removed"][ref].copy()
    cv2.circle(target_img, (int(fx), int(fy)), max(target_img.shape[1] // 80, 4), (47, 123, 255), -1, cv2.LINE_AA)
    return st, mp4(scene, "2_removed.mp4", sbs), target_img


@show_errors
def do_recolor(st, color, tool):
    need(st, "masks", "Track the object first")
    scene = P.Scene(st["scene"], ARGS.root)
    color = _hex(color)
    st["recolored"] = P.run_recolor(st["frames"], st["masks"], {"Recolor": "recolor", "Color splash": "splash", "Glow": "glow"}[tool], color)
    sbs = P.side_by_side([st["frames"], st["recolored"]], ["original", tool.lower()], 480)
    return st, mp4(scene, "3_recolored.mp4", sbs)


def _hex(c):
    """ColorPicker can give '#rrggbb' or 'rgba(r, g, b, a)'."""
    if c.startswith("#"):
        return c[:7]
    nums = [float(v) for v in c[c.index("(") + 1:c.index(")")].split(",")[:3]]
    return "#" + "".join(f"{int(round(v)):02x}" for v in nums)


@show_errors
def do_move(st, evt: gr.SelectData, progress=gr.Progress()):
    need(st, "removal", "Erase the object first (the move uses the empty background)")
    scene = P.Scene(st["scene"], ARGS.root)
    target = tuple(int(v) for v in evt.index)
    progress(0.2, desc="moving object + shadow (perspective)")
    st["moved"] = P.run_move(st["frames"], st["masks"], st["removal"], target)
    scene.save_json("click_move.json", {"ref": st["ref"], "x": target[0], "y": target[1]})
    sbs = P.side_by_side([st["frames"], st["moved"]], ["original", "moved"], 480)
    return st, mp4(scene, "4_moved.mp4", sbs)


@show_errors
def teaser(st, progress=gr.Progress()):
    need(st, "removal", "Run Erase first")
    scene = P.Scene(st["scene"], ARGS.root)
    frames = st["frames"]
    tracked = np.stack([F.red_overlay(frames[i], st["masks"][i]) for i in range(len(frames))])
    vids = [frames, st["removal"]["removed"], st.get("recolored", tracked), st.get("moved", tracked)]
    names = ["original", "erased (with shadow)", "recolored" if "recolored" in st else "tracked", "moved" if "moved" in st else "tracked"]
    progress(0.3, desc="rendering teaser")
    return P.write_mp4(P.grid(vids, names, 640), os.path.join(scene.out, "teaser_grid.mp4"))


# ------------------------------------------------------------------ layout
CSS = """
.gradio-container {max-width: 1400px !important; margin: auto !important;}
#title h1 {font-size: 2.3em; margin-bottom: 0; background: linear-gradient(90deg,#a78bfa,#22d3ee,#34d399);
           -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
#title p {opacity: .75; font-size: 1.05em;}
.step {border-radius: 14px !important;}
"""
DARK_JS = """() => { const u = new URL(window.location); if (u.searchParams.get('__theme') !== 'dark') {
  u.searchParams.set('__theme', 'dark'); window.location.href = u.href; } }"""
THEME = gr.themes.Soft(primary_hue="violet", secondary_hue="cyan", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])
style = dict(theme=THEME, css=CSS, js=DARK_JS)
in_blocks = "theme" in inspect.signature(gr.Blocks.__init__).parameters  # Gradio 4/5 vs 6

with gr.Blocks(title="Click-to-edit video objects", fill_width=True, **(style if in_blocks else {})) as demo:
    st = gr.State(None)
    gr.Markdown("# Click once. Edit the whole video.\nTrack any object with SAM 2, then erase it with its shadow, recolor it, or make it walk somewhere else.", elem_id="title")

    with gr.Row(equal_height=True):
        scene_dd = gr.Dropdown(P.list_scenes(ARGS.root), label="① Scene in data/", value=None, scale=2)
        with gr.Accordion("…or upload a video", open=False):
            video_in = gr.File(label="video", file_types=["video"], type="filepath")
            with gr.Row():
                first = gr.Number(0, label="first frame", precision=0)
                count = gr.Number(250, label="frames", precision=0)
            load_btn = gr.Button("Load video", variant="secondary")
        use_saved = gr.Checkbox(False, label="use saved masks (skip SAM 2)", scale=1)
    info = gr.Markdown()
    with gr.Row(equal_height=True):
        with gr.Column(elem_classes="step"):
            click_img = gr.Image(label="② click on the object (frame 0)", interactive=False, height=360, type="numpy")
            with gr.Row():
                kind = gr.Radio(["object", "not object"], value="object", show_label=False, scale=2)
                reset_btn = gr.Button("Reset", size="sm", scale=1)
                track_btn = gr.Button("Track ▶", variant="primary", scale=1)
        with gr.Column(elem_classes="step"):
            tracked_vid = gr.Video(label="③ tracked by SAM 2", autoplay=True, loop=True, height=360)

    with gr.Tabs():
        with gr.Tab("🧽 Erase"):
            with gr.Row():
                fast = gr.Checkbox(False, label="fast fill (median instead of Poisson)")
                erase_btn = gr.Button("Erase object + shadow ▶", variant="primary")
            erase_vid = gr.Video(autoplay=True, loop=True, height=360)
        with gr.Tab("🎨 Recolor"):
            with gr.Row():
                color = gr.ColorPicker("#00ff66", label="color")
                tool = gr.Radio(["Recolor", "Color splash", "Glow"], value="Recolor", label="effect")
                recolor_btn = gr.Button("Apply ▶", variant="primary")
            recolor_vid = gr.Video(autoplay=True, loop=True, height=360)
        with gr.Tab("🚶 Move"):
            with gr.Row():
                with gr.Column(scale=1):
                    move_img = gr.Image(label="click where the feet should go (blue = now)", interactive=False, height=320)
                with gr.Column(scale=2):
                    move_vid = gr.Video(autoplay=True, loop=True, height=320)
        with gr.Tab("✨ Teaser"):
            teaser_btn = gr.Button("Build 2×2 teaser ▶", variant="primary")
            teaser_vid = gr.Video(autoplay=True, loop=True, height=480)

    load_btn.click(load_scene, [scene_dd, video_in, first, count], [st, click_img, info, scene_dd])
    scene_dd.change(load_scene, [scene_dd, gr.State(None), first, count], [st, click_img, info, scene_dd])
    click_img.select(click_object, [st, kind], [st, click_img])
    reset_btn.click(reset_clicks, st, [st, click_img])
    track_btn.click(track, [st, use_saved], [st, tracked_vid])
    erase_btn.click(erase, [st, fast], [st, erase_vid, move_img])
    recolor_btn.click(do_recolor, [st, color, tool], [st, recolor_vid])
    move_img.select(do_move, st, [st, move_vid])
    teaser_btn.click(teaser, st, teaser_vid)

if __name__ == "__main__":
    demo.queue().launch(inbrowser=True, server_port=ARGS.port, allowed_paths=[ARGS.root],
                        **({} if in_blocks else style))
