"""
Step-by-step demo of the whole pipeline in one window.

    python run_demo.py --scene cubicle                 # frames already in data/cubicle/frames
    python run_demo.py --scene mine --src ~/clip.mp4 --first 0 --count 200
    python run_demo.py --scene cubicle --use-saved-masks   # skip SAM 2, use data/<scene>/masks

Keys in the window:  SPACE / ENTER = next stage,  q = quit.
Click stage:  left click = "this is the object",  right click = "not the object",  r = reset clicks.
Recolor stage: 1-6 = colors, s = color splash, g = glow.
"""
import os
import sys
import argparse
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import functions as F

PALETTE = {"1": "#00ff66", "2": "#2f7bff", "3": "#ff2bd6", "4": "#ffd400", "5": "#00e5ff", "6": "#ff3b30"}


class Window:
    """One dark matplotlib window, reused by every stage."""

    def __init__(self, auto=False):
        import matplotlib
        if auto:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.style.use("dark_background")
        plt.rcParams["toolbar"] = "None"
        self.plt = plt
        self.auto = auto
        self.fig = plt.figure(figsize=(12, 6.2), facecolor="#0e0f13")
        try:
            self.fig.canvas.manager.set_window_title("Click-to-edit video objects")
        except Exception:
            pass
        self.key = None
        self.clicks = []
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _on_key(self, e):
        self.key = e.key

    def _on_click(self, e):
        if e.inaxes is not None and e.xdata is not None:
            self.clicks.append((e.inaxes, int(e.xdata), int(e.ydata), 0 if e.button == 3 else 1))

    def layout(self, n, titles, header, footer=""):
        self.fig.clf()
        self.fig.suptitle(header, fontsize=17, fontweight="bold", color="white", y=0.97)
        self.footer = self.fig.text(0.5, 0.03, footer, ha="center", fontsize=11, color="#9aa0aa")
        self.axes, self.ims = [], []
        for k in range(n):
            ax = self.fig.add_subplot(1, n, k + 1)
            ax.set_axis_off()
            ax.set_title(titles[k], fontsize=12, color="#d6d9de")
            self.axes.append(ax)
            self.ims.append(None)
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.09, wspace=0.04)

    def show(self, k, img):
        if self.ims[k] is None:
            self.ims[k] = self.axes[k].imshow(img)
        else:
            self.ims[k].set_data(img)

    def set_footer(self, text):
        self.footer.set_text(text)
        self.refresh()

    def refresh(self, t=0.001):
        if not self.auto:
            self.plt.pause(t)

    def wait_key(self, keys=(" ", "enter")):
        """Block until one of keys (or q)."""
        if self.auto:
            return keys[0]
        self.key = None
        while self.key not in keys:
            if self.key == "q" or not self.plt.fignum_exists(self.fig.number):
                sys.exit(0)
            self.plt.pause(0.05)
        return self.key

    def play(self, videos, keys=(" ", "enter"), fps=30):
        """Loop the videos side by side until a key in keys is pressed. Returns the key."""
        if self.auto:
            for k, v in enumerate(videos):
                self.show(k, v[len(v) // 2])
            return keys[0]
        self.key = None
        i, n = 0, len(videos[0])
        while True:
            t0 = time.time()
            for k, v in enumerate(videos):
                self.show(k, v[i])
            self.plt.pause(max(1 / fps - (time.time() - t0), 0.001))
            i = (i + 1) % n
            if self.key == "q" or not self.plt.fignum_exists(self.fig.number):
                sys.exit(0)
            if self.key in keys:
                return self.key
            if self.key is not None and self.key not in keys:
                self.key = None

    def save(self, path):
        self.fig.savefig(path, facecolor=self.fig.get_facecolor())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="name of the folder in data/")
    ap.add_argument("--root", default=P.ROOT_DEFAULT, help="project folder that contains data/, checkpoints/, outputs/")
    ap.add_argument("--src", help="video file or folder of images to extract frames from (optional)")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--checkpoint", default=None, help="default: <root>/checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--use-saved-masks", action="store_true", help="skip SAM 2, load data/<scene>/masks/*.npy")
    ap.add_argument("--method", default="poisson_st", choices=["poisson_st", "median"], help="hole filling (median = fast)")
    ap.add_argument("--fresh", action="store_true", help="ignore the cache and recompute everything")
    ap.add_argument("--auto", action="store_true", help="no window: reuse saved clicks (for testing)")
    args = ap.parse_args()

    scene = P.Scene(args.scene, args.root)
    if args.fresh:
        scene.clear_cache()
    if args.src:
        print("extracting frames:", scene.extract(os.path.expanduser(args.src), args.first, args.count))
    frames = scene.load_frames()
    n, H, W = frames.shape[:3]
    print(f"{n} frames of {W}x{H}")

    win = Window(auto=args.auto)

    # ---------------------------------------------------------- 1. the clip
    win.layout(1, [f"{args.scene}  ·  {n} frames"], "1 · Input video", "SPACE to continue")
    win.play([frames])

    # ---------------------------------------------------------- 2. click + SAM 2
    if args.use_saved_masks:
        masks = scene.load_saved_masks(n)
    else:
        ckpt = args.checkpoint or os.path.join(args.root, "checkpoints", "sam2.1_hiera_small.pt")
        win.layout(1, [""], "2 · Click on the object", "loading SAM 2 ...")
        win.show(0, frames[0]); win.refresh()
        tracker = P.Tracker(scene.frames_dir, ckpt)
        saved = scene.load_json("click.json")
        points, labels = [], []
        win.set_footer("left click = object   ·   right click = not the object   ·   r = reset   ·   SPACE = track")
        if args.auto:
            points, labels = [(saved["x"], saved["y"])], [1]
        win.clicks, win.key, mask0 = [], None, None
        while not args.auto:
            if win.clicks:
                _, x, y, lab = win.clicks.pop(0)
                points.append((x, y)); labels.append(lab)
                mask0 = tracker.click(0, points, labels)
                img = F.red_overlay(frames[0], mask0)
                win.show(0, img)
                for (px, py), lb in zip(points, labels):
                    win.axes[0].plot(px, py, "*" if lb else "x", color="lime" if lb else "red", markersize=16, markeredgecolor="black")
                win.refresh()
            if win.key == "r":
                points, labels, win.key = [], [], None
                [ln.remove() for ln in list(win.axes[0].lines)]
                win.show(0, frames[0]); win.refresh()
            if win.key in (" ", "enter") and points:
                break
            if win.key == "q":
                sys.exit(0)
            win.refresh(0.05)
        scene.save_json("click.json", {"frame": 0, "x": int(points[0][0]), "y": int(points[0][1]),
                                       "points": [list(map(int, p)) for p in points], "labels": labels})
        if args.auto:
            tracker.click(0, points, labels)
        win.set_footer("SAM 2 is tracking the object ...")
        masks = tracker.propagate(n, on_progress=lambda p: win.set_footer(f"SAM 2 is tracking the object ...  {int(100 * p)} %"))
        scene.save_masks(masks)
        scene.clear_cache()  # new masks -> old results are wrong

    # ---------------------------------------------------------- 3. tracking result
    red = np.stack([F.red_overlay(frames[i], masks[i]) for i in range(n)])
    win.layout(2, ["original", "SAM 2 mask"], "3 · Tracking", "SPACE to remove the object")
    win.play([frames, red])

    # ---------------------------------------------------------- 4. shadow + removal
    win.layout(2, ["object + shadow", "removed"], "4 · Remove the object and its shadow", "computing ...")
    win.show(0, frames[0]); win.show(1, frames[0]); win.refresh()
    removal = P.run_removal(scene, frames, masks, method=args.method,
                            on_progress=lambda p: win.set_footer(f"background plate · shadow · Poisson fill ...  {int(100 * p)} %"))
    shadow_view = np.stack([_tint(frames[i], masks[i], removal["shadow_masks"][i]) for i in range(n)])
    win.set_footer("SPACE to recolor")
    win.play([shadow_view, removal["removed"]])

    # ---------------------------------------------------------- 5. recolor
    tool, color = "recolor", PALETTE["1"]
    win.layout(2, ["original", "recolored"], "5 · Recolor", "1-6 = color   ·   s = splash   ·   g = glow   ·   SPACE = continue")
    while True:
        recolored = P.run_recolor(frames, masks, tool, color)
        key = win.play([frames, recolored], keys=(" ", "enter") + tuple(PALETTE) + ("s", "g"))
        if key in PALETTE:
            tool, color = "recolor", PALETTE[key]
        elif key == "s":
            tool = "splash"
        elif key == "g":
            tool = "glow"
        else:
            break

    # ---------------------------------------------------------- 6. move
    ref, (fx, fy) = P.move_reference(masks)
    win.layout(1, [f"frame {ref}  ·  blue = feet now"], "6 · Move: click where the feet should go", "click on the floor")
    win.show(0, removal["removed"][ref])
    win.axes[0].plot(fx, fy, "o", color="#2f7bff", markersize=12, markeredgecolor="white")
    win.refresh()
    if args.auto:
        c = scene.load_json("click_move.json") or {"x": W // 2, "y": fy}
        target = (c["x"], c["y"])
    else:
        win.clicks = []
        while not win.clicks:
            if win.key == "q": sys.exit(0)
            win.refresh(0.05)
        _, tx, ty, _ = win.clicks[0]
        target = (tx, ty)
        scene.save_json("click_move.json", {"ref": ref, "x": tx, "y": ty})
    win.axes[0].plot(*target, "+", color="#ff3b30", markersize=20, markeredgewidth=3)
    win.set_footer("moving the object + its shadow ...")
    moved = P.run_move(frames, masks, removal, target)
    win.layout(2, ["original", "moved"], "6 · Move (with perspective + shadow)", "SPACE for the final teaser")
    win.play([frames, moved])

    # ---------------------------------------------------------- 7. teaser
    win.layout(1, [""], "Click once → track · erase · recolor · move", "saving videos ...")
    teaser = P.grid([frames, removal["removed"], recolored, moved], ["original", "erased (with shadow)", "recolored", "moved"])
    win.show(0, teaser[0]); win.refresh()
    P.write_mp4(red, os.path.join(scene.out, "1_tracked.mp4"))
    P.write_mp4(removal["removed"], os.path.join(scene.out, "2_removed.mp4"))
    P.write_mp4(recolored, os.path.join(scene.out, "3_recolored.mp4"))
    P.write_mp4(moved, os.path.join(scene.out, "4_moved.mp4"))
    P.write_mp4(teaser, os.path.join(scene.out, "teaser_grid.mp4"))
    if args.auto:
        win.show(0, teaser[n // 2]); win.save(os.path.join(scene.out, "teaser_still.png"))
    win.set_footer(f"saved in {scene.out}   ·   q to quit")
    print("videos saved in", scene.out)
    win.play([teaser], keys=("q",))


def _tint(frame, mask, shadow):
    """object in red, shadow in blue (just for the display)."""
    out = F.red_overlay(frame, mask)
    s = shadow & ~mask
    out[s] = (0.55 * out[s] + 0.45 * np.array([40, 120, 255])).astype(np.uint8)
    return out


if __name__ == "__main__":
    main()
