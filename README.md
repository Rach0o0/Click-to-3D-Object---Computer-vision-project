# Click-to-Edit Video Objects

**Click once on an object in a video. Then erase it (shadow included), recolor it, or move it somewhere else in the scene.**

Computer-vision project *Analysis and Computer Vision*.
[SAM 2](https://github.com/facebookresearch/sam2) turns one click into a mask that follows the object through the whole clip.
Everything after that is classical computer vision, written from scratch: temporal medians, optical flow, Poisson editing, HSV color manipulation and a simple perspective model.

---

## Pipeline

```
 video / image folder
        │
        ▼
 video_to_masks   extract frames → click on the object → SAM 2 tracks it → one mask per frame
        │
        ├──► removal   rebuild the background behind the object and its shadow
        │                                      
        ├──► move      paste the object (and its shadow) at a new place, with perspective scaling
        │
        └──► recolor   change the object's color / color splash / glow
```

### Video → masks ([notebooks/video_to_masks.ipynb](notebooks/video_to_masks.ipynb))
- Extracts frames from a video file or a folder of images, resizing to a max width of 640 px.
- You click on the object in the first frame: left click means "object", right click means "not object". The clicks are saved to `data/<scene>/click.json`.
- SAM 2 (`sam2.1_hiera_small`) propagates the mask to every frame. The masks are saved as `.npy` files in `data/<scene>/masks/`.
- Optionally, SAM 2 can also track *other* moving people. Their masks give the removal step a cleaner background.

### Object removal ([notebooks/removal.ipynb](notebooks/removal.ipynb))
The mask is first dilated so the blurry edge pixels get removed too. Several hole-filling methods are then implemented and compared:

| # | Method | Idea |
|---|--------|------|
| 1 | `cv2.inpaint` | Extend the surrounding pixels into the hole. Has no knowledge of what is really behind the object. |
| 2 | Temporal median | For each pixel, take the median over the frames where the object doesn't cover it. |
| 2b | Two-pass median | Detect the pixels that move in a first pass, then exclude them in a second median. This keeps other passers-by out of the background. |
| 3 | Nearest clean frame | Copy each pixel from the closest frame in time where it is visible. |
| 4 | Poisson (`Ax = b`) | Copy the background's *gradients* rather than its values, so the fill blends with the hole border. Solved with sparse linear algebra. |
| – | Robust background | Ignore pixels that are visible in too few frames, and use optical flow to find moving regions to exclude. |
| – | Shadow handling | Find the darker region next to the object: pixels whose ratio to the background falls below a threshold. Remove that region too. |
| 5 | Poisson guided by the background | A Poisson fill anchored to the reconstructed background plate. |
| 6 | **Spatio-temporal Poisson** | Solve the Poisson fill jointly in space and time, so the result does not flicker from frame to frame. |
| – | Match light | Adjust the filled region to the current frame's lighting. |

### Recolor ([notebooks/recolor.ipynb](notebooks/recolor.ipynb))
- Works in HSV: change the hue, shift the saturation and scale the value inside the mask.
- Soft edges: the blurred mask is used as an alpha so the object has no hard outline.
- Pick any RGB color, or click on one part of the object to recolor only the pixels with a similar hue. Hue is treated as a circle.
- Two effects: **color splash** (the object stays in color, the rest turns grey) and **glow** (a colored halo around the object).

### Move ([notebooks/move.ipynb](notebooks/move.ipynb))
- Cuts the object out as a soft layer, then composites it onto the video where the object has been removed.
- The shadow moves with the object: its darkening ratio is measured and re-applied at the new position.
- **Perspective offset:** a ground-plane model (horizon and centre) is fitted to the object's feet position and height across frames. Moving the object closer or further therefore scales it correctly.

---

## Interactive demo ([notebooks/Demo/](notebooks/Demo))

The notebook algorithms are bundled into a demo that runs the whole pipeline end to end:

| File | Role |
|------|------|
| [functions.py](notebooks/Demo/functions.py) | The algorithm functions, copied unchanged from the notebooks. Any change is marked `# DEMO:`. |
| [pipeline.py](notebooks/Demo/pipeline.py) | Glue code: `Scene` handles paths, frames and the cache, `Tracker` wraps SAM 2, and `run_removal`, `run_recolor` and `run_move` call the functions. |
| [app.py](notebooks/Demo/app.py) | Web UI built with **Gradio**. |
| [run_demo.py](notebooks/Demo/run_demo.py) | The same steps in a single matplotlib window, for when you don't want a browser. |

**Web UI**
```bash
cd notebooks/Demo
python app.py                 # → http://127.0.0.1:7860
```
1. Pick a scene from `data/`, or upload a video.
2. Click on the object.
3. Press **Track**.
4. Use the **Erase**, **Recolor** and **Move** tabs. **Teaser** builds a 2×2 comparison video.

**Desktop window**
```bash
cd notebooks/Demo
python run_demo.py --scene cubicle                        # frames already in data/cubicle/frames
python run_demo.py --scene mine --src ~/clip.mp4 --count 200
python run_demo.py --scene cubicle --use-saved-masks      # skip SAM 2
```
Keys: `SPACE`/`ENTER` = next stage, `q` = quit. On the click stage, left click = object, right click = not object, `r` = reset. On the recolor stage, `1`–`6` pick a color, `s` = splash, `g` = glow.
Other options: `--method median` for a fast fill, `--fresh` to ignore the cache, `--checkpoint <path>`.

Heavy stages are cached in `data/<scene>/demo_cache/`, so a second run is instant. Videos are written to `outputs/<scene>/demo/`.

---

## Setup

Tested with Python 3.14, PyTorch 2.15, OpenCV 5, Gradio 6.

```bash
python -m venv venv
source venv/bin/activate

pip install torch torchvision numpy scipy opencv-python scikit-image matplotlib imageio imageio-ffmpeg gradio jupyter

# SAM 2 (editable install from source)
git clone https://github.com/facebookresearch/sam2.git
pip install -e ./sam2

# checkpoint
mkdir -p checkpoints
curl -L -o checkpoints/sam2.1_hiera_small.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
```

SAM 2 runs on CUDA, Apple MPS or the CPU. If it is not available, every stage can still run on saved masks (`--use-saved-masks`, or the matching checkbox in the web UI).

---

## Project layout

```
.
├── notebooks/
│   ├── video_to_masks.ipynb   ① frames + click + SAM 2 masks
│   ├── removal.ipynb          ② object + shadow removal
│   ├── recolor.ipynb          ③ recoloring and effects
│   ├── move.ipynb             ④ moving the object with perspective
│   ├── utils.py               shared helpers (paths, frame I/O, imshow, save_video, dilate_mask)
│   └── Demo/                  Gradio app + desktop demo
├── data/        (git-ignored) one folder per scene
├── outputs/     (git-ignored) result videos per scene
└── checkpoints/ (git-ignored) SAM 2 weights
```

`data/`, `outputs/`, `checkpoints/` and `venv/` are not tracked by git. You have to create or download them locally.

### Data
The videos are not included in the repo. They come from the **CDnet 2014** change-detection dataset, which you can download here: <https://changedetection.net/dataset2014/>

Put each scene in its own folder `data/<scene>/`, with either a video file or a folder of images as the source. Clips used during the project:

| Scene | Content | Notes |
|---|---|---|
| `metro` | indoor station, woman in a hat and black coat | main demo clip (`FIRST=60`, `COUNT=130`) |
| `pedestrians` | person walking across the image | CDnet 2014, frames 306–456; first milestone (red overlay) |
| `cubicle` | office, strong shadow on the floor | CDnet 2014, used for shadow figures |
| `busStation` | bus stop | CDnet 2014, includes `groundtruth/` (255 = moving object, 50 = shadow) |

The `FIRST` / `COUNT` values for each clip are kept as comments in [notebooks/video_to_masks.ipynb](notebooks/video_to_masks.ipynb).

### Choosing the scene in the notebooks
The notebooks read their paths from [notebooks/utils.py](notebooks/utils.py). To work on another scene, change `SCENE` there:
```python
SCENE = "cubicle"
SRC   = f"../data/{SCENE}/input"     # or a .mp4 file
```

---

## Credits
- **SAM 2**: Ravi et al., *SAM 2: Segment Anything in Images and Videos*, Meta AI, 2024.
- Poisson image editing: Pérez, Gangnet & Blake, SIGGRAPH 2003.
- The `imshow` helper comes from the course tutorials.
