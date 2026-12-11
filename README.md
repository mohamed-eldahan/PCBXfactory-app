# PCB cross-factory defect detection

Fine-tune a YOLO11 detector on one PCB surface-defect dataset, test the same weights untouched on a second dataset, then measure how much of the gap fine-tuning closes and how little new data that takes.

Every number below comes from `notebooks/pcb_crossfactory.ipynb`, one seed (0), a YOLO11s detector at 640 px, trained on a single Tesla T4. Nothing here is re-typed from a paper.

| run | mAP@0.5 | what it is |
| --- | --- | --- |
| A | 0.853 | trained on DsPCBSD+, scored on its own val split |
| B | 0.335 | same weights, zero-shot on the PCB-IND test split |
| C | 0.772 | A fine-tuned on PCB-IND train, re-scored on PCB-IND test |
| D | 0.764 | control: COCO weights fine-tuned on PCB-IND only |

The story in one line: 0.853 in domain, 0.335 on the next dataset, 0.772 after fine-tuning, and the source weights are worth only +0.008 mAP@0.5 once you have the full target set. They are worth +0.19 when you have 5 percent of it.

The trained models also run as a small Streamlit app: upload a board photo, get numbered boxes, a zoom panel per defect and a PDF report. That is `streamlit_app.py`, described under [The app](#the-app).

## Repository layout

```
streamlit_app.py   the app: upload a photo, get boxes, zoom panels and a PDF report
models/            best.pt for runs A, C, D and H, renamed A_best.pt and so on
notebooks/         the notebook that produced every number (pcb_crossfactory.ipynb)
data/              the YOLO yaml configs used by the runs, and where the datasets come from
results/           each run's results.csv, args.yaml and key plots, plus the results JSONs
docs/report/       the presentation, the exported PDF reports and the Arabic write-up
requirements.txt   Python dependencies for the app
packages.txt       Debian packages the app needs (opencv's libGL)
```

Datasets and training output are not committed. `data/` holds only the yaml configs; the images and labels live on Kaggle or Colab.

## The app

`streamlit_app.py` is a small web app around the trained detectors. You upload a board photo, pick a model, and get:

- the photo with numbered boxes drawn on it
- a table of every box in the pixel coordinates of your photo, with class, confidence and size
- a zoom panel per detection, cropped around the box and scaled up, so a 70 px defect is visible
- a PDF report that runs the same photo through every model you tick, one section per model, with its boxes, a zoom panel per defect and what that model was trained on
- a download button for the annotated image and for the PDF

The app loads the weights itself. There is no separate API process, because Streamlit Community Cloud runs one process per app.

The models it offers, from `models/`:

| key | file | trained on | scored on | mAP@0.5 |
| --- | --- | --- | --- | --- |
| A | `A_best.pt` | DsPCBSD+, 60 epochs | DsPCBSD+ val | 0.853 |
| C | `C_best.pt` | A, fine-tuned on PCB-IND, 40 epochs | PCB-IND test | 0.772 |
| D | `D_best.pt` | COCO weights, PCB-IND only (control) | PCB-IND test | 0.764 |
| H | `H_best.pt` | A, fine-tuned on the Peking synthetic set | Peking test | 0.991 |

Any other `.pt` in `models/` is listed too, under the first part of its file name. If a file is missing, that model is simply not offered.

What the app does not do:

- **No anomaly detection.** The PatchCore memory bank from the notebook needs a folder of good boards per board type and a build step that takes minutes; that does not fit a free-tier container. The notebook still has it.
- **No training.** Inference only.
- **No class of its own.** A model can only name the classes it was trained on. The six shared classes are `short`, `open`, `mouse_bite`, `spurious_copper`, `scratch`, `spur`, in that order.

Limits worth knowing before you trust a box:

- A confidence from one model is not comparable with a confidence from another. They were trained on different data and calibrated differently.
- With tiling on, a large photo is cut into overlapping 640 px tiles and the boxes are merged afterwards. One defect near a tile edge can show up as two boxes.
- The app runs on CPU on Community Cloud. A 4000 px board becomes 30 to 40 tiles, so one photo takes seconds to a minute, and a very large photo can run into the 2.7 GB memory cap.
- Model H was trained on drawn defects. On a real photograph it will mostly find nothing. That is what runs F and H in the table below measure, not a bug in the app.

## The runs

| run | starts from | trained on | scored on | answers |
| --- | --- | --- | --- | --- |
| A | COCO (yolo11s.pt) | DsPCBSD+, 60 epochs | DsPCBSD+ val | can it learn the task at all |
| B | A | nothing | PCB-IND test | what the move to a new source costs |
| C | A | PCB-IND train, 40 epochs | PCB-IND test | does target data fix it |
| D | COCO (yolo11s.pt) | PCB-IND train, 40 epochs | PCB-IND test | did DsPCBSD+ help at all |
| E (5, 10, 25 pct) | A and COCO | that share of PCB-IND train | PCB-IND test | how much target data is needed |
| F | A | nothing | Peking test | does it survive a synthetic domain |
| G | C | nothing | Peking test | did adapting to PCB-IND cost generality |
| H | A | Peking, 40 epochs | Peking test | can it learn a renderer |
| I | COCO (yolo11s.pt) | Peking, 40 epochs | Peking test | control for H |

A and every fine-tune share the same recipe except for the starting weights: imgsz 640, batch 32, cos_lr, patience 15, seed 0. A used the Ultralytics defaults (optimizer auto, lr0 0.01); C, D, E, H and I used AdamW with lr0 5e-4.

## Datasets

None of these are in the repo. `data/README.md` has the download links and what to point the notebook at.

| dataset | role | classes | images used here |
| --- | --- | --- | --- |
| DsPCBSD+ | source, run A | 9 raw, 6 kept | 5,970 train / 1,455 val |
| PCB-IND | target, runs B, C, D, E | 8 raw, 6 kept | 2,738 train / 348 val / 353 test |
| Peking PCB (Kaggle copy) | extension, runs F to I | 6 raw, 5 kept | 5,259 train / 684 val / 684 test |
| VisA PCB1 to PCB4 | anomaly bonus | no defect labels | 200 normal per board, 200 test |

DsPCBSD+ has no official test split, so run A is scored on its val split and is optimistic.

The two detector datasets are called a source and a target, not two factories. The notebook does not establish that PCB-IND was produced in a different factory from DsPCBSD+, only that it is a different dataset with a different camera, lighting and board.

## One label space

Both datasets ship COCO annotations with their own class names. The notebook maps the names onto six shared classes with regex rules, prints the mapping, and writes YOLO labels with identical ids for both datasets. Images whose only defects fall in a dropped class are removed, so the model is not punished for finding a real defect that has no label. Images with no annotations stay as true negatives.

| shared class | from DsPCBSD+ | from PCB-IND |
| --- | --- | --- |
| short | SH, 915 | short, 360 |
| open | OP, 1,770 | open, 132 |
| mouse_bite | MB, 2,529 | mouse_bite, 844 |
| spurious_copper | SC, 1,593 | spurious_copper, 660 |
| scratch | CS, 2,490 | scratch, 463 |
| spur | SP, 4,584 | copper_burr, 1,174 |
| dropped | HB 2,883, CFO 1,832, BMFO 1,680 | missing_copper 1,714, stain 584 |

Matching DsPCBSD+ `spur` to PCB-IND `copper_burr` is a judgement call, not something either dataset states. The notebook sets `INCLUDE_SPUR = True`; the honest version reports the run with and without it.

## Results

Scored on the PCB-IND test split, 353 images and 363 boxes:

| run | mAP@0.5 | mAP@0.5:0.95 | precision | recall |
| --- | --- | --- | --- | --- |
| A, DsPCBSD+ val | 0.853 | 0.478 | 0.836 | 0.797 |
| B, zero-shot | 0.335 | 0.128 | 0.540 | 0.409 |
| C, fine-tuned from A | 0.772 | 0.524 | 0.679 | 0.754 |
| D, control from COCO | 0.764 | 0.544 | 0.746 | 0.741 |

The drop A to B is 0.518 mAP@0.5, but A and B are scored on different datasets, so part of that gap is test-set difficulty rather than domain shift. Runs D and E are what make the comparison honest.

Per-class AP@0.5:

| class | A | B | C | D |
| --- | --- | --- | --- | --- |
| short | 0.876 | 0.775 | 0.913 | 0.866 |
| open | 0.907 | 0.148 | 0.394 | 0.401 |
| mouse_bite | 0.866 | 0.407 | 0.857 | 0.827 |
| spurious_copper | 0.847 | 0.141 | 0.685 | 0.741 |
| scratch | 0.770 | 0.052 | 0.881 | 0.847 |
| spur | 0.854 | 0.487 | 0.901 | 0.904 |

Few-shot curve, mAP@0.5 on the PCB-IND test split:

| share of PCB-IND train | from A | from COCO | gap |
| --- | --- | --- | --- |
| 5 percent | 0.658 | 0.464 | +0.19 |
| 10 percent | 0.689 | 0.600 | +0.09 |
| 25 percent | 0.713 | 0.674 | +0.04 |
| 100 percent | 0.772 | 0.764 | +0.01 |

The source weights pay off exactly where labels are scarce, and the advantage is gone by the time you have the whole target set.

Extension, the Peking synthetic dataset (test split, 684 tiles):

| run | mAP@0.5 |
| --- | --- |
| F, A zero-shot | 0.000 |
| G, C zero-shot | 0.000 |
| H, A fine-tuned on Peking | 0.991 |
| I, COCO control on Peking | 0.990 |

A detector trained on real boards finds nothing on drawn defects, and fine-tuning to the renderer is what scores 0.99. H is level with its own control, so that number says the model learned the renderer, not a factory.

Bonus, PatchCore anomaly detection on VisA PCB1 to PCB4. No weights are trained and no defect labels are used: a frozen WideResNet50 turns normal boards into patch features, and a test board is scored by its distance to the nearest patch in a 10 percent coreset memory bank. 200 normal images per board, input 256 px.

| board | image AUROC | pixel AUROC |
| --- | --- | --- |
| pcb1 | 0.944 | 0.997 |
| pcb2 | 0.939 | 0.983 |
| pcb3 | 0.931 | 0.984 |
| pcb4 | 0.992 | 0.982 |
| mean | 0.952 | 0.987 |

The notebook caps training images at 200 and uses a 10 percent coreset to fit a free GPU session, so these are not comparable to published PatchCore numbers.

## Run the app locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

It opens on `http://localhost:8501`. The weights are read from `models/` next to `streamlit_app.py`; set `PCB_MODELS_DIR` to point somewhere else.

On a laptop CPU the first photo takes a few seconds per tile batch. Nothing is uploaded anywhere: inference runs in the same process as the page.

## Deploy on Streamlit Community Cloud

1. Put the files in the table below into your clone, commit and push to `main`.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **Create app**, then "Yup, I have an app".
4. Repository `MohamedEl-Damrawy/pcbxfactory-defect-anomaly-detection`, branch `main`, main file path `streamlit_app.py`.
5. Open **Advanced settings** and pick **Python 3.12**.
6. Deploy. The first build installs torch and ultralytics and takes several minutes; later code changes redeploy in seconds. Changes to `requirements.txt` rebuild the environment again.

Things about the platform that matter here:

- Community Cloud gives each app up to 2 cores and 2.7 GB of memory, and no GPU. Apps sleep after 12 hours without traffic and wake on the next visit.
- The app is started from the repository root, so `models/` is found at `models/`, not relative to the app file's folder.
- `packages.txt` is read from the repository root and installed with apt. It is there for opencv's `libGL`, which the Python wheel expects on a bare Debian image.
- The build installs from the CPU wheel index in `requirements.txt`. Without it, pip pulls the CUDA build of torch plus 2 to 3 GB of `nvidia-*` packages.

## Where each file goes

| path in the repo | file | where it comes from |
| --- | --- | --- |
| `streamlit_app.py` | the app, and the entry file you pick when deploying | this pack |
| `requirements.txt` | pinned Python dependencies | this pack |
| `packages.txt` | apt packages for opencv (`libgl1`, `libglib2.0-0`) | this pack |
| `.streamlit/config.toml` | optional, pins the upload cap | this pack |
| `models/A_best.pt` | run A weights, about 19 MB | `runs/A_dspcbsd_source/weights/best.pt` |
| `models/C_best.pt` | run C weights, the default model | `runs/C_finetune_from_A/weights/best.pt` |
| `models/D_best.pt` | run D weights, the control | `runs/D_control_from_coco/weights/best.pt` |
| `models/H_best.pt` | run H weights | `runs/H_finetune_A_on_peking/weights/best.pt` |
| `README.md` | this file | replaces `Readme.md` |
| `data/*.yaml`, `notebooks/`, `results/`, `docs/report/` | unchanged | already in the repo |

Copy the weights and rename them: the app looks for `models/<key>_best.pt`. Leave out any run you do not want in the app; the model picker only shows what is there.

## What these numbers do not say

- DsPCBSD+ has no official test split. 0.853 is a validation score on the same distribution it trained on.
- A is scored on DsPCBSD+ val and B on PCB-IND test, so "the drop" mixes domain shift with test-set difficulty.
- One seed. A 353-image test split can move by several points between seeds.
- The spur to copper_burr match is a judgement call. Report both settings.
- Peking's split does not separate boards (file names carry no board id), so H and I may be optimistic. F and G stay valid, those models never saw the data.
- The Peking defects are drawn, not photographed. It is a sanity check, not evidence about a real line.
- PCB-IND boxes come from small crops; training at 640 px upsamples them. The typical training defect is about 17 px across in DsPCBSD+ and about 40 px in PCB-IND.

## Running the notebook

1. Open `notebooks/pcb_crossfactory.ipynb` in Colab or Kaggle and pick a GPU runtime.
2. Leave `SMOKE_TEST = True` for the first pass. It runs a tiny version end to end so broken paths show up in minutes. Smoke-test numbers are not results.
3. Point `DS_SOURCE`, `IND_SOURCE`, `PKU_SOURCE` and `VISA_SOURCE` at the downloaded datasets (see `data/README.md`). Set a source to `None` to skip that section.
4. Read the class mapping table the notebook prints in Step 2 before trusting anything after it.
5. Set `SMOKE_TEST = False`, then Restart and run all.

The notebook writes yaml configs, label lists and runs under `ROOT`, which is `/kaggle/working/pcb_xfactory` by default. `runs/` and `outputs/` are gitignored.

## Data credits

- DsPCBSD+ : https://figshare.com/articles/dataset/DsPCBSD_/24970329
- PCB-IND : https://doi.org/10.5281/zenodo.19723114 (CC BY 4.0)
- Peking PCB, Kaggle copy : https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset (defects drawn per Huang and Wei, arXiv:1901.08204)
- VisA : https://github.com/amazon-science/spot-diff (CC BY 4.0)

Check each dataset's own licence before reusing anything beyond this project.

