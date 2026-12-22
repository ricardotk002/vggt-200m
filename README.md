# VGGT-200M

Ricardo Diaz and Purvansh Arora (NYU Tandon), Deep Learning Fall 2026, Project 3.

We distill [VGGT](https://github.com/facebookresearch/vggt) (1.26B parameters) into a 192M-parameter student.
The student is trained only on VGGT-1B's own predictions (pseudo-labels) for cameras and depth.

```
download_data.py        download Co3D, DL3DV and BlendedMVS scenes into data/raw/
make_teacher_labels.py  run VGGT-1B once per scene, data/raw/... -> data/teacher/...
model.py                the student (VGGTSmall) and its size presets
dataset.py              teacher-label dataset, frame sampling, crop and resize
losses.py               camera and depth losses (adapted from VGGT's training code)
metrics.py              pose AUC@30/@10, rotation and translation errors, depth AbsRel and delta1
train.py                distillation training on one GPU
evaluate.py             score a checkpoint against teacher labels
predict.py              run a checkpoint on a folder of images -> predictions.npz + points.ply
render_video.py         render point clouds side by side (student vs teacher)
modal_app.py            the same steps on Modal (what we used)
results/                logged metrics and arguments of every run in the report
report/figures/         sample reconstructions shown below
```

We ran everything on one NVIDIA A100-40GB through Modal (`modal_app.py`). The commands below run on any
machine with a CUDA GPU. Training took about 23 GPU-hours in total and labeling about 6.

## 1. Setup

Install (Python 3.12):
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # install the torch build for your CUDA version first
```
This installs the `vggt` package from GitHub at a pinned commit.

Download the data. Each scene keeps 32 evenly spaced frames, saved as `data/raw/<dataset>/<scene>/images/`.
```bash
python download_data.py co3d          # Co3D v2, one archive per category: 7.2k sequences (needed for all stages)
python download_data.py dl3dv         # DL3DV, 3,000 scenes (stage C)
python download_data.py blendedmvs    # BlendedMVS, 502 scenes (stage D)
```
DL3DV is gated. Accept its terms on [Hugging Face](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P),
then run `hf auth login`. Restarting a download skips scenes that are already done.

The 88-sequence ablation (A-88) uses Co3D's single-sequence subset, downloaded with the official script:
```bash
git clone https://github.com/facebookresearch/co3d /tmp/co3d
python /tmp/co3d/co3d/download_dataset.py --download_folder data/raw/co3d \
    --single_sequence_subset --clear_archives_after_unpacking
```

## 2. Labeling

Run the VGGT-1B teacher once on the 32 frames of every scene. It stores cameras, depth and depth confidence
in `data/teacher/train/<dataset>/<scene>/labels.npz`. The teacher weights (about 5 GB) download on first use.
```bash
python make_teacher_labels.py --dataset co3d_full --max_frames 32
python make_teacher_labels.py --dataset dl3dv --max_frames 32
python make_teacher_labels.py --dataset blendedmvs --max_frames 32
python make_teacher_labels.py --dataset co3d --max_frames 32 --out data/teacher/a88/co3d   # A-88 only
```
`train.py` trains on every dataset under `data/teacher/train`. To reproduce the stages exactly, label DL3DV
only before stage C and BlendedMVS only before stage D. Each dataset holds out its own 20 validation scenes
(fixed seed), so adding a dataset does not change the others' validation scenes.

## 3. Training

Each stage starts from the previous one. A run resumes from `<out>/ckpt_last.pt` if it is stopped, and logs to
`<out>/metrics.csv`.
```bash
# A-88: data-scale ablation, 88 sequences
python train.py --data data/teacher/a88 --out runs/stageA --max_images 64

# A1 (baseline): Co3D, 224 px, 2-8 frames, 20k steps
python train.py --out runs/stageA_full --num_val_scenes 20 --max_images 64

# A2: 40k more steps on the same data
python train.py --out runs/stageA_full2 --num_val_scenes 20 --max_images 64 \
    --init_from runs/stageA_full/ckpt_last.pt --steps 40000 --freeze_tokenizer_steps 0

# B: 518 px, 2-24 frames
python train.py --out runs/stageB --num_val_scenes 20 --img_size 518 --max_frames 24 --max_images 24 \
    --init_from runs/stageA_full2/ckpt_last.pt --steps 5000 --lr 5e-5 --warmup_steps 200 --freeze_tokenizer_steps 0

# C: + DL3DV (label it first)
python train.py --out runs/stageC --num_val_scenes 20 --img_size 518 --max_frames 24 --max_images 24 \
    --init_from runs/stageB/ckpt_last.pt --steps 15000 --lr 5e-5 --warmup_steps 500 --freeze_tokenizer_steps 0

# D: + BlendedMVS, repeated 8 times (label it first)
python train.py --out runs/stageD --num_val_scenes 20 --img_size 518 --max_frames 24 --max_images 24 \
    --init_from runs/stageC/ckpt_last.pt --steps 5000 --lr 5e-5 --warmup_steps 500 --freeze_tokenizer_steps 0 \
    --oversample blendedmvs=8
```
The full arguments of every run are in `results/<run>/args.json`, where `<run>` is the `--out` folder name above.

## 4. Evaluation

All scores measure agreement with VGGT-1B, not accuracy against ground truth.

The stage C checkpoint is on [Hugging Face](https://huggingface.co/ricardotk002/vggt-200m-student) (2.3 GB). To use
it without training, download it to the path the commands below expect:
```bash
hf download ricardotk002/vggt-200m-student ckpt_last.pt --local-dir runs/stageC
```

Score a checkpoint on the held-out scenes of one dataset (3 fixed 8-frame clips per scene):
```bash
python evaluate.py --ckpt runs/stageC/ckpt_last.pt --split val --dataset co3d_full --per_scene val.csv
python evaluate.py --ckpt runs/stageC/ckpt_last.pt --split train --dataset co3d_full --per_scene train.csv
```

Reconstruct a scene and compare it with the teacher:
```bash
python predict.py --ckpt runs/stageC/ckpt_last.pt --images data/raw/co3d_full/bowl/70_5857_13662/images \
    --out out/bowl --teacher
python render_video.py out/bowl/points.ply out/bowl/teacher_points.ply --labels student teacher --out bowl.mp4
```

## Results

Validation AUC@30 of camera poses and depth delta1 (after scale alignment), on held-out scenes, compared with
the teacher. Higher is better. Stages A are scored at 224 px, the others at 518 px.

| Run | What changes | Co3D AUC@30 | Co3D depth delta1 | DL3DV AUC@30 | BlendedMVS AUC@30 | GPU-h |
|---|---|---|---|---|---|---|
| A-88 | 88 Co3D sequences only (86 train, 2 validation) | 0.053 | 0.966 | | | 3.5 |
| A1 | baseline, 7.2k Co3D sequences, 224 px | 0.233 | 0.926 | | | 3.4 |
| A2 | 40k more steps | **0.366** | **0.935** | | | 6.9 |
| B | 518 px, up to 24 frames | 0.332 | 0.925 | | | 1.8 |
| C | + 3,000 DL3DV scenes | 0.363 | 0.931 | 0.218 | | 5.5 |
| D | + 502 BlendedMVS scenes | 0.355 | 0.930 | **0.222** | **0.141** | 2.3 |

Depth transfers well and cameras do not. More training data and longer training help the cameras the most. Stage C
also trained for 15k more steps than B, so its small Co3D gain can't be credited to DL3DV alone.

The table shows the last validation step of each run. The logs behind it are in `results/`:

- `results/<run>/metrics.csv`: training and validation metrics by step (`step,split,key,value`). A-88 is `stageA`,
  A1 is `stageA_full`, A2 is `stageA_full2`, and B, C and D are `stageB`, `stageC` and `stageD`. Depth delta1 in the
  table is `depth_delta1_aligned`.
- `results/eval/`: per-scene scores of stage C from `evaluate.py`, on the 20 held-out Co3D scenes and 40 training scenes.

Sample reconstructions (input frame, student, teacher):

![bowl](report/figures/bowl.jpg)
![orange](report/figures/orange.jpg)
![hydrant](report/figures/hydrant.jpg)

## Acknowledgments

The student reuses building blocks from the official [VGGT code](https://github.com/facebookresearch/vggt),
the teacher is the public VGGT-1B checkpoint, and the tokenizer starts from DINOv2 ViT-S/14 with registers.
Data come from Co3D v2, DL3DV-10K and BlendedMVS under their own terms. Code was written with the help of
Claude Code (Anthropic). We reviewed and tested it and checked all reported numbers against our logs.
