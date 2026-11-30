# UCOD-MKD: Qwen2.5-VL + SAM Camouflaged Object Segmentation

[Paper](UCOD_MKD.pdf) | [Pre_Map](https://drive.google.com/file/d/13TUCACDs6fNNKwMqKCWNSzvez8ftweyz/view?usp=drive_link)

## Environment Setup

Clone the repository and run all commands from its root directory:

```bash
git clone https://github.com/2231122/UCOD-MKD.git
cd UCOD-MKD
```

Use separate environments for Stage 1 and Stages 2–4. The commands below use the tested PyTorch/CUDA versions; a compatible NVIDIA driver is required.

### Stage 1

```bash
conda create -n ucod-mkd python=3.10 -y
conda activate ucod-mkd
pip install torch==2.1.1 torchvision==0.16.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-qwen.txt
```

### Stages 2–4 and evaluation

```bash
conda create -n ucod-stage4 python=3.7 -y
conda activate ucod-stage4
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
```

Qwen vision utilities, SAM, and the student-network source adapted from [Scribble COD](https://github.com/dddraxxx/Weakly-Supervised-Camouflaged-Object-Detection-with-Scribble-Annotations) are included under `third_party/`.

## Prepare Models and Data

Prepare the SAM ViT-H checkpoint (`sam_vit_h_4b8939.pth`) from the [official SAM repository](https://github.com/facebookresearch/segment-anything#model-checkpoints) and the PVT-v2-B4 backbone checkpoint (`pvt_v2_b4.pth`). Stage 1 uses `Qwen/Qwen2.5-VL-3B-Instruct` by default and downloads it on first use.

Copy the path configuration and edit it for your machine:

```bash
cp local_paths.example.py local_paths.py
```

```python
QWEN_MODEL_PATH = None  # Use the default model, or set a local model directory.
SAM_CHECKPOINT_PATH = "/path/to/sam_vit_h_4b8939.pth"
PVT_BACKBONE_PATH = "/path/to/pvt_v2_b4.pth"
TEST_DATA_ROOT = "/path/to/Test"
```

Place input images in `Imgs_or/`. Three example images are included. Keep the prompt files under `Qwen-Prompt/`.

Prepare test datasets as follows; image and GT filenames must share the same stem:

```text
Test/
├── CAMO/          # 250 images
│   ├── Imgs/
│   └── GT/
├── CHAMELEON/     # 76 images; same Imgs/ and GT/ layout
├── COD10K/        # 2026 images; same Imgs/ and GT/ layout
└── NC4K/          # 4121 images; same Imgs/ and GT/ layout
```

`HCK4/` is also accepted as the NC4K folder name. COD10K is required during training; final evaluation requires all four datasets.

## Run Stage 1

Generate bounding-box predictions:

```bash
conda activate ucod-mkd
python Stage_1.py
```

Output: `Json_case1/`. For a one-image demo, use `python Stage_1.py --limit 1` with a fresh output directory.

## Run Stage 2

Generate SAM masks:

```bash
conda activate ucod-stage4
python Stage_2.py
```

Output: `SAM_Masks/single_mask/` and `SAM_Masks/multi_mask/`.

## Run Stage 3

Prepare quality-tiered masks:

```bash
python Stage_3.py
```

Output: `Quality_Masks/`, including `manifest.jsonl` for Stage 4.

## Run Stage 4

Prepare the training data, then train the student:

```bash
python Stage_4.py
python Stage_4_train.py --epochs 60 --batch-size 8
```

Training data: `Stage_4_Data/`. Best checkpoint: `Stage_4_Checkpoints/best.pth`.

Use a new `--output-dir` for each training run. To regenerate existing Stage 1, 3, or 4 preparation outputs, add `--overwrite` to the corresponding script.

## Evaluate

```bash
conda activate ucod-stage4
python evaluate.py \
  --checkpoint Stage_4_Checkpoints/best.pth \
  --data-dir Stage_4_Data \
  --output-dir evaluation/best \
  --workers 8
```

Predictions and metrics are saved under `evaluation/best/` (`predictions/`, `metrics.csv`, and `metrics.json`).

Run any script with `--help` for path and runtime options. If training runs out of GPU memory, reduce `--batch-size`.
