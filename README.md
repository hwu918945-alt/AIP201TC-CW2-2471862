# Oxford-IIIT Pet breed classification

This project compares three ways to train ResNet-18 to recognise 37 cat and dog breeds. **Scratch** learns all weights from random initialisation. **Frozen** trains only the classifier on an ImageNet-1K backbone. **Fine-tuning** updates both the pre-trained backbone and the classifier. All three use the same stratified five-fold splits.

**This [GitHub repository](https://github.com/hwu918945-alt/AIP201TC-CW2-2471862) includes [all 15 checkpoints](code/checkpoints/)** for the three models across five folds. You can run inference and five-fold analysis without retraining or downloading extra weights.

The four notebooks are identical to those in the smaller coursework ZIP, which includes only the three fold 1 checkpoints. If you cloned this repository or downloaded it from GitHub, skip the instructions for downloading or rebuilding folds 2–5.

## Predict a breed

With [the inference dependencies](#environment) installed, run the following from the project root.

```shell
cd code
ipython inference.ipynb
```

The [inference notebook](code/inference.ipynb) selects CUDA when available and otherwise uses the CPU. It prints each model’s predicted breed and confidence. The supplied example works offline without the dataset or any training steps.

- **Input** — [`code/samples/pomeranian_163.jpeg`](code/samples/pomeranian_163.jpeg), a held-out image from fold 1. To use another JPEG or PNG, set the `PET_IMAGE` environment variable to its path before running the command.
- **Weights** — `code/checkpoints/scratch_fold1.pt`, `code/checkpoints/frozen_fold1.pt` and `code/checkpoints/full_fold1.pt`. Each file includes the breed labels and normalisation statistics for that fold.

## Project structure

```text
AIP201TC-CW2-2471862/
├── README.md
├── code/
│   ├── inference.ipynb
│   ├── baseline.ipynb
│   ├── advanced.ipynb
│   ├── analysis.ipynb
│   ├── samples/
│   │   └── pomeranian_163.jpeg
│   └── checkpoints/
│       ├── scratch_fold1.pt … scratch_fold5.pt
│       ├── frozen_fold1.pt  … frozen_fold5.pt
│       └── full_fold1.pt    … full_fold5.pt
└── report_latex/
    ├── bare_jrnl.pdf
    ├── bare_jrnl.tex
    ├── bare_jrnl.bbl
    ├── refs.bib
    ├── IEEEtran.cls
    ├── IEEEtran.bst
    ├── IEEEtran-linked.bst
    └── fig/
        ├── print/     Figures 1–2
        └── t4/        Figures 3–6
```

Open the [compiled report](report_latex/bare_jrnl.pdf) to read the paper. To rebuild it, use [bare_jrnl.tex](report_latex/bare_jrnl.tex) as the main document with pdfLaTeX and BibTeX. Keep the figure subfolders in place.

## Explore the project

Open the notebooks in [`code/`](code/) with Jupyter to view their saved outputs.

| Notebook | Purpose |
| --- | --- |
| [`baseline.ipynb`](code/baseline.ipynb) | Prepares the data and trains Scratch from random initialisation. |
| [`advanced.ipynb`](code/advanced.ipynb) | Trains Frozen and Fine-tuning on the same partitions as Scratch. |
| [`analysis.ipynb`](code/analysis.ipynb) | Combines the training records and saved models to produce the comparisons, tables and figures used in the report. |

Each checkpoint stores the model from the first epoch with the lowest validation loss for its strategy and fold.

## Environment

Training ran on Windows with Python 3.11.17 and an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB). Both training notebooks recorded PyTorch `2.5.1+cu121`, torchvision `0.20.1+cu121`, CUDA 12.1 and cuDNN 9.1.0. The NVIDIA driver used for the inference check was 617.71.

For **CUDA inference**, run these commands in a Python 3.11 environment. For **CPU inference**, replace `cu121` with `cpu` in the first command.

```shell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==2.4.3 Pillow==12.1.1 ipython==9.17.1
```

For **training and analysis**, install the additional packages below and select the same Python environment as the Jupyter kernel.

```shell
python -m pip install ipykernel==7.4.0 pandas==3.1.0 matplotlib==3.11.2 scipy==1.17.1 scikit-learn==1.9.0 threadpoolctl==3.7.0
```

## Rerun training or analysis

For a fresh run, place the original Oxford-IIIT Pet archives `images.tar.gz` and `annotations.tar.gz` in `code/data/` without extracting them. The dataset is not included. Run the notebooks from `code/`.

- **Analysis** — Keep the saved outputs in both training notebooks. Run [`analysis.ipynb`](code/analysis.ipynb) from the first cell. It uses all five folds.
- **Training** — Work in a copy of `code/` because training replaces the corresponding files in `code/checkpoints/`. Run either training notebook independently. The advanced notebook downloads the ImageNet-1K weights if they are absent from the PyTorch cache.

## Reproducibility

| Setting | Value |
| --- | --- |
| Data split | Seed `42` for both stratified splits. Each fold uses approximately 64% for training, 16% for validation and 20% for testing. |
| Input | Resize the longer side to 224 pixels, centre-pad to 224 × 224 and standardise with the training fold’s channel statistics. |
| Initialisation and order | Seed `2471862` for classifier initialisation and sample order. Frozen and Fine-tuning start from `ResNet18_Weights.IMAGENET1K_V1`. |
| Training | Adam, 50 epochs, batch size 32, weight decay `1e-4`. Cosine annealing reduces the learning rate from `3e-4` (Scratch and Frozen) or `1e-4` (Fine-tuning) to `1e-5`. |

`analysis.ipynb` checks that the three strategies share the same image IDs, labels, initial classifier weights and training order within each fold. The seeds fix these choices. Retraining can still produce small numerical differences across devices.

Training and analysis use BF16 mixed precision on supported GPUs. Single-image inference uses FP32. In a check with the supplied sample, CPU and CUDA agreed on each model’s predicted breed. The largest difference in displayed confidence was 0.09 percentage points.
