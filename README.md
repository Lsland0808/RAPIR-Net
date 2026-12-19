<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rapir-net-dark.svg">
    <img src="assets/rapir-net.svg" alt="RAPIR-Net" width="360">
  </picture>
</h1>

<h3 align="center">Camouflaged Object Detection under Reflection Interference</h3>

<p align="center">
  Xuanlin Li<sup>1</sup> &nbsp; Zeyu Xiao<sup>2</sup> &nbsp; Haoyu Shi<sup>1</sup> &nbsp; Yanan Zhang<sup>1</sup> &nbsp; Yang Zhao<sup>1</sup> &nbsp; Wei Jia<sup>1,†</sup><br>
  <sup>1</sup> Hefei University of Technology &nbsp; &nbsp; <sup>2</sup> National University of Singapore<br>
  <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/1etnY6pz312ywWAfAjzJO-tjmCs8VkzoB/view?usp=drive_link"><img alt="Download RAPIR-Net weights" src="https://img.shields.io/badge/RAPIR--Net-Weights-087f78?style=flat-square"></a>
  <a href="https://drive.google.com/file/d/1Z0opiRhydviNIWE046oZ4ry0-5QdNOVC/view?usp=sharing"><img alt="Download PVTv2-B2 weights" src="https://img.shields.io/badge/PVTv2--B2-Backbone-235a80?style=flat-square"></a>
  <a href="https://drive.google.com/drive/folders/1OWqiToLobmAOYx93dn5QodQ5V8Q6YBOr?usp=sharing"><img alt="Download training set" src="https://img.shields.io/badge/Data-Training_set-087f78?style=flat-square"></a>
  <a href="https://drive.google.com/drive/folders/12x_sD-AgzNHPCNH135NQxefe6iq9Nsn1?usp=sharing"><img alt="Download testing set" src="https://img.shields.io/badge/Data-Testing_set-235a80?style=flat-square"></a>
</p>

<p align="center">
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#downloads">Downloads</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#reflection-synthesis">Reflection synthesis</a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Clear and reflective views of a camouflaged animal, followed by two examples comparing RAPIR-Net with C2FNet, DGNet, SINet and BGNet. Red overlays show predicted masks.">
</p>

**What happens when a camera looks through glass?** Reflected branches and highlights can split an animal’s outline or make the background look like part of the animal. Look at the vertical post below the branch in the bottom row. Several models include it in their masks (red), while RAPIR-Net separates it from the animal.

## Method

The **Reflection-Aware Prior Iterative Refinement Network (RAPIR-Net)** predicts a mask directly from a single RGB image. It separates cues from the scene behind the glass and the reflection in feature space, without a separate reflection removal step.

![One refinement iteration. The encoder uses decoder feedback to update two sets of cues, which guide four backbone scales and two decoding paths.](assets/architecture.png)

Each of the **four refinement iterations** has three steps.

1. **[Adaptive Cue Encoder](lib/modules/ace.py)** combines backbone features with feedback from the previous iteration to estimate positive cues for the scene and negative cues for reflections.
2. **[Multi-Scale Cue Injection](lib/modules/msci.py)** uses both sets of cues to modulate PVTv2-B2 features at four resolutions.
3. **[Dual-Path Iterative Refinement](lib/modules/dpir.py)** compares target and distractor features to refine the mask and sends feedback to the next iteration.

During training, an auxiliary head reconstructs the scene behind the glass to supervise the transmission features.

## Results

The paper reports the following scores on **reflection-contaminated test images** paired with their original ground-truth masks. RAPIR-Net has **26.25M parameters** and achieved the highest structure-measure and adaptive E-measure among the methods in the main comparison on all four datasets.

| Dataset | S<sub>α</sub> ↑ | F<sub>β</sub><sup>w</sup> ↑ | MAE ↓ | Adaptive E ↑ |
|:---|---:|---:|---:|---:|
| CHAMELEON | 0.912 | 0.880 | 0.024 | 0.960 |
| CAMO | 0.816 | 0.759 | 0.069 | 0.878 |
| COD10K | 0.850 | 0.768 | 0.027 | 0.922 |
| NC4K | 0.855 | 0.798 | 0.043 | 0.909 |

To compare your results with the table, use the `Smeasure`, `wFmeasure`, `MAE` and `adpEm` columns of the evaluation CSV.

## Downloads

| Resource | Google Drive | Path relative to the repository root |
|:---|:---:|:---|
| Well-trained weights | [Download](https://drive.google.com/file/d/1etnY6pz312ywWAfAjzJO-tjmCs8VkzoB/view?usp=drive_link) | `model_pth/Net_epoch_best.pth` |
| Pre-trained weights | [Download](https://drive.google.com/file/d/1Z0opiRhydviNIWE046oZ4ry0-5QdNOVC/view?usp=sharing) | `pretrained_pvt/pvt_v2_b2.pth` |
| Training set | [Download](https://drive.google.com/drive/folders/1OWqiToLobmAOYx93dn5QodQ5V8Q6YBOr?usp=sharing) | `data/TrainDataset/` |
| Testing set | [Download](https://drive.google.com/drive/folders/12x_sD-AgzNHPCNH135NQxefe6iq9Nsn1?usp=sharing) | `data/TestDataset/` |

## Quick start

### Installation

```bash
git clone https://github.com/Lsland0808/RAPIR-Net.git
cd RAPIR-Net
python -m pip install -r requirement.txt
```

### Evaluation

Download the well-trained weights, pre-trained weights and testing set from [Downloads](#downloads), and organize them according to the specified paths.

Run the following command to evaluate RAPIR-Net on CAMO, COD10K, CHAMELEON and NC4K.

```bash
python Inference.py --data-root ./data/TestDataset
```

The predicted masks and evaluation results will be saved to `./res/Net_epoch_best/`.

## Training

Training requires CUDA, the PVTv2-B2 weights and all four validation folders. Place clean training images and masks in `TrainDataset` and separate reflection images in `reflection_layer`.

```text
data/
├── TrainDataset/
│   ├── Imgs/
│   └── GT/
├── reflection_layer/
└── TestDataset/
    ├── CAMO/                 # Each dataset contains Imgs/ and GT/
    ├── CHAMELEON/
    ├── COD10K/
    └── NC4K/
```

```bash
python Train.py --data_root ./data
```

[Train.py](Train.py) defaults to 100 epochs, a batch size of 4, 704 × 704 inputs, four refinement iterations and AdamW with an initial learning rate of 5 × 10⁻⁵ and weight decay of 10⁻⁴. The paper used 4,040 COD10K training images and one NVIDIA RTX 3090. The full experiment configuration is not included.

- **Reflection augmentation** runs on the GPU by default. Check the startup log for the number of reflection images. If the folder is missing or empty, the script warns and disables augmentation. Use `--reflection_dir` for a custom directory or `--no_reflection_aug` to disable it explicitly.
- **Validation** runs on all four datasets after each epoch. The script uses MAE on CAMO, COD10K and NC4K to select `checkpoints/RAPIRNet/Net_epoch_best.pth`.

## Reflection synthesis

By default, [the synthesis script](tools/synthesize_reflection_dataset.py) generates reflection-contaminated test images for CAMO, CHAMELEON, COD10K and NC4K. Each source dataset needs `Imgs/`, `GT/` and either `Edge/` or `Instance/`. Keep the output separate from the downloaded test set.

```bash
python tools/synthesize_reflection_dataset.py \
  --test-root ./data/CleanTestDataset \
  --reflection-dir ./data/reflection_layer \
  --output-root ./data/SyntheticTestDataset
```

The script randomly samples reflection images, blur levels and blending strengths while preserving the original masks. New samples will differ from the fixed test images used for the paper.

## Contact

For questions about the code or datasets, please [open an issue](https://github.com/Lsland0808/RAPIR-Net/issues).
