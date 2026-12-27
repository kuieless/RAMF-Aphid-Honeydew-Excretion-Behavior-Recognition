# News

* **April 15, 2025** We released the Aphid-Honeydew.1 dataset and model weights on Google Drive.
* **June 12, 2025** Our paper was accepted for publication.
* **July 7, 2025** *Frontiers in Plant Science* published [our paper](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1609222/abstract).
* **July 16, 2025** We released the RAMF motion feature extraction code in this repository.

---

<h2 align="center">
  High-Throughput End-to-End Aphid Honeydew Excretion Behavior Recognition Method Based on Rapid Adaptive Motion-Feature Fusion
</h2>

<div align="center">
  Zhongqiang Song<sup>1</sup>,
  Jiahao Shen<sup>1</sup>,
  Qiaoyi Liu<sup>1</sup>,
  Wanyue Zhang<sup>3</sup>,
  Ziqian Ren<sup>1</sup>,
  Kaiwen Yang<sup>1</sup>,
  Xinle Li<sup>1</sup>,
  Jialei Liu<sup>2</sup>,
  Fengming Yan<sup>2</sup>,
  Wenqiang Li<sup>1</sup>,
  Yuqing Xing<sup>1</sup>,
  Lili Wu<sup>1,*</sup>,
</div>

<p align="center">
<i>
1. College of Science, Henan Agricultural University, Zhengzhou, Henan 450002, China &nbsp; 2. College of Plant Protection, Henan Agricultural University, Zhengzhou, Henan 450046, China &nbsp; 3. College of Computing, City University of Hong Kong, Hong Kong, 999077, China &nbsp;
</i>
</p>

## Read Paper：
https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1609222/abstract

## Aphid Behavior Recognition Demo
### Effect Preview

| Origin                      | RAMF: Full Motion                         |
| :--------------------------: | :---------------------------------: |
| ![Origin Preview](assets/origin.gif) | ![Full Motion Preview](assets/Fullmotion(Flow10).gif) |
| **RAMF: Cross Motion**            | **Results**                   |
| _(No preview GIF)_       | ![Results Preview](assets/Results.gif) |

### Detailed Description and Links

*   **Origin:**
    *   [Watch on YouTube](https://www.youtube.com/watch?v=w-TXDCyeVK0)
    *   Original input video.
*   **Full Motion:**
    *   [Watch on YouTube](https://www.youtube.com/watch?v=U6TFHKn_7Y0)
    *   `flow10.py` highlights motion throughout the video for annotation.
*   **Cross Motion:**
    *   [Watch on YouTube](https://www.youtube.com/watch?v=ACB2qWA67pI)
    *   `flow10%2.py` alternates motion frames with original frames to preserve the appearance of honeydew.
*   **Results:**
    *   [Watch on YouTube](https://www.youtube.com/watch?v=KLuSV7d23nI)

## Data and model weights

### RT-DETR-RK50-2

[Download kan.pt](https://github.com/kuieless/RAMF-Aphid-Honeydew-Excretion-Behavior-Recognition/releases/download/rk50-v1/kan.pt) (163 MiB). This is the original exp5 checkpoint. The loader checks the file against the SHA-256 digest in [rk50.py](rk50.py) before deserializing the model.

The backbone uses standard residual bottlenecks in stages 2 and 3. Stages 4 and 5 replace the middle convolution with a Gram polynomial convolution. [rk50.py](rk50.py) implements these inference paths. The pinned Ultralytics package provides the RT-DETR decoder and feature fusion layers.

### Aphid-Honeydew.1 Dataset

[Download Aphid-Honeydew.1 from Google Drive](https://drive.google.com/file/d/1t4zzeHRdeLPf2Tc20Okqaht6DApJqKxm/view?usp=sharing) (`10-video-yolo2-milu2.tar.gz`, 827.4 MiB). Please cite the paper when using the dataset.

## Evaluate the checkpoint

Use Python 3.11. Place both downloads in the repository root and run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
tar -xzf 10-video-yolo2-milu2.tar.gz
python evaluate.py --weights kan.pt --data 10-video-yolo2-milu2 --split val
```

The published archive contains 615 validation images and an empty test directory. The 11 images without label files count as background images. The original experiment used `val`. For a separate labeled test set, supply matching `images/test` and `labels/test` directories and select `--split test`. The evaluator uses CUDA when available and otherwise runs on CPU. Use `--batch 1` for lower memory use.

The evaluator stretches each image to 640 × 640 and ranks all 300 RT-DETR predictions by confidence. AP50 uses class-aware matching at IoU 0.50. The mean covers the three classes with ground truth. The annotation IDs for HeadProbe (2) and born (3) remain reserved.

### Validation results

Measured on Apple Silicon CPU with Python 3.11, FP32 and batch size 4. The last column reports the RK50-2 results from the [paper](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1609222/full). Hardware and numerical precision can affect the last digits.

| Behavior | Annotation ID | Instances | Measured AP50 | Paper AP50 |
| --- | --- | ---: | ---: | ---: |
| Crawling | 1 (`move`) | 397 | 0.854815 | 0.855 |
| Flicking | 0 (`kicking`) | 866 | 0.832292 | 0.832 |
| Honeydew | 4 (`milu2`) | 159 | 0.858672 | 0.859 |
| **Mean (mAP50)** | | **1,422** | **0.848593** | **0.849** |

## Predict on one image

For a visual check using the first validation image, run:

```bash
python evaluate.py --image 10-video-yolo2-milu2/images/val/c0055-2-1_frame176.jpg --output runs/prediction.jpg
```

The command prints the class, score and pixel coordinates of each detection. The default display threshold is 0.25. The `--conf` option applies only to single-image predictions.

## Extract motion features from video

The two optional video scripts require CUDA. The dataset already contains prepared images, so evaluation can run directly on the extracted archive.

```bash
python flow10.py input.mp4 runs/full
python 'flow10%2.py' input.mp4 runs/cross
```

### RAMF：Rapid Adaptive Motion-Feature Fusion
![UI Components Overview/UI组件界面](assets/RAMF%20(1).png)

### Stage-wise Honeydew Excreting Detection Pipeline and Results.
![UI Components Overview/UI组件界面](assets/Stage-wise%20Honeydew%20Excreting%20Detection%20Pipeline%20and%20Results.png)

## Acknowledgements

The detector uses [RT-DETR](https://github.com/lyuwenyu/RT-DETR) through [Ultralytics](https://github.com/ultralytics/ultralytics). The Gram polynomial convolution follows [torch-conv-kan](https://github.com/IvanDrokin/torch-conv-kan) and [GRAMKAN](https://github.com/Khochawongwat/GRAMKAN).
