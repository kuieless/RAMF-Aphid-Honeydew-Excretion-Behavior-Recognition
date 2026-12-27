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
| ![Origin Preview](origin.gif) | ![Full Motion Preview](Fullmotion(Flow10).gif) |
| **RAMF: Cross Motion**            | **Results**                   |
| _(No preview GIF)_       | ![Results Preview](Results.gif) |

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

### Weights
The weight files mentioned in the paper can be found at https://drive.google.com/drive/folders/1IWmjOV7a7ilVVY_DsyyO_hXcQOXaDpBI?usp=sharing
https://drive.google.com/drive/folders/1x6HPU3UU2AmzN1T9mhmMuSibFtoCTB2J?usp=sharing

### Aphid-Honeydew.1 Dataset
In the experiment, the first fine-grained aphid behavior dataset, encompassing crawling, flicking, and honeydew excretion behaviors, was constructed.If you wish to use this dataset, please cite our paper. The dataset can be referred to as **Aphid-Honeydew.1**.

The classes mapping table of the dataset downloaded from the network drive contains the following five categories:

*   kicking
*   move
*   HeadProbe
*   born
*   milu2

Category Mappings:

*   Category 0 "kicking" represents the behavior category "Flicking".
*   Category 1 "move" represents the behavior category "Crawling".
*   Category 4 "milu2" represents the category "Honeydew".


[Download Aphid-Honeydew.1 from Google Drive](https://drive.google.com/file/d/1t4zzeHRdeLPf2Tc20Okqaht6DApJqKxm/view?usp=sharing) (`10-video-yolo2-milu2.tar.gz`, 827.4 MiB)

### RAMF：Rapid Adaptive Motion-Feature Fusion
![UI Components Overview/UI组件界面](https://github.com/kuieless/RAMF-Aphid-Honeydew-Excretion-Behavior-Recognition/blob/master/RAMF%20(1).png)

### Stage-wise Honeydew Excreting Detection Pipeline and Results.
![UI Components Overview/UI组件界面](https://github.com/kuieless/RAMF-Aphid-Honeydew-Excretion-Behavior-Recognition/blob/master/Stage-wise%20Honeydew%20Excreting%20Detection%20Pipeline%20and%20Results.png)

## Acknowledgement
Our work is built upon [RT-DETR](https://github.com/lyuwenyu/RT-DETR)、https://github.com/IvanDrokin/torch-conv-kan

✨ Feel free to contribute and reach out if you have any questions! ✨
