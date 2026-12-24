# Phakic or Pseudophakic? Lens Status Classification from Optos Fundus Photographs

**A simple EfficientNet-based deep learning model that tells whether an eye is phakic or pseudophakic from a single Optos ultra-widefield fundus photograph.**

This repository contains the official source code for our paper:

> Identifying Phakic and Pseudophakic eyes on ultra-wide fundus photo using deep learning method
> Keunheung Park, MD, Jinmi Kim, PhD, Sunghyun Jo, MD, Younghwan Jung, MD, Bohyun Park, MD3, Nohae Park, MD, Iksoo Byon, MD, PhD, Sungwho Park, MD, PhD
> Graefe's Archive for Clinical and Experimental Ophthalmology

## Overview

A fundus photograph is taken to look at the retina, but the light that forms it passes through the lens twice. That raises a simple question: **can a model tell from the fundus image alone whether the natural lens is still there, or has been replaced by an intraocular lens?**

This project answers that question with a deliberately simple approach: one fundus image and age in, one binary prediction out, built on a well-established convolutional backbone.

|||
|-|-|
|**Input**|Optos ultra-widefield fundus photo, Age|
|**Output**|0 (phakic) or  1 (pseudophakic)|
|**Backbone**|EfficientNet B3|
|**Task**|Binary image classification|



## Results

Performance on the \[TODO: internal / external] test set (\[TODO: N] images from \[TODO: N] patients):

|Metric|Value (95% CI)|
|-|-|
|AUROC|0.988 (0.968 \~ 1.000)|
|Accuracy|98.2% 94.7 \~ 99.4%)|
|Sensitivity (pseudophakic)|97.3% (90.7 \~ 99.3%)|
|Specificity|98.9% (93.9 \~ 99.8%)|

See the paper for the full study design, dataset characteristics and analysis.

## Getting Started

### Requirements

* Python 3.12
* Pytorch 2.2.2
* A CUDA-capable GPU for training



## Limitations

* The model was developed for Optos ultra-widefield images. Performance on conventional fundus photographs or images from other devices should not be assumed.
* Performance may differ across populations, clinical sites and image quality levels.
* The model separates phakic from pseudophakic eyes only. It is not designed to recognize aphakic eyes, grade cataract or identify intraocular lens types.

## 

## Disclaimer

This software is provided **for research purposes only**. It is not a medical device and must not be used for diagnosis, treatment or any other clinical decision.

This project is independent of Optos plc. Optos is a trademark of its respective owner.



## License

\[Released under the MIT License.] See [LICENSE](LICENSE) for details.

