# Restoring Cardiac 4D Flow MRI Magnitude Images with Restormer

## 1. Introduction

4D Flow MRI measures blood flow through the cardiac chambers in three dimensions over the cardiac cycle, but the acquisition time needed to encode velocity limits the spatial resolution of the accompanying magnitude images. In these images the boundary between blood and myocardium appears blurred. This project explores a new way to restore these images and improve their quality using deep learning, with Cine MRI of the same anatomy and cardiac phase as the reference.

We tested **Restormer**, which adapts the self-attention mechanism familiar from large language models to image restoration. In a language model, attention compares tokens. Comparing every pixel with every other pixel in a 256 × 256 image would require attention scores for more than four billion pairs. Restormer instead compares **feature channels**. Each channel is a learned map of image features, and the attention matrix describes how these maps relate across the image. We compared three Restormer configurations with a convolutional **U-Net**, a standard model used in medical imaging. [Original Restormer paper, Zamir et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Zamir_Restormer_Efficient_Transformer_for_High-Resolution_Image_Restoration_CVPR_2022_paper.html)

## 2. Methods

Leiden University Medical Center (LUMC) provided paired 4D Flow magnitude and Cine MRI slices, matched by patient, imaging view, slice and cardiac phase. We split the data by patient, with **153 for training, 35 for validation and 35 for testing**. Each model takes one 256 × 256 grayscale magnitude frame and predicts a restored frame of the same size. During training, the loss gives 80% weight to absolute intensity error within an input-derived signal mask and 20% to a structural similarity penalty over the full image.

All four models use an encoder to extract features at progressively coarser scales and a decoder to reconstruct the image. Skip connections carry fine detail from the encoder to the decoder. The three Restormers share the architecture below and vary in feature width and the number of transformer blocks at each level. U-Net uses convolutional blocks and predicts the output intensities directly. Restormer learns a correction that it adds to the input.

![Restormer encoder–decoder with four scales, skip connections and a channel-wise attention block](figures/Restormer_pipeline.png)

*Figure 1. Restormer architecture from Zamir et al. (2022). The lower-right inset shows the channel attention matrix. The original diagram illustrates an RGB image. Our implementation uses one MRI magnitude channel.*

| Model | Initial feature channels | Transformer blocks by level¹ | Role in the comparison |
| --- | ---: | --- | --- |
| U-Net | 64 | Convolutional blocks | Baseline for restoration using convolutions and skip connections |
| Restormer 1 | 32 | 2, 2, 2, 2 | Compact attention-based model |
| Restormer 2 | 48 | 2, 4, 4, 4 | Tests wider features and more blocks at coarser scales |
| Restormer 3 | 32 | 4, 6, 6, 8 | Tests greater depth at the same initial width as Model 1 |

¹ Levels run from the finest image scale to the bottleneck. All three Restormers use four additional refinement blocks at full resolution.

## 3. Results

In the visual review, all three Restormers preserved cardiac anatomy more clearly than the U-Net baseline. In the example below, look at the dark band separating the two bright blood-filled regions. Its course is easier to trace in the Restormer predictions and more diffuse in the U-Net prediction. All four models still smooth some fine detail visible in Cine.

| Restormer 1 | Restormer 2 |
| --- | --- |
| ![Restormer 1 reconstruction and absolute error](figures/model1_visual_example.png) | ![Restormer 2 reconstruction and absolute error](figures/model2_visual_example.png) |
| **Restormer 3** | **U-Net baseline** |
| ![Restormer 3 reconstruction and absolute error](figures/model3_visual_example.png) | ![U-Net reconstruction and absolute error](figures/UNet_visual_example.png) |

*Figure 2. Four reconstructions of the same cardiac frame. Within each panel, the top row shows the 4D Flow input and prediction. The bottom row shows the matched Cine reference and the absolute error. Brighter colors indicate larger differences from Cine.*

The three Restormers reached similar validation losses of approximately **0.24**, compared with approximately **0.25** for U-Net. On the displayed frame, Model 3 had the highest peak signal-to-noise ratio (12.96 dB), and Model 1 had the highest structural similarity (0.3780) among the Restormers.

**Model 2 was our preferred model for cardiac sequences.** When we reviewed successive frames alongside Cine, its chamber boundaries and myocardial walls appeared to follow the motion of the heart most consistently. Each frame was restored independently. This preference comes from visual review across cardiac phases. A numerical measure of motion agreement would be needed to quantify it.
