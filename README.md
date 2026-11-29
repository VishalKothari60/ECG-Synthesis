# Conditional Generative Models for Synthetic ECG Heartbeats and Minority-Class Augmentation

AI4009 Generative AI, Fall 2026, FAST-NUCES Karachi

Vishal Kothari (23K-0040), Samay Kumar (23K-0620)

This project trains class-conditional generative models that produce single ECG heartbeats of a chosen type: normal (N), supraventricular ectopic (S) or ventricular ectopic (V). The models are trained on the MIT-BIH Arrhythmia Database. We then test three things:

1. **Fidelity:** do the generated beats look and behave like real beats?
2. **Utility:** does adding generated S and V beats to the training data help a beat classifier on patients it has never seen?
3. **Privacy:** do the generators copy, or reveal, the patients they were trained on?

The main model follows Delaney et al. (2019), *Synthesis of Realistic ECG using Generative Adversarial Networks*: a BiLSTM generator and a CNN discriminator. We made it class-conditional. A conditional VAE is the comparison model, and random oversampling and SMOTE are the non-generative baselines. A Gradio web demo generates labelled synthetic beats.

> **Warning:** synthetic ECG produced by this project is for research and teaching only. It is not suitable for medical diagnosis or clinical decisions.

## Main results

| Question | Result |
|---|---|
| Does the paper's GAN work on N/S/V beats? | Not as published. With the paper's BCE loss the discriminator won within 5 epochs. With WGAN-GP training was stable, but the generator put the R-peak at random positions. Our **GAN v2** fixes this (see [GAN v2](#gan-v2-what-we-changed-and-why)) and reaches MMD² 0.016-0.023 against real beats, compared with 0.51-0.77 for the paper-style GAN. |
| GAN or VAE? | GAN v2 matches the real distribution more closely (lower MMD² for every class) and covers more of the real variety (recall 0.46-0.75 vs 0.21-0.51). The VAE is more precise for normal beats, stable, and trains in 13 minutes on a CPU. |
| Does augmentation help the classifier? | No significant gain on unseen patients. Generated beats make training more consistent across random seeds, but S beats stay almost undetected (F1 about 0.05) with every method. |
| Do the generators leak training data? | They copy no training beats (SMOTE does, for half its output). But they reveal which patients were in the training set almost as well as releasing those patients' real beats would. The more realistic the GAN became, the more it leaked. |

## Dataset

- **Source:** [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (PhysioNet): 48 half-hour two-lead recordings of 47 subjects at 360 Hz, with beat annotations.
- **Lead:** MLII, band-pass filtered at 0.5-40 Hz (zero-phase Butterworth).
- **Beats:** a 256-sample window (0.71 s) around each annotated beat, with the R-peak at sample 90.
- **Classes:** MIT-BIH symbols are mapped to AAMI classes:
  - N: N, L, R, e, j
  - S: A, a, J, S
  - V: V, E
  - F and Q beats are excluded.
- **Excluded records:** the paced records 102, 104, 107 and 217.
- **Split:** the de Chazal et al. (2004) DS1/DS2 inter-patient split, so no patient appears in more than one set.
  - Record 202 is moved to the training side, because records 201 and 202 come from the same patient.
  - Five DS1 records (101, 106, 118, 203, 207) are held out for validation.
  - The split is fixed in `configs/patient_split.json`.

| Split | Records | N | S | V |
|---|---|---|---|---|
| Train | 18 | 38,306 | 791 | 2,617 |
| Validation | 5 | 9,602 | 208 | 1,190 |
| Test | 21 | 42,180 | 1,782 | 3,201 |

S beats are under 2% of the training data. On the standard DS1/DS2 grouping, our annotation counts match de Chazal et al. (2004) exactly.

## Methods

### Conditional GAN (paper-style)

- **Generator:** two bidirectional LSTM layers (50 units, forward and backward outputs summed), then a linear layer and tanh at each time step. The input is one Gaussian noise value per time step, plus a learned 8-dimensional class embedding repeated at every step.
- **Discriminator:** the paper's "4CNN" stack of Conv-ReLU-MaxPool blocks (3, 5, 8 and 12 channels), with minibatch discrimination (5 kernels) and a linear output. The class label is added as one-hot input channels.
- **Training:** Adam (lr 2e-4), class-balanced batches of 128, and either the paper's non-saturating BCE loss or WGAN-GP with 5 critic steps per generator step.
- **Checkpoint selection:** per-class MMD² against real training beats is computed every epoch, and the best checkpoint is kept.

Before training on ECG, we reproduced the paper's sine-wave experiment, using three frequency bands as classes. Without minibatch discrimination the conditional GAN collapsed to one wave per class (MMD² about 3.0). With it, 99.5-99.9% of generated waves fell in the requested band (MMD² 0.06).

### GAN v2: what we changed and why

The paper-style WGAN-GP run had two problems:

- **The generator had no sense of position.** Every real beat peaks at sample 90: the maximum lies within 5 samples of it for 97% of N, 76% of S and 78% of V training beats. Only 15% of the generated N beats peaked there. A recurrent generator fed only noise and a constant label cannot tell where it is in the window.
- **Minibatch discrimination conflicts with WGAN-GP.** It makes the critic score each beat relative to the rest of the batch, while the gradient penalty assumes each beat is scored on its own.

GAN v2 (`scripts/train_gan.py --preset v2`) keeps the same generator and loss, and adds:

- 8 sinusoidal time-position features and a 16-dimensional per-beat latent vector, both fed to the generator at every step;
- a wider critic with the same layout (16, 32, 64 and 64 channels) and no minibatch discrimination;
- Adam with lr 1e-4 and betas (0, 0.9) (Gulrajani et al. 2017);
- an exponential moving average of the generator weights (decay 0.999, with a warm-up), which is what gets evaluated and saved.

The paper's settings remain the defaults in `configs/default.yaml`.

| Run (Colab T4) | Epochs | Best mean MMD² | Notes |
|---|---|---|---|
| Paper GAN, BCE loss | 60 | 1.846 (epoch 1) | Discriminator won by epoch 5; generator saturated |
| Paper GAN, WGAN-GP | 60 | 0.627 | Stable but plateaued and oscillated |
| Paper GAN, WGAN-GP | 150 | 0.720 | Longer training did not help |
| **GAN v2** | 100 | **0.016** (epoch 94) | 50 min; R-peak in place for 98% / 96% / 82% of N / S / V beats |

### Conditional VAE

- **Encoder:** four stride-2 Conv-BatchNorm-LeakyReLU blocks (16, 32, 64 and 64 channels) on the beat plus one-hot label channels, producing the mean and log-variance of a 16-dimensional latent.
- **Decoder:** mirrors the encoder with transposed convolutions; it receives the latent together with the label.
- **Loss:** squared reconstruction error plus KL divergence (beta = 1), with the KL term warmed up over 10 epochs.
- **Training:** 50 epochs, using the same scaling, balanced batches and MMD-based checkpoint selection as the GAN.

### Classifier and augmentation

- **Classifier:** a 1D CNN (four convolutional blocks and a pooled MLP head). It sees only the beat waveform, with no RR intervals, so generated beats can be added to its training data.
- **Training:** Adam (lr 1e-3, batch 256) for a fixed 15 epochs; the final weights are evaluated.
- **Augmentation:** every method raises S and V to 25% of the N count (9,576 beats each):
  - **none:** real beats only;
  - **random oversampling;**
  - **SMOTE;**
  - **VAE** and **GAN:** the missing beats are sampled from the trained generator.
- **Seeds:** each method is trained with seeds 0-4. Every method uses the same classifier initialisation for a given seed.
- **Evaluation:** on the 21 test patients.

## Results

### Fidelity and diversity

`scripts/evaluate_fidelity.py` compares up to 1,000 beats per class and source against real training beats. "Real" is a second, disjoint set of real training beats: the best score a perfect generator could reach.

| Metric | Better when |
|---|---|
| MMD² | lower |
| PSD L1 (power-spectrum distance) | lower |
| Diversity | closer to 1 |
| Precision (realism) | higher |
| Recall (coverage) | higher |

| Class | Source | MMD² | PSD L1 | Diversity | Precision | Recall |
|---|---|---|---|---|---|---|
| N | real | 0.000 | 0.011 | 1.03 | 0.95 | 0.92 |
| N | VAE | 0.039 | 0.073 | 0.88 | 0.82 | 0.21 |
| N | GAN, paper-style (60 ep.) | 0.768 | 0.500 | 1.40 | 0.01 | 0.10 |
| N | GAN v2 | 0.023 | 0.026 | 1.00 | 0.56 | 0.46 |
| S | real | -0.002 | 0.027 | 0.96 | 0.96 | 0.95 |
| S | VAE | 0.051 | 0.048 | 0.79 | 0.95 | 0.51 |
| S | GAN, paper-style (60 ep.) | 0.575 | 0.094 | 0.92 | 0.30 | 0.01 |
| S | GAN v2 | 0.017 | 0.021 | 0.96 | 0.89 | 0.75 |
| S | SMOTE | -0.002 | 0.033 | 0.92 | 0.99 | 0.91 |
| V | real | -0.001 | 0.005 | 0.99 | 0.92 | 0.96 |
| V | VAE | 0.043 | 0.130 | 0.81 | 0.78 | 0.41 |
| V | GAN, paper-style (60 ep.) | 0.514 | 0.294 | 0.96 | 0.04 | 0.00 |
| V | GAN v2 | 0.016 | 0.041 | 0.95 | 0.61 | 0.56 |
| V | SMOTE | 0.000 | 0.028 | 0.98 | 0.98 | 0.92 |

- **GAN v2 is closer to real unseen patients too.** Against test-patient beats it also has a lower MMD² than the VAE (N 0.14 vs 0.16, S 0.90 vs 0.96, V 0.90 vs 1.06).
- **SMOTE scores like real data** because it interpolates between neighbouring training beats; the privacy results below show the cost.
- **DTW** is also computed (it's in the result files). It rewards smooth, average beats, so we rely on MMD and precision/recall.
- **Artefact:** GAN v2 beats show a small upturn in the last ~10 samples of the window.

### Augmentation on unseen patients

`scripts/run_experiments.py`; test set, mean ± std over 5 seeds. Δ is the mean paired difference in macro-F1 from no augmentation, on the same seed.

| Method | Macro-F1 | S F1 | V F1 | Δ macro-F1 |
|---|---|---|---|---|
| None | 0.601 ± 0.056 | 0.041 ± 0.015 | 0.829 ± 0.135 | - |
| Random oversampling | 0.594 ± 0.045 | 0.049 ± 0.011 | 0.823 ± 0.116 | -0.007 |
| SMOTE | 0.575 ± 0.053 | 0.041 ± 0.017 | 0.776 ± 0.146 | -0.026 |
| VAE | 0.613 ± 0.024 | 0.046 ± 0.011 | 0.858 ± 0.057 | +0.012 |
| GAN, paper-style (60 ep.) | 0.610 ± 0.037 | 0.049 ± 0.023 | 0.828 ± 0.092 | +0.008 |
| GAN v2 | 0.607 ± 0.015 | 0.042 ± 0.011 | 0.849 ± 0.056 | +0.005 |

- **No method clearly beats training on real beats only:** every Δ is smaller than the spread between seeds.
- **The generative methods mainly reduce that spread:** the standard deviation drops from 0.056 to 0.015-0.024.
- **S beats remain the hard case.** What separates S from N is mostly timing (the beat comes early), which a single-beat window barely shows.

### Privacy

`scripts/evaluate_privacy.py`. For each class, half of the training beats are the attacked "members" and test-patient beats are the "non-members". Two reference releases calibrate the scale:
- **real-same:** releases other real beats of the training patients;
- **real-other:** releases beats of the validation patients.

The table reports:
- **Membership AUC:** 0.5 means the attacker learns nothing.
- **Median DCR:** distance from each released beat to its closest training beat.
- **Copy rate:** the share of released beats closer to a training beat than the 5th percentile of training-to-training distances.

| Class | Released set | Membership AUC | Median DCR | Copy rate |
|---|---|---|---|---|
| N | VAE | 0.905 | 0.84 | 0.000 |
| N | GAN v2 (paper-style GAN) | 0.892 (0.464) | 1.04 (5.23) | 0.000 |
| N | real-same / real-other | 0.971 / 0.499 | 0.49 / 2.59 | 0.054 / 0.000 |
| S | VAE | 0.869 | 1.24 | 0.004 |
| S | GAN v2 (paper-style GAN) | 0.851 (0.733) | 1.40 (3.85) | 0.000 |
| S | SMOTE | 0.958 | 0.57 | 0.506 |
| S | real-same / real-other | 0.868 / 0.228 | 1.10 / 7.50 | 0.086 / 0.000 |
| V | VAE | 0.913 | 1.02 | 0.003 |
| V | GAN v2 (paper-style GAN) | 0.886 (0.799) | 1.02 (3.58) | 0.000 |
| V | SMOTE | 0.977 | 0.35 | 0.502 |
| V | real-same / real-other | 0.945 / 0.339 | 0.65 / 3.04 | 0.063 / 0.000 |

- **Neither generator copies training beats.** SMOTE does, for half of its output.
- **Both generators reveal which patients were in the training set,** almost as well as releasing those patients' real beats.
- **The paper-style GAN leaked less only because its beats were poor.** This is the fidelity-privacy trade-off described by Hayes et al. (2019).
- **The scores are Euclidean only:** no DTW-based matching is used.

## Demo

```
python app.py
```

Open the printed address (normally http://127.0.0.1:7860).

- **Generate tab:** choose a generator (GAN v2 or VAE), a class, the number of beats (1-64) and a seed, then generate. Each batch is plotted against real beats and checked twice:
  - a classifier trained on real beats only labels each beat;
  - each beat's distance to its closest real training beat is compared with the typical distance between real beats, to flag possible near-copies.
- **Project results tab:** shows the saved result figures.
- **Downloads** are CSV files whose header marks the beats as synthetic.

For 500 beats per class, GAN v2 beats are recognised as the requested class 99% (N), 65% (S) and 100% (V) of the time, against 99%, 68% and 98% for the VAE.

Options: `--port` to choose the port, `--share` for a temporary public link. The demo needs the processed dataset and at least one generator checkpoint.

## Repository structure

```
ecg-synthesis/
├── app.py                         Gradio demo
├── configs/
│   ├── default.yaml               all settings: beat window, models, training, checkpoints used
│   └── patient_split.json         train / validation / test records
├── docs/
│   └── run_guide.pdf              step-by-step run guide
├── notebooks/
│   ├── results_walkthrough.ipynb  all results in one place, with live generated beats
│   └── train_gan_colab.ipynb      GAN training on a Colab GPU
├── scripts/                       one command per pipeline step (see below)
├── src/
│   ├── data/                      MIT-BIH reading, AAMI mapping, segmentation, datasets, augmentation, sine data
│   ├── models/                    conditional GAN, conditional VAE, 1D-CNN classifier
│   ├── training/                  GAN, VAE and classifier training loops; multi-seed experiments
│   ├── evaluation/                fidelity metrics, classification metrics, privacy tests
│   ├── demo/                      demo logic, independent of Gradio
│   └── utils/                     config loading, seeding, plotting
├── tests/                         pytest suite
├── requirements.txt
├── data/                          raw and processed data (created by the scripts, not in git)
└── outputs/                       checkpoints, results and figures (created by the scripts, not in git)
```

## Setup

Requirements:
- Python 3.11;
- about 1 GB of free disk space;
- a GPU only for training the GAN. We used a free Google Colab T4; everything else runs on a CPU.

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

```
python scripts/download_data.py     # 48 MIT-BIH records, checksum-verified
python scripts/build_dataset.py     # filters, segments and saves the beats
python -m pytest                    # test suite
```

Tests that need the data are skipped until the dataset has been built. On Windows, one test also skips because creating symlinks needs extra permissions.

## Reproducing the results

| Step | Command | Time |
|---|---|---|
| Data summaries | `python scripts/class_stats.py`, `python scripts/plot_beats.py` | seconds |
| Train the VAE | `python scripts/train_vae.py` | ~13 min on a CPU |
| Train GAN v2 | `notebooks/train_gan_colab.ipynb` on Colab, or `python scripts/train_gan.py --data ecg --preset v2 --epochs 100 --tag ecg_v2` with a GPU | ~50 min on a T4 |
| Fidelity | `python scripts/evaluate_fidelity.py` | a few minutes |
| Augmentation, 5 methods x 5 seeds | `python scripts/run_experiments.py` | ~1.5 h on a CPU |
| Privacy | `python scripts/evaluate_privacy.py` | a few minutes |
| GAN training curves | `python scripts/plot_gan_runs.py` | seconds |

- **Paper-style GAN runs:** `python scripts/train_gan.py --data ecg --tag ecg_bce` (BCE loss, the default) and `--loss wgan-gp --d-steps 5 --tag ecg_wgangp`.
- **Which checkpoints are used:** the evaluation scripts and the demo read the GAN and VAE checkpoints from `configs/default.yaml` (`augmentation.gan_checkpoint`, `augmentation.vae_checkpoint`); `--gan` and `--vae` override them.
- **Outputs:** results are written to `outputs/results/` and figures to `outputs/figures/`.

To train on Colab:
1. Run `python scripts/make_bundle.py` to zip the source code.
2. Open `notebooks/train_gan_colab.ipynb` in Colab with a T4 runtime, run all cells, and upload the zip when asked.
3. Unzip the downloaded `gan_outputs_<tag>.zip` in the project folder.

`docs/run_guide.pdf` has the full step-by-step guide, including troubleshooting.

## Notebooks

| Notebook | What it is for |
|---|---|
| `notebooks/train_gan_colab.ipynb` | Trains the GAN on Colab. It installs packages, downloads and builds the data, runs the tests, trains, plots the curves and packages the results for download. |
| `notebooks/results_walkthrough.ipynb` | Walks through all results: the data, the GAN runs and the R-peak diagnosis, live generated beats from all three generators, and the fidelity, augmentation and privacy tables. It reads the saved outputs and runs in about 30 seconds on a CPU. Run it locally from the project folder, with the data built and the `outputs/` folder present. |

## Limitations

- **One lead, one cohort.** We used a single ECG lead and 47 subjects from one hospital, so results may not generalise to other populations or devices.
- **One GAN v2 training run.** GAN v2 was trained once, and its changes were not tested one at a time. The five seeds apply to the classifier only.
- **Euclidean privacy matching only.** Privacy matching uses Euclidean distance; DTW-based matching would also catch time-shifted copies.
- **R-peak check.** The proposal listed NeuroKit2 for R-peak checks; we checked R-peak placement directly from the beat maxima instead, because every window is aligned on an annotated R-peak.

## References

1. Delaney, A. M., Brophy, E., & Ward, T. E. (2019). Synthesis of Realistic ECG using Generative Adversarial Networks. arXiv:1909.09150.
2. Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology, 20(3), 45-50.
3. Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. Circulation, 101(23), e215-e220.
4. de Chazal, P., O'Dwyer, M., & Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Transactions on Biomedical Engineering, 51(7), 1196-1206.
5. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017). Improved Training of Wasserstein GANs. NeurIPS.
6. Mirza, M., & Osindero, S. (2014). Conditional Generative Adversarial Nets. arXiv:1411.1784.
7. Salimans, T., et al. (2016). Improved Techniques for Training GANs. NeurIPS.
8. Kingma, D. P., & Welling, M. (2014). Auto-Encoding Variational Bayes. arXiv:1312.6114.
9. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. JAIR, 16, 321-357.
10. Kynkäänniemi, T., Karras, T., Laine, S., Lehtinen, J., & Aila, T. (2019). Improved Precision and Recall Metric for Assessing Generative Models. NeurIPS.
11. Hayes, J., Melis, L., Danezis, G., & De Cristofaro, E. (2019). LOGAN: Membership Inference Attacks Against Generative Models. Proceedings on Privacy Enhancing Technologies, 2019(1), 133-152.
12. Adib, E., Afghah, F., & Prevost, J. J. Synthetic ECG Signal Generation Using Generative Neural Networks. PLOS ONE. DOI 10.1371/journal.pone.0271270.

The MIT-BIH Arrhythmia Database is used under its PhysioNet licence (Open Data Commons Attribution License v1.0).
