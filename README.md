# Automatic Modulation Classification

**CMPE 401 self-defined project:** a neural network that listens to a noisy radio signal and works out how it was encoded, using only the raw samples.

**Best result:** 91.3% accuracy on clean signals, from a model about 10 times smaller than the baseline.

| | Baseline (VT-CNN2) | Best model (CNN+LSTM + phase rotation) |
|---|---:|---:|
| Accuracy on clean signals | 80.1% | **91.3%** |
| Accuracy on all noise levels | 54.1% | **61.7%** |
| Parameters (size of the model) | 2,830,427 | **283,595** |

**Contents:** [Objective](#1-project-objective) · [Data](#2-the-data) · [Models](#3-the-three-models) · [Training](#4-training) · [Changes](#5-the-three-changes) · [Results](#6-results) · [Findings](#7-key-findings) · [Limits](#8-limits) · [Usage](#9-usage) · [Files](#10-whats-in-this-repository) · [References](#11-references)

---

## 1. Project objective

Radio signals carry information by changing their wave in a particular way. This is called the **modulation**. Examples are BPSK, QPSK and QAM16. A receiver must know the modulation before it can read the message.

Finding the modulation automatically is called **automatic modulation classification**. The model gets a short piece of a radio signal (128 samples) and must say which of 11 modulations it uses, even when the signal is very noisy.

**Why it is useful**
- Smart radio receivers can pick the right decoder quickly.
- Spectrum monitors can see what is on the air and spot unauthorized signals.
- Radios that share crowded airwaves can recognise other signals and avoid interference.

**What I did.** I trained three neural networks in the same way and compared them. Then I tried three small changes, one at a time, and looked at the mistakes the models make.

---

## 2. The data

The dataset is RadioML 2016.10A from DeepSig. You can get it from [IEEE DataPort](https://ieee-dataport.org/documents/radioml201610a10b10c-0) or from the [Kaggle copy](https://www.kaggle.com/datasets/nolasthitnotomorrow/radioml2016-deepsigcom) that the notebook uses. The signals are made by computer, with noise and distortion added to imitate a real radio link.

| Item | Value |
|---|---|
| Number of signals | 220,000 |
| Size of each signal | 2 x 128 numbers (called I and Q) |
| Modulation types (11) | 8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM |
| Noise levels (SNR) | -20 dB to 18 dB, in steps of 2 dB |

**What SNR means.** It compares the strength of the signal with the strength of the noise. At 0 dB they are equal. Below 0 dB the noise is stronger. In this README, **"clean" means 0 dB or above**.

**Preparation.** Every signal is scaled to the same average power. The data is then split into 60% for training (132,000 signals), 20% for validation (44,000) and 20% for testing (44,000). The test set is used only once, for the final score. A fixed random seed (0) makes the split repeatable.

### What the signals look like

One example of each type, at the cleanest noise level (18 dB):

<img src="results/examples.png" width="760" alt="One example signal for each of the 11 modulations">

Each plot shows one signal over time, with I in blue and Q in orange. QAM64 and AM-SSB look jagged, while CPFSK and QPSK are smooth waves. AM-DSB and WBFM look almost the same, which I think is why the networks confuse them later.

The same signals drawn as I against Q (called a constellation):

<img src="results/constellations.png" width="760" alt="Constellation of each modulation">

CPFSK and GFSK form rings, QAM16 and QAM64 fill a square-shaped patch, and BPSK and PAM4 make a narrow stripe. AM-DSB and WBFM look alike here too.

---

## 3. The three models

Each model takes the 2 x 128 numbers and gives 11 scores, one for each type. The highest score is the guess.

| Model | What it does | Parameters* |
|---|---|---:|
| **VT-CNN2** (baseline) | Looks for short shapes in the signal, then decides. | 2,830,427 |
| **LSTM** | Reads the signal one sample at a time and remembers what came before. | 201,099 |
| **CNN+LSTM** | Finds short shapes first, then reads them in order. | 283,595 |

*Parameters are the numbers a network learns. More parameters means a bigger model.

- **VT-CNN2** is the example network that comes with the dataset, so it is the one to beat. It has two convolution layers (256 and 80 filters), a dense layer of 256 units and an output layer.
- **LSTM** has two LSTM layers with 128 units each, followed by dropout and an output layer. Dropout switches off random units during training so the network does not just memorise the data. Its sizes follow Rajendran et al.
- **CNN+LSTM** has three convolution layers with 64 filters each (with batch normalisation and ReLU), one pooling layer that halves the signal length, two LSTM layers with 128 units, and a small classifier. The sizes were chosen for this project and are not copied from any paper.

---

## 4. Training

Every model used the same settings, so any difference in the results comes from the network design.

- **Framework:** PyTorch, on a Google Colab GPU
- **Optimiser:** Adam, learning rate 0.001, batch size 512
- **Length:** up to 25 epochs (an epoch is one pass through the training data)
- **Learning rate:** halved when the validation loss stops improving for 3 epochs
- **Early stopping:** after 8 epochs with no improvement. It never triggered, so every model trained for all 25 epochs.
- **Best weights:** kept from the epoch with the lowest validation loss
- **Dropout:** 0.5
- **Random seed:** 0

Each model took about 5 to 9 minutes to train.

---

## 5. The three changes

After the three base models, I tried three small changes, one at a time:

1. **Phase rotation.** A real receiver never knows exactly where a signal starts in its wave cycle. So during training, every signal is turned by a random angle. The validation and test signals are never changed. I tried this on all three networks.
2. **Dropout 0.3** instead of 0.5 (CNN+LSTM).
3. **256 LSTM units** instead of 128 (CNN+LSTM).

In total, 8 models were trained.

---

## 6. Results

All numbers are measured on the test set, which the networks never saw during training.

| Model | Parameters | All noise levels | Clean signals |
|---|---:|---:|---:|
| VT-CNN2 (baseline) | 2,830,427 | 54.1% | 80.1% |
| LSTM | 201,099 | 56.7% | 83.0% |
| CNN+LSTM | 283,595 | 57.7% | 84.2% |
| VT-CNN2 + phase rotation | 2,830,427 | 51.9% | 74.6% |
| LSTM + phase rotation | 201,099 | 57.6% | 85.0% |
| **CNN+LSTM + phase rotation** | **283,595** | **61.7%** | **91.3%** |
| CNN+LSTM, dropout 0.3 | 283,595 | 61.2% | 90.1% |
| CNN+LSTM, 256 LSTM units | 924,619 | 61.4% | 90.9% |

"All noise levels" includes the very noisy signals, so it is lower. The same table is in `results/summary.csv`.

### What each change did

| Change | Network | Clean before | Clean after | Difference |
|---|---|---:|---:|---:|
| Phase rotation | CNN+LSTM | 84.2% | 91.3% | +7.1 |
| Phase rotation | LSTM | 83.0% | 85.0% | +2.0 |
| Phase rotation | VT-CNN2 | 80.1% | 74.6% | -5.5 |
| Dropout 0.3 | CNN+LSTM | 84.2% | 90.1% | +5.9 |
| 256 LSTM units | CNN+LSTM | 84.2% | 90.9% | +6.7 |

### Accuracy at each noise level

<img src="results/accuracy_vs_snr.png" width="800" alt="Accuracy at each noise level for all models">

The left chart shows all noise levels and the right chart zooms in on clean signals. When the signal is very noisy, every model is close to guessing (about 9% for 11 types). Accuracy then climbs quickly and levels off. The best models (green and red dashed lines) reach 91 to 92%, while the baseline stays at 80 to 82%. The full numbers are in `results/accuracy_by_snr.csv`.

### Which signals get mixed up

<img src="results/confusion_matrices.png" width="760" alt="Confusion matrices for all eight models">

Each grid is one model, for clean signals. Rows are the true type and columns are the network's guess. The numbers are percentages, so a dark number on the diagonal means correct.

- **QAM16 and QAM64 get mixed up with each other.** The plain CNN+LSTM gets only 57% of QAM16 and 51% of QAM64 right. With phase rotation this rises to **91% and 88%**, which explains almost all of its gain.
- **WBFM is often called AM-DSB.** The three base models call 54 to 63% of WBFM signals AM-DSB. The two look alike in the example plots.
- **VT-CNN2 sometimes calls QPSK 8PSK** (23% of the time). With phase rotation this gets much worse (69%), which is why that change hurt VT-CNN2. The CNN+LSTM does not have this problem.

All other types are recognised well. Precision, recall and F1 for every type are in `results/per_class_metrics.csv`.

### Training curves

<img src="results/loss.png" width="800" alt="Training and validation loss of all eight models">

Blue is the training loss and orange is the validation loss. Lower is better, and the dotted line marks the best epoch. VT-CNN2 shows mild overfitting: its validation loss stops improving around epoch 12 while the training loss keeps falling. The other models keep the two lines close together. Seven of the eight models had their best epoch between 22 and 25, so longer training might help a little.

### Example predictions

<img src="results/predictions.png" width="760" alt="Most confident correct prediction for each modulation">

For each type, this shows the clean test signal that the CNN+LSTM with 256 units got right with the highest confidence. These are best cases, not a typical sample. Ten of the 11 are 98% sure or more. The exception is AM-SSB, at 47%.

---

## 7. Key findings

1. **The CNN+LSTM is the best of the three basic models:** 84.2% on clean signals, against 83.0% for the LSTM and 80.1% for VT-CNN2, with about a tenth of the baseline's parameters.
2. **Phase rotation helped the CNN+LSTM a lot** (84.2% to 91.3%), helped the LSTM a little, and hurt VT-CNN2. A training trick has to be tested on each network.
3. **Almost all of the gain comes from QAM16 and QAM64**, which became much easier to tell apart.
4. **Dropout 0.3 and a larger LSTM gave similar gains** for the CNN+LSTM (90.1% and 90.9%).
5. **Noise sets the limit.** Below about -14 dB, every model is close to guessing.
6. **WBFM against AM-DSB is still hard** for every model.

## 8. Limits

- Each model was trained once (seed 0), so small differences, such as between 90.1%, 90.9% and 91.3%, are not firm.
- The data is made by computer. Real radio signals may behave differently.
- Little tuning was done. The layer sizes were set by hand.

---

## 9. Usage

The notebook `modulation_classification_three_models.ipynb` contains all the code. It downloads the data, trains the 8 models and makes every table and figure. The trained models are also saved in `results/`, so you can use them without retraining.

**Google Colab (easiest)**
1. Open the notebook in [Google Colab](https://colab.research.google.com).
2. Choose **Runtime > Change runtime type > GPU**.
3. Choose **Runtime > Run all**. This takes about 45 minutes.

**Your own computer**
```
pip install -r requirements.txt
jupyter notebook modulation_classification_three_models.ipynb
```

**Use a trained model** (first run the model cells in the notebook):
```python
import torch

model = CNNLSTM()
model.load_state_dict(torch.load("results/CNN+LSTM + phase aug.pt", map_location="cpu"))
model.eval()
```
The input has shape `(batch, 2, 128)`. The output is 11 scores, one for each type, in alphabetical order.

---

## 10. What's in this repository

```
modulation_classification_three_models.ipynb   the whole project, step by step
requirements.txt                                Python packages needed
results/
    <model>.pt, <model>.json                    trained weights and results for the 8 models
    summary.csv                                 the main results table
    accuracy_by_snr.csv                         accuracy at every noise level
    per_class_metrics.csv                       precision, recall and F1 for each type
    examples.png                                one example signal per type
    constellations.png                          I against Q for each type
    accuracy_vs_snr.png                         accuracy at each noise level
    confusion_matrices.png                      which signal types get mixed up
    loss.png                                    training and validation loss
    predictions.png                             most confident correct prediction per type
```

---

## 11. References

1. T. J. O'Shea, J. Corgan, T. C. Clancy, "Convolutional radio modulation recognition networks," EANN 2016.
2. T. J. O'Shea, N. West, "Radio machine learning dataset generation with GNU Radio," GNU Radio Conference 2016.
3. S. Rajendran et al., "Deep learning models for wireless signal classification with distributed low-cost spectrum sensors," IEEE TCCN, 2018.
4. X. Liu, D. Yang, A. El Gamal, "Deep neural network architectures for modulation classification," arXiv:1712.00443.
5. K. Liao et al., "Sequential convolutional recurrent neural networks for fast automatic modulation classification," IEEE Access, vol. 9, 2021.
6. T. J. O'Shea, "RadioML2016.10A/10B/10C," IEEE DataPort, 2025, doi:10.21227/wz93-h307.
