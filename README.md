# Automatic Modulation Classification with Deep Learning

**CMPE 401 self-defined project.** A neural network that listens to a noisy radio signal and says how it was encoded, using only the raw samples.

**Best result:** 91.3% correct on clean signals, with a model about 10 times smaller than the baseline.

| | Baseline (VT-CNN2) | Best model (CNN+LSTM + phase rotation) |
|---|---:|---:|
| Accuracy on clean signals | 80.1% | **91.3%** |
| Accuracy on all noise levels | 54.1% | **61.7%** |
| Parameters (size of the model) | 2,830,427 | **283,595** |

**Contents:** [What is this?](#1-what-is-this-project) · [Data](#2-the-data) · [Models](#3-the-three-models) · [Training](#4-how-the-models-were-trained) · [Experiments](#5-the-experiments) · [Results](#6-results) · [Findings](#7-key-findings) · [Limits](#8-limits) · [How to run](#9-how-to-run-it) · [Files](#10-whats-in-this-repository) · [References](#11-references)

---

## 1. What is this project?

A radio signal carries information by changing its wave in a particular way. That way is called the **modulation**. Examples are BPSK, QPSK and QAM16. A receiver that does not know which modulation it is hearing cannot read the message.

**The task:** given a short piece of a radio signal (128 samples), name which of 11 modulations it uses. The signal can be very noisy.

**Why it is useful**
- Smart radio-frequency receivers can detect the modulation quickly and switch to the right decoder.
- Spectrum monitoring: knowing what kinds of signals are on the air, and spotting unauthorized activity.
- Radios that share crowded airwaves can recognise other signals and avoid interference.

**What I did**
1. Trained three neural networks on the same data in exactly the same way.
2. Compared them, to see which design works best.
3. Tried three small changes, one at a time, to see if any makes the best network better.
4. Looked at where the networks make mistakes.

---

## 2. The data

**Dataset:** RadioML 2016.10A from DeepSig. It is made by computer (with GNU Radio), with noise and other distortion added to mimic a real radio link.

| Item | Value |
|---|---|
| Number of signals | 220,000 |
| Size of each signal | 2 x 128 numbers (I and Q, 128 samples each) |
| Modulation types (11) | 8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM |
| Noise levels (SNR) | -20 dB to 18 dB, in steps of 2 dB (20 levels) |
| Signals per modulation and noise level | 1,000 |

**What SNR means.** It tells you how strong the signal is compared with the noise. At 0 dB the signal and the noise are equally strong. Below 0 dB the noise wins, and at -20 dB the signal is almost buried. In this README, **"clean" means 0 dB or above**.

### What the signals look like

Here is one example of each of the 11 types at 18 dB, the cleanest level.

<img src="results/examples.png" width="760" alt="One example signal for each of the 11 modulations at 18 dB">

**How to read it.** Each small plot is one signal. The horizontal direction is time (128 samples). The two lines, blue and orange, are the two parts of the signal, called **I** and **Q**. The network sees only these numbers and is never told the type. Some types are easy to tell apart by eye. For example, QAM64 and AM-SSB look jagged, while CPFSK and QPSK look like smooth waves. AM-DSB and WBFM look almost the same: two nearly flat lines. I think this is why the networks mix them up later (see the results).

Another way to look at the same data is to plot I against Q. This is called a **constellation**.

<img src="results/constellations.png" width="760" alt="Constellation of each modulation at 18 dB">

**How to read it.** Each dot is one sample. The horizontal direction is I and the vertical direction is Q. CPFSK and GFSK draw a ring. QAM16 and QAM64 fill a square-shaped patch. BPSK and PAM4 give a narrow stripe. AM-DSB and WBFM both show a few blobs along a line, which again makes them look alike. Even at 18 dB the shapes are smeared, because the dataset adds noise and other distortion.

### How I prepared the data
- Each signal is scaled to the same average power, so the networks learn the shape and not the loudness.
- The signals are split into three groups:

| Group | Signals | Used for |
|---|---:|---|
| Training (60%) | 132,000 | Teaching the network |
| Validation (20%) | 44,000 | Checking progress during training and choosing the best epoch |
| Test (20%) | 44,000 | The final score, used once, after training |

- The split keeps every modulation and noise level in equal shares in each group, and uses a fixed random seed (0), so it can be repeated.

**The data is not in this repository.** It is large and has its own licence (CC BY-NC-SA 4.0), so please do not re-host it. The notebook downloads it by itself from a Kaggle copy (`nolasthitnotomorrow/radioml2016-deepsigcom`). You can also place `RML2016.10a_dict.pkl` next to the notebook.

---

## 3. The three models

All three models take the same input (2 x 128 numbers) and give 11 scores, one for each modulation. The highest score is the guess.

| Model | In simple words | Parameters* |
|---|---|---:|
| **VT-CNN2** (baseline) | Slides small windows over the signal to spot short shapes, then decides. It has no memory of the order of events. | 2,830,427 |
| **LSTM** | Reads the signal one sample at a time and remembers what came before, like reading a sentence word by word. | 201,099 |
| **CNN+LSTM** | Does both: first spots short shapes, then reads them in order. | 283,595 |

*Parameters are the numbers a network learns. More parameters means a bigger model.

### VT-CNN2 (the baseline)

This is the example network that comes with the dataset, so it is the standard to beat. It is the larger version of the network from the original paper.

1. **Convolution layer 1:** 256 filters, each looking at 3 samples of I or Q on their own. This finds short shapes.
2. **Convolution layer 2:** 80 filters that look at I and Q together.
3. **Dense layer:** 256 units that combine everything.
4. **Output layer:** 11 scores.

Most of its parameters sit in the dense layer, which is why it is so large.

### LSTM

An LSTM (long short-term memory) network reads data in order and keeps a memory.

1. **Two LSTM layers**, 128 memory units each, read the 128 samples one at a time.
2. The memory after the last sample goes through **dropout** (randomly switching off some units during training, so the network does not memorise) and one **output layer** of 11 scores.

It uses the raw numbers directly. Its layer sizes follow the LSTM network of Rajendran et al., though that paper fed amplitude and phase while this one uses I and Q.

### CNN+LSTM

A CNN (convolutional neural network) finds short patterns. An LSTM follows how things change over time. This model uses the CNN first so that the LSTM gets a better input than raw numbers.

1. **Three convolution layers**, 64 filters each, looking at 7, then 5, then 3 samples. Each is followed by **batch normalisation** (keeps the numbers on a steady scale so training is stable) and **ReLU** (keeps positive numbers and turns negative ones into zero).
2. **Max-pooling** after the second layer halves the length from 128 to 64 steps, so the LSTM has fewer steps to read.
3. **Two LSTM layers**, 128 units each, read the 64 steps.
4. **Classifier:** dropout, a dense layer of 128 units, ReLU, dropout, and an output layer of 11 scores.

The layer sizes were chosen for this project and are not copied from any of the papers. The kernel sizes (7, 5, 3), the single pooling layer and the 64 channels were set by hand and not tuned.

---

## 4. How the models were trained

Every model was trained with exactly the same settings, so any difference in results comes from the network design.

| Setting | Value | What it means |
|---|---|---|
| Framework | PyTorch, on a Google Colab GPU | |
| Loss | Cross-entropy | The score that training tries to make smaller |
| Optimiser | Adam, learning rate 0.001 | How the network learns from its mistakes |
| Batch size | 512 | Signals processed at once |
| Maximum epochs | 25 | One epoch is one pass through all training signals |
| Learning rate schedule | Halved when validation loss has not improved for 3 epochs | Takes smaller steps when progress stalls |
| Early stopping | Stop after 8 epochs without improvement | Stops training if it stops getting better |
| Best weights | From the epoch with the lowest validation loss | |
| Dropout | 0.5 | Randomly switches off half the units during training, to stop the network memorising |
| Starting weights | Xavier-uniform (convolution and dense layers) | |
| Random seed | 0 | Makes the run repeatable |

Early stopping never triggered, so every model used all 25 epochs available. Training one model took 4.6 to 8.9 minutes.

---

## 5. The experiments

After the three base models, I tried **three small changes**. Each changes only one thing, so I can see its effect clearly.

1. **Phase rotation (phase augmentation).** A real receiver never knows exactly where a signal starts in its wave cycle. So in every training batch, each signal is turned by a random angle between 0 and 360 degrees (a rotation of its I and Q values). This teaches the network to ignore that unknown. Only training signals are rotated. Validation and test signals are never touched. I tried it on all three networks.
2. **Dropout 0.3.** The CNN+LSTM with dropout 0.3 instead of 0.5.
3. **Larger LSTM.** The CNN+LSTM with 256 LSTM units instead of 128 (924,619 parameters).

That makes 8 trained models in total.

---

## 6. Results

All numbers are on the test set, which the networks never saw during training.

### Main results

| Model | Parameters | All noise levels | Clean (0 dB and above) | Best epoch | Training time |
|---|---:|---:|---:|---:|---:|
| VT-CNN2 (baseline) | 2,830,427 | 54.1% | 80.1% | 23 | 4.9 min |
| LSTM | 201,099 | 56.7% | 83.0% | 25 | 6.4 min |
| CNN+LSTM | 283,595 | 57.7% | 84.2% | 20 | 4.6 min |
| VT-CNN2 + phase aug | 2,830,427 | 51.9% | 74.6% | 25 | 5.0 min |
| LSTM + phase aug | 201,099 | 57.6% | 85.0% | 24 | 6.5 min |
| **CNN+LSTM + phase aug** | **283,595** | **61.7%** | **91.3%** | 25 | 4.6 min |
| CNN+LSTM, dropout 0.3 | 283,595 | 61.2% | 90.1% | 22 | 4.6 min |
| CNN+LSTM, 256 hidden | 924,619 | 61.4% | 90.9% | 24 | 8.9 min |

"All noise levels" includes the very noisy signals, so it is lower. The same table is in `results/summary.csv`.

### Effect of each change

| Change | Network | Clean before | Clean after | Change |
|---|---|---:|---:|---:|
| Phase rotation | CNN+LSTM | 84.2% | 91.3% | +7.1 |
| Phase rotation | LSTM | 83.0% | 85.0% | +2.0 |
| Phase rotation | VT-CNN2 | 80.1% | 74.6% | -5.5 |
| Dropout 0.3 | CNN+LSTM | 84.2% | 90.1% | +5.9 |
| 256 LSTM units | CNN+LSTM | 84.2% | 90.9% | +6.7 |

**Size against accuracy.** Bigger is not better here. The VT-CNN2 models are about 10 times larger than the CNN+LSTM models but less accurate.

### Accuracy at each noise level

Every model is close to guessing when the signal is very noisy (guessing among 11 types would give 9.1%). Accuracy rises as the signal gets cleaner and then levels off.

| Noise level | VT-CNN2 | LSTM | CNN+LSTM | CNN+LSTM + phase aug |
|---|---:|---:|---:|---:|
| -20 dB | 9.2% | 9.3% | 9.4% | 9.1% |
| -10 dB | 20.0% | 24.9% | 22.5% | 21.9% |
| 0 dB | 76.7% | 78.9% | 82.4% | 87.8% |
| 10 dB | 81.0% | 83.5% | 84.9% | 91.9% |
| 18 dB | 81.6% | 84.6% | 85.6% | 91.7% |

<img src="results/accuracy_vs_snr.png" width="800" alt="Accuracy at each noise level for all models">

**How to read it.** The left chart shows all 20 noise levels. The right chart zooms in on the clean signals (0 dB and above). On the left side of the left chart, where the signal is buried in noise, every line sits near 9%, which is the same as guessing. Moving right, the lines climb quickly between about -10 dB and 0 dB and then flatten out. The best models (the green and red dashed lines) stay on top and level off near 91 to 92%. The baseline levels off at about 80 to 82%, and VT-CNN2 with phase rotation (yellow dashed line) is the lowest.

The full table, for every model and noise level, is in `results/accuracy_by_snr.csv`.

### Which signals get mixed up

<img src="results/confusion_matrices.png" width="760" alt="Confusion matrices for all eight models">

**How to read it.** Each square grid is one model, for clean signals. The rows are the **true** signal type and the columns are what the network **guessed**. The numbers are percentages of each true type, so each row adds up to about 100. A dark number on the diagonal means the network got that type right. A number off the diagonal is a mistake, and its column tells you which type was guessed instead.

Most types are easy. BPSK, CPFSK, GFSK and PAM4 are recognised very well by every model. The mistakes are mainly in three places:

- **QAM16 and QAM64.** These two are mixed up with each other. Both are square patches of points, which probably look alike once noise is added. The plain CNN+LSTM gets only 57% of QAM16 and 51% of QAM64 right. It calls 41% of QAM16 signals QAM64, and 48% of QAM64 signals QAM16. With phase rotation, the correct answers rise to **91% and 88%**, and the mix-ups drop to 7% and 11%. This explains almost all of the CNN+LSTM's gain. Compare the CNN+LSTM grid with the CNN+LSTM + phase aug grid to see it.
- **WBFM and AM-DSB.** WBFM is recognised only 32 to 45% of the time by the three base networks. 54 to 63% of WBFM signals are called AM-DSB. The two look alike in the example plots above. I did not test why they are confused.
- **8PSK and QPSK.** VT-CNN2 calls 23% of QPSK signals 8PSK. The LSTM and CNN+LSTM do not make this mistake.

Detailed scores for every type and model (precision, recall and F1) are in `results/per_class_metrics.csv`.

**Why phase rotation hurt VT-CNN2.** Rotating the phase removes the carrier phase as a clue. VT-CNN2 seems to use that clue to tell the PSK types apart: with rotation, it labels 69% of QPSK signals as 8PSK and recognises only 3% of QAM16 signals. The CNN+LSTM does not depend on it.

### Loss curves

<img src="results/loss.png" width="800" alt="Training and validation loss of all eight models">

**How to read it.** There is one plot per model. The blue line is the **training loss** and the orange line is the **validation loss**, over the 25 epochs. Loss is the score that training tries to make smaller, so a line going down means the network is learning. The dotted vertical line marks the best epoch. If the blue line keeps falling while the orange line stays flat, the network is starting to memorise the training data (overfitting).

- **VT-CNN2:** the largest gap between the two lines of the three base networks. Its validation loss stops improving around epoch 12 while the training loss keeps falling. This is a sign of mild overfitting.
- **LSTM:** the two lines stay together and were still going down slowly at epoch 25.
- **CNN+LSTM:** a small gap, and the validation loss barely improves after epoch 17.
- **VT-CNN2 + phase aug:** the training loss is higher than the validation loss, because the rotated training signals are harder than the unrotated validation signals.
- **CNN+LSTM with dropout 0.3 or 256 hidden:** a small gap, with the validation loss levelling off while the training loss keeps going down.
- Early stopping never triggered, and seven of the eight models kept their weights from epoch 22 to 25. Longer training could give a bit more.

### Example predictions

<img src="results/predictions.png" width="760" alt="Most confident correct prediction for each modulation">

**How to read it.** For each of the 11 types, this shows the clean test signal that the CNN+LSTM with 256 hidden units got right with the highest confidence. Above each plot you can see the true type, the network's guess, and how sure it was. These are the network's best cases and not a typical sample. Ten of the 11 are 98% sure or more. The exception is AM-SSB, where even the best case is only 47% sure.

---

## 7. Key findings

1. **The CNN+LSTM is the best of the three basic models:** 84.2% on clean signals, against 83.0% for the LSTM and 80.1% for VT-CNN2. It has about a tenth of the baseline's parameters (283,595 against 2,830,427).
2. **Phase rotation made the CNN+LSTM much better:** from 84.2% to 91.3% on clean signals, and from 57.7% to 61.7% over all noise levels. It helped the LSTM a little and made VT-CNN2 worse, so a training trick has to be tested on each network.
3. **Almost all of the gain is in one pair of types:** QAM16 and QAM64 were the hardest, and phase rotation made them easy to tell apart.
4. **Lower dropout and a larger LSTM gave similar gains** (90.1% and 90.9%) on the CNN+LSTM.
5. **Noise sets the limit.** Below about -14 dB every model is close to guessing.
6. **Two pairs are still hard:** WBFM against AM-DSB, and (for the weaker models) QAM16 against QAM64.

## 8. Limits

- **Each model was trained once** (seed 0). Small differences, such as between the three changes (90.1%, 90.9% and 91.3%), are not firm. Repeating with several seeds would show how much of a difference is real.
- **The data is made by computer.** Real radio signals may behave differently, so a test on real recordings is the next step.
- **The changes were not tested together or one part at a time.** For example, I did not remove batch normalisation or pooling from the CNN+LSTM to see how much each one helps.
- **Little tuning.** The layer sizes and settings were set by hand. Only the LSTM size and the dropout were tested.

---

## 9. How to run it

### Easiest: Google Colab
1. Open `modulation_classification_three_models.ipynb` in [Google Colab](https://colab.research.google.com).
2. Choose **Runtime > Change runtime type > GPU**.
3. Choose **Runtime > Run all**. The data downloads by itself. Training all 8 models takes about 45 minutes.
4. Results and figures are saved in the `results/` folder.

### On your own computer
```
pip install -r requirements.txt
jupyter notebook modulation_classification_three_models.ipynb
```
A GPU makes it much faster. Results can differ a little on a different machine.

### Use a trained model
The trained weights are in `results/`. After running the model cells in the notebook (the section "The three networks"):
```python
import torch

model = CNNLSTM()
model.load_state_dict(torch.load("results/CNN+LSTM + phase aug.pt", map_location="cpu"))
model.eval()
```
The input is a tensor of shape `(batch, 2, 128)`: the I and Q samples of each signal, scaled to the same average power as in the notebook. The output is 11 scores, one for each modulation, in alphabetical order of their names.

---

## 10. What's in this repository

```
modulation_classification_three_models.ipynb   the whole project, step by step
requirements.txt                                Python packages needed
results/                                        everything the notebook writes
    <model>.pt                                  trained weights (8 models)
    <model>.json                                accuracy per noise level, confusion matrix, training history
    summary.csv                                 the main results table
    accuracy_by_snr.csv                         accuracy at every noise level
    per_class_metrics.csv                       precision, recall and F1 for each type
    examples.png                                one example signal per modulation
    constellations.png                          I against Q for each modulation
    accuracy_vs_snr.png                         accuracy at each noise level
    confusion_matrices.png                      which signal types get mixed up
    loss.png                                    training and validation loss
    predictions.png                             most confident correct prediction per type
```

File names in `results/` match the model names used in the notebook, for example `CNN+LSTM + phase aug.pt`.

---

## 11. References

1. T. J. O'Shea, J. Corgan, T. C. Clancy, "Convolutional radio modulation recognition networks," EANN 2016.
2. T. J. O'Shea, N. West, "Radio machine learning dataset generation with GNU Radio," GNU Radio Conference 2016.
3. S. Rajendran et al., "Deep learning models for wireless signal classification with distributed low-cost spectrum sensors," IEEE TCCN, 2018.
4. X. Liu, D. Yang, A. El Gamal, "Deep neural network architectures for modulation classification," arXiv:1712.00443.
5. K. Liao et al., "Sequential convolutional recurrent neural networks for fast automatic modulation classification," IEEE Access, vol. 9, 2021.
6. T. J. O'Shea, "RadioML2016.10A/10B/10C," IEEE DataPort, 2025, doi:10.21227/wz93-h307.
