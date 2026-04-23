# Adversarial Attacks on Street Signs using PGD and FGM

**Course:** 24784 — Trustworthy AI Autonomy | Carnegie Mellon University  
**Team:** Aishwarya Ravi · Soumith Udatha · Linji Wang

---

## Overview

This project demonstrates how adversarial perturbations — invisible to the human eye — can reliably fool a deep neural network into misclassifying a **stop sign**. Using a ResNet-18 model pre-trained on ImageNet, we implement three attack strategies of increasing sophistication, visualize what the network has learned internally, and statistically estimate how likely it is to be fooled near adversarial examples.

---

## Methods

### 1. Random Perturbation (Baseline)
Adds uniform random noise at three epsilon levels (ε ∈ {0.1, 0.5, 1.0}) to establish a baseline. Shows that naive noise alone is unlikely to cause misclassification at small ε.

### 2. FGM — Fast Gradient Method
A single-step gradient attack. Computes the gradient of the cross-entropy loss with respect to the input image and steps in the sign of that gradient by ε:

```
x_adv = x + ε · sign(∇_x L(f(x), y))
```

Fast but less reliable than iterative methods — a single large step can overshoot the decision boundary.

### 3. PGD — Projected Gradient Descent
The gold-standard iterative attack. Runs multiple FGM steps and after each step **projects back** onto the ε-ball around the original image to stay imperceptible. Configured to target a specific misclassification (ImageNet class 829: *street car*):

```
x^(t+1) = Π_{ε}(x^(t) + α · sign(∇_x L(f(x^(t))), y_target))
```

### 4. Network Visualization
Understanding *why* the model is vulnerable requires seeing what it has learned:

- **Activation Maximization** (FlashTorch / GradientAscent): synthesizes images that maximally excite individual AlexNet neurons, revealing learned feature detectors
- **Saliency Maps** (MapExtrackt): highlights which pixels of the stop sign image most influence the ResNet-18 prediction

### 5. Robustness Estimation
We quantify the probability that a random perturbation of size ε will cause misclassification:

- **Monte Carlo (MC):** samples random perturbations uniformly; straightforward but needs many samples for rare events
- **Importance Sampling (IS):** uses a proposal distribution concentrated near adversarial examples to estimate low-probability misclassification events with far lower variance; compares relative error between MC and IS

---

## Results

### Attack Comparison — Original vs FGM vs PGD

![Attack Comparison](screenshots/attack_comparison.png)

| Attack | Predicted Class | Confidence |
|--------|----------------|-----------|
| No attack (baseline) | traffic sign (919) | 89.8% |
| Random noise ε=0.1 | traffic sign | Robust |
| FGM (ε=0.03) | T-shirt | 27.7% — misclassified |
| **PGD targeted (ε=0.06)** | **tram / street car (829)** | **100%** — forced |

PGD achieves **perfect targeted misclassification** with 100% confidence, while the perturbation remains imperceptible.

### Perturbations Visualized (10× Amplified)

![Perturbations](screenshots/perturbations.png)

### Effect of ε on Robustness

![Epsilon Sweep](screenshots/epsilon_sweep.png)

---

## Setup

```bash
pip install torch==1.1.0 torchvision==0.3.0
pip install scratchai-nightly
pip install flashtorch
pip install mapextrackt
```

> Tested with Python 3.7+. The notebook downloads the stop sign image automatically via `wget`.

## Usage

Open `adversarial_attack_using_PGD_FGM.ipynb` in Jupyter Notebook or Google Colab and run all cells top to bottom. Each section is self-contained with markdown explanations.

---

## Key Concepts

| Term | What it means here |
|------|--------------------|
| **Adversarial example** | An input image with a human-imperceptible perturbation that causes a wrong prediction |
| **ε (epsilon)** | Maximum allowed perturbation magnitude (L∞ norm) |
| **L∞ norm** | Worst-case pixel change — all pixels perturbed by at most ε |
| **Targeted attack** | Forces the model to predict a *specific* wrong class |
| **Saliency map** | Gradient of the predicted class score w.r.t. input pixels |
