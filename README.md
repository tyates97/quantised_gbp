# Quantised GBP: An Information-Theoretic Approach to Compression in Multi-Robot Communication

**Tom Yates, Yuzhou Cheng, Pedro A.M. Mediano, Andrew J. Davison** 
Imperial College London

[Paper (arXiv)](https://arxiv.org/abs/2612.17096) | [Project
Page](https://tyates97.github.io/quantised-gbp/) |
[Video](https://www.youtube.com/watch?v=qFMENilRIms)

---
Official implementation of **Quantised GBP**, an online, fully-distributed quantisation
scheme for Gaussian Belief Propagation (GBP) using predictive distributions, dynamic bit
allocation, and parameter whitening.

## Installation

```bash
git clone https://github.com/tyates97/quantised_gbp.git
cd quantised_gbp
pip install -r requirements.txt
```

## Repository Structure

• quantisation/ — Core Quantised GBP encoding/decoding: predictive distributions, dynamic
bit allocation, whitening, and message packing. \
• graph/ — Factor graph, SE(2), and multi-robot web implementations. \
• experiments/ — Jupyter notebooks reproducing the paper's experiments (ex0–ex7) and
baselines. \
• app/ — Interactive multi-robot localisation visualiser (python -m app.run). \
• config.py — Shared experiment and quantisation parameters. 

## Running the Experiments

• Synthetic experiments (ex0–ex5) run directly in Jupyter with no external data. \
• Dataset experiments (ex6–ex7): \
<space><space>1. ex6_mr_clam_dataset.ipynb: Download the UTIAS MR.CLAM dataset
  http://asrl.utias.utoronto.ca/datasets/mrclam/ and place it in experiments/data/ex6/. \
<space><space>2. ex7_pose_graph_datasets.ipynb: Place the 2D pose-graph .g2o datasets (intel, fr079,
  frh, csail, mit) in experiments/data/ex7/, downloadable at https://lucacarlone.mit.edu/datasets/

