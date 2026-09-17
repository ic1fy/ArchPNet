# State-Conditioned Prototype Matching with Adaptive Hierarchical Refinement for Interpretable Non-Intrusive Load Monitoring

<p align="center">
  <img src="assets/pipeline.png" width="95%">
</p>

## 🛠️ Installation

```bash
git clone https://github.com/ic1fy/ArchPNet.git
cd ArchPNet
pip install -e .
```

## 🚀 Quick Start

```bash
archpnet-train --config configs/REDD/House_1/fridge.yaml --device cuda:0
```

## 📂 Project Structure

```text
ArchPNet/
├── assets/
├── configs/
├── dataset/
├── outputs/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   └── training/
└── pyproject.toml
```
