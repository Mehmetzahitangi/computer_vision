# Perception to Decision: Defense-Oriented Computer Vision Projects

A 24-week, project-based study of modern computer vision for defense applications, from detection and tracking to sensor fusion and decision-making. Each project asks one question, compares methods under a fixed methodology, and reports what came out, including failures.

> **Status:** in progress. Results tables are filled in as each project is completed. No number in this repository is reported before it is measured.

---

## Why this repository

Modern defense AI systems are not single models. They are chains: **perceive → fuse → decide → act**. This repository builds that chain end to end with open, license-compatible tools:

- small and fast targets (drones, vehicles) in RGB and thermal video,
- multi-sensor fusion (camera + radar) and target tracking,
- perception outputs feeding a control / RL policy,
- deployment on edge hardware (TensorRT, NVIDIA Jetson).

---

## Projects

### Core track (weeks 1–12)

| # | Project | Question | Main methods | Main metric | Status |
|---|---------|----------|--------------|-------------|--------|
| [P1](p1_detection_mot/) | Detection and RGB multi-object tracking | Does the COCO ranking still hold for small objects in drone imagery? | YOLO11, RF-DETR, SAHI, ByteTrack, TensorRT | AP50:95, AP_small, HOTA | Planned |
| [P3](p3_thermal_uav_tracking/) | Tiny UAV tracking in thermal video | Detector + simple association, or a SAM-based tracker? | Detector + ByteTrack vs SAMURAI | State accuracy | Planned |
| [P8](p8_sensor_fusion_tracking/) | Camera + radar fusion and target tracking | How much does fusion improve tracking over a single sensor? | Kalman, EKF/UKF, IMM, GNN, JPDA | Position RMSE (m) | Planned |
| [P6](p6_perception_to_control/) | From perception to control | How much do perception noise and latency degrade decision safety? | Tracker output → RL / CBF policy in simulation | Success rate, safety violations | Planned |

### Extended track (weeks 13–24)

| # | Project | Question | Main methods | Main metric | Status |
|---|---------|----------|--------------|-------------|--------|
| [P9](p9_segmentation/) | Segmentation: instance, semantic, video | Can a camouflaged target be separated at pixel level and kept through a video? | RF-DETR-Seg, DINOv2 + head, Mask2Former, SAM 2 | mask AP, mIoU, J&F | Planned |
| [P2](p2_data_engine/) | Auto-labeling and distillation | How many human labels can a large model's labels replace? | Grounding DINO + SAM 2 → small detector | AP50:95 | Planned |
| [P7](p7_visual_geolocalization/) | GNSS-denied visual localization | Can a drone find its position on a satellite map from its camera? | DINOv2 retrieval, LightGlue + homography | Recall@1, error (m) | Planned |
| [P4](p4_few_label_backbone/) | Few-label learning with a foundation backbone | How much does a frozen foundation backbone help when labels are scarce? | Frozen DINOv2 + light head vs ImageNet backbone | AP50:95 | Optional |
| [P5](p5_detector_vlm_agent/) | Detector + VLM verification | Can a VLM act as a reliable verifier on top of a detector? | Detector proposals → Qwen3-VL | F1, hallucination count | Optional |

---

## Repository structure

```
.
├── README.md
├── LICENSES.md                  # model and dataset license notes
├── common/                      # shared code: data conversion, metrics, export, logging
│   ├── data/
│   ├── eval/
│   └── deploy/                  # ONNX / TensorRT export and latency measurement
├── p1_detection_mot/
├── p2_data_engine/
├── p3_thermal_uav_tracking/
├── p4_few_label_backbone/
├── p5_detector_vlm_agent/
├── p6_perception_to_control/
├── p7_visual_geolocalization/
├── p8_sensor_fusion_tracking/
└── p9_segmentation/
```

Each project folder contains:

```
pX_name/
├── README.md        # question, setup, results table, findings, failure cases
├── configs/         # one YAML per run
├── scripts/         # train / eval / export entry points
└── runs/            # logs and metrics, one folder per run (large files not committed)
```

---

## Methodology

Every project follows the same fixed sequence. Each step is measured, so the answer to "why this method?" is a number, not an opinion.

1. **Zero-shot baseline:** a pretrained model with no training.
2. **Frozen backbone + light head.**
3. **Parameter-efficient fine-tuning** (LoRA / adapters), if step 2 is not enough.
4. **Full fine-tuning**, if step 3 is not enough.
5. **Distillation and INT8 quantization** for edge deployment.
6. **Slice-based evaluation:** day/night, small/large objects, RGB/IR, plus failure analysis.

Rules applied across all projects:

- Fixed train/val/test splits, saved with the data.
- All models on the same dataset are evaluated with the same metric.
- Each configuration is run with at least 3 seeds; mean ± std is reported.
- Latency is measured at batch size 1 and reported with its standard deviation.

---

## Experiment logging

One folder per run:

```
runs/2026-12-08_rfdetr-s_640/
├── config.yaml      # model, input size, epochs, seed, data split
├── train.log
├── metrics.json     # main and secondary metrics, latency mean/std
└── notes.md         # hardware, precision (FP32/FP16/INT8), split name, result, one-line observation
```

---

## Datasets

| Dataset | Modality | Task | Used in |
|---------|----------|------|---------|
| VisDrone | RGB, drone camera | Detection, MOT | P1, P2 |
| Anti-UAV410 | Thermal IR video | Single-object tracking | P3 |
| CST Anti-UAV | Thermal IR video | Tiny UAV tracking | P3 |
| DOTA | Aerial RGB | Oriented detection | P4 |
| Camouflaged object dataset (e.g. COD10K) | RGB | Segmentation | P9 |
| Drone–satellite matching dataset (e.g. University-1652) | RGB + satellite | Geo-localization | P7 |
| Simulation | Synthetic trajectories, radar + camera | Fusion, control | P6, P8 |

Datasets are not redistributed here. Each project README explains how to download and prepare them. Some datasets are licensed for research use only.

---

## Licenses

This repository's code: _choose a license (e.g. MIT or Apache 2.0)_.

Third-party models are used under their own licenses. License compatibility was a selection criterion:

- **Used:** RF-DETR (N–L), D-FINE, Grounding DINO, SAM 2, DINOv2, ByteTrack (Apache 2.0 / MIT).
- **Used for learning only:** Ultralytics YOLO (AGPL-3.0; closed-source products require an enterprise license).
- **Deliberately not used:** SAM 3 and DINOv3. Their licenses prohibit military use.

See [LICENSES.md](LICENSES.md) for details. Always check each upstream repository's LICENSE file before reuse.

---

## Hardware

- Training: single GPU (NVIDIA 5070TI)
- Edge benchmarks: NVIDIA Jetson, TensorRT FP16 / INT8

If a benchmark was run on a desktop GPU instead of Jetson, it is labeled "desktop latency".

---

## Quick start

```bash
git clone https://github.com/<username>/<repo-name>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# example: P1 baseline
python p1_detection_mot/scripts/train.py --config p1_detection_mot/configs/rfdetr_s.yaml
```

---

## Findings

_Updated as projects are completed: one line per project with the key number and what it means in the field._

| Project | Key finding |
|---------|-------------|
| P1 | — |
| P3 | — |
| P8 | — |
| P6 | — |

---

## Author

**Mehmet Zahit Angi**, AI engineer, MSc in Unmanned and Autonomous Systems Engineering.
Interests: reinforcement learning, safe RL, guidance and control, perception for autonomous systems.

