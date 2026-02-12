# SafetyGuard  🛡️ 

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/AI-YOLOv8-green?style=for-the-badge)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows-lightgrey?style=for-the-badge)

**SafetyGuard Pro** is a state-of-the-art computer vision system designed to prevent driver drowsiness accidents. It features a modern, "Apple-Style" interface, hardware acceleration for high FPS, and intelligent resource management.

---

## 🌟 Key Features

* **⚡ Hardware Accelerated**: Automatically detects and uses **Apple Metal (MPS)** or **NVIDIA CUDA** for smooth performance.
* **👁️ Real-Time Eye Tracking**: Uses MediaPipe 468-point face mesh to calculate Eye Aspect Ratio (EAR) with high precision.
* **🧠 Smart Age Estimation**: Optimizes CPU usage by triggering DeepFace age analysis **only** when a person falls asleep.
* **👥 Multi-Person Tracking**: Simultaneously monitors multiple drivers or passengers using YOLOv8.
* **🎨 Modern UI**: A beautiful, Dark/Light mode interface built with `CustomTkinter`.

---

## 🛠️ Installation Guide

### 1. Clone the Repository
```bash
git clone [https://github.com/UtkarstDawar/SafetyGuard-Drowsiness-detection.git](https://github.com/UtkarstDawar/SafetyGuard-Drowsiness-detection.git)
cd SafetyGuard-Drowsiness-detection# SafetyGuard-Drowsiness-detection
