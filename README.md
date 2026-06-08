# 🎵 CLIP-Guided StyleGAN3 Audio-Reactive Visual Synthesis

Generating text-conditioned, music-synchronized facial visualizations using CLIP, StyleGAN3, and multimodal audio analysis.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-red">
  <img src="https://img.shields.io/badge/StyleGAN3-NVIDIA-green">
  <img src="https://img.shields.io/badge/OpenCLIP-Multimodal-orange">
</p>

## 🎬 Demo

### Prompt: Vampire Gothic Red Highlights
**Track:** Better Now — Post Malone

<p align="center">
  <img src="screenshots/vampire.gif" width="850">
</p>

---

## 📖 Overview

## 📖 Overview

This project explores the intersection of **Generative AI**, **Computer Vision**, and **Audio Signal Processing**.

The system generates facial videos that are simultaneously influenced by:

* Natural language prompts
* Music tempo and rhythm
* Spectral and frequency characteristics of audio

Unlike traditional music visualizers that react only to beats, this system analyzes multiple audio features and maps them into StyleGAN3's latent space to produce synchronized visual transitions.

---

## 🎥 Demo Examples

### Example 1

#### Prompt

`vampire gothic red highlights`

#### Track

**Better Now — Post Malone**

#### Observed Behavior

* Aggressive latent transitions
* Dark visual themes
* Strong red hue modulation
* Faster motion synchronized with high-energy segments

<p align="center">
  <img src="screenshots/vampire.png" width="800">
</p>

---

### Example 2

#### Prompt

`happy face smiling`

#### Track

**Saanson Ki Mala — Rahat Fateh Ali Khan**

#### Observed Behavior

* Smoother transitions
* Softer color dynamics
* Reduced latent perturbation
* Emotionally calmer visual output

<p align="center">
  <img src="screenshots/happyface.png" width="800">
</p>

---

## 🏗️ System Architecture

```text
                 Text Prompt
                       │
                       ▼
                    OpenCLIP
                       │
                       ▼
            CLIP Latent Optimization
                       │
                       ▼
                  StyleGAN3
                       ▲
                       │
    ┌──────────────────┴──────────────────┐
    │                                     │
    ▼                                     ▼

 Audio Beat Detection          Audio Feature Analysis
 (Tempo / Onsets)         (RMS, Spectral, MFCC, Chroma)

    │                                     │
    └──────────────────┬──────────────────┘
                       ▼
              Latent Space Modulation
                       │
                       ▼
               Generated Video Frames
```

---

## ⚙️ Key Features

###  Text-Guided Generation

* CLIP-guided latent optimization
* Prompt-controlled facial appearance
* Semantic alignment between text and generated visuals

###  Audio-Reactive Synthesis

* Beat-aware interpolation
* Tempo-sensitive transitions
* Frequency-driven visual modulation

###  Multimodal Audio Analysis

The visualizer utilizes:

* Onset Strength
* RMS Energy
* Spectral Centroid
* MFCC Features
* Chroma Features
* Tempo Estimation

to generate expressive and stable latent-space transformations.

###  Efficient Rendering

* GPU acceleration
* Batch-based generation
* Asynchronous frame saving
* VRAM-conscious optimization

---

## 🧠 Technical Pipeline

### Step 1: Prompt Encoding

OpenCLIP converts text prompts into semantic embeddings.

```python
text_embedding = clip_model.encode_text(tokens)
```

### Step 2: CLIP Latent Optimization

StyleGAN3 latent vectors are optimized to maximize prompt similarity.

```python
loss = clip_loss + regularization_loss
```

### Step 3: Audio Feature Extraction

Using Librosa:

```python
onset_env
rms
spectral_centroid
mfcc
chroma
tempo
```

### Step 4: Latent Modulation

Audio-derived energy controls:

* Latent perturbation
* Transition speed
* Color modulation

### Step 5: Video Synthesis

StyleGAN3 generates video frames which are assembled using FFmpeg.

---

##  Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/CLIP-StyleGAN3-Audio-Reactive-Visual-Synthesis.git

cd CLIP-StyleGAN3-Audio-Reactive-Visual-Synthesis
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Required Models

Download StyleGAN3 FFHQ weights from NVIDIA:

https://github.com/NVlabs/stylegan3

Place:

```text
stylegan3-r-ffhq-1024x1024.pkl
```

inside the project root directory.

---

##  Usage

### Windows

```powershell
python music_visualizer_pro.py ^
  --network stylegan3-r-ffhq-1024x1024.pkl ^
  --audio track.mp3 ^
  --text "dark gothic vampire, pale skin, red lighting" ^
  --num-faces 6 ^
  --clip-steps 150 ^
  --strength 4.0 ^
  --duration 30 ^
  --out vampire_output.mp4
```

### Linux / macOS

```bash
python music_visualizer_pro.py \
  --network stylegan3-r-ffhq-1024x1024.pkl \
  --audio track.mp3 \
  --text "dark gothic vampire, pale skin, red lighting" \
  --num-faces 6 \
  --clip-steps 150 \
  --strength 4.0 \
  --duration 30 \
  --out vampire_output.mp4
```

---

##  Repository Structure

```text
CLIP-StyleGAN3-Audio-Reactive-Visual-Synthesis
│
├── music_visualizer_pro.py
├── legacy.py
├── requirements.txt
├── README.md
│
├── dnnlib/
├── torch_utils/
│
├── screenshots/
│   ├── vampire.png
│   └── happyface.png
│
├── sample_outputs/
│   ├── vampire_postmalone.mp4
│   └── happyface_rahat.mp4
│
└── LICENSE
```

---

##  Skills Demonstrated

* Deep Learning
* Generative AI
* StyleGAN3
* OpenCLIP
* Computer Vision
* Audio Signal Processing
* PyTorch
* Multimodal Learning
* GPU Optimization
* Video Processing

---

## 👥 Contributors

* Krishna Garg
* Ayush Tiwari
* Parth Agarwal

---

##  Acknowledgements

* NVIDIA StyleGAN3
* OpenCLIP
* Librosa
* PyTorch

---

##  Project Motivation

This project started as an attempt to make generative models respond meaningfully to both language and music.

The challenge was not only generating realistic images, but ensuring that visual behavior remained coherent as audio tempo, frequency content, and prompt semantics changed over time.

The final system demonstrates how multimodal signals can be fused to create synchronized, prompt-driven visual experiences.
