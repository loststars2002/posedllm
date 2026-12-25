# PoseDLLM

[Project website](https://loststars2002.github.io/posedllm/) · [Paper](https://loststars2002.github.io/posedllm/PoseDLLM.pdf) · [Inference code and model weights](https://huggingface.co/GuoruiSong/posedllm-inference)

This repository contains the interactive project page for *PoseDLLM: Bridging Semantic Reasoning and Geometric Refinement with Diffusion Language Models for Multimodal 3D Human Pose*. Inference code and the released checkpoint are available from the Hugging Face repository linked above.

## Run locally

Run `python3 -m http.server 8000` at the repository root and visit http://localhost:8000/. No build step is needed.

## Examples

Drag any 3D pose to rotate its entire row. If the 3D data cannot load, the viewer displays the original images instead. Select a baseline or the ground truth to enlarge it alongside PoseDLLM. The viewer shares one WebGL 2 context and supports software rendering.

The page opens with interactive 3D demos, followed by the task overview, architecture, benchmark comparisons and failure cases. Generation and adjustment each have three interactive comparisons. The 33 panels use 9 input or ground-truth annotations and 24 single-view reconstructions of model predictions using GVHMR and image landmarks. All use the neutral body shape. Depth and hand orientation are approximate.

Estimation, captioning and pose-difference captioning have separate results. All metrics come from the paper. The page loads 3D assets as their rows approach the viewport. See the included Three.js and Inter license files for their respective terms.
