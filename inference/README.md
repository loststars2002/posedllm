---
library_name: transformers
tags:
  - posedllm
  - 3d-human-pose
  - diffusion-language-model
license: apache-2.0
---

# PoseDLLM

PoseDLLM code for text and image conditioned 3D human pose tasks. Download the model weights from [Hugging Face](https://huggingface.co/GuoruiSong/posedllm-inference).

## Requirements

- Python 3.12
- NVIDIA GPU with at least 40 GB of memory
- CUDA-enabled PyTorch 2.6 or newer

Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Text to pose

```bash
python infer.py generate \
  --text "A person stands upright with both arms extended horizontally." \
  --output pose.json
```

The output contains 72 SMPL axis-angle values in radians.

## Tasks

`infer.py` provides these tasks:

- `generate` — generate a pose from text
- `fix-smpl` — edit a pose from text and an input pose
- `part-smpl` — edit selected body parts in a pose
- `estimate` — estimate a pose from an image
- `fix-image` — edit a pose using an image and text
- `human-image` — follow an instruction about a person in an image
- `part-image` — edit selected body parts using an image
- `caption` — describe a pose
- `difference` — describe the difference between two poses

Run `python infer.py --help` for command options. Pose inputs are JSON arrays containing 72 values. Image tasks accept a local image file. The `--mode` option accepts `fast` or `remask`.

## Files

`combined.safetensors` contains the model weights. The remaining files provide the model configuration, tokenizer, image encoder configuration, and inference implementation.

## Citation

```bibtex
@inproceedings{song2027posedllm,
  title={Bridging Semantic Reasoning and Geometric Refinement with Diffusion Language Models for Multimodal 3D Human Pose},
  author={Song, Guorui and Wang, Guocun and Tang, Runqing and others},
  booktitle={International Conference on Learning Representations},
  year={2027}
}
```
