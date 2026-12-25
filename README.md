<!-- SECOURSES:START -->
<div align="center">

# NVFP4 Quantizer: Convert FLUX Models to NVFP4 for ComfyUI

**A Gradio app that turns full FLUX checkpoints into small, fast NVFP4 or FP8 safetensors files for RTX 50 cards, with presets for quality and speed.**

<a href="https://www.patreon.com/posts/148217625"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="NVFP4 Model Converter Gradio App for FLUX: Windows &amp; Linux"></a>
<a href="https://furkangozukara.com/apps/nvfp4-model-converter-gradio-app-for-flux-windows-linux/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=XDzspWgnzxI"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[NVFP4 Model Converter Gradio App for FLUX: Windows & Linux](https://www.patreon.com/posts/148217625)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer)

NVFP4 is a 4-bit number format that RTX 50 graphics cards run in hardware. This app converts a BF16 FLUX model to it with NVIDIA Model Optimizer and saves a file that ComfyUI loads. Our FLUX SRPO file came out at 6.32 GB.

SECourses wrote the interface and fixed many problems on the way from the optimizer's output to a working ComfyUI model. The Patreon post has the installers for Windows, Linux and cloud GPUs.

## What you get

- NVFP4, mixed NVFP4 and FP8 output
- Four presets, from a quick test to best quality
- Automatic conversion to safetensors after quantizing
- A second tab for language models
- Tools to inspect a model and repair its metadata

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=XDzspWgnzxI"><img src="https://img.youtube.com/vi/XDzspWgnzxI/maxresdefault.jpg" width="100%" alt="Which FLUX Dev Model Format Is Fastest? GGUF, FP8 Scaled, NVFP4 and BF16 Tested in ComfyUI"></a><br><a href="https://www.youtube.com/watch?v=XDzspWgnzxI"><b>Which FLUX Dev Model Format Is Fastest? GGUF, FP8 Scaled, NVFP4 and BF16 Tested in ComfyUI</b></a><br><a href="https://furkangozukara.com/videos/stop-using-gguf-for-flux-dev-fp8-scaled-and-nvfp4-run-up-to-2x-faster/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=yOj9PYq3XYM"><img src="https://img.youtube.com/vi/yOj9PYq3XYM/maxresdefault.jpg" width="100%" alt="Generate AI Images 2x Faster in ComfyUI and SwarmUI: NVFP4 and CUDA 13 on RTX 50 Explained"></a><br><a href="https://www.youtube.com/watch?v=yOj9PYq3XYM"><b>Generate AI Images 2x Faster in ComfyUI and SwarmUI: NVFP4 and CUDA 13 on RTX 50 Explained</b></a><br><a href="https://furkangozukara.com/videos/make-ai-images-2x-faster-on-rtx-50-gpus-nvfp4-with-cuda-13-in-comfyui/">Chapters, notes and transcript</a></td>
</tr>
</table>

## Diffusion models

The first tab converts image models for ComfyUI and SwarmUI.

| Setting | Choices |
|---|---|
| Model types in the list | FLUX, Stable Diffusion 3 and 3.5, SDXL |
| Formats | NVFP4 (`fp4`), mixed NVFP4 with some layers in FP8 (`fp4_mixed_dev`), FP8 (`fp8`) |
| Methods | `max` and `svdquant` |
| Output | A safetensors file for ComfyUI, written after the conversion |

We have tested and verified FLUX models only. Treat the other entries in the list as experimental.

### Presets

| Preset | Calibration samples | Use it for |
|---|---|---|
| Best Quality | 512 | The final file |
| Balanced | 256 | A good result in less time |
| Fast | 128 | A first look |
| Ultra Fast Test | 64, in FP8 | Checking that the whole chain works |

More samples let the quantizer see more of the model's normal activity before it chooses the scales, so the conversion takes longer.

## Language models

The second tab quantizes text models such as Llama, Mistral, Mixtral, Qwen, Phi and Gemma. It offers NVFP4, AWQ and MLP-only formats and can quantize the KV cache too.

## NVFP4 speed and quality in our tests

We compared formats in ComfyUI with CUDA 13. These are the speed gains of NVFP4 over GGUF Q8:

| Model | NVFP4 faster by |
|---|---|
| Z Image Turbo | 87% |
| FLUX 2 Dev | 100% |
| FLUX 1 Dev | 118% |
| FLUX 1 Kontext Dev | 93% |

The speed has a cost. The quality loss was small on FLUX 2 Dev and Kontext, and easy to see on FLUX 1 Dev. The [format comparison post](https://www.patreon.com/posts/148472710) has the images side by side.

## Files

| File | What it does |
|---|---|
| `nvfp4_quantizer.py` | Starts the Gradio app. Options: `--listen`, `--port`, `--share`, `--headless` |
| `nvfp4_quantizer_gui/` | The tabs, presets and help text of the app |
| `convert_mto_to_safetensors.py` | Turns a Model Optimizer checkpoint into a safetensors file |
| `fix_quantization_metadata.py` | Repairs the quantization metadata of a converted file |
| `inspect_model.py` | Shows what is inside a model file |

## 📖 Guides on furkangozukara.com

- [NVFP4 Model Converter Gradio App for FLUX: Windows & Linux](https://furkangozukara.com/apps/nvfp4-model-converter-gradio-app-for-flux-windows-linux/): NVFP4 Model Converter app quantizes FLUX models to NVFP4, which runs 100%+ faster than BF16, FP8 or GGUF; the FLUX SRPO NVFP4 result is only 6.32 GB.
- [CUDA Out of Memory in ComfyUI: Fixes by Error Text and Stage](https://furkangozukara.com/guides/fix-cuda-out-of-memory-comfyui-swarmui/): CUDA out of memory in ComfyUI or SwarmUI? Match the error and failing node to its fix, see why --lowvram stopped helping, and what lower VRAM cost in 3 tests.
- [RTX 5090 vs 4090 vs 3090 Ti: Measured AI Speeds for Video, Image, Training and Speech](https://furkangozukara.com/guides/gpu-benchmarks-rtx-5090-4090-3090-ai-speeds/): RTX 5090 AI benchmark from real tutorial runs: Wan 2.1, FLUX, LoRA training, Whisper and TTS speeds on RTX 5090, 4090, 3090 Ti, 3060 and cloud GPUs.
- [AI Image Generation and Editing Apps](https://furkangozukara.com/topics/ai-image/): Text-to-image and image editing apps and guides: Qwen Image, FLUX, HiDream, SANA, Forge, Automatic1111, InstantID, IC-Light, background removal and more.

## 🧩 Related SECourses apps and posts

- **[BF16 vs GGUF Q8 vs FP8 Scaled vs NVFP4: Quality and Speed Comparison](https://www.patreon.com/posts/148472710)**: BF16, GGUF Q8, FP8 Scaled and NVFP4 precisions compared for speed and quality in ComfyUI with CUDA 13; NVFP4 ran 87% faster than GGUF Q8 on Z Image Turbo. ([guide](https://furkangozukara.com/apps/bf16-vs-gguf-q8-vs-fp8-scaled-vs-nvfp4-quality-and-speed-comparison/))
- **[NVFP4 With CUDA 13 Tutorial: 100%+ Speed Gain & Quality Comparison](https://www.patreon.com/posts/147993041)**: NVFP4 models run over 100% faster in ComfyUI and SwarmUI with CUDA 13; this full tutorial compares NVFP4 quality on FLUX 2, Z Image Turbo and FLUX 1 in grids. ([guide](https://furkangozukara.com/apps/nvfp4-with-cuda-13-tutorial-100-speed-gain-quality-comparison/))
- **[Musubi Tuner App: 1-Click LoRA & Fine-Tune Training With 435 Presets](https://www.patreon.com/posts/137551634)**: SECourses Musubi Tuner trains LoRAs and full fine-tunes of Qwen Image, Wan 2.2, FLUX 2, Z Image and LTX 2.3 on Windows or cloud GPUs with 435 ready presets. ([guide](https://furkangozukara.com/apps/musubi-tuner-app-1-click-lora-fine-tune-training-with-435-presets/))
- **[ComfyUI Auto Installer: 1-Click Windows, Linux & Cloud With Presets](https://www.patreon.com/posts/105023709)**: ComfyUI auto installer that sets up Sage Attention, Triton, xFormers and Flash Attention in one click, with ready presets for image, video and lip sync models. ([guide](https://furkangozukara.com/apps/comfyui-auto-installer-1-click-windows-linux-cloud-with-presets/))

## ❓ Questions and answers

**Where is the NVFP4 converter installer?**

It is attached to the [NVFP4 Model Converter post on Patreon](https://www.patreon.com/posts/148217625), with scripts for Windows, Linux, RunPod, SimplePod and Massed Compute.

**How much VRAM do I need to convert FLUX to NVFP4?**

A 48 GB GPU. If yours is smaller, run the conversion once on a rented cloud GPU and download the result.

**Is NVFP4 better than GGUF or FP8?**

It is faster on RTX 50 cards, and GGUF Q8 or FP8 Scaled stay closer to the original image. Our [comparison video](https://www.youtube.com/watch?v=XDzspWgnzxI) tests all of them on four models.

**Can I quantize other models to INT8 or NVFP4?**

Yes, with the Model Quantizer inside [SECourses Musubi Trainer](https://www.patreon.com/posts/137551634). It has presets for Krea 2, Qwen Image, Wan, LTX, Z Image and more.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
