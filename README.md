<!---
Copyright 2022 The OFA-Sys Team. 
Copyright 2023 Kai Zhang @ Lehigh. 
All rights reserved.
This source code is licensed under the Apache 2.0 license found in the LICENSE file in the root directory.
-->

# [Nature Medicine'24] <img src="examples/logo.jpg" alt="logo" width="35">iomedGPT
*A Generalist Vision-Language Foundation Model for Diverse Biomedical Tasks.* [![Arxiv](https://img.shields.io/badge/arXiv-2305.17100-B21A1B)](https://arxiv.org/abs/2305.17100
)

**BiomedGPT** is pre-trained and fine-tuned with multi-modal & multi-task biomedical datasets. Details of used datasets are shown in [datasets.md](datasets.md). If you have any questions, feel free to contact us or post issues. 

- **[2025/07/07]** Released larger-scale checkpoints—up to 5× larger (930M parameters)—including stronger *large* and *xlarge* pre-trained models. [[ckpt](https://www.dropbox.com/sh/cu2r5zkj2r0e6zu/AADZ-KHn-emsICawm9CM4MqVa?dl=0)] [[technical report](https://www.sciencedirect.com/science/article/pii/S1532046425001753)]

## Installation (fairseq, Linux)

1. Clone this repository and navigate to the BiomedGPT folder
```bash
git clone https://github.com/taokz/BiomedGPT
cd BiomedGPT/
```

2. Install required packages
```Shell
conda create --name biomedgpt python=3.10
conda activate biomedgpt
python -m pip install pip==24.0
pip install -r requirements.txt
```
`requirements.txt` pins a tested set of versions (torch 1.13.1, numpy 1.23.5, hydra-core 1.0.7, omegaconf 2.0.6), so no
packages need to be downgraded afterwards. pip 24.1 or later refuses to install omegaconf 2.0.6, hence `pip==24.0`.
For a CPU-only machine, add `--extra-index-url https://download.pytorch.org/whl/cpu` to the last command.

### Quick start without fairseq (Hugging Face `transformers`)

The `biomedgpt` package in this repository runs BiomedGPT in plain PyTorch through the standard `transformers` classes.
It needs no fairseq and no OFA fork, and works with Python 3.10+, `transformers` 4.46+ / 5.x and CPU or GPU.

```bash
pip install "git+https://github.com/taokz/BiomedGPT.git"
# convert once: from the Hugging Face Hub, or from any fairseq checkpoint (.pt) of this repository
python -m biomedgpt.convert --hf PanaceaAI/BiomedGPT-Base-Pretrained --out checkpoints/biomedgpt-base
python -m biomedgpt.convert --fairseq vqa_rad.pt --out checkpoints/biomedgpt-base-vqa-rad --trust-pickle
```

```python
import biomedgpt.hf  # registers BiomedGPT with the transformers Auto* classes
from PIL import Image
from transformers import AutoModelForSeq2SeqLM, AutoProcessor

image = Image.open("example.jpg")
model = AutoModelForSeq2SeqLM.from_pretrained("checkpoints/biomedgpt-base").eval()
processor = AutoProcessor.from_pretrained("checkpoints/biomedgpt-base")
inputs = processor(images=image, text="<VQA> What modality is used to take this image?")
out = model.generate(**inputs, num_beams=1, normalize_scores=False, max_new_tokens=16)
# fine-tuned VQA checkpoints force the question as decoder prompt: pass prefix_len (see the notebook)
processor.post_process_generation(out, task="<VQA>")
```

Examples (free-form and closed-set VQA, captioning, batches): [Colab notebook](https://colab.research.google.com/github/taokz/BiomedGPT/blob/main/examples/biomedgpt_hf_inference.ipynb).

The results match the fairseq code: `tests/test_equivalence.py` compares encoder states, logits and beam-search outputs
with `models/ofa` and `models/sequence_generator.py`, and `tests/test_real_weights.py` does the same with released
weights (`pip install -e ".[test]" && pytest`). Preprocessing follows the original datasets (question normalisation,
prompts, and the resolution the checkpoint was trained at: 384 px for the pretrained checkpoints). The weights of
`PanaceaAI/BiomedGPT-Base-Pretrained` are identical to `biomedgpt_base.pt`.

BiomedGPT uses the OFA encoder-decoder architecture with the NormFormer options of the training scripts
(`--scale-attn --scale-fc --scale-heads`) and its own vocabulary, which is why the OFA classes of the
transformers fork could load its weights. The `biomedgpt` package implements exactly this configuration.

### Image embeddings

```python
from biomedgpt.embeddings import ImageEmbedder, aggregate_slices

embedder = ImageEmbedder(model.core, patch_image_size=384)   # the model loaded above
image_emb = embedder.embed_images([image1, image2])           # (N, 768), L2-normalised
volume_emb = aggregate_slices(embedder.embed_images(slices))  # one vector per 3D volume (median over slices)
```

An image embedding is the final encoder output averaged over the image patches. Use it for image-image retrieval or
as features for a classifier: BiomedGPT was not trained contrastively, so image and text embeddings are not aligned
and their similarity is not meaningful.

## Checkpoints
We provid pretrained checkpoints of BiomedGPT (<a href="https://www.dropbox.com/sh/cu2r5zkj2r0e6zu/AADZ-KHn-emsICawm9CM4MqVa?dl=0">Dropbox</a>), which can be put in the `scripts/` folder for further development. For finetuned checkpoints, please refer to [checkpoints.md](checkpoints.md). 

transformers-compatible weights are accessible through the [collection](https://huggingface.co/collections/PanaceaAI/biomedgpt-v1-66ca7c51e378662e15178be3); convert them with `python -m biomedgpt.convert --hf` (see above).

### Note:
We emphasize that BiomedGPT, including its files, code, and checkpoints, is strictly for academic research purposes. Commercial and clinical uses are strictly prohibited for three key reasons: First, BiomedGPT is based on the OFA framework, which carries a non-commercial license that we have inherited. Second, our model is not licensed for use in healthcare settings. Finally, we have not implemented sufficient security measures, and the current model cannot guarantee the accuracy required for medical diagnoses.


## Implementation
We provide the preprocessing, pretraining, finetuning and inference scripts in the `scripts/` folder. You can follow the directory setting below:

```
BiomedGPT/
├── checkpoints/
├── datasets/
│   ├── pretraining/
│   ├── finetuning/
│   └── ...
├── scripts/
│   ├── preprocess/
│   │   ├── pretraining/
│   │   └── finetuning/
│   ├── pretrain/
│   ├── vqa/
│   └── ...
└── ...
```

## Pretraining
Please follow [datasets.md](datasets.md) to prepare pretraining datasets, which includes 4 TSV files: <code>vision_language.tsv</code>, <code>text.tsv</code>, <code>image.tsv</code> and <code>detection.tsv</code> in the directory of `./datasets/pretraining/`.

<pre>
cd scripts/pretrain
bash pretrain_tiny.sh
</pre>
Feel free to modify the hyperparameters in the bash script for your requirements or ablation study.

### Zero-shot VQA inference using pre-trained checkpoints
Add ```--zero-shot``` argument in the script. Example script: ```/scripts/vqa/evaluate_vqa_rad_zero_shot.sh```.

**Warning:** The current implementation is not yet designed for chatbot or copilot applications, as its primary focus is on learning general representations in medicine that can be transferred to downstream tasks, as outlined in our paper. Large-scale training and instruction tuning for improving robust conversational abilities are still in progress.

## Downstreams
We provide the run scripts of fine-tuning and inference. There will be log files during execution. Before fine-tuning or inference, please refer to 
<details>
    <summary><b>Visual Question Answering</b></summary>
<pre>
cd scripts/vqa
# for fine-tuning
bash train_vqa_rad_beam_scale.sh
# for inference using fine-tuned weights
bash evaluate_vqa_rad_beam_scale.sh
# for zero-shot inference using instruction-tuned weights
bash evaluate_vqa_rad_unconstrained.sh
</pre>
</details>
<details>
    <summary><b>Image Captioning</b></summary>
<pre>
cd scripts/caption
# for fine-tuning
bash train_peir_gross.sh
# for inference
bash evaluate_peir_gross.sh
</pre>
</details>
<details>
    <summary><b>Text Summarization</b></summary>
<pre>
cd scripts/text_sum
# for fine-tuning
bash train_meqsum.sh
# for inference
bash evaluate_meqsum.sh
</pre>
</details>
<details>
    <summary><b>Natural Language Inference</b></summary>
<pre>
cd scripts/mednli
# for fine-tuning
bash train_mednli.sh
# for inference
bash evaluate_mednli.sh
</pre>
</details>
<details>
    <summary><b>Image Classification</b></summary>
<pre>
cd scripts/image_cls
# for fine-tuning: I provide a template, please set different hyparameters for each dataset in MedMNIST if required.
bash train_medmnist.sh 
# for inference: a template
bash evaluate_medmnist.sh
</pre>
</details>

<br></br>

# Related Codebase
* [OFA](https://github.com/OFA-Sys/OFA)
* [Fairseq](https://github.com/pytorch/fairseq)
* [taming-transformers](https://github.com/CompVis/taming-transformers)
* [self-critical.pytorch](https://github.com/ruotianluo/self-critical.pytorch)
<br></br>


# Citation
If you use BiomedGPT model or our code for publications, please cite 🤗: 
```
@article{zhang2024generalist,
  title={A generalist vision--language foundation model for diverse biomedical tasks},
  author={Zhang, Kai and Zhou, Rong and Adhikarla, Eashan and Yan, Zhiling and Liu, Yixin and Yu, Jun and Liu, Zhengliang and Chen, Xun and Davison, Brian D and Ren, Hui and others},
  journal={Nature Medicine},
  volume={30},
  number={11},
  pages={3129--3141},
  year={2024},
  publisher={Nature Publishing Group US New York},
  doi={10.1038/s41591-024-03185-2}
}

@article{peng2025scaling,
  title={Scaling Up Biomedical Vision-Language Models: Fine-Tuning, Instruction Tuning, and Multi-Modal Learning},
  author={Peng, Cheng and Zhang, Kai and Lyu, Mengxian and Liu, Hongfang and Sun, Lichao and Wu, Yonghui},
  journal={Journal of Biomedical Informatics},
  volume={171},
  pages={104946},
  year={2025},
  publisher={Elsevier},
  doi={10.1016/j.jbi.2025.104946}
}
```
<br></br>
