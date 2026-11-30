# Datasets

We provide links to download the raw datasets in our paper (the **Data Availability** section), and we share our preprocessed python scripts in the `./scripts/preprocess/` folder. Before processing data, we need to put the downloaded compressed file into `./datasets/` and uncompress it (**change the folder's name if required**). You can also process the data on your own according to the instructions given by <a href="https://github.com/OFA-Sys/OFA#image-processing"> OFA </a>. There are several useful notes below. Additionally, for convenience, we also provide some preprocessed data for fine-tuning and evaluation. However, for restricted datasets such as MIMIC-CXR, please follow our processing codes to handle them by yourselves.

## Pre-processed Downstream Datasets (tsv files)
- **VQA:** <a href="https://www.dropbox.com/scl/fo/14m2f6spes8uiii2283q4/APxHP_cE7EW1ezWLb1ZlGgU?rlkey=zo4tfabbyj1ychiq7xf0lv9ft&st=4zon9c7d&dl=0"> PathVQA </a>, <a href="https://www.dropbox.com/scl/fo/19ld9c6l43v1jwk765hlk/ADU2no3WA4Br4M5NH0INBos?rlkey=ksi5ftbhrotac2xfs1j4d73dw&st=i3jinona&dl=0"> SLAKE </a>, <a href="https://www.dropbox.com/scl/fo/sbx4rtzhq3svqx478rc4q/AIvU0Swu7lmS-FDWN3JeXjw?rlkey=xwglcec0141evvrqmv7o7rpv5&st=zuystjs3&dl=0"> VQA-RAD </a>
- **Image Captioning:** <a href="https://www.dropbox.com/scl/fo/q2dbzo0asa2ntuur31pcm/AF6IzLj67vILCN_SQ-eFtpc?rlkey=1poxl0hxmcc3ax2nd9ke6bpid&st=vczdse9h&dl=0"> IU X-Ray </a>, <a href="https://www.dropbox.com/scl/fo/zug0ebho6a1b7wqxwzvv5/AIImsIPzug9DBJynGsE9mm4?rlkey=uo0t9pt8pc75i2sx65ikj99jf&st=66ckzjsf&dl=0"> Peir Gross </a>
- **Image Classification:** <a href="https://www.dropbox.com/scl/fo/ic2a0x1gwjuldy8opnqa6/ADPBixRESC112vkMN67Kw_k?rlkey=jv5qnc897qx7yx1md1c06ib2a&st=3ywo7fzx&dl=0"> MedMNIST (224*224) </a>
- **Conversation Summarization:** <a href="https://www.dropbox.com/scl/fo/7qlt4sc5kt1au3s9kh71u/AENbPhZdu-QjTRXroc0iBY0?rlkey=ux8ll92n1nw9oiaicqaotub8x&st=1yf5v7j0&dl=0"> HealthcareMagic </a>, <a href="https://www.dropbox.com/t/loMjdszN4GNbEZYT"> MeQSum </a>
- **Text Understanding:** <a href="https://www.dropbox.com/scl/fi/5famdp91kjyw9r6ium112/trec.zip?rlkey=73lydsn0dssww0z12yuo6ysx5&st=5ktllpd7&dl=0"> TREC'22 (clinical trial matching) </a>
<br></br>

## Data Preparation Notes
- VQA-RAD: put the `VQA_RAD Dataset Public.json` and the images (`VQA_RAD Image Folder`) of the [release](https://osf.io/89kps/) in `datasets/data_RAD/` and `datasets/data_RAD/images/`, then run `python vqa_rad.py` in `scripts/preprocess/finetuning/`. It writes `train.tsv`, `val.tsv` (held out from the train split), `test.tsv` and `trainval_ans2label.pkl` to `datasets/finetuning/vqa-rad/`.
- For preprocessing the `MedMNIST` dataset, the following steps are employed: First, the `.npy` files are converted to `.png` images using the command `python medmnist.py --mode 0`. Subsequently, these `.png` images are converted into a `.tsv` file using the command `--mode 1`.
- For pretraining, we provide sample codes for preprocessing image infilling, text-only, captioning, and vqa, respectively. You can process any data you want via following the logic, and remember to concatenate captioning and vqa datasets as `vision_language.tsv`. Shuffling is a good choice for pretraining, e.g., `shuf -o your_file.tsv your_file.tsv`. Pretraining reads four files in `datasets/pretraining/`: `vision_language.tsv`, `text.tsv`, `image.tsv` and `detection.tsv`.

## Candidate Answer Files (`*.pkl`)
Closed-set tasks (VQA, image classification) constrain the output to a list of candidate answers given by a
pickled Python dictionary that maps each answer string to an id: `{answer: id}`, e.g. `{'yes': 0, 'no': 1}`
(VQA-RAD) or `{'malignant': '0', 'normal, benign': '1'}` (BreastMNIST). Only the keys are used (they become the
constraint trie in training and inference), so the ids can be integers or strings and just need to be unique. Each dataset has
its own file, passed as `ans2label_file` in the scripts (e.g. `datasets/finetuning/vqa-rad/trainval_ans2label.pkl`,
`datasets/finetuning/MedMNIST/bloodmnist_class2label.pkl`).

The keys must be exactly the answer strings of the tsv files (the class names for classification, not the label
indices). For your own dataset, build the file from the answers of the training and validation splits, e.g. for a
classification tsv with the class name in the third column:

```python
import pickle

answers = []
for split in ("train", "val"):
    for line in open(f"my_dataset_{split}.tsv", encoding="utf-8"):
        name = line.rstrip("\n").split("\t")[2]
        if name not in answers:
            answers.append(name)
pickle.dump({name: i for i, name in enumerate(answers)}, open("my_dataset_class2label.pkl", "wb"))
```

## CIDEr Document Frequencies (`word_freq/*.p`)
Caption validation (`--eval-cider-cached-tokens`) uses pre-computed CIDEr-D document frequencies. Build them for a
new dataset with `scripts/caption/build_cider_df.py` and pass the file to `--eval-cider-cached-tokens`. Build
it from the training captions only, so that test captions do not influence validation (as for COCO's
`coco-train-words.p`):

```bash
cd scripts/caption
python build_cider_df.py --tsv ../../datasets/finetuning/my_dataset/train.tsv \
    --out ../../datasets/finetuning/word_freq/my-dataset-words.p
```

## Negative Samples for Pretraining (`--neg-sample-dir`)
Pretraining (`unify_task`) samples negative captions and answers for the image-text matching and answer
verification objectives from three files: `type2ans.json`, `object.txt` and `all_captions.txt`. They are the
`negative_sample/` folder of OFA's example pretraining data
([pretrain_data_examples.zip](https://ofa-beijing.oss-cn-beijing.aliyuncs.com/datasets/pretrain_data/pretrain_data_examples.zip));
extract it and pass the folder with `--neg-sample-dir`.

These files are not needed for evaluation: `evaluate.py` evaluates a pretrained checkpoint zero-shot on the task
given with `--task` (VQA, visual grounding or visual entailment), as with `--zero-shot`.
