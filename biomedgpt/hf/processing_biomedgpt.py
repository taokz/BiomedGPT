"""Processor: images + task prompts -> model inputs; generated ids -> answers / boxes (Florence-2 style API).

    processor = BiomedGPTProcessor.from_pretrained("checkpoints/biomedgpt-base-vqa-rad")  # prompt_type/add_object
    inputs = processor(images=img, text="<VQA> is there a fracture?", objects=["chest"])   # from the converted config
    plen = inputs["decoder_input_ids"].shape[1] - 1       # forced decoder prompt (prompt_type src / prev_output)
    out = model.generate(**inputs, num_beams=1, max_new_tokens=40,
                         prefix_allowed_tokens_fn=processor.constraint_fn(answers, plen))
    processor.post_process_generation(out, task="<VQA>", prefix_len=plen)   # -> {"<VQA>": "no"}
Batches of ragged decoder prompts are LEFT-padded (with decoder_attention_mask), so `plen` is the same for every row.

Task tokens (Florence-2 convention) map to the verbatim BiomedGPT prompts in biomedgpt/data/tasks.py:
  <VQA> q  | <CAPTION> | <CLASSIFY> | <SUMMARIZE> text | <NLI> premise ||| hypothesis | <GROUND> text | <DETECT>
  <VE> caption ||| hypothesis | <OCR> | <REGION_CAPTION> x0,y0,x1,y1 | <INSTRUCT> text
Plain text without a task token is used as the prompt verbatim.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import torch
import transformers
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin

from biomedgpt.constraints import CandidateSet
from biomedgpt.processing import Tokenizer as CoreTokenizer
from biomedgpt.processing import collate_tokens
from biomedgpt.schema import Record
from biomedgpt.tasks import TASKS, Encoding

TASK_TOKENS = {
    "<VQA>": "vqa", "<CAPTION>": "caption", "<CLASSIFY>": "image_classification", "<SUMMARIZE>": "summarization",
    "<NLI>": "nli", "<GROUND>": "grounding", "<DETECT>": "detection", "<VE>": "visual_entailment", "<OCR>": "ocr",
    "<REGION_CAPTION>": "region_caption", "<INSTRUCT>": "instruction", "<TEXT_QA>": "text_qa",
}
POST_PROCESSING = {"grounding": "boxes", "detection": "boxes_with_labels", "region_caption": "pure_text"}


class BiomedGPTProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    if int(transformers.__version__.split(".")[0]) < 5:  # transformers >= 5 resolves it through AutoImageProcessor
        image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, image_processor=None, tokenizer=None, max_src_length: int = 128, max_tgt_length: int = 30,
                 prompt_type: str = "none", add_object: bool = False, max_object_length: int = 30, **kwargs):
        super().__init__(image_processor, tokenizer, **kwargs)
        self.max_src_length, self.max_tgt_length = max_src_length, max_tgt_length
        self.prompt_type, self.add_object, self.max_object_length = prompt_type, add_object, max_object_length
        self._core_tok = CoreTokenizer(tokenizer.vocab_file, tokenizer.merges_file) if getattr(
            tokenizer, "vocab_file", None) else CoreTokenizer()
        self.enc = Encoding(self._core_tok, patch_image_size=image_processor.patch_image_size,
                            max_src_length=max_src_length, max_tgt_length=max_tgt_length,
                            imagenet_default_mean_and_std=image_processor.imagenet_default_mean_and_std,
                            prompt_type=prompt_type, add_object=add_object, max_object_length=max_object_length)

    # -- prompts -------------------------------------------------------------------------------------------------------
    @staticmethod
    def parse(text: str) -> tuple[Optional[str], str]:
        """'<VQA> is there ...' -> ('vqa', 'is there ...'); plain text -> (None, text)."""
        m = re.match(r"^\s*(<[A-Z_]+>)\s*(.*)$", text or "", re.S)
        if m and m.group(1) in TASK_TOKENS:
            return TASK_TOKENS[m.group(1)], m.group(2)
        return None, text or ""

    def record(self, task: Optional[str], text: str, image: Optional[Image.Image], objects=None,
               boxes=None) -> Record:
        text2 = None
        if "|||" in text:
            text, text2 = (s.strip() for s in text.split("|||", 1))
        if task == "region_caption" and boxes is None:
            boxes = [[float(c) for c in text.split(",")]]
        return Record(id="0", task=task or "raw", image=image, text=text, text2=text2, objects=list(objects or []),
                      boxes=list(boxes or []))

    def __call__(self, images=None, text=None, objects=None, boxes=None, return_tensors="pt", padding=True,
                 **kwargs) -> BatchFeature:
        texts = [text] if isinstance(text, str) or text is None else list(text)
        if images is not None and isinstance(images, (Image.Image,)):
            images = [images]
        if images is None:
            images = [None] * len(texts)
        if len(texts) == 1 and len(images) > 1:
            texts = texts * len(images)
        sources, prefixes, examples = [], [], []
        for i, (t, im) in enumerate(zip(texts, images)):
            task, body = self.parse(t or "")
            per_sample = isinstance(objects, list) and objects and isinstance(objects[0], list)
            objs = objects[i] if per_sample else objects
            if task is None:  # raw prompt: ' text' as given
                ids = self._core_tok.encode(body if body.startswith(" ") else " " + body)
                sources.append([self._core_tok.bos_id] + ids + [self._core_tok.eos_id])
                prefixes.append([])
                examples.append(None)
                continue
            rec = self.record(task, body, im, objs, boxes)
            ex = TASKS[task].encode(rec, self.enc, train=False)
            sources.append(ex.source)
            prefixes.append(ex.prefix)
            examples.append(ex)
        pad = self._core_tok.pad_id
        data: dict[str, Any] = {"input_ids": collate_tokens(sources, pad)}
        data["attention_mask"] = data["input_ids"].ne(pad).long()
        real = [im for im in images if im is not None]
        if real:
            feats = self.image_processor(real)
            shape = feats["patch_images"].shape[1:]
            imgs, masks, j = [], [], 0
            for im in images:
                if im is None:
                    imgs.append(torch.zeros(shape))
                    masks.append(False)
                else:
                    imgs.append(feats["patch_images"][j])
                    masks.append(True)
                    j += 1
            data["patch_images"] = torch.stack(imgs)
            data["patch_masks"] = torch.tensor(masks)
        if any(prefixes):  # decoder prompt (prompt_type src / prev_output): force it through decoder_input_ids.
            # LEFT-padded, with decoder_attention_mask: generate() appends after the longest prompt, and the decoder
            # derives contiguous positions from the mask, so every sample decodes exactly as it would alone.
            seqs = [[self._core_tok.bos_id] + p for p in prefixes]
            width = max(len(s) for s in seqs)
            data["decoder_input_ids"] = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], dtype=torch.long)
            data["decoder_attention_mask"] = data["decoder_input_ids"].ne(pad).long()
        self._last_examples = examples
        return BatchFeature(data=data, tensor_type=None)

    # -- constraints ---------------------------------------------------------------------------------------------------
    def candidate_set(self, answers: list[str]) -> CandidateSet:
        return CandidateSet(answers, self._core_tok)

    def constraint_fn(self, answers, prefix_len: int | torch.Tensor = 0):
        """`prefix_allowed_tokens_fn` for transformers `generate`: Trie constraint over `answers` starting after
        the forced decoder prompt (prefix_len tokens, excluding bos; int or per-batch tensor)."""
        cands = answers if isinstance(answers, CandidateSet) else self.candidate_set(list(answers))
        bos, eos = self._core_tok.bos_id, self._core_tok.eos_id

        def fn(batch_id: int, input_ids: torch.Tensor) -> list[int]:
            plen = int(prefix_len[batch_id]) if torch.is_tensor(prefix_len) else int(prefix_len)
            ids = input_ids.tolist()
            if len(ids) <= plen:  # still inside the forced prompt
                return list(range(len(self._core_tok)))
            allowed = cands.allowed_next([bos] + ids[plen + 1:])
            return allowed if allowed else [eos]

        return fn

    # -- post-processing -----------------------------------------------------------------------------------------------
    def post_process_generation(self, generated_ids, task: Optional[str] = None, image_size=None, prefix_len=0,
                                skip_special_tokens: bool = True):
        """generated_ids (B, L) incl. bos and any forced decoder prompt -> list of answers (str), boxes
        ([x0,y0,x1,y1] in original pixels) or [(box, label), ...] for detection, wrapped in {task: value} for a
        single sample like Florence-2."""
        task_name = TASK_TOKENS.get(task, task) if task else None
        spec = TASKS.get(task_name) if task_name else None
        ids = generated_ids.tolist() if torch.is_tensor(generated_ids) else list(generated_ids)
        if ids and isinstance(ids[0], int):
            ids = [ids]
        outs = []
        for i, seq in enumerate(ids):
            plen = int(prefix_len[i]) if torch.is_tensor(prefix_len) else int(prefix_len)
            starts_with_prompt = seq and seq[0] in (self._core_tok.bos_id, self._core_tok.pad_id)
            body = seq[1 + plen:] if starts_with_prompt else seq[plen:]  # (left pads + bos + prompt) are plen + 1
            kind = POST_PROCESSING.get(task_name or "", "pure_text")
            if kind == "boxes":
                boxes = self._core_tok.decode_boxes(body, image_size, self.image_processor.patch_image_size)
                outs.append(boxes[0] if boxes else [0.0, 0.0, 0.0, 0.0])
            elif kind == "boxes_with_labels":
                from biomedgpt.schema import Example

                ex = Example(id="0", task="detection", source=[], prev_output=[], target=[],
                             meta={"image_size": image_size})
                outs.append(spec.decode(body, ex, self.enc))
            else:
                text = self._core_tok.decode(body, skip_special=skip_special_tokens).strip()
                if spec is not None and task_name in ("caption",):
                    from biomedgpt.tasks import strip_punctuation

                    text = strip_punctuation(text)
                outs.append(text)
        if len(outs) == 1 and task:
            return {task: outs[0]}
        return outs
