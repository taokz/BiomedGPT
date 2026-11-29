"""Beam search for BiomedGPT, numerically equivalent to the fairseq SequenceGenerator used by the original code
(BiomedGPT/models/sequence_generator.py + fairseq/search.py BeamSearch).

The functions below are attached to `biomedgpt.model.BiomedGPT` as methods (end of model.py); they live here only
to keep model.py focused on the network. `model.generate(...)` is the public entry point.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor


@torch.no_grad()
def generate(self, src_tokens: Tensor, patch_images: Optional[Tensor] = None, patch_masks: Optional[Tensor] = None,
             patch_images_2: Optional[Tensor] = None, beam_size: int = 1, max_len: int = 200, min_len: int = 1,
             len_penalty: float = 1.0, normalize_scores: bool = True, temperature: float = 1.0,
             no_repeat_ngram_size: int = 0, unk_penalty: float = 0.0, prefix_tokens: Optional[Tensor] = None,
             allowed_tokens_fn: Optional[Callable[[list[int]], list[int]]] = None,
             constrain_after_softmax: bool = False,
             constraint_range: Optional[tuple[int, int]] = None, gen_code: bool = False,
             return_scores: bool = False, use_cache: bool = True):
    """Beam search equivalent to the fairseq SequenceGenerator used by BiomedGPT (models/sequence_generator.py).

    prefix_tokens (B, P): force the first P generated tokens (right-padded with pad_token_id; e.g. the VQA decoder
        prompt without bos). transformers-style decoder_input_ids (left-padded, starting with bos) are accepted too.
        allowed_tokens_fn(prefix) -> allowed next ids, prefix = [bos] + tokens after the forced prefix;
        applied to the logits before log-softmax (Trie constraint, utils/trie.py) unless constrain_after_softmax
        (zero-shot mode).
    constraint_range (start, end): only ids 0-3 and [start, end) may be produced. gen_code: emit <code_i> tokens.
    use_cache=False recomputes the whole prefix at every step (benchmark baseline; same results).
    Returns a list (len B) of lists of (tokens, score) sorted by score, best first (tokens exclude bos, include eos).
    """
    cfg, device = self.cfg, src_tokens.device
    bos, pad, eos, unk = cfg.bos_token_id, cfg.pad_token_id, cfg.eos_token_id, cfg.unk_token_id
    if prefix_tokens is not None and bool(prefix_tokens[:, 0].eq(pad).any() | prefix_tokens[:, 0].eq(bos).any()):
        # accept transformers-style decoder_input_ids: LEFT-padded and/or starting with bos -> fairseq prefix format
        # (right-padded, bos excluded)
        rows = []
        for row in prefix_tokens:
            toks = row[row.ne(pad)]
            toks = toks[1:] if toks.numel() and toks[0] == bos else toks
            rows.append(torch.cat([toks, row.new_full((row.numel() - toks.numel(),), pad)]))
        prefix_tokens = torch.stack(rows)
    bsz, beam, V = src_tokens.size(0), beam_size, cfg.vocab_size
    enc = self.encoder(src_tokens, patch_images, patch_masks, patch_images_2)
    enc = enc.index_select(torch.arange(bsz, device=device).repeat_interleave(beam))
    code_masks = torch.full((bsz * beam,), gen_code, dtype=torch.bool, device=device) if gen_code else None
    cache = self.new_cache() if use_cache else None

    scores = torch.zeros(bsz * beam, max_len + 1, device=device)
    tokens = torch.full((bsz * beam, max_len + 2), pad, dtype=torch.long, device=device)
    tokens[:, 0] = bos
    finalized: list[list] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    num_remaining = bsz
    cand_size = 2 * beam
    bbsz_offsets = (torch.arange(bsz, device=device) * beam).unsqueeze(1)
    cand_offsets = torch.arange(cand_size, device=device)
    cands_to_ignore = torch.zeros(bsz, beam, dtype=torch.bool, device=device)
    orig_batch_idxs = torch.arange(bsz, device=device)  # original sentence index of each current batch row
    reorder_state = None
    batch_idxs = None

    for step in range(max_len + 1):
        if reorder_state is not None:
            if batch_idxs is not None:
                corr = batch_idxs - torch.arange(batch_idxs.numel(), device=device)
                reorder_state.view(-1, beam).add_(corr.unsqueeze(-1) * beam)
            if cache is not None:
                self.reorder_cache(cache, reorder_state)
            enc = enc.index_select(reorder_state)
            if code_masks is not None:
                code_masks = code_masks[reorder_state]
        logits = self.decoder(tokens[:, : step + 1], enc, code_masks, cache)[:, -1, :].float() / temperature
        logits = self._apply_constraints(logits, tokens[:, : step + 1], prefix_tokens, beam, allowed_tokens_fn,
                                         constraint_range, before=True, after_softmax=constrain_after_softmax,
                                         orig_batch_idxs=orig_batch_idxs)
        lprobs = F.log_softmax(logits, dim=-1)
        lprobs = self._apply_constraints(lprobs, tokens[:, : step + 1], prefix_tokens, beam, allowed_tokens_fn,
                                         constraint_range, before=False, after_softmax=constrain_after_softmax,
                                         orig_batch_idxs=orig_batch_idxs)
        if prefix_tokens is not None and step < prefix_tokens.size(1) and step < max_len:
            lprobs, tokens, scores = self._prefix_step(step, lprobs, scores, tokens, prefix_tokens, beam)
        elif step < min_len:
            lprobs[:, eos] = -math.inf
        lprobs[lprobs != lprobs] = -math.inf
        lprobs[:, pad] = -math.inf
        lprobs[:, unk] -= unk_penalty
        if gen_code and step < max_len:
            lprobs[:, :4] = -math.inf
        if step >= max_len:  # length limit: only eos may be produced
            lprobs[:, :eos] = -math.inf
            lprobs[:, eos + 1:] = -math.inf
            # a constraint that never allows eos would leave every hypothesis at -inf (the original asserts here);
            # force eos with log-prob 0 instead so generation always terminates.
            lprobs[:, eos] = lprobs[:, eos].masked_fill(torch.isinf(lprobs[:, eos]), 0.0)
        if no_repeat_ngram_size > 0:
            lprobs = _block_ngrams(tokens, lprobs, step, no_repeat_ngram_size)

        # beam step (fairseq.search.BeamSearch.step)
        lp = lprobs.view(bsz, -1, V)
        if step == 0:
            lp = lp[:, ::beam, :].contiguous()
        else:
            lp = lp + scores.view(bsz, beam, -1)[:, :, step - 1].unsqueeze(-1)
        top = torch.topk(lp.view(bsz, -1), k=min(cand_size, lp.view(bsz, -1).size(1) - 1))
        cand_scores, cand_indices = top.values, top.indices
        cand_beams = torch.div(cand_indices, V, rounding_mode="floor")
        cand_indices = cand_indices.fmod(V)
        cand_bbsz_idx = cand_beams.add(bbsz_offsets)

        eos_mask = cand_indices.eq(eos) & cand_scores.ne(-math.inf)
        eos_mask[:, :beam][cands_to_ignore] = False
        finalized_sents: list = []
        eos_bbsz_idx = torch.masked_select(cand_bbsz_idx[:, :beam], mask=eos_mask[:, :beam])
        if eos_bbsz_idx.numel() > 0:
            eos_scores = torch.masked_select(cand_scores[:, :beam], mask=eos_mask[:, :beam])
            finalized_sents = self._finalize(step, eos_bbsz_idx, eos_scores, tokens, scores, finalized, finished,
                                             beam, max_len, len_penalty, normalize_scores)
            num_remaining -= len(finalized_sents)
        if num_remaining == 0:
            break
        if step >= max_len:
            # Only reachable when a sentence has no finite beam left (constraints allowed fewer than `beam`
            # hypotheses): the original asserts here. Keep what was finalised; a sentence with nothing finalised gets
            # its current (-inf) beams so the caller always receives `beam` hypotheses per sentence.
            for b in range(bsz):
                sent = int(orig_batch_idxs[b])
                if finished[sent]:
                    continue
                if not finalized[sent]:
                    for row in range(b * beam, (b + 1) * beam):
                        toks = torch.cat([tokens[row, 1: step + 1], tokens.new_tensor([eos])])
                        finalized[sent].append((toks, -math.inf))
                finished[sent] = True
            break

        if len(finalized_sents) > 0:  # drop finished sentences from the batch
            new_bsz = bsz - len(finalized_sents)
            batch_mask = torch.ones(bsz, dtype=torch.bool, device=device)
            batch_mask[finalized_sents] = False
            batch_idxs = torch.arange(bsz, device=device).masked_select(batch_mask)
            eos_mask, cand_beams, cand_bbsz_idx = eos_mask[batch_idxs], cand_beams[batch_idxs], None
            bbsz_offsets.resize_(new_bsz, 1)
            cand_bbsz_idx = cand_beams.add(bbsz_offsets)
            cand_scores, cand_indices = cand_scores[batch_idxs], cand_indices[batch_idxs]
            if prefix_tokens is not None:
                prefix_tokens = prefix_tokens[batch_idxs]
            cands_to_ignore = cands_to_ignore[batch_idxs]
            orig_batch_idxs = orig_batch_idxs[batch_idxs]
            scores = scores.view(bsz, -1)[batch_idxs].view(new_bsz * beam, -1)
            tokens = tokens.view(bsz, -1)[batch_idxs].view(new_bsz * beam, -1)
            bsz = new_bsz
        else:
            batch_idxs = None

        # keep the first `beam` non-eos candidates of each sentence (values >= cand_size mark eos hypotheses)
        eos_mask[:, :beam] = ~((~cands_to_ignore) & (~eos_mask[:, :beam]))
        active_mask = torch.add(eos_mask.type_as(cand_offsets) * cand_size, cand_offsets[: eos_mask.size(1)])
        new_cands_to_ignore, active_hypos = torch.topk(active_mask, k=beam, dim=1, largest=False)
        cands_to_ignore = new_cands_to_ignore.ge(cand_size)[:, :beam]
        active_bbsz_idx = torch.gather(cand_bbsz_idx, dim=1, index=active_hypos).view(-1)
        active_scores = torch.gather(cand_scores, dim=1, index=active_hypos).view(-1)
        tokens[:, : step + 1] = torch.index_select(tokens[:, : step + 1], dim=0, index=active_bbsz_idx)
        tokens.view(bsz, beam, -1)[:, :, step + 1] = torch.gather(cand_indices, dim=1, index=active_hypos)
        if step > 0:
            scores[:, :step] = torch.index_select(scores[:, :step], dim=0, index=active_bbsz_idx)
        scores.view(bsz, beam, -1)[:, :, step] = active_scores.view(bsz, beam)
        reorder_state = active_bbsz_idx

    out = [sorted(f, key=lambda e: e[1], reverse=True) for f in finalized]
    return out if return_scores else [[t for t, _ in f] for f in out]

def _apply_constraints(self, x, tokens, prefix_tokens, beam, allowed_fn, constraint_range, before, after_softmax,
                       orig_batch_idxs=None):
    """Constraint masking (sequence_generator.py:853-883). Before log-softmax by default; after in zero-shot.

    allowed_fn(prefix) receives [bos] + the tokens generated after the forced prefix (utils/trie.py). A hook with
    the attribute `hf_style = True` is called transformers-style instead: allowed_fn(batch_id, input_ids) with the full
    decoder ids of the hypothesis ([bos] + forced prompt + generated) and the ORIGINAL sentence index."""
    if (allowed_fn is None and constraint_range is None) or (before == after_softmax):
        return x
    if allowed_fn is not None:
        mask = torch.zeros_like(x, dtype=torch.bool)
        prefix = prefix_tokens.repeat_interleave(beam, 0) if prefix_tokens is not None else None
        hf_style = getattr(allowed_fn, "hf_style", False)
        for i, hyp in enumerate(tokens.tolist()):
            plen = int(prefix[i].ne(self.cfg.pad_token_id).sum()) if prefix is not None else 0
            if hf_style:
                sent = int(orig_batch_idxs[i // beam]) if orig_batch_idxs is not None else i // beam
                allowed = list(allowed_fn(sent, tokens[i]))
                if len(hyp) <= plen or not allowed:  # inside the forced prompt: everything allowed (forced anyway)
                    mask[i] = True
                else:
                    mask[i, allowed] = True
            elif len(hyp) > plen:
                mask[i, allowed_fn([self.cfg.bos_token_id] + hyp[plen + 1:])] = True
            else:
                mask[i] = True
        x = x.masked_fill(~mask, -math.inf)
    if constraint_range is not None:
        start, end = constraint_range
        x[:, 4:start] = -math.inf
        x[:, end:] = -math.inf
    return x


def _prefix_step(self, step, lprobs, scores, tokens, prefix_tokens, beam):
    """Force prefix tokens (sequence_generator.py:600-627)."""
    pad = self.cfg.pad_token_id
    prefix = prefix_tokens
    prefix_toks = prefix[:, step].unsqueeze(-1).repeat(1, beam).view(-1)
    prefix_lprobs = lprobs.gather(-1, prefix_toks.unsqueeze(-1))
    prefix_mask = prefix_toks.ne(pad)
    lprobs[prefix_mask] = -math.inf
    lprobs[prefix_mask] = lprobs[prefix_mask].scatter(-1, prefix_toks[prefix_mask].unsqueeze(-1),
                                                      prefix_lprobs[prefix_mask])
    eos_mask = prefix_toks.eq(self.cfg.eos_token_id)
    if eos_mask.any():  # (not used by BiomedGPT prompts; kept for parity)
        first_beam = tokens[eos_mask].view(-1, beam, tokens.size(-1))[:, 0, 1: step + 1]
        eos_mask_batch_dim = eos_mask.view(-1, beam)[:, 0]
        target_prefix = prefix[eos_mask_batch_dim][:, :step]
        assert (first_beam == target_prefix).all()
        tokens = _replicate_first_beam(tokens, eos_mask_batch_dim, beam)
        scores = _replicate_first_beam(scores, eos_mask_batch_dim, beam)
        lprobs = _replicate_first_beam(lprobs, eos_mask_batch_dim, beam)
    return lprobs, tokens, scores

def _replicate_first_beam(tensor, mask, beam):
    tensor = tensor.view(-1, beam, tensor.size(-1))
    tensor[mask] = tensor[mask][:, :1, :]
    return tensor.view(-1, tensor.size(-1))

def _finalize(self, step, bbsz_idx, eos_scores, tokens, scores, finalized, finished, beam, max_len, len_penalty,
              normalize_scores):
    """Store finished hypotheses; return the (current-batch) indices of sentences that are now done."""
    tokens_clone = tokens.index_select(0, bbsz_idx)[:, 1: step + 2]
    tokens_clone[:, step] = self.cfg.eos_token_id
    pos_scores = scores.index_select(0, bbsz_idx)[:, : step + 1]
    pos_scores[:, step] = eos_scores
    pos_scores[:, 1:] = pos_scores[:, 1:] - pos_scores[:, :-1]
    if normalize_scores:
        eos_scores = eos_scores / ((step + 1) ** len_penalty)
    cum_unfin, prev = [], 0
    for f in finished:
        if f:
            prev += 1
        else:
            cum_unfin.append(prev)
    unfin_idx = torch.div(bbsz_idx, beam, rounding_mode="floor")
    sent = unfin_idx + torch.tensor(cum_unfin, device=bbsz_idx.device)[unfin_idx]
    seen = set()
    sents_seen = [(int(s), int(u)) for s, u in zip(sent.tolist(), unfin_idx.tolist())]
    for i, (s, _u) in enumerate(sents_seen):
        if len(finalized[s]) < beam:
            finalized[s].append((tokens_clone[i].clone(), float(eos_scores[i])))
    newly_finished = []
    for s, u in sents_seen:
        if (s, u) in seen:
            continue
        seen.add((s, u))
        if not finished[s] and (len(finalized[s]) == beam or step == max_len):
            finished[s] = True
            newly_finished.append(u)
    return newly_finished

def _block_ngrams(tokens, lprobs, step, n):
    """Ban tokens that would repeat an n-gram (fairseq NGramRepeatBlock, CPU version)."""
    if step + 2 - n < 0:
        return lprobs
    for i, hyp in enumerate(tokens[:, : step + 1].tolist()):
        banned = set()
        prefix = tuple(hyp[step + 2 - n:])
        for j in range(len(hyp) - n + 1):
            if tuple(hyp[j: j + n - 1]) == prefix:
                banned.add(hyp[j + n - 1])
        if banned:
            lprobs[i, list(banned)] = -math.inf
    return lprobs
