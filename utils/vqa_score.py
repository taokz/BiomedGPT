# Copyright 2022 The OFA-Sys Team.
# All rights reserved.
# This source code is licensed under the Apache 2.0 license
# found in the LICENSE file in the root directory.


def normalize_vqa_answer(answer: str) -> str:
    """Lowercase and collapse whitespace, so that 'Yes', 'yes' and 'yes ' count as the same answer."""
    return " ".join(answer.lower().split())


def vqa_answer_score(ref_dict: dict, answer: str) -> float:
    """Score of `answer` against the reference answers {answer: score}, ignoring case and extra whitespace."""
    normalized = {}
    for ref, score in ref_dict.items():
        key = normalize_vqa_answer(ref)
        normalized[key] = max(score, normalized.get(key, 0))
    return normalized.get(normalize_vqa_answer(answer), 0)
