"""Build the CIDEr-D document-frequency pickle used for caption validation (`--eval-cider-cached-tokens`,
datasets/finetuning/word_freq/*-words.p).

Each caption is tokenised by whitespace (optionally removing periods / splitting off colons), words occurring at
most `--min-count` times in all the given files are replaced by UNK, `<eos>` is appended, and the document
frequency of every 1-4-gram is counted over all captions. The pickle holds
{"document_frequency": defaultdict(float), "ref_len": number of captions}, the format read by
utils/cider/pyciderevalcap/ciderD/ciderD_scorer.py.

Example (use the --split-colon / --remove-periods options that match how the captions of your dataset are
written, e.g. --split-colon for PEIR Gross and --remove-periods for IU X-ray):

    python build_cider_df.py --tsv my_dataset_train.tsv --out my-dataset-words.p

`--check` compares the result with an existing pickle.
"""
import argparse
import pickle
from collections import Counter, defaultdict


def tokenize(caption, split_colon=False, remove_periods=False):
    if remove_periods:
        caption = caption.replace(".", "")
    if split_colon:
        caption = caption.replace(":", " : ")
    return caption.split()


def build(captions, min_count=5, n=4, **tok_kw):
    tokens = [tokenize(c, **tok_kw) for c in captions]
    counts = Counter(w for ws in tokens for w in ws)
    vocab = {w for w, c in counts.items() if c > min_count}
    df = defaultdict(float)
    for ws in tokens:
        ws = [w if w in vocab else "UNK" for w in ws] + ["<eos>"]
        for ngram in {tuple(ws[i:i + k]) for k in range(1, n + 1) for i in range(len(ws) - k + 1)}:
            df[ngram] += 1
    return {"document_frequency": df, "ref_len": len(captions)}


def read_captions(paths, column):
    captions = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                captions.append(line.rstrip("\n").split("\t")[column])
    return captions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tsv", nargs="+", required=True, help="caption tsv files")
    parser.add_argument("--column", type=int, default=2, help="caption column (default: 2)")
    parser.add_argument("--out", required=True, help="output pickle")
    parser.add_argument("--min-count", type=int, default=5, help="words occurring at most this often become UNK")
    parser.add_argument("--split-colon", action="store_true", help="treat ':' as a separate token (PEIR Gross)")
    parser.add_argument("--remove-periods", action="store_true", help="delete '.' characters (IU X-ray)")
    parser.add_argument("--check", help="existing pickle to compare with")
    args = parser.parse_args()

    result = build(read_captions(args.tsv, args.column), args.min_count, split_colon=args.split_colon,
                   remove_periods=args.remove_periods)
    with open(args.out, "wb") as f:
        pickle.dump(result, f)
    print("{} captions, {} n-grams -> {}".format(result["ref_len"], len(result["document_frequency"]), args.out))
    if args.check:
        ref = pickle.load(open(args.check, "rb"))
        same = (dict(result["document_frequency"]) == dict(ref["document_frequency"])
                and result["ref_len"] == ref["ref_len"])
        print("identical to {}: {}".format(args.check, same))


if __name__ == "__main__":
    main()
