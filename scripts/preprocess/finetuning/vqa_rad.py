"""Convert VQA-RAD (https://osf.io/89kps/) into the tsv files used by scripts/vqa/*vqa_rad*.sh.

Expected input (paths relative to this folder):
    ../../../datasets/data_RAD/trainset.json, testset.json   questions of the train and test splits
    ../../../datasets/data_RAD/images/                       the images ("VQA_RAD Image Folder" of the release)
If trainset.json / testset.json are missing, the official "VQA_RAD Dataset Public.json" in data_RAD/ is split by its
phrase_type field: test_freeform and test_para form the test split (451 questions).

Output in ../../../datasets/finetuning/vqa-rad/:
    train.tsv, val.tsv   the train split, of which --val-ratio is held out for validation (random, --seed)
    test.tsv             the test split
    trainval_ans2label.pkl   {answer: id} over the answers of all splits
Each tsv row: question_id, image_id, question, 1|!+answer, organ, base64 image.
"""
import argparse
import base64
import json
import os
import pickle
import random
from io import BytesIO

from PIL import Image

qa_dir = '../../../datasets/data_RAD'
img_dir = '../../../datasets/data_RAD/images'
output_dir = '../../../datasets/finetuning/vqa-rad'


def clean(text):
    """Lowercase; tabs (present in a few questions and answers) become spaces, as in the released files."""
    return " ".join(str(text).replace('\t', ' ').lower().split())


def load_splits():
    train_path, test_path = os.path.join(qa_dir, 'trainset.json'), os.path.join(qa_dir, 'testset.json')
    if os.path.exists(train_path) and os.path.exists(test_path):
        return json.load(open(train_path)), json.load(open(test_path))
    public = os.path.join(qa_dir, 'VQA_RAD Dataset Public.json')
    if not os.path.exists(public):
        raise FileNotFoundError(f"put trainset.json and testset.json, or 'VQA_RAD Dataset Public.json', in {qa_dir}")
    data = json.load(open(public))
    return ([q for q in data if not q['phrase_type'].startswith('test')],
            [q for q in data if q['phrase_type'].startswith('test')])


def encode_image(img_id):
    img = Image.open(os.path.join(img_dir, img_id + '.jpg'))
    buffer = BytesIO()
    img.save(buffer, format=img.format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def write(name, items):
    rows, missing = 0, []
    with open(os.path.join(output_dir, name), 'w') as out:
        for item in items:
            img_id = item['image_name'][:-4]
            try:
                image = encode_image(img_id)
            except FileNotFoundError:
                missing.append(img_id)
                continue
            out.write('\t'.join([str(item['qid']), img_id, clean(item['question']), '1|!+' + clean(item['answer']),
                                 clean(item['image_organ']), image]) + '\n')
            rows += 1
    if missing:
        print(f"warning: {len(missing)} questions of {name} skipped, image not found in {img_dir} "
              f"(e.g. {missing[0]}.jpg)")
    if rows == 0:
        raise FileNotFoundError(f"no image found in {img_dir}: put the images of the release there")
    print(f"{name}: {rows} questions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--val-ratio', type=float, default=0.1, help='part of the train split held out for validation')
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()

    os.makedirs(output_dir, exist_ok=True)
    train, test = load_splits()
    ans2label = {}
    for item in train + test:
        ans2label.setdefault(clean(item['answer']), len(ans2label))
    with open(os.path.join(output_dir, 'trainval_ans2label.pkl'), 'wb') as f:
        pickle.dump(ans2label, f)
    print(f"trainval_ans2label.pkl: {len(ans2label)} answers")

    shuffled = train[:]
    random.Random(args.seed).shuffle(shuffled)
    n_val = int(round(len(shuffled) * args.val_ratio))
    write('train.tsv', shuffled[n_val:])
    write('val.tsv', shuffled[:n_val])
    write('test.tsv', test)


if __name__ == '__main__':
    main()
