"""
RAS 585 - Team 4 - Reproduction of the frozen WS1 split (suggested addition to WS1).

The WS1 package documents the split in split_manifest.json but ships no script
that creates it. WS2 verified that the following procedure regenerates the
frozen Train / Validation / Test partitions exactly (same rows, 9,480 / 2,031 / 2,032):

  1. Read Dry_Bean_Dataset.arff from the original UCI ZIP.
  2. Drop the 68 exact duplicate rows (all HOROZ)  -> 13,543 rows.
  3. Stratified split 70 / 30 with random_state=42  -> Train / Temp.
  4. Stratified split of Temp 50 / 50 with random_state=42 -> Validation / Test.

Usage:
    python 01_reproduce_ws1_split.py --arff PATH/Dry_Bean_Dataset.arff \
        [--frozen-dir PATH/02_Datasets]   # optional: verify against the frozen CSVs
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split

SEED = 42


def make_split(arff_path):
    raw = pd.DataFrame(arff.loadarff(arff_path)[0])
    raw['Class'] = raw['Class'].str.decode('utf-8')
    clean = raw.drop_duplicates().reset_index(drop=True)
    train, temp = train_test_split(clean, test_size=0.30, stratify=clean['Class'], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp['Class'], random_state=SEED)
    return raw, clean, train, val, test


def row_keys(df):
    feats = [c for c in df.columns if c != 'Class']
    return set(map(tuple, df[feats].round(6).to_numpy())) , len(df)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arff', required=True)
    ap.add_argument('--frozen-dir', default=None)
    a = ap.parse_args()
    raw, clean, train, val, test = make_split(a.arff)
    print(f'raw={len(raw)}  duplicates={len(raw) - len(clean)}  clean={len(clean)}')
    print(f'train={len(train)}  validation={len(val)}  test={len(test)}')
    if a.frozen_dir:
        d = Path(a.frozen_dir)
        for name, part in [('Train', train), ('Validation', val), ('Test', test)]:
            frozen = pd.read_csv(d / f'DryBean_{name}.csv')
            same = row_keys(frozen) == row_keys(part)
            print(f'{name:<10} identical rows to frozen WS1 file: {same}')
