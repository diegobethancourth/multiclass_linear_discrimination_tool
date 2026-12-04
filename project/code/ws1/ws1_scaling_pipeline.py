"""RAS 585 WS1: leakage-safe scaling, using the FROZEN raw partitions.
Run: python ws1_scaling_pipeline.py --input-dir PATH_TO_SPLIT_CSVS --output-dir PATH
Do not use the test set during model selection. Test transformation is performed only
when the final locked model is evaluated, by loading the fitted scaler.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURES = ['Area','Perimeter','MajorAxisLength','MinorAxisLength','AspectRation',
            'Eccentricity','ConvexArea','EquivDiameter','Extent','Solidity',
            'roundness','Compactness','ShapeFactor1','ShapeFactor2','ShapeFactor3','ShapeFactor4']
TARGET = 'Class'

def read_split(path):
    df = pd.read_csv(path)
    assert list(df.columns) == FEATURES + [TARGET], f'Unexpected columns: {path}'
    assert len(df) > 0 and not df.isna().any().any(), f'Empty or missing data: {path}'
    assert np.isfinite(df[FEATURES].to_numpy(dtype=float)).all(), f'Nonfinite feature: {path}'
    return df

def fit_and_transform(input_dir, output_dir):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train = read_split(input_dir / 'DryBean_Train.csv')
    val = read_split(input_dir / 'DryBean_Validation.csv')
    scaler = StandardScaler().fit(train[FEATURES])  # TRAIN ONLY
    joblib.dump(scaler, output_dir / 'standard_scaler_train_only.joblib')
    for name, df in [('Train',train),('Validation',val)]:
        scaled = pd.DataFrame(scaler.transform(df[FEATURES]), columns=FEATURES)
        scaled[TARGET] = df[TARGET].to_numpy()
        scaled.to_csv(output_dir / f'DryBean_{name}_StandardScaled.csv', index=False)
    info = {
        'method':'StandardScaler', 'fit_subset':'Train only',
        'training_rows':len(train), 'validation_rows':len(val),
        'features':FEATURES, 'target':TARGET,
        'scaler_mean':dict(zip(FEATURES,map(float,scaler.mean_))),
        'scaler_scale':dict(zip(FEATURES,map(float,scaler.scale_))),
        'ddof':'0 (sklearn StandardScaler)',
        'test_policy':'Do not load or transform Test until final locked-model evaluation',
        'warning':'Do not refit scaler on Validation or Test; do not select models using Test.'
    }
    (output_dir/'scaling_metadata.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    return scaler, train, val

def transform_final_test(test_csv, scaler_file):
    """Call only for final evaluation AFTER model selection is frozen."""
    test = read_split(test_csv)
    scaler = joblib.load(scaler_file)  # only load trusted locally generated joblib files
    return scaler.transform(test[FEATURES]), test[TARGET].to_numpy()

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-dir',required=True)
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    fit_and_transform(args.input_dir,args.output_dir)
    print('Training-only scaling complete. Test untouched.')
