import json, os, sys
import joblib
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ids_preproc  # required so joblib can unpickle the preprocessor
from tensorflow import keras

class IDSDetector:
    def __init__(self, export_dir=None):
        d = export_dir or os.path.dirname(os.path.abspath(__file__))
        self.cfg = json.load(open(os.path.join(d, 'config.json')))
        self.pre = joblib.load(os.path.join(d, 'ids_preprocessor.joblib'))      # ONE pipeline for both models
        self.iso = joblib.load(os.path.join(d, 'ids_isolation_forest.joblib'))
        self.ae = keras.models.load_model(os.path.join(d, 'ids_autoencoder.keras'))
        ref = np.load(os.path.join(d, 'ref_scores.npz'))
        self.ref = {'Isolation Forest': ref['iso'], 'Autoencoder': ref['ae']}
        f = os.path.join(d, self.cfg['supervised_file'])
        if f.endswith('.json'):
            import xgboost as xgb
            self.sup = xgb.XGBClassifier()
            self.sup.load_model(f)
            self.sup.set_params(device='cpu')
        else:
            self.sup = joblib.load(f)
        self.classes = np.array(self.cfg['classes'])
        self.benign_id = self.cfg['benign_id']

    def anomaly_scores(self, Z):
        s = {'Isolation Forest': -self.iso.score_samples(Z)}
        s['Autoencoder'] = ((Z - self.ae.predict(Z, batch_size=4096, verbose=0)) ** 2).mean(axis=1)
        s['Ensemble'] = np.mean([np.searchsorted(self.ref[k], s[k]) / len(self.ref[k]) for k in self.ref], axis=0)
        return s

    def predict(self, df):
        # df: DataFrame of raw flow features (column names as in training, extra columns are ignored)
        Z = self.pre.transform(df)                       # preprocess once, reuse for both models
        proba = self.sup.predict_proba(Z)
        cls = proba.argmax(1)
        det = self.cfg['anomaly_detector']
        score = self.anomaly_scores(Z)[det]
        flag = score > self.cfg['thresholds'][det]
        known = cls != self.benign_id
        verdict = np.where(known, 'Known attack', np.where(flag, 'Unknown anomaly', 'Benign'))
        attack_type = np.where(known, self.classes[cls], np.where(flag, 'Unknown', 'Benign'))
        return pd.DataFrame({'verdict': verdict, 'attack_type': attack_type,
                             'supervised_confidence': proba.max(1),
                             'anomaly_score': score, 'anomaly_flag': flag.astype(int),
                             'is_attack': (known | flag).astype(int)}, index=getattr(df, 'index', None))
