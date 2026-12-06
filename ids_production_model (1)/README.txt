Usage:
  from ids_predict import IDSDetector
  det = IDSDetector("path/to/this/folder")
  out = det.predict(raw_flows_dataframe)   # columns: verdict, attack_type, supervised_confidence, anomaly_score, anomaly_flag, is_attack

verdict: "Known attack" (supervised model names the type), "Unknown anomaly" (only the anomaly model flags it), or "Benign".
Load with the same library versions listed in config.json (pickles are version-sensitive).
