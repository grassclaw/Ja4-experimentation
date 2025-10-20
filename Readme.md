Quick setup and usage

1. Create a python virtual environment and install requirements

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

2. Capture JA4 fingerprints from real traffic (optional)
To capture JA4 fingerprints from real network traffic, install JA4 Fox:
```bash
# Install JA4 Fox for capturing JA4 fingerprints from PCAPs
pip install ja4-fox
# Or follow instructions at: https://github.com/FoxIO-LLC/ja4
```

3. Prepare your CSV
The CSV should have one row per session and include columns for the features and a label.
Example columns:
mean_packet_size,std_packet_size,avg_inter_arrival,jitter,flow_duration,total_bytes,ja4_distinct,device

4. Run the pipeline
Example invocation:

./run_poc.sh \
  /path/to/encrypted_traffic.csv \
  device \
  "mean_packet_size,std_packet_size,avg_inter_arrival,jitter,flow_duration,total_bytes,ja4_distinct" \
  "ja4_distinct" \
  /path/to/output_dir

Optional: To simulate ECH masking set environment variable SIMULATE_ECH=1 before running:

SIMULATE_ECH=1 ./run_poc.sh /path/to/encrypted_traffic.csv device "..." "ja4_distinct" /tmp/poc_out

4. Outputs
- splits/dataset_splits.joblib
- models/rf_model.joblib
- models/svm_model.joblib
- models/feature_importances.json
- models/confusion_rf.png
- results_rf/eval_metrics.json
- results_svm/eval_metrics.json

5. Notes and extensions
- To change hyperparameters, edit train.py CLI flags or add a config JSON wrapper.
- To reproduce ECH with real data, capture ECH-enabled browser traffic and pass that CSV to the pipeline.
- For sequence models, extend train.py to build 1D CNN or LSTM models using frameworks like PyTorch or TensorFlow.
- For capturing JA4 fingerprints from real PCAP files, use JA4 Fox or similar tools to extract TLS fingerprinting data.
