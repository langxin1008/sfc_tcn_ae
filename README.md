# Trust-Aware Service Chain Governance via Event-Level Anomaly Detection

This repository contains the experimental code for reproducing the results of the paper on
event-level anomaly detection for service chain governance.

## Environment

- Python 3.8 (recommended)
- Tested on macOS and Linux

Install dependencies:

```bash
pip install -r requirements.txt
```

At minimum, the following packages are required:
- numpy
- pandas
- scikit-learn
- torch
- PyYAML

## Project Structure

```text
.
├── config.yaml
├── data/            # dataset (generated or provided)
├── outputs/         # detection and evaluation results
├── src/             # source code
└── run_with_baselines.sh
```

## Running Experiments

Make the script executable:

```bash
chmod +x run_with_baselines.sh
```

Run the full pipeline (training, detection, baselines, evaluation):

```bash
./run_with_baselines.sh
```

The script will output:
- alarm files: `outputs/alarms_*.csv`
- window-level evaluation: `outputs/eval_window_level_*.json`
- event-level evaluation: `outputs/eval_event_based_*.json`

## Notes

- All methods are evaluated under the same event aggregation and matching protocol.
- Event-level metrics (including detection delay) are used to reflect governance-oriented performance.

## License

For research and academic use only.
