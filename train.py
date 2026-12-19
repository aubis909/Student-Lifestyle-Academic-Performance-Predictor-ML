"""Train and evaluate the real or simulated student dataset."""
import argparse
import json

from predictor.model import ROOT, save_bundle, train
from predictor import synthetic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Train on simulated lifestyle data")
    args = parser.parse_args()
    if args.synthetic:
        bundle = synthetic.train()
        save_bundle(bundle, synthetic.ARTIFACT)
        output = ROOT / "artifacts" / "synthetic_metrics.json"
    else:
        bundle = train()
        save_bundle(bundle)
        output = ROOT / "artifacts" / "metrics.json"
    output.write_text(json.dumps(bundle["metrics"], indent=2), encoding="utf-8")
    print(json.dumps(bundle["metrics"], indent=2))


if __name__ == "__main__":
    main()
