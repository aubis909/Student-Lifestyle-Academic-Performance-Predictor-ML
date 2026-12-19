"""Train and evaluate the models using the bundled UCI dataset."""
import json

from predictor.model import ROOT, save_bundle, train


def main():
    bundle = train()
    save_bundle(bundle)
    output = ROOT / "artifacts" / "metrics.json"
    output.write_text(json.dumps(bundle["metrics"], indent=2), encoding="utf-8")
    print(json.dumps(bundle["metrics"], indent=2))


if __name__ == "__main__":
    main()
