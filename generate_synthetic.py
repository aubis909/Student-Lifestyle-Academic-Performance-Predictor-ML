"""Regenerate the bundled synthetic lifestyle CSV."""
from predictor.synthetic import DATA, generate

if __name__ == "__main__":
    DATA.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(DATA, index=False)
    print(f"Saved {DATA}")
