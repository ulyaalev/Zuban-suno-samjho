"""Train urgency + context AI models on data/training.csv (no pip needed).

    python train_model.py
"""
from ml_model import train_and_evaluate

if __name__ == "__main__":
    models = train_and_evaluate()
    m = models.metrics
    print("=== Awaz Tarjuman AI models trained ===")
    print(f"Dataset: {m['dataset_rows']} labelled rows "
          f"({m['train_rows']} train / {m['test_rows']} held-out test)")
    print(f"Urgency model TEST accuracy (unseen base phrases): "
          f"{m['urgency_test_accuracy']}%  ({m['urgency_features']} features)")
    print(f"Context model TEST accuracy (unseen base phrases): "
          f"{m['context_test_accuracy']}%  ({m['context_features']} features)")
    print("Weights saved to model/model.json")
    print("\nUnseen examples:")
    for phrase in ["mere seene mein dard hai ambulance bulayein",
                   "bhai dawa kitne ki hai",
                   "mainu station jana hai kiraya kinna hai",
                   "assalam o alaikum aap kaise hain"]:
        result = models.predict(phrase)
        print(f"  {phrase!r}\n    urgency={result['urgency']['label']} "
              f"({result['urgency']['confidence']}%)  "
              f"context={result['context']['label']} "
              f"({result['context']['confidence']}%)")
