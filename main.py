"""Command line entry point of the project (run from the project folder).

python main.py analyze                                              data checks and EDA plots (outputs/eda)
python main.py train --task regression --model xgboost              lightgbm, ridge or all
python main.py train --task classification --model gradient_boosting    random_forest, mlp or all
python main.py cluster --algorithm kmeans                           agglomerative, gmm, dbscan or all
python main.py app                                                  open the web app (uses the saved models)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

REGRESSION = ["xgboost", "lightgbm", "ridge"]
CLASSIFICATION = ["gradient_boosting", "random_forest", "mlp"]
CLUSTERING = ["kmeans", "agglomerative", "gmm", "dbscan"]


def analyze():
    subprocess.run([sys.executable, str(PROJECT_DIR / "outputs" / "eda.py")], cwd=PROJECT_DIR, check=True)


def train(task, model):
    if task == "regression":
        from Src.regression.train import train as train_one
        names = REGRESSION if model == "all" else [model]
    else:
        from Src.classification.train import train as train_one
        names = CLASSIFICATION if model == "all" else [model]
    for name in names:
        start = time.time()
        train_one(name)
        print(f"{name}: done in {time.time() - start:.0f}s")


def cluster(algorithm):
    from Src.clustering.train import ALGORITHMS
    names = CLUSTERING if algorithm == "all" else [algorithm]
    for name in names:
        start = time.time()
        ALGORITHMS[name]()
        print(f"{name}: done in {time.time() - start:.0f}s")


def app():
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(PROJECT_DIR / "app.py")], cwd=PROJECT_DIR)


def main():
    parser = argparse.ArgumentParser(description="City Hotel (H2) booking project: train, cluster and run the app.")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("analyze", help="data checks and EDA plots")

    train_cmd = commands.add_parser("train", help="train, tune, test and save a supervised model")
    train_cmd.add_argument("--task", required=True, choices=["regression", "classification"])
    train_cmd.add_argument("--model", required=True, help="regression: " + ", ".join(REGRESSION) +
                           " | classification: " + ", ".join(CLASSIFICATION) + " | or all")

    cluster_cmd = commands.add_parser("cluster", help="run and optimize a clustering algorithm")
    cluster_cmd.add_argument("--algorithm", required=True, choices=CLUSTERING + ["all"])

    commands.add_parser("app", help="open the web app")

    args = parser.parse_args()
    if args.command == "analyze":
        analyze()
    elif args.command == "train":
        valid = REGRESSION if args.task == "regression" else CLASSIFICATION
        if args.model not in valid + ["all"]:
            parser.error(f"--model for {args.task} must be one of: {', '.join(valid)}, all")
        train(args.task, args.model)
    elif args.command == "cluster":
        cluster(args.algorithm)
    else:
        app()


if __name__ == "__main__":
    main()
