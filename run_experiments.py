import yaml
import subprocess
import os
import sys

experiments = [
    {"n_estimators": 50, "max_depth": 3, "min_samples_split": 2},
    {"n_estimators": 100, "max_depth": 5, "min_samples_split": 5},
    {"n_estimators": 200, "max_depth": 10, "min_samples_split": 10},
    {"n_estimators": 150, "max_depth": None, "min_samples_split": 2},
]

env = os.environ.copy()
# set pythonpath so src module can be found
env["PYTHONPATH"] = os.getcwd()

for i, params in enumerate(experiments):
    print(f"--- Running experiment {i+1} with params: {params} ---")
    with open("params.yaml", "w") as f:
        yaml.dump(params, f)
    result = subprocess.run([sys.executable, "src/train.py"], env=env)
    if result.returncode != 0:
        print(f"Experiment {i+1} failed.")
