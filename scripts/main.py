import os
import re
from time import time

import torch
from torch import nn

from scripts.experiment import Experiment
from scripts.models import BaselineOnlineMLP

from tqdm import tqdm


def get_experiment_names():
    full_dir = os.listdir("../data/Datasets/")
    prefix = map(lambda s: s.split('.')[0].split("_")[0], full_dir)
    prefix = list(set(prefix))
    prefix.remove('')
    return prefix

def shallow_mlp(name):
    return Experiment(
            model=BaselineOnlineMLP,
            dataset_name=name,
            optimizer=torch.optim.Adam,
            device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
            loss=nn.BCEWithLogitsLoss(),
            num_epochs=10,
            batch_size=64,
            model_params={"layers": (128, 128)}
        )

def mid_mlp(name):
    return Experiment(
            model=BaselineOnlineMLP,
            dataset_name=name,
            optimizer=torch.optim.Adam,
            device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
            loss=nn.BCEWithLogitsLoss(),
            num_epochs=15,
            batch_size=64,
            model_params={"layers": (150, 150, 150)}
    )
def deep_mlp(name):
    return Experiment(
            model=BaselineOnlineMLP,
            dataset_name=name,
            optimizer=torch.optim.Adam,
            device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
            loss=nn.BCEWithLogitsLoss(),
            num_epochs=20,
            batch_size=64,
            model_params={"layers": (180, 180, 180, 180)}
    )

def mlp_experiments(experiment_names):
    pbar = tqdm(total=len(experiment_names) * 3)
    for name in experiment_names:
        for model, size in zip([shallow_mlp(name), mid_mlp(name), deep_mlp(name) ], ["shallow", "mid", "deep"]):
            model.pre_train(False)
            model.stream_test()
            model.eval_stream()
            model.save_results(f"{name}_{size}_MLP")
            pbar.update(1)

def main():
    experiment_names = get_experiment_names()
    mlp_experiments(experiment_names)

if __name__ == "__main__":
    timestamp = time()
    main()
    print(f'Finished in {time()-timestamp:.2f}s')