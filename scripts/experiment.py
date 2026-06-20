from dataloaders import ArffData
import torch.nn as nn
import torch
import os
import pandas as pd


RESULTS_PATH = "../data/results/"

class Experiment:
    """"
    Encapsulates running the experiment data loading and model training
    """
    def __init__(self, *, model, dataset_name : str, optimizer : torch.optim.Optimizer,
                  device : torch.device, loss : nn.Module,
                 num_epochs : int, batch_size : int, model_params : dict = None):
        model_params = {} if model_params is None else model_params
        self.dataset = ArffData(dataset_name, batch_size)
        model_params |= {"in_features" : self.dataset.num_features, "out_labels" : self.dataset.num_classes}
        self.model = model(**model_params).to(device)
        self.device = device
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.optimizer = optimizer(self.model.parameters())
        self.loss = loss

        # Build standard scaler
        self._scaler_mean = self.dataset.train_ds.X.mean(0)
        self._scaler_std = self.dataset.train_ds.X.std(0).clamp(min=1e-6)

        # stream test results
        self.stream_pred = None
        self.stream_true = None

        # evaluation results
        self.chunked_results = None
        self.windowed_results = None


    def scale(self, x):
        return (x - self._scaler_mean) / self._scaler_std

    def pre_train(self, verbose = True):
        train_dl = self.dataset.train_loader
        self.model.train()
        for i in range(self.num_epochs):
            running_loss = 0.0
            n = 0
            for batch in train_dl:
                x, y = batch
                x = self.scale(x)
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                y_pred = self.model(x)
                loss = self.loss(y_pred, y)
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item() * x.size(0)
                n += x.size(0)

            if verbose:
                print(f"Epoch {i+1}/{self.num_epochs}, Loss: {running_loss/n:.4f}")

    def stream_test(self):
        stream_dl = self.dataset.stream_loader
        stream_probs = []
        stream_true = []
        self.model.eval() # Need to change if starting to use dropout

        for batch in stream_dl:
            x, y = batch
            x = self.scale(x)
            x, y = x.to(self.device), y.to(self.device)
            # test
            y_pred = self.model(x)
            probs = torch.sigmoid(y_pred)
            stream_probs.append(probs.detach().cpu())
            stream_true.append(y.detach().cpu())
            # then train
            self.optimizer.zero_grad()
            loss = self.loss(y_pred, y)
            loss.backward()
            self.optimizer.step()
        self.stream_pred = torch.cat(stream_probs)
        self.stream_true = torch.cat(stream_true)

    def eval_segment(self, segment_pred : torch.Tensor, segment_true : torch.Tensor):
        tp = segment_pred * segment_true
        tn = (1.0 - segment_pred) * (1 - segment_true)
        fp = segment_pred * (1 - segment_true)
        fn = (1.0 - segment_pred) * segment_true
        eps = 1e-8
        # Micro (pools all labels and samples)
        TP, FP, FN, TN = tp.sum(), fp.sum(), fn.sum(), tn.sum()
        micro_precision = TP / (TP + FP + eps)
        micro_recall = TP / (TP + FN + eps)
        micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + eps)
        # Macro (averages per label)
        TP, FP, FN, TN = tp.sum(0), fp.sum(0), fn.sum(0), tn.sum(0)
        macro_precision = TP / TP + FP
        macro_recall = TP / (TP + FN + eps)
        macro_f1 = 2 * macro_precision * macro_recall / (macro_precision + macro_recall + eps)
        macro_f1 = macro_f1.nanmean()
        # Accuracy (requires all labels to be correct)
        exact_acc = (segment_pred == segment_true).all(1).float().mean()
        # Hamming accuracy (considers both correct and incorrect predictions for an observation)
        hamming_acc = (segment_pred == segment_true).float().mean()
        return {
            'micro_f1' : micro_f1.item(),
            'macro_f1' : macro_f1.item(),
            'subset_acc' : exact_acc.item(),
            'hamming_acc' : hamming_acc.item(),
        }


    def eval_stream_chunked(self, threshold = 0.5, n_chunks = 50):
        pred_labels = (self.stream_pred > threshold).float()
        true_labels = self.stream_true.float()
        chunk_size = len(pred_labels) // n_chunks
        full_len = pred_labels.shape[0]
        results = []
        for i in range(n_chunks):
            chunk_pred = pred_labels[i*chunk_size : min((i+1)*chunk_size, full_len)]
            chunk_true = true_labels[i*chunk_size : min((i+1)*chunk_size, full_len)]
            results.append(self.eval_segment(chunk_pred, chunk_true) | {"chunk_n" : i})
        self.chunked_results =  pd.DataFrame(results)
        return self.chunked_results

    def eval_stream_windowed(self, threshold = 0.5, window_size = 100):
        pred_labels = (self.stream_pred > threshold).float()
        true_labels = self.stream_true.float()
        windowed_results = []
        for i in range(len(pred_labels) - window_size + 1):
            window_pred = pred_labels[i : i+window_size]
            window_true = true_labels[i : i+window_size]
            windowed_results.append(self.eval_segment(window_pred, window_true) | {"window_start" : i})
        self.windowed_results = pd.DataFrame(windowed_results)
        return self.windowed_results

    def save_results(self, name, save_model = False):
        os.makedirs(RESULTS_PATH + name, exist_ok=True)
        self.chunked_results.to_csv(RESULTS_PATH + name + "/chunked_results.csv")
        self.windowed_results.to_csv(RESULTS_PATH + name + "/windowed_results.csv")
        if save_model:
            torch.save(self.model, RESULTS_PATH + name + "/model.pt")




# Test routines
if __name__ == "__main__":
    from models import BaselineOnlineMLP
    experiment = Experiment(
        model = BaselineOnlineMLP,
        dataset_name = "MOA-Spher-2C-2A",
        optimizer = torch.optim.Adam,
        device = torch.device("cuda"),
        loss = nn.BCEWithLogitsLoss(),
        num_epochs = 15,
        batch_size = 64,
        model_params={"layers" : (180, 180, 180)}
    )
    experiment.pre_train()
    experiment.stream_test()