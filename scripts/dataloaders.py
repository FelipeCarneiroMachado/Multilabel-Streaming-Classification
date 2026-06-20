import torch
from torch.utils.data import DataLoader, Dataset
import xmltodict
from scipy.io import arff
import numpy as np

BASE_PATH = "../data/Datasets/"



class ArrfDataset(Dataset):
    def __init__(self, file_path):
        # Arff input as numpy record array
        self._array, self._meta = arff.loadarff(file_path+'.arff')
        # Reads the xml to get the class labels (only needed for the nus dataset, but here for consistency)
        with open(file_path+'.xml', "rb") as f:
            xml_dict = xmltodict.parse(f)
            self.class_labels = sorted(list(map(lambda i: i['@name'], xml_dict["labels"]['label'])))
        # Column names not in class labels
        self.feature_names = sorted(name for name in self._meta.names() if name not in self.class_labels)

        self._X = torch.tensor(np.stack([self._array[label].astype(np.float32) for label in self.feature_names], axis=1))
        self._Y = torch.tensor(np.stack([self._array[label].astype(np.float32) for label in self.class_labels], axis=1))

    def __len__(self):
        return len(self._X)

    def __getitem__(self, idx):
        return self._X[idx], self._Y[idx]

    # For training the scaler
    @property
    def X(self):
        return self._X
    @property
    def Y(self):
        return self._Y

    def test(self):
        print(self._X.shape, self._Y.shape)
        print(self._X[:10])
        print(self._Y[:10])


class ArffData:
    """
    Class defined to encapsulate both train and test datasets and dataloaders
    """
    def __init__(self, arff_file_prefix, batch_size):
        self.prefix = arff_file_prefix
        # Datasets
        self.train_ds = ArrfDataset(BASE_PATH + self.prefix + "_train")
        self.test_ds = ArrfDataset(BASE_PATH + self.prefix + "_test")
        # Stats
        self.num_classes = len(self.train_ds.class_labels)
        self.num_features = len(self.train_ds.feature_names)
        # Verify the features and classes are the same
        assert self.train_ds.feature_names == self.test_ds.feature_names
        assert self.train_ds.class_labels == self.test_ds.class_labels
        # DataLoaders
        self.train_loader = DataLoader(self.train_ds, batch_size=batch_size, shuffle=True)
        self.stream_loader = DataLoader(self.test_ds, batch_size=16, shuffle=False)


# Test routines
if __name__ == "__main__":
    ds = ArrfDataset(BASE_PATH + "mediamill_train")
    print(ds.test())