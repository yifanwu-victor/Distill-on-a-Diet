import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class TinyCNN(nn.Module):
    """
    A minimal CNN feature extractor with a single convolution layer,
    as described in the paper for BWS on CIFAR-100.
    """
    def __init__(self, output_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),                
            nn.Flatten(),
            nn.Linear(32, output_dim)
        )

    def forward(self, x):
        return self.net(x)



@staticmethod
def get_feature_extractor(images, labels):
    """
    Always train a small CNN on m randomly chosen samples to use as feature extractor.
    Works for any dataset.
    """
    print("[INFO] Training small CNN feature extractor for all datasets")
    return BWSSelection.train_small_cnn_feature_extractor(images, labels)


class BWSSelection(object):
    @staticmethod
    def train_small_cnn_feature_extractor(
        images, labels, n_epochs=5, batch_size=128, feat_dim=128, device='cuda'
    ):
        print("[INFO] Training small CNN feature extractor...")

        model = TinyCNN(output_dim=feat_dim).to(device)
        model.train()

        dataset = TensorDataset(images, labels)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(n_epochs):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                optimizer.zero_grad()
                out = model(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()

        print("[INFO] Finished training feature extractor.")

        @torch.no_grad()
        def feature_extractor(x):
            model.eval()
            all_feats = []
            for i in range(0, x.size(0), batch_size):
                batch = x[i:i+batch_size].to(device)
                feats = model(batch)
                all_feats.append(feats.cpu())
            return torch.cat(all_feats, dim=0).numpy()

        return feature_extractor
    
    @staticmethod
    def best_window_selection(
        data_score,
        images,
        labels,
        ratio,
        step_size=100,
        lamb=1.0,
        feature_extractor=None
    ):
        """
        - data_score: dict with sorting key
        - images, labels: full dataset tensors
        - ratio: target ratio (e.g. 0.1)
        - feature_extractor: a callable to extract features
        """
        print("[INFO] Running Best Window Selection (BWS)")

        sorted_key = data_score['forgetting']
        sorted_idx = sorted_key.argsort()  
        n_samples = len(sorted_idx)
        m = int(n_samples * ratio)

        
        if feature_extractor is None:
            
            feature_extractor = lambda x: x.view(x.size(0), -1).cpu().numpy()

        all_features = np.hstack([
            feature_extractor(images),
            np.ones((images.shape[0], 1))
        ])
        
        best_acc = -1
        best_window = None

        for start in range(0, n_samples - m, step_size):
            window_idx = sorted_idx[start:start + m]
            window_features = all_features[window_idx]
            window_labels = labels[window_idx].numpy()

            
            W = BWSSelection.fit_krr(window_features, window_labels, lamb)

            
            logits = all_features @ W.T
            pred = logits.argmax(axis=1)
            acc = (pred == labels.numpy()).mean()

            if acc > best_acc:
                best_acc = acc
                best_window = window_idx

        print(f"[INFO] BWS best window acc={best_acc:.4f}")
        return best_window

    @staticmethod
    def fit_krr(X, y, lamb=1.0):
        classes = np.unique(y)
        W = []
        for c in classes:
            binary_y = (y == c).astype(float)
            w_c = np.linalg.solve(
                lamb * np.eye(X.shape[1]) + X.T @ X,
                X.T @ binary_y
            )
            W.append(w_c)
        return np.stack(W)
