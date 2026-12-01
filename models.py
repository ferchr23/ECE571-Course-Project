from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier, LabelSpreading
import numpy as np
import torch 
from torch import nn, optim
from torch.utils.data import TensorDataset, DataLoader
import copy

def _to_loader (features, labels, batch_size=64, shuffle=False):
    """Standardize windowed input features and labels to be a tensor dataset for PyTorch RNN models.
    
    args:
        features - features of dataset, shape of (N (number of windows), K (size of window), F (number of features))
        labels - labels of dataset (N (number of windows))
    """
    # Make features and labels tensors, make labels shape (N, 1)
    dataset = TensorDataset(torch.as_tensor(features, dtype=torch.float32), torch.as_tensor(labels, dtype=torch.float32).unsqueeze(-1))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def train_and_predict_nb(train_features, train_labels, test_features):
    sklearn_nb = GaussianNB()
    sklearn_nb.fit(train_features, train_labels)
    sklearn_predictions = sklearn_nb.predict(test_features)
    return sklearn_predictions

def train_and_predict_knn(train_features, train_labels, test_features):
    sklearn_knn = KNeighborsClassifier(n_neighbors=7)
    sklearn_knn.fit(train_features, train_labels)
    sklearn_knn_predictions = sklearn_knn.predict(test_features)
    return sklearn_knn_predictions

def train_and_predict_rf(train_features, train_labels, test_features, seed):
    sklearn_rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    sklearn_rf.fit(train_features, train_labels)
    sklearn_rf_predictions = sklearn_rf.predict(test_features)
    return sklearn_rf_predictions

def train_and_predict_mlpc(train_features, train_labels, test_features, seed):
    sklearn_mlpc = MLPClassifier(hidden_layer_sizes=(100,), activation='tanh', max_iter=1000, random_state=seed)
    sklearn_mlpc.fit(train_features, train_labels)
    sklearn_mlpc_predictions = sklearn_mlpc.predict(test_features)
    return sklearn_mlpc_predictions

def train_and_predict_linreg(train_features, train_labels, test_features):
    sklearn_linreg = LinearRegression()
    sklearn_linreg.fit(train_features, train_labels)
    sklearn_linreg_predictions = sklearn_linreg.predict(test_features)
    return sklearn_linreg_predictions

def train_and_predict_mlpr(train_features, train_labels, test_features, seed):
    sklearn_mlpr = MLPRegressor(hidden_layer_sizes=(100,), activation='tanh', max_iter=1000, random_state=seed)
    sklearn_mlpr.fit(train_features, train_labels)
    sklearn_mlpr_predictions = sklearn_mlpr.predict(test_features)
    return sklearn_mlpr_predictions

def train_linreg(x_tr, y_tr):
    sklearn_linreg = LinearRegression()
    sklearn_linreg.fit(x_tr, y_tr)
    return sklearn_linreg

def train_mlpr(x_tr, y_tr, seed):
    sklearn_mlpr = MLPRegressor(hidden_layer_sizes=(100,), activation='tanh', max_iter=1000, random_state=seed)
    sklearn_mlpr.fit(x_tr, y_tr)
    return sklearn_mlpr

def predict_model(model, x_te):
    return model.predict(x_te)
    

class RecurrentRegressionModel(nn.Module):
    def __init__(self, num_feats, rnn_type, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        # If there is only 1 RNN layer, no dropout is needed, as it controls how much info is "saved"
        dropout = dropout if layers > 1 else 0.0
        rnn_type = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[rnn_type]
        # Create rnn layers of chosen type
        self.rnn = rnn_type(num_feats, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        # Create head linear layer to network, so an output can be taken
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        # input X is of shape (B (batches), K (size of window), F (number of features))
        out, _ = self.rnn(x)
        # out is of shape (B, K, hidden)
        # Feed in the last timestamp into the linear head to get output of shape (B, 1)
        return self.head(out[:, -1, :])

class TransformerRegressorModel(nn.Module):
    def __init__(self, num_feats, seq_len=12, d_model=64, nhead=4, layers=2, dropout=0.1):
        """
        
        num_feats - number of features in data
        seq_len - lenth of sequence in context window
        d_model - hidden dimensionality of model
        nhead - number of heads in multiheaded attention

        Positional encoding is used here, only 12 positions it works well
        d_model must be divisable by nhead
        Layer norm is done prior to attention, more reliable for small datasets
        """
        super().__init__()
        # Project the inputs from F (number of features) up to d_model (dimensionality of model)
        self.proj = nn.Linear(num_feats, d_model)
        # Learned positions in the sequence (Here sequence is size of the context window)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        # Making an Encoder only transformer model
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # project input to hidden size, and add learned positions
        h = self.proj(x) + self.pos
        # feed into transformer encoder layers
        h = self.encoder(h)
        # feed last token into the head layer, alternately may try h.mean(dim=1) in the future
        return self.head(h[:, -1, :])

def train_and_predict_sequence_reg(model, train_features, train_labels, test_features, seed, epochs=100, patience=10, lr=1e-3, batch_size=64, val_frac=0.15):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Create a chronological tail for validation on the training set
    n_val = int(len(train_features) * val_frac)
    # Shuffling the batches should not affect chronological splits of training and test, also have days encoded as cos / sin, so time can be calculated
    train_dl = _to_loader(train_features[:-n_val],train_labels[:-n_val],batch_size, shuffle=True)
    val_dl = _to_loader(train_features[-n_val:], train_labels[-n_val:],batch_size)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_function(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        # Skip gradient tracking during evaluation to save memory
        with torch.no_grad():
            val = sum(loss_function(model(xb.to(device)), yb.to(device)).item() * len(xb) for xb, yb in val_dl) / n_val
            if val < best:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()
    # Again, skip gradient tracking during eval to save memory
    with torch.no_grad():
        predictions = model(torch.as_tensor(test_features, dtype=torch.float32, device=device))
    return predictions.cpu().numpy().ravel()

class AutoEncoder(nn.Module):
    def __init__(self, num_feats, target_d):
        super().__init__()
        int_d1 = num_feats - int((num_feats - target_d)/2)
        int_d2 = int_d1 - int((num_feats - target_d)/4)
        self.encoder = nn.Sequential(
            nn.Linear(num_feats, int_d1),
            nn.ReLU(),
            nn.Linear(int_d1, int_d2),
            nn.ReLU(),
            nn.Linear(int_d2, target_d)
        )
        self.decoder = nn.Sequential(
            nn.Linear(target_d, int_d2),
            nn.ReLU(),
            nn.Linear(int_d2, int_d1),
            nn.ReLU(),
            nn.Linear(int_d1, num_feats)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def loss(self, x):
        return nn.functional.mse_loss(self(x), x)

def train_autoencoder(model, X_tr, seed, epochs=100, patience=10, lr=1e-3, batch_size=64, val_frac=0.15):
    torch.manual_seed(seed)
    X = torch.as_tensor(np.asarray(X_tr),dtype=torch.float32)

    # Create a chronological tail for validation on the training set
    n_val = int(len(X) * val_frac)
    train_dl = DataLoader(TensorDataset(X[:-n_val]),batch_size=batch_size, shuffle=True)
    X_val = X[-n_val:]

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad = float("inf"), None, 0  

    for epoch in range(epochs):
        model.train()
        for xb, in train_dl:
            opt.zero_grad()
            loss = model.loss(xb)
            loss.backward()
            opt.step()
        model.eval()

        # Skip gradient tracking during evaluation to save memory
        with torch.no_grad():
            val = model.loss(X_val).item()
            if val < best:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()
    return model

class VariationalAutoEncoder(nn.Module):
    def __init__(self, num_feats, target_d, beta=1.0):
        super().__init__()
        int_d1 = num_feats - int((num_feats - target_d)/2)
        int_d2 = int_d1 - int((num_feats - target_d)/4)
        self.beta = beta
        # Same first 4 encoder layers as autoencoder
        self.trunk = nn.Sequential(
            nn.Linear(num_feats, int_d1),
            nn.ReLU(),
            nn.Linear(int_d1, int_d2),
            nn.ReLU(),
        )
        # New encoding heads
        self.mu_head = nn.Linear(int_d2, target_d)
        self.logvar_head = nn.Linear(int_d2, target_d)

        # Decoder is identical
        self.decoder = nn.Sequential(
            nn.Linear(target_d, int_d2),
            nn.ReLU(),
            nn.Linear(int_d2, int_d1),
            nn.ReLU(),
            nn.Linear(int_d1, num_feats)
        )

    # Apply encoding, returning both head outputs
    def _posterior(self,x):
        h = self.trunk(x)
        return self.mu_head(h), self.logvar_head(h)

    # Give just the mean head output
    def encode(self,x):
        mu, _ = self._posterior(x)
        return mu

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self._posterior(x)
        # Sample when training the model, as VAE predicts within a region of variance when training
        if self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            # When not training, model just encodes to mean of prediction region
            z = mu
        return self.decode(z), mu, logvar

    def loss(self, x):
        recon, mu, logvar = self(x)
        recon_loss = ((recon - x) ** 2).sum(dim=1).mean()  # per sample, batch mean
        # Need a counterweight term to prevent VAE from converging back to a regular AE
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()
        return recon_loss + self.beta * kl


# Threshold raised for all self-training classifiers, as it was pseudo-labeling too many rows during the first iteration
def self_training_nb(x_tr, y_tr, x_te):
    clf = GaussianNB()
    self_training_model = SelfTrainingClassifier(clf, threshold=0.9)
    self_training_model.fit(x_tr, y_tr)
    predictions = self_training_model.predict(x_te)
    return predictions

def self_training_knn(x_tr, y_tr, x_te):
    clf = KNeighborsClassifier(n_neighbors=7)
    self_training_model = SelfTrainingClassifier(clf, threshold=0.9)
    self_training_model.fit(x_tr, y_tr)
    predictions = self_training_model.predict(x_te)
    return predictions

def self_training_rf(x_tr, y_tr, x_te, seed:int):
    clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    self_training_model = SelfTrainingClassifier(clf, threshold=0.9)
    self_training_model.fit(x_tr, y_tr)
    predictions = self_training_model.predict(x_te)
    return predictions

def self_training_mlp(x_tr, y_tr, x_te, seed:int):
    clf = MLPClassifier(hidden_layer_sizes=(100,), activation='tanh', max_iter=1000, early_stopping=True, n_iter_no_change=10, random_state=seed)
    self_training_model = SelfTrainingClassifier(clf, threshold=0.9)
    self_training_model.fit(x_tr, y_tr)
    predictions = self_training_model.predict(x_te)
    return predictions

def label_spreading_train_predict(x_tr, y_tr, x_te):
    # The default kernel for labelspreading is rbf, which creates too large of a matrix for my memory
    # Reduced it to KNN which is more sparse
    label_spread = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2, max_iter=100)
    label_spread.fit(x_tr, y_tr)

    predictions = label_spread.predict(x_te)
    # Return predictions and all assigned pseudo labels
    return predictions, label_spread.transduction_

# Given a base weak classifier, make two instances of the model with disjoint training features
def co_train(clf, x_tr, y_tr, x_te, cols_a, cols_b, k_per_class=300, threshold=0.9, max_iter=15):
    y = y_tr.copy()
    X_a, X_b = x_tr[cols_a].to_numpy(), x_tr[cols_b].to_numpy()
    classes = np.unique(y[y != -1])
    for _ in range(max_iter):
        lab, unlab = y != -1, np.where(y==-1)[0]
        if len(unlab) == 0:
            break
        h_a = clf().fit(X_a[lab], y[lab])
        h_b = clf().fit(X_b[lab], y[lab])

        new_lab = {}
        for h, Xv in [(h_a, X_a), (h_b, X_b)]:
            proba = h.predict_proba(Xv[unlab])
            pred, conf = h.classes_[proba.argmax(1)], proba.max(1)
            for c in classes:
                idx = np.where((pred == c) & (conf >= threshold))[0]
                top = idx[np.argsort(-conf[idx])][:k_per_class]
                for i in unlab[top]:
                    # If two models disagree, keep unlabeled
                    if new_lab.get(i, c) != c:
                        new_lab[i] = None
                    else:
                        new_lab[i] = c

        added = {i: c for i, c in new_lab.items() if c is not None}
        if not added:
            break

        y[list(added)] = list(added.values())
    
    lab = y != -1
    h_a = clf().fit(X_a[lab], y[lab])
    h_b = clf().fit(X_b[lab], y[lab])
    # Final prediction is an average of the two models
    proba = (h_a.predict_proba(x_te[cols_a].to_numpy()) + h_b.predict_proba(x_te[cols_b].to_numpy())) / 2
    # Return final predictions and final labels for diagnostics
    return h_a.classes_[proba.argmax(1)], y

# Using a early stopping version of MLP Classifier for problem 4, as otherwise self-training and co-training with it took far too long
def mlpc_with_early_stop(train_features, train_labels, test_features, seed):
    sklearn_mlpc = MLPClassifier(hidden_layer_sizes=(100,), activation='tanh', max_iter=1000, early_stopping=True, n_iter_no_change=10, random_state=seed)
    sklearn_mlpc.fit(train_features, train_labels)
    sklearn_mlpc_predictions = sklearn_mlpc.predict(test_features)
    return sklearn_mlpc_predictions

# Transfer Learning Recalibrate, using a logistic regression on the base model probabilities
def tl_recalibrate(P_src_k, y_tr, P_src_test):
    if len(np.unique(y_tr)) < 2:                     # if one class, revert to zero-shot
        return P_src_test.argmax(1)
    Z_tr, Z_te = np.log(P_src_k + 1e-3), np.log(P_src_test + 1e-3)   # RF gives exact zeros, so add a little noise (+1e-3)
    cal = LogisticRegression(C=1.0, max_iter=1000).fit(Z_tr, y_tr)
    return cal.predict(Z_te)

# Transfer Learning using base model prediction as a feature
def tl_pred_as_feat(X_k, P_src_k, y_tr, X_test, P_src_test, seed):
    F_tr  = np.hstack([X_k.to_numpy(),    P_src_k])      # original features + source class probabilities
    F_te = np.hstack([X_test.to_numpy(), P_src_test])

    # Now stack a new RF, using the new features
    model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1).fit(F_tr, y_tr)
    return model.predict(F_te)

# Transfer Learning MLP Classifier, with a feature extracting "body" and a classifier "head"
class MLPClassifierNet(nn.Module):
    def __init__(self, num_feats, n_classes, hidden=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_feats, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )
        # Reduce down to number of classes
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        return self.head(self.body(x))

def fit_tlclassifier(model, x, y, epochs, lr, seed, batch_size=64, params=None):
    # Set seed
    torch.manual_seed(seed)
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)                       # long labels for cross-entropy

    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()

    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

    model.eval()
    return model

def predict_classifier(model, x):
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy()

# Transfer learning fine-tuning using target data
def fine_tune(pretrained, X_k, y_k, mode, seed, epochs=50):
    # Make a copy of pretrained model, so nothing is modified
    model = copy.deepcopy(pretrained)
    # Freeze the body, just classifier head is updated
    if mode == "head":                                
        for p in model.body.parameters():
            p.requires_grad = False
        return fit_tlclassifier(model, X_k, y_k, epochs=epochs, lr=1e-2, batch_size=16,
                              params=model.head.parameters(), seed=seed)
    # Other option, a slow full model fine-tuning
    return fit_tlclassifier(model, X_k, y_k, epochs=epochs, lr=1e-4, batch_size=16, seed=seed)