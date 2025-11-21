#!/usr/bin/env python
# coding: utf-8

# # Importing Necessary Library

# In[182]:


import numpy as np


# # Sigmoid Function

# In[184]:


def sigmoid_basic(x, lam=1.0):
    return 1.0/(1.0+np.exp(-lam * x))

def sigmoid_stable(x, lam=1.0):
    #using tanh for numerical stability: sig(x) = 0.5*(1 + tanh(x/2)) to prevent NaN and for scaling
    return 0.5*(1.0+np.tanh(0.5*lam*x))

def dsigmoid_from_output(y,lam=1.0):
    return lam*y*(1.0-y)


# # Metrics

# In[186]:


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred)**2))

def r2_score(y_true, y_pred):
    diff = y_true - y_pred
    ss_res = float(np.sum(diff * diff))
    mean_y = float(np.mean(y_true))
    centered = y_true - mean_y
    ss_tot = float(np.sum(centered * centered))
    if ss_tot > 0.0:
        ratio = ss_res / ss_tot
        r2 = 1.0 - ratio
    else:
        r2 = 0.0
    return r2


# # Standardization

# In[188]:


def fit_standardizer(X):
    mu = np.mean(X, axis=0, keepdims=True)
    sigma = np.std(X, axis=0, keepdims=True) + 1e-8
    return mu, sigma

def apply_standardizer(X, mu, sigma):
    return (X - mu) / sigma


# # Loading The Dataset

# In[190]:


def load_dataset(filename="housing.csv", delimiter=","):
    data = np.genfromtxt(filename, delimiter=delimiter, dtype=float, skip_header=1)
    if np.isnan(data).any():
        data = np.genfromtxt(filename, delimiter=delimiter, dtype=float, skip_header=0)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    X = data[:, :-1].astype(float)
    y = data[:, -1].astype(float).reshape(-1, 1)
    return X, y


# # Model

# In[192]:


LAMBDA = 1e-3 # Regularization 

class MLP:
    def __init__(self, n_in, hidden_sizes, n_out, lr=0.01, lam=1.0, seed=42,stable_sigmoid=False, zclip=None, gclip=None, weight_decay=LAMBDA):
        rng = np.random.RandomState(seed)
        layer_sizes = [n_in] + list(hidden_sizes) + [n_out]
        self.W = []
        for i in range(len(layer_sizes)-1):
            fan_in,fan_out=layer_sizes[i], layer_sizes[i+1]
            limit = np.sqrt(6.0/(fan_in+fan_out))
            self.W.append(rng.uniform(-limit, limit, size=(fan_in, fan_out)))
        self.lr = float(lr)
        self.lam = float(lam)
        self.weight_decay = float(weight_decay)

        #to avoid overflow or Nan vlaues
        self.stable_sigmoid = bool(stable_sigmoid)
        if zclip is not None:
            self.zclip=float(zclip)
        else:
            self.zclip=None
        if gclip is not None:
            self.gclip=float(gclip)
        else:
            self.gclip=None
        if self.stable_sigmoid:
            self._sigmoid = sigmoid_stable
        else:
            self._sigmoid = sigmoid_basic

    def forward(self, X):
        A = [X]
        Z = []
        # sigmoid
        for i in range(len(self.W)-1):
            z = A[-1] @ self.W[i]
            if self.zclip is not None:
                z = np.clip(z, -self.zclip, self.zclip)
            a = self._sigmoid(z, self.lam)
            Z.append(z); A.append(a)
        # output(linear)
        z = A[-1] @ self.W[-1]
        if self.zclip is not None:
            z = np.clip(z, -self.zclip, self.zclip)
        a = z
        Z.append(z);
        A.append(a)
        return A, Z

    def backward(self, A, Z, y_true):
        y_pred = A[-1]
        delta = (y_true - y_pred) # output
        grads = [None]*len(self.W)
        # last layer grad
        grads[-1] = A[-2].T @ delta
        for i in range(len(self.W)-2, -1, -1):
            delta = (delta @ self.W[i+1].T) * dsigmoid_from_output(A[i+1], self.lam)
            grads[i] = A[i].T @ delta
        if self.gclip is not None:
            total_norm = 0.0
            for g in grads:
                total_norm += np.sum(g*g)
            total_norm = np.sqrt(total_norm) + 1e-12
            if total_norm > self.gclip:
                inv_norm = 1.0 / total_norm # compute inverse ratio
                scale = self.gclip * inv_norm # compute scale factor
                scaled_grads = [] # preparing new list for scaled gradients
                for g in grads:
                    new_g = g * scale
                    scaled_grads.append(new_g)
                # replace the original gradients
                grads = scaled_grads

        return grads

    def step(self, grads):
        for i in range(len(self.W)):
            self.W[i] = (1.0 - self.lr * self.weight_decay) * self.W[i] + self.lr * grads[i]

    def fit(self, X, y, epochs=1000, verbose=False, every=100):
        for ep in range(1, epochs+1):
            A, Z = self.forward(X)
            grads = self.backward(A, Z, y)
            self.step(grads)
            if verbose and (ep == 1 or ep % every == 0 or ep == epochs):
                yhat = A[-1]
                print(f"Epoch {ep:10d} | MSE={mse(y, yhat):.10f} | R2={r2_score(y, yhat):.10f}")

    def predict(self, X):
        return self.forward(X)[0][-1]


# # Fold Implementation

# In[194]:


def kfold_indices(n, k, seed=123):
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    splits = []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((train_idx, test_idx))
    return splits

def run_cv(X, y, k, hidden_sizes, lr, epochs=1000, seed_base=7,special=None):
    results = []
    splits = kfold_indices(len(X), k, seed=seed_base)
    for fold, (tr, te) in enumerate(splits, start=1):
        Xtr, Xte = X[tr], X[te]; ytr, yte = y[tr], y[te]
        mu, sig = fit_standardizer(Xtr) # standardize X per fold
        Xtr_s = apply_standardizer(Xtr, mu, sig)
        Xte_s = apply_standardizer(Xte, mu, sig)
        # standardize y per fold for stability
        ymu, ysig = float(np.mean(ytr)), float(np.std(ytr) + 1e-8)
        ytr_s = (ytr - ymu) / ysig
        #building model
        model_kwargs = dict(n_in=X.shape[1], hidden_sizes=hidden_sizes, n_out=1,lr=lr, lam=1.0, seed=seed_base+fold,weight_decay=LAMBDA)
        if special:model_kwargs.update(stable_sigmoid=bool(special.get('stable_sigmoid', False)),zclip=special.get('zclip', None),gclip=special.get('gclip', None))
        else:model_kwargs.update(stable_sigmoid=False, zclip=None, gclip=None)

        model = MLP(**model_kwargs)
        model.fit(Xtr_s, ytr_s, epochs=epochs, verbose=False)
        ytr_pred_s = model.predict(Xtr_s)
        yte_pred_s = model.predict(Xte_s)
        ytr_pred = ytr_pred_s * ysig + ymu
        yte_pred = yte_pred_s * ysig + ymu
        tr_mse, te_mse = mse(ytr, ytr_pred), mse(yte, yte_pred)
        tr_r2,  te_r2  = r2_score(ytr, ytr_pred), r2_score(yte, yte_pred)
        results.append((tr_mse, te_mse, tr_r2, te_r2))
        print(f"  Fold {fold}/{k}: Train MSE={tr_mse:.4f}, Test MSE={te_mse:.4f}, Train R2={tr_r2:.4f}, Test R2={te_r2:.4f}")
    return np.array(results)

def stats(x):
    n=len(x)
    mean_val=float(np.mean(x))
    if n>1:std_val=float(np.std(x, ddof=1))
    else:std_val=0.0
    return mean_val, std_val


def summarize(tag, res):
    trm,tem,trr,ter=res[:, 0], res[:, 1], res[:, 2], res[:, 3]
    trm_mu, trm_sd=stats(trm)
    tem_mu, tem_sd=stats(tem)
    trr_mu, trr_sd=stats(trr)
    ter_mu, ter_sd=stats(ter)
    print(f"Train MSE: {trm_mu:.4f} ± {trm_sd:.4f}")
    print(f"Test  MSE: {tem_mu:.4f} ± {tem_sd:.4f}") 
    print(f"Train R2 : {trr_mu:.4f} ± {trr_sd:.4f}")
    print(f"Test  R2 : {ter_mu:.4f} ± {ter_sd:.4f}")



# # Main Function

# In[196]:


if __name__ == '__main__':
    X, y = load_dataset('housing.csv')
    print(f'Loaded dataset: X={X.shape}, y={y.shape}')

    # Custom run using user inputs
    try:
        n_in = int(input(f'Enter no. of input neurons (default {X.shape[1]}): ') or X.shape[1])
    except:
        n_in = X.shape[1]
    if n_in < X.shape[1]:
        print(f'Using first {n_in} features of {X.shape[1]}.')
        X = X[:, :n_in]
    elif n_in > X.shape[1]:
        print(f'Requested {n_in} > available {X.shape[1]}. Hence, using all features.')
        n_in = X.shape[1]

    try:
        n_out = int(input('Enter no. of output neurons (default 1): ') or 1)
    except:
        n_out = 1

    try:
        num_hlayers = int(input('Enter no. of hidden layers (1–3, default 1): ') or 1)
    except:
        num_hlayers = 1
    try:
        hs_text = input("Enter neurons per hidden layer (e.g., '3' or '4,4' or '3,4,5'): ").strip()
        if hs_text:
            hs_text = hs_text.replace(',', ' ')
            parts = hs_text.split()
            hidden_sizes = []          
            for t in parts:         
                value = int(t)       
                hidden_sizes.append(value) 
        else:
            hidden_sizes = [3] * num_hlayers
        if len(hidden_sizes) != num_hlayers:
            print(f'Expected {num_hlayers} sizes, got {len(hidden_sizes)}. Using {[3]*num_hlayers}.')
            hidden_sizes = [3]*num_hlayers
    except:
        hidden_sizes = [3]*num_hlayers

    try:
        lr_user = float(input('Enter learning rate for custom run (e.g., 0.01): ') or 0.01)
    except:
        lr_user = 0.01

    custom_special = dict(stable_sigmoid=True, zclip=60.0, gclip=5.0)

    print('\nCustom Run — train/test via 5-fold & 10-fold\n')
    res5 = run_cv(X, y, k=5,hidden_sizes=hidden_sizes, lr=lr_user, epochs=1000, seed_base=101, special=custom_special)
    summarize('5 Fold:', res5)
    res10 = run_cv(X, y, k=10,hidden_sizes=hidden_sizes, lr=lr_user, epochs=1000, seed_base=201, special=custom_special)
    summarize('10 Fold:', res10)

    print('Cases:')  # for the 3 cases
    cases = [
        # applying stability sigmoid function only for a) as I was getting NaN value
        ('(a) H=3, lr=0.01',   [3],  0.01,   dict(stable_sigmoid=True, zclip=60.0, gclip=5.0)),
        # default sigmoid (no extra stabilization)
        ('(b) H=4, lr=0.001',  [4],  0.001,  None),
        ('(c) H=5, lr=0.0001', [5],  0.0001, None),
    ]
    for label, Hs, LR, special in cases:
        print(f'\nCase {label}\n')
        r5  = run_cv(X, y, k=5,  hidden_sizes=Hs, lr=LR, epochs=1000, seed_base=300, special=special)
        summarize(f'Case {label} - 5-fold', r5)
        r10 = run_cv(X, y, k=10, hidden_sizes=Hs, lr=LR, epochs=1000, seed_base=400, special=special)
        summarize(f'Case {label} - 10-fold', r10)


# In[ ]:




