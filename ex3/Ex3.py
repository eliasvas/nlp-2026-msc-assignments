
import copy, itertools, random, re, tarfile

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wget

from nltk.corpus import stopwords
from sklearn.datasets import load_files
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.optim import Adam

# To ensure reproducibility of the classifier
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
  torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

### Data + splitting to dev/test/train
url = "https://www.cs.cornell.edu/people/pabo/movie-review-data/review_polarity.tar.gz"
filename = wget.download(url)
with tarfile.open(filename, "r:gz") as tar:
  tar.extractall()
movies = load_files(container_path="txt_sentoken",encoding="utf-8")
x, y = movies.data, movies.target
N_Doc = len(y)
print("N_Doc:", N_Doc)


x_train, x_temp, y_train, y_temp = train_test_split(
  x, y,
  test_size=0.5,
  random_state=42,
  stratify=y
)
x_dev, x_test, y_dev, y_test = train_test_split(
  x_temp, y_temp,
  test_size=0.5,
  random_state=42,
  stratify=y_temp
)


### Stopwords, using NLTK here, didnt opt for the static array this time..
nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))
STOPWORDS -= {"no", "not"}

### Tokenization from ex2 pretty much
def tokenize(doc):
  return [
    w for w in re.findall(r"[a-z']+", doc.lower())
    if w not in STOPWORDS
  ]
vocab = sorted(set(w for doc in x_train for w in tokenize(doc)))
vword_to_idx = {w: i for i, w in enumerate(vocab)}


def compute_tf(vocab, vword_to_idx, doc):
  new_tf = np.zeros(len(vocab))
  for word in tokenize(doc):
    j = vword_to_idx.get(word)
    if j is not None:
      new_tf[j] += 1
  return new_tf

### Select the top-k featrues
def calc_tf_all(docs, vocab, vword_to_idx, k=7):
  tf = np.array([compute_tf(vocab, vword_to_idx, d) for d in docs])
  sum_tfs = tf.sum(axis=0)
  sel = np.argsort(sum_tfs)[-k:]
  sel_vocab = [vocab[i] for i in sel]
  sel_idx = {w_: i for i, w_ in enumerate(sel_vocab)}
  return tf[:, sel], sel_vocab, sel_idx


def tf_features(k):
  X_tr, vocab_k, idx_k = calc_tf_all(x_train, vocab, vword_to_idx, k)
  X_dv = np.array([compute_tf(vocab_k, idx_k, d) for d in x_dev])
  X_te = np.array([compute_tf(vocab_k, idx_k, d) for d in x_test])
  return X_tr, X_dv, X_te

### Also logisitic classifier from ex2
def sigmoid(z):
  return 1 / (1 + np.exp(-z))
def train_logistic(X, y, epochs=100, lr=1, lambda_reg = 0.01):
  w = np.zeros(X.shape[1])
  b = 0.0
  for epoch in range(epochs):
    z = np.dot(X, w) + b
    predictions = sigmoid(z)

    dw = np.dot(X.T, (predictions - y)) / X.shape[0]
    # regualrize
    dw += (lambda_reg / X.shape[0]) * w

    db = np.mean(predictions - y)

    w -= lr * dw
    b -= lr * db
  return w, b

### MLP NN, kinda crude
class MLP(nn.Module):
  def __init__(self, k, hidden, dropout):
    super(MLP, self).__init__()
    if hidden == (16, 8):
      self.network = nn.Sequential(
        nn.Linear(k, 16),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(8, 2)
      )
    elif hidden == (64,):
      self.network = nn.Sequential(
        nn.Linear(k, 64),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(64, 2)
      )
  def forward(self, input):
      return self.network(input)

def to_tensor(a, dtype=torch.float32):
  return torch.tensor(a, dtype=dtype).to(device)


def train_mlp(X_tr, y_tr, X_dv, y_dv, hidden, dropout, weight_decay, lr=0.001, max_epochs=200, patience=10, batch_size=64):
  X_tr, X_dv = to_tensor(X_tr), to_tensor(X_dv)
  y_tr, y_dv = to_tensor(y_tr, torch.long), to_tensor(y_dv, torch.long)

  model = MLP(X_tr.shape[1], hidden, dropout).to(device)
  criterion = nn.CrossEntropyLoss()
  optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

  history = {"train": [], "dev": []}
  best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0

  for epoch in range(1, max_epochs + 1):
    model.train()
    for idx in torch.randperm(len(X_tr), device=device).split(batch_size):
      optimizer.zero_grad()
      criterion(model(X_tr[idx]), y_tr[idx]).backward()
      optimizer.step()

    model.eval()
    with torch.no_grad():
      train_loss = criterion(model(X_tr), y_tr).item()
      dev_loss = criterion(model(X_dv), y_dv).item()
    history["train"].append(train_loss)
    history["dev"].append(dev_loss)

    if dev_loss < best_loss:
      best_loss, best_epoch, wait = dev_loss, epoch, 0
      best_state = copy.deepcopy(model.state_dict())
    else:
      wait += 1
      if wait >= patience:
        break

  model.load_state_dict(best_state)
  return model, history, best_epoch, best_loss


def proba_mlp(X, model):
  model.eval()
  with torch.no_grad():
    return torch.softmax(model(to_tensor(X)), dim=1).cpu().numpy()


### Hyper param tuning on devset
# 1. Logistic regression
best_log = None
for k, reg in itertools.product([10, 50, 200, 500], [0.001, 0.01, 0.1]):
  X_tr, X_dv, _ = tf_features(k)
  w, b = train_logistic(X_tr, y_train, lambda_reg=reg)
  acc = np.mean((sigmoid(X_dv @ w + b) >= 0.5) == y_dev)
  if best_log is None or acc > best_log["acc"]:
    best_log = {"acc": acc, "k": k, "reg": reg, "w": w, "b": b}
print(f"Logistic: k={best_log['k']}, lambda={best_log['reg']}, dev acc={best_log['acc']:.3f}")

# 2. MLP (using hyperparameter grid)
grid = {
  "hidden": [(16, 8), (64,)],
  "dropout": [0.3, 0.5],
  "weight_decay": [0, 1e-4, 1e-3],
}
best_mlp = None
for k in [10, 50, 200, 500]:
  X_tr, X_dv, _ = tf_features(k)
  for values in itertools.product(*grid.values()):
    params = dict(zip(grid.keys(), values))
    model, history, epoch, loss = train_mlp(X_tr, y_train, X_dv, y_dev, **params)
    if best_mlp is None or loss < best_mlp["loss"]:
      best_mlp = {"loss": loss, "k": k, "params": params, "model": model, "history": history, "epoch": epoch}
  print(f"  k={k} done, best dev loss so far: {best_mlp['loss']:.4f}")
print(f"MLP: k={best_mlp['k']}, {best_mlp['params']}, best epoch={best_mlp['epoch']}")


# Evaluate the models
log_X = tf_features(best_log["k"])
mlp_X = tf_features(best_mlp["k"])
majority = np.bincount(y_train).argmax()

rows = []
for i, (split, y_true) in enumerate([("train", y_train), ("dev", y_dev), ("test", y_test)]):
  p = sigmoid(np.dot(log_X[i], best_log["w"]) + best_log["b"])
  # one column of scores per class: [score for (-), score for (+)]
  scores = {
    "majority": np.tile(np.eye(2)[majority], (len(y_true), 1)),
    "logistic": np.column_stack([1 - p, p]),
    "mlp": proba_mlp(mlp_X[i], best_mlp["model"]),
  }
  for name, s in scores.items():
    pred = s.argmax(axis=1)
    prec, rec, f1, _ = precision_recall_fscore_support(
      y_true, pred, labels=[0, 1], zero_division=0
    )
    for cls, label in enumerate(["-", "+"]):
      rows.append({
        "split": split, "classifier": name, "class": label,
        "precision": prec[cls], "recall": rec[cls], "f1": f1[cls],
        "pr_auc": average_precision_score(y_true == cls, s[:, cls]),
      })

per_class = pd.DataFrame(rows)
macro = (per_class.drop(columns="class").groupby(["split", "classifier"], sort=False).mean().reset_index())

for title, table in [("Per class", per_class), ("Macro average", macro)]:
  for split in ["train", "dev", "test"]:
    print(f"\n=== {title}: {split} ===")
    print(table[table["split"] == split].drop(columns="split").to_string(index=False, float_format="{:.3f}".format))


# Plot the MLP loss curve
history = best_mlp["history"]
epochs = range(1, len(history["train"]) + 1)
plt.figure(figsize=(7, 5))
plt.plot(epochs, history["train"], label="Training")
plt.plot(epochs, history["dev"], label="Development")
plt.axvline(best_mlp["epoch"], color="gray", linestyle=":", label=f"Best epoch ({best_mlp['epoch']})")
plt.title("MLP loss curves")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("mlp_loss.png", dpi=150)
plt.show()


### Print dataset statistics
doc_lengths = [len(tokenize(d)) for d in x]
print("=== Dataset Statistics ===")
print(f"Average document length: {np.mean(doc_lengths):.2f}")
print(f"Vocabulary size: {len(vocab)}")

for name, data, labels in [("Training", x_train, y_train),("Development", x_dev, y_dev),("Test", x_test, y_test)]:
  print(f"{name}: {len(data)} documents, classes (-, +): {np.bincount(labels)}")


### Plot dataset sizes

names = ["Training", "Development", "Test"]
sizes = [len(x_train), len(x_dev), len(x_test)]

plt.figure(figsize=(7, 4))
bars = plt.bar(names, sizes, color=["#4C68A8", "#52B5A2", "#F2AF5A"])

for bar, size in zip(bars, sizes):
    plt.text(bar.get_x() + bar.get_width()/2, size + 10, str(size), ha="center")

plt.title("Dataset Statistics")
plt.ylabel("Number of Documents")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("dataset_stats.png", dpi=150)
plt.show()


