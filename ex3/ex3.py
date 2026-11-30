%pip install --upgrade pip --quiet
%pip install notebook jupyter --quiet
%pip install nltk --quiet
%pip install spacy --quiet
%pip install numpy --quiet
%pip install scikit-learn --quiet
%pip install pandas --quiet
%pip install matplotlib seaborn --quiet
%pip install umap-learn --quiet
%pip install wget --quiet

import wget
import tarfile
import numpy as np
from sklearn.datasets import load_files
url = "https://www.cs.cornell.edu/people/pabo/movie-review-data/review_polarity.tar.gz"
filename = wget.download(url)
with tarfile.open(filename, "r:gz") as tar:
    tar.extractall()
movies = load_files(container_path="txt_sentoken",encoding="utf-8")
x, y = movies.data, movies.target
N_Doc = len(y)

print("N_Doc:", N_Doc)
print("Class distribution:", movies.target_names)
print("Counts:", np.bincount(y))

import numpy as np
from collections import Counter
import re
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

## NOTE: Even though we use the PyTorch module, we import it with the name 'torch', which was the original name.
import torch # torch provides basic functions, from setting a random seed (for reproducibility) to creating tensors.
import torch.nn as nn # torch.nn allows us to create a neural network.
import torch.nn.functional as F # nn.functional give us access to the activation and loss functions.
from torch.optim import Adam # optim contains many optimizers. Here, we're using SGD, stochastic gradient descent, specifically Adam.

# Set the device to GPU if available, otherwise CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# Tokenization
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
STOPWORDS = set(stopwords.words('english'))
def tokenize(doc):
  return [
    w for w in re.findall(r"[a-z']+", doc.lower())
    if w not in STOPWORDS
  ]
STOPWORDS -= {'no', 'not'}



class MLP_tf(nn.Module):
  def __init__(self, k, hidden1=16, hidden2=8, num_classes=2, dropout=0.3):
    super(MLP_tf, self).__init__()
    self.dense1 = nn.Linear(k, hidden1)
    self.dense2 = nn.Linear(hidden1, hidden2)
    self.dense3 = nn.Linear(hidden2, num_classes)
    self.dropout = nn.Dropout(dropout)

  def forward(self, input):
    d1 = F.relu(self.dense1(input))
    d1 = self.dropout(d1)

    d2 = F.relu(self.dense2(d1))
    d2 = self.dropout(d2)

    return self.dense3(d2)


# Dataset split to train/dev/test
set_splits = [0.5, 0.25, 0.25]
y = np.asarray(y)
N_Doc = len(y)
n_train = int(N_Doc * set_splits[0])
n_dev = int(N_Doc * set_splits[1])
x_train, y_train = x[:n_train], y[:n_train]
x_dev, y_dev = x[n_train:n_train+n_dev], y[n_train:n_train+n_dev]
x_test, y_test   = x[n_train+n_dev:N_Doc], y[n_train+n_dev:N_Doc]

# Term-Frequency/Vocab calculation
def compute_tf(vocab, vword_to_idx, doc):
  new_tf = np.zeros(len(vocab))
  words = tokenize(doc)
  for word in words:
    j = vword_to_idx.get(word)
    if j is not None:
      new_tf[j] += 1

  return new_tf
def calc_tf_all(docs, vocab, vword_to_idx, k=7):
  tf = np.array([compute_tf(vocab, vword_to_idx, d) for d in docs])
  sum_tfs = tf.sum(axis=0)
  sel = np.argsort(sum_tfs)[-k:]
  sel_vocab = [vocab[i] for i in sel]
  sel_idx = {w_: i for i, w_ in enumerate(sel_vocab)}
  return tf[:, sel], sel_vocab, sel_idx



# Logistic classifier Training/classification
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def train_logistic(X, y, epochs=1000, lr=0.1, lambda_reg = 0.01):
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
def classify_logistic(X, w, b):
  pred = sigmoid(np.dot(X, w) + b)
  pred_labels = (pred >= 0.5).astype(int)
  return pred_labels
def evaluate_logistic(X, y, w, b):
  pred_labels = classify_logistic(X,w,b)
  return np.mean(pred_labels == y)


# MLP classifier Training/classification
def train_mlp(X, y, k, epochs=100, lr=0.001, lambda_reg=0.01, dropout=0.3, X_dev=None, y_dev=None, history=None):
  model = MLP_tf(k, dropout=dropout).to(device)
  X = torch.tensor(X, dtype=torch.float32).to(device)
  y = torch.tensor(y, dtype=torch.long).to(device)
  if history is not None:
    X_dev = torch.tensor(X_dev, dtype=torch.float32).to(device)
    y_dev = torch.tensor(y_dev, dtype=torch.long).to(device)
  criterion = nn.CrossEntropyLoss()
  optimizer = Adam(model.parameters(), lr=lr, weight_decay=lambda_reg)

  for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(X), y)
    loss.backward()
    optimizer.step()

    if history is not None:
      model.eval()
      with torch.no_grad():
        history["train"].append(criterion(model(X), y).item())
        history["dev"].append(criterion(model(X_dev), y_dev).item())

  return model

def classify_mlp(X, model):
  model.eval()
  X = torch.tensor(X, dtype=torch.float32).to(device)
  with torch.no_grad():
    logits = model(X)
    predictions = torch.argmax(logits, dim=1)
  return predictions.cpu().numpy()
def evaluate_mlp(X, y, model):
    pred_labels = classify_mlp(X, model)
    return np.mean(pred_labels == y)


#  Majority classification
def classify_majority(X, w, b):
    majority = np.bincount(y_train).argmax()
    return np.full(X.shape[0], majority)


# Metrics
def calc_macro_f1(y_true, y_pred):
  f1_scores = []
  for cls in [0,1]:
    tp = np.sum((y_pred == cls) & (y_true == cls))
    fp = np.sum((y_pred == cls) & (y_true != cls))
    fn = np.sum((y_pred != cls) & (y_true == cls))
    acc = np.mean(y_pred == y_true)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    acc = np.mean(y_pred == y_true)
    f1 = (2 * precision * recall / (precision + recall) if precision + recall > 0 else 0)
    f1_scores.append(f1)
  return np.mean(f1_scores)

class Quality_Metrics:
  precision : float
  recall : float
  accuracy : float
  f1 : float
  pr_auc : float
  def __init__(self, precision, recall, accuracy, f1, pr_auc):
    self.precision = precision
    self.recall = recall
    self.accuracy = accuracy
    self.f1 = f1
    self.pr_auc = pr_auc
  def __add__(self, other):
    return Quality_Metrics(
        self.precision + other.precision,
        self.recall + other.recall,
        self.accuracy + other.accuracy,
        self.f1 + other.f1,
        self.pr_auc + other.pr_auc
    )
  def __truediv__(self, other):
    return Quality_Metrics(
        self.precision / other,
        self.recall / other,
        self.accuracy / other,
        self.f1 / other,
        self.pr_auc / other
    )

vocab = sorted(set(
  w.lower()
  for doc in x[0:int(N_Doc*set_splits[0])]
  for w in tokenize(doc)
  if w.lower() not in STOPWORDS
))
vword_to_idx = {w:idx for idx, w in enumerate(vocab)}

# train logistic
best_k_logistic, best_reg_logistic, best_acc_logistic = 0, 0, 0
for k in [10, 50, 200, 500]:
  X_train, vocab_k, idx_k = calc_tf_all(x_train, vocab, vword_to_idx, k)
  X_dev  = np.array([compute_tf(vocab_k, idx_k, d) for d in x_dev])

  for reg in [0.001, 0.01, 0.1, 1, 10]:
    w, b = train_logistic(X_train, y_train, epochs=100,lambda_reg=reg)
    acc = evaluate_logistic(X_dev, y_dev, w, b)
    if acc > best_acc_logistic:
      best_acc_logistic = acc
      best_k_logistic = k
      best_reg_logistic = reg

print("Logistic best k:", best_k_logistic)
print("Logistic best lambda_reg:", best_reg_logistic)



# train MLP
best_k_mlp, best_reg_mlp, best_acc_mlp, best_dropout = 0, 0, 0, 0
for k in [10, 50, 200, 500]:
  X_train, vocab_k, idx_k = calc_tf_all(x_train, vocab, vword_to_idx, k)
  X_dev  = np.array([compute_tf(vocab_k, idx_k, d) for d in x_dev])

  for reg in [0.001, 0.01, 0.1, 1, 10]:
    for dropout in [0.0, 0.3, 0.5]:
      mlp_model = train_mlp(
        X_train,
        y_train,
        k,
        epochs=100,
        lambda_reg=reg,
        dropout = dropout
      )

      acc = evaluate_mlp(X_dev, y_dev, mlp_model)
      if acc > best_acc_mlp:
        best_acc_mlp = acc
        best_k_mlp = k
        best_reg_mlp = reg
        best_dropout = dropout

print("MLP best k:", best_k_mlp)
print("MLP best lambda_reg:", best_reg_mlp)
print("MLP best dropout:", best_dropout)



# Logistic features
X_train_log, vocab_log, idx_log = calc_tf_all(
    x_train, vocab, vword_to_idx, best_k_logistic
)
X_dev_log = np.array([
    compute_tf(vocab_log, idx_log, d) for d in x_dev
])
X_test_log = np.array([
    compute_tf(vocab_log, idx_log, d) for d in x_test
])

# MLP features
X_train_mlp, vocab_mlp, idx_mlp = calc_tf_all(
    x_train, vocab, vword_to_idx, best_k_mlp
)
X_dev_mlp = np.array([
    compute_tf(vocab_mlp, idx_mlp, d) for d in x_dev
])
X_test_mlp = np.array([
    compute_tf(vocab_mlp, idx_mlp, d) for d in x_test
])




# Train one final time for the correct hyperparameters
w, b = train_logistic(X_train_log, y_train, epochs=100, lambda_reg=best_reg_logistic)
mlp_model = train_mlp(
  X_train_mlp,
  y_train,
  best_k_mlp,
  epochs=100,
  lambda_reg=best_reg_mlp,
  dropout=best_dropout
)

for set_name, X_log, X_mlp, my_y in [
    ("train", X_train_log, X_train_mlp, y_train),
    ("dev", X_dev_log, X_dev_mlp, y_dev),
    ("test", X_test_log, X_test_mlp, y_test),
]:
  metrics = []
  for cls in [0,1]:
    predictions_logistic = classify_logistic(X_log, w, b)
    predictions_majority = classify_majority(X_log, w, b)
    predictions_mlp = classify_mlp(X_mlp, mlp_model)
    for cidx, predictions in enumerate([predictions_logistic, predictions_majority, predictions_mlp]):
      tp = np.sum((predictions == cls) & (my_y == cls))
      fp = np.sum((predictions == cls) & (my_y != cls))
      fn = np.sum((predictions != cls) & (my_y == cls))
      acc = np.mean(predictions == my_y)
      precision = tp / (tp + fp) if tp + fp > 0 else 0
      recall = tp / (tp + fn) if tp + fn > 0 else 0
      acc = np.mean(predictions == my_y)
      f1 = (2 * precision * recall / (precision + recall) if precision + recall > 0 else 0)

      #This ok?
      scores = (predictions == cls).astype(int)
      pr_auc = average_precision_score(
          (my_y == cls).astype(int), scores
      )

      m = Quality_Metrics(precision, recall, acc, f1, pr_auc)
      metrics.append(
          ['+' if cls == 1 else '-',
          'logistic' if cidx == 0 else 'majority' if cidx == 1 else 'mlp', m]
      )

  total = 7*12
  pad = (total - len(set_name)) // 2
  print('-' * pad, end="");print(set_name, end="");print('-' * pad)
  print(f"{'class':>12}{'classifier':>12}{'acc':>12}{'prec':>12}{'recall':>12}{'f1':>12}{'auc':>12}")

  avgs = [Quality_Metrics(0,0,0,0,0), Quality_Metrics(0,0,0,0,0), Quality_Metrics(0,0,0,0,0)]
  for metric in metrics:
    m = metric[2]
    avgs[0 if metric[1] == 'majority' else 1 if metric[1] == 'logistic' else 2] += m
    print(f"{metric[0]:>12}{metric[1]:>12}{m.accuracy:>12.2f}{m.precision:>12.2f}{m.recall:>12.2f}{m.f1:>12.2f}{m.pr_auc:>12.2f}")
  for idx, avg in enumerate(avgs):
    avg /= 2 # 1 for (+) 1 for (-) for each classifier
    print(f"{'macro':>12}{'majority' if idx == 0 else 'logistic' if idx == 1 else 'mlp':>12}{avg.accuracy:>12.2f}{avg.precision:>12.2f}{avg.recall:>12.2f}{avg.f1:>12.2f}{avg.pr_auc:>12.2f}")
  print('-' * total)



mlp_train = []
mlp_dev = []

logistic_train = []
logistic_dev = []

majority_train = []
majority_dev = []

percentages = [0.1, 0.3, 0.7, 1]

for percentage in percentages:
  # Logistic regression subset
  n = int(percentage * len(X_train_log))
  X_subset_log = X_train_log[:n]
  y_subset = y_train[:n]

  # MLP subset
  X_subset_mlp = X_train_mlp[:n]

  # Train MLP
  mlp_model_subset = train_mlp(
    X_subset_mlp,
    y_subset,
    best_k_mlp,
    epochs=100,
    lambda_reg=best_reg_mlp,
    dropout=best_dropout
  )

  # Train logistic regression
  w_subset, b_subset = train_logistic(
    X_subset_log,
    y_subset,
    epochs=100,
    lambda_reg=best_reg_logistic
  )

  # MLP
  train_pred = classify_mlp(X_subset_mlp, mlp_model_subset)
  dev_pred = classify_mlp(X_dev_mlp, mlp_model_subset)
  mlp_train.append(calc_macro_f1(y_subset, train_pred))
  mlp_dev.append(calc_macro_f1(y_dev, dev_pred))

  # Logistic
  train_pred = classify_logistic(X_subset_log, w_subset, b_subset)
  dev_pred = classify_logistic(X_dev_log, w_subset, b_subset)
  logistic_train.append(calc_macro_f1(y_subset, train_pred))
  logistic_dev.append(calc_macro_f1(y_dev, dev_pred))

  # Majority
  majority = np.bincount(y_subset).argmax()
  train_pred = np.full(len(y_subset), majority)
  dev_pred = np.full(len(y_dev), majority)
  majority_train.append(calc_macro_f1(y_subset, train_pred))
  majority_dev.append(calc_macro_f1(y_dev, dev_pred))


# mlp plot
plt.figure(figsize=(7, 5))
plt.plot(percentages, mlp_train, marker='o', label='Training')
plt.plot(percentages, mlp_dev, marker='o', label='Development')
plt.title("MLP learning curve")
plt.xlabel("train split")
plt.ylabel("macro_f1")
plt.xticks(percentages, ['10%', '30%', '70%', '100%'])
plt.ylim(0, 1)
plt.legend()
plt.grid()
plt.show()

# logistic plot
plt.figure(figsize=(7, 5))
plt.plot(percentages, logistic_train, marker='o', label='Training')
plt.plot(percentages, logistic_dev, marker='o', label='Development')
plt.title("Logistic learning curve")
plt.xlabel("train split")
plt.ylabel("macro_f1")
plt.xticks(percentages, ['10%', '30%', '70%', '100%'])
plt.ylim(0, 1)
plt.legend()
plt.grid()
plt.show()

# majority plot
plt.figure(figsize=(7, 5))
plt.plot(percentages, majority_train, marker='o', label='Training')
plt.plot(percentages, majority_dev, marker='o', label='Development')
plt.title("Majority learning curve")
plt.xlabel("train split")
plt.ylabel("macro_f1")
plt.xticks(percentages, ['10%', '30%', '70%', '100%'])
plt.ylim(0, 1)
plt.legend()
plt.grid()
plt.show()


# Plot loss based on epochs
history = {"train": [], "dev": []}
train_mlp(X_train_mlp, y_train, best_k_mlp, epochs=100, lambda_reg=best_reg_mlp, dropout=best_dropout, X_dev=X_dev_mlp, y_dev=y_dev, history=history)
epochs = range(1, len(history["train"]) + 1)
best_epoch = np.argmin(history["dev"]) + 1
plt.figure(figsize=(7, 5))
plt.plot(epochs, history["train"], label="Training")
plt.plot(epochs, history["dev"], label="Development")
plt.axvline(best_epoch, color="gray", linestyle=":", label=f"Best epoch ({best_epoch})")
plt.title("MLP loss curves")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.legend()
plt.grid()
plt.show()


# Dataset stats plotting
labels = ["Training", "Development", "Test"]
counts = [1000, 500, 500]
percentages = [50, 25, 25]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(
  labels, counts,
  color=["#4C68A8", "#52B5A2", "#F2AF5A"],
  width=0.6
)
for bar, count, percentage in zip(bars, counts, percentages):
  ax.text(
    bar.get_x() + bar.get_width()/2,
    bar.get_height() + 20,
    f"{count} ({percentage}%)",
    ha="center", fontsize=11
  )
ax.set_title("Dataset stats",fontsize=14, fontweight="bold")
ax.set_ylabel("Number of Documents")
ax.set_ylim(0, 1200)
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()
doc_lengths = [len(tokenize(doc)) for doc in x]
print("Average document length:", np.mean(doc_lengths))
print("Vocabulary size:", len(vocab))
print("Training documents:", len(x_train))
print("Development documents:", len(x_dev))
print("Test documents:", len(x_test))


"""
> Dataset: The Cornell review polarity dataset (film reviews), with two classes, (+) and (-),
  of 1000 documents each. We split it into 50% train, 25% dev and 25% test.
> On the MLP development:
  1.) We lowercase and tokenize the reviews and remove common stopwords.
  2.) We build the vocabulary from the training set only and keep its k most frequent words.
  3.) Each document becomes a vector of size k, counting how many times each of these words appears in it.
  4.) The network (based on the lab code) has two hidden layers of 16 and 8 neurons, each with ReLU activation and dropout, and an output layer with two neurons, one for each class.
  5.) We train it on the training set for 100 epochs using Adam (lr=0.001) and cross-entropy loss, which does softmax, and then we do dropout and weight decay.
  6.) We try different combinations of k, lambda_reg and dropout, and keep the one best suited to the devset
  7.) With this combination we train once more. The predicted class is the one with the highest output.
  8.) We compute accuracy, precision, recall, f1 and pr_auc for each classifier and class as for the previous assignment.
  9.) We plot the learning curves, i.e. train and dev macro_f1 for increasing slices of the training set.
  10.) Finally we plot the train and dev loss per epoch and mark the epoch with the lowest dev loss.
"""
