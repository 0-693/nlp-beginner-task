import os
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm, trange
from torch.optim import Adam
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from Model import RNN, CNN, LSTM   # 保持原有模型文件

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========= 与原脚本完全一致的参数 =========
train_epochs = 5
batch_size = 512
learning_rate = 0.001
max_seq_length = 48
num_classes = 5
dropout_rate = 0.1
data_path = "data"
clip = 5
embed_size = 200
glove_path = r"E:/project/nlp/nlp-beginner/embedding/glove.6B.200d.txt"
freeze = False
use_rnn = True
hidden_size = 256
num_layers = 1
bidirectional = True
use_lstm = False
num_filters = 200
kernel_sizes = [2, 3, 4]
UNK, PAD = '<unk>', '<pad>'
# =========================================


# ---------- 1. 读取 GloVe ----------
def load_glove(path):
    """返回 {word: np.ndarray(200,)} 和 维度"""
    vectors, dim = {}, None
    with open(path, encoding='utf-8') as f:
        for line in f:
            tokens = line.rstrip().split()
            word, vals = tokens[0], tokens[1:]
            if dim is None:
                dim = len(vals)
            vectors[word] = np.array(vals, dtype=np.float32)
    return vectors, dim


glove_dict, _ = load_glove(glove_path)


# ---------- 2. 数据集 ----------
class PhraseDataset(Dataset):
    def __init__(self, tsv_path, with_label=True):
        df = pd.read_csv(tsv_path, sep='\t')
        self.texts = df['Phrase'].astype(str).tolist()
        self.with_label = with_label
        if with_label:
            self.labels = torch.tensor(df['Sentiment'].values, dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = self.texts[idx].lower().split()
        if self.with_label:
            return tokens, self.labels[idx]
        return tokens


# ---------- 3. 构建 Vocab ----------
class Vocab:
    def __init__(self, texts):
        # 统计词频
        counter = {}
        for sent in texts:
            for w in sent:
                counter[w] = counter.get(w, 0) + 1
        # 词表
        self.itos = [UNK, PAD] + sorted(counter.keys())
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        # 初始化 embedding 矩阵
        self.vectors = self._build_embedding()

    def _build_embedding(self):
        matrix = np.random.normal(0, 0.01, (len(self.itos), embed_size)).astype(np.float32)
        for i, w in enumerate(self.itos):
            if w in glove_dict:
                matrix[i] = glove_dict[w]
        matrix[1] = 0.0   # PAD 向量置零
        return torch.from_numpy(matrix)

    def encode(self, tokens):
        return torch.tensor([self.stoi.get(t, self.stoi[UNK]) for t in tokens],
                            dtype=torch.long)


vocab = None   # 全局变量，将在 load_iters 中初始化


# ---------- 4. DataLoader ----------
def collate_fn(batch):
    if isinstance(batch[0], tuple):   # 训练/验证
        texts, labels = zip(*batch)
        # labels 是一堆 LongTensor，应该用 stack
        if isinstance(labels[0], torch.Tensor):
            labels = torch.stack(labels)
        else:
            labels = torch.tensor(labels, dtype=torch.long)
    else:                             # 测试
        texts, labels = batch, None

    encoded = [vocab.encode(s) for s in texts]
    lengths = torch.tensor([len(x) for x in encoded])
    padded = pad_sequence(encoded, batch_first=True, padding_value=vocab.stoi[PAD])

    # 降序排序
    sorted_idx = torch.argsort(lengths, descending=True)
    padded, lengths = padded[sorted_idx], lengths[sorted_idx]
    if labels is not None:
        labels = labels[sorted_idx]
    return (padded, lengths), labels



def load_iters(batch_size=512, device='cpu', data_path='data'):
    global vocab
    train_ds = PhraseDataset(os.path.join(data_path, 'train.tsv'), with_label=True)
    texts = [train_ds[i][0] for i in range(len(train_ds))]
    vocab = Vocab(texts)

    # 8:2 划分
    train_len = int(0.8 * len(train_ds))
    val_len = len(train_ds) - train_len
    train_ds, val_ds = random_split(train_ds, [train_len, val_len])

    train_iter = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            collate_fn=collate_fn, drop_last=False)
    dev_iter = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          collate_fn=collate_fn, drop_last=False)
    test_iter = DataLoader(PhraseDataset(os.path.join(data_path, 'test.tsv'),
                                         with_label=False),
                           batch_size=batch_size, shuffle=False,
                           collate_fn=collate_fn, drop_last=False)

    # 兼容旧接口
    class DummyField:
        def __init__(self, vocab):
            self.vocab = vocab
    TEXT = DummyField(vocab)
    LABEL = None
    return train_iter, dev_iter, test_iter, TEXT, LABEL


# ================== 主程序（与原脚本完全一致） ==================
if __name__ == "__main__":
    train_iter, dev_iter, test_iter, TEXT, LABEL = load_iters(batch_size, device, data_path)
    vocab_size = len(TEXT.vocab.itos)

    if use_lstm:
        model = LSTM(vocab_size, embed_size, hidden_size, num_layers, num_classes, bidirectional, dropout_rate)
    elif use_rnn:
        model = RNN(vocab_size, embed_size, hidden_size, num_layers, num_classes, bidirectional, dropout_rate)
    else:
        model = CNN(vocab_size, embed_size, num_classes, num_filters, kernel_sizes, dropout_rate)

    model.embed.weight.data.copy_(TEXT.vocab.vectors)
    if freeze:
        model.embed.weight.requires_grad = False
    model.to(device)

    optimizer = Adam(model.parameters(), lr=learning_rate)
    loss_func = nn.CrossEntropyLoss()
    from tensorboardX import SummaryWriter
    writer = SummaryWriter('logs', comment="rnn")
    loss_history = []

    for epoch in trange(train_epochs, desc="Epoch"):
        model.train()
        ep_loss = 0
        for step, (batch, labels) in enumerate(tqdm(train_iter, desc="Iteration")):
            inputs, lens = batch               # ← 先解包
            inputs = inputs.to(device)         # ← 分别搬到设备
            lens   = lens.to(device)
            labels = labels.to(device)

            outputs = model(inputs, lens)
            loss = loss_func(outputs, labels)
            ep_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

            if step % 10 == 0:
                loss_history.append(loss.item())
            writer.add_scalar('Train_Loss', loss.item(), epoch)
            if step % 10 == 0:
                tqdm.write(f'Epoch {epoch}, Step {step}, Loss {loss.item():.4f}')


        # evaluating
        model.eval()
        with torch.no_grad():
            corr_num = 0
            err_num = 0
            for batch, labels in dev_iter:
                inputs, lens = batch
                inputs = inputs.to(device)
                lens   = lens.to(device)
                labels = labels.to(device)

                outputs = model(inputs, lens)
                pred = outputs.argmax(1)
                corr_num += (pred == labels).sum().item()
                err_num  += (pred != labels).sum().item()
            tqdm.write(f'Epoch {epoch}, Accuracy {corr_num / (corr_num + err_num):.4f}')


    title = 'LSTM' if use_lstm else ('RNN' if use_rnn else 'CNN')
    plt.title(f'{title} Model')
    plt.plot(loss_history)
    plt.xlabel('Iterations')
    plt.ylabel('Training Loss')
    plt.show()

    # predicting
    model.eval()
    with torch.no_grad():
        predicts = []
        for batch, _ in test_iter:
            inputs, lens = batch
            outputs = model(inputs.to(device), lens.to(device))
            predicts.extend(outputs.argmax(1).cpu().numpy())

        test_df = pd.read_csv(os.path.join(data_path, 'test.tsv'), sep='\t')
        test_df['Sentiment'] = predicts
        test_df[['PhraseId', 'Sentiment']].set_index('PhraseId').to_csv('result.csv')