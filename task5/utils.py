# -*- coding: utf-8 -*-
import os
import random
from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


def _resolve_data_file(data_path: str, filename: str = "poetryFromTang.txt") -> str:
    """
    在不改对外接口的前提下更鲁棒地定位数据文件：
    - 若 data_path 本身就是文件路径，直接用
    - 若是目录，尝试常见的几处组合
    - 若均失败，抛出带候选路径的异常
    """
    candidates = []

    # 1) 传入就是文件
    if os.path.isfile(data_path):
        return data_path

    # 2) 传入是目录：data_path/filename
    if os.path.isdir(data_path):
        candidates.append(os.path.join(data_path, filename))

    # 3) 以当前文件（utils.py）所在目录为基准
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(base_dir, data_path, filename))    # <utils_dir>/<data_path>/<file>
    candidates.append(os.path.join(base_dir, "data", filename))       # <utils_dir>/data/<file>

    # 4) 以运行时工作目录为基准（兼容你现在的调用）
    candidates.append(os.path.join(os.getcwd(), data_path, filename)) # <cwd>/<data_path>/<file>
    candidates.append(os.path.join(os.getcwd(), "data", filename))    # <cwd>/data/<file>

    for p in candidates:
        if os.path.isfile(p):
            return p

    raise FileNotFoundError(
        f"Cannot locate {filename}. Tried:\n  " + "\n  ".join(candidates)
    )

def read_data(path: str, max_length: int):
    """
    保持与你原始代码一致的行为：
    - 在遇到空行时，只有当当前poetry长度<=max_length才加入列表
    - 文件末尾的最后一首poetry不再检查max_length（与你原代码一致）
    """
    with open(path, 'r', encoding="utf8") as f:
        poetries_list = []
        poetry = []
        for line in f:
            line = line.strip()
            if not line:
                if len(poetry) + len(line) <= max_length:
                    if poetry:
                        poetries_list.append(poetry)
                        poetry = []
            else:
                poetry.append(line)
        if poetry:
            poetries_list.append(poetry)
        return poetries_list


class _Vocab:
    """最小可用Vocab，兼容 TEXT.vocab.stoi / TEXT.vocab.itos 的访问方式"""
    def __init__(self, itos: List[str], pad_token: str, unk_token: str):
        self.itos = itos
        self.stoi = defaultdict(lambda: self.stoi[unk_token])
        for i, tok in enumerate(itos):
            self.stoi[tok] = i
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.pad_index = self.stoi[pad_token]
        self.unk_index = self.stoi[unk_token]

    def __len__(self):
        return len(self.itos)


class _TextField:
    """
    一个轻量的 Field 替身，满足：
    - eos_token / batch_first / include_lengths 属性
    - build_vocab(dataset) 方法
    - vocab(stoi/itos/pad_index/unk_index) 属性
    """
    def __init__(self, eos_token: str = "[EOS]", batch_first: bool = True, include_lengths: bool = True):
        self.eos_token = eos_token
        self.batch_first = batch_first
        self.include_lengths = include_lengths

        # 与 torchtext.Field 类似的特殊符号
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"

        self.vocab = None  # 构建后赋值

    def build_vocab(self, dataset: Dataset):
        """
        从训练集统计词表。这里假定每个样本是 List[str] 形式的“token序列”（你的每一行诗句即一个token）。
        """
        counter = Counter()
        # 允许传入 Subset/自定义Dataset；只要求 __getitem__ 返回拥有 .text 的对象或dict
        for i in range(len(dataset)):
            item = dataset[i]
            tokens = item["text"] if isinstance(item, dict) else getattr(item, "text")
            counter.update(tokens)
        # vocab 顺序：special tokens -> 按频次
        specials = [self.pad_token, self.unk_token, self.eos_token]
        itos = specials + [tok for tok, _ in counter.most_common() if tok not in specials]
        self.vocab = _Vocab(itos, pad_token=self.pad_token, unk_token=self.unk_token)

    def numericalize(self, tokens: List[str]) -> List[int]:
        """
        把一个 token 序列转成 id 序列，并在末尾追加 eos_token（与 Field(eos_token=...) 的行为一致）
        """
        ids = [self.vocab.stoi[t] for t in tokens]
        ids.append(self.vocab.stoi[self.eos_token])
        return ids


class PoetryDataset(Dataset):
    """
    维持与原构造签名兼容：PoetryDataset(text_field, path, max_length, **kwargs)
    - 内部用 read_data 读出 List[List[str]]
    - 提供 .split([0.8,0.1,0.1]) 方法，保持你的调用风格
    - __getitem__ 返回拥有 .text 的对象（也支持字典访问），以适配 sort_key=lambda x: len(x.text) 这类习惯
    """
    def __init__(self, text_field: _TextField, path: str, max_length: int, **kwargs):
        super().__init__()
        self.text_field = text_field
        self.path = path
        self.max_length = max_length
        self._data = read_data(path, max_length)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx: int):
        # 返回 SimpleNamespace(text=...)，也可被 dict 方式容纳
        return SimpleNamespace(text=self._data[idx])

    def subset_from_indices(self, indices: List[int]):
        ds = PoetryDataset(self.text_field, self.path, self.max_length)
        ds._data = [self._data[i] for i in indices]
        return ds

    def split(self, split_ratio: List[float], seed: int = 2020) -> Tuple['PoetryDataset', 'PoetryDataset', 'PoetryDataset']:
        """
        模拟 torchtext 的 Dataset.split 接口：传入 [0.8,0.1,0.1] 比例，返回 (train, dev, test)
        """
        assert abs(sum(split_ratio) - 1.0) < 1e-6 and len(split_ratio) == 3
        n = len(self._data)
        idxs = list(range(n))
        random.Random(seed).shuffle(idxs)

        n_train = int(n * split_ratio[0])
        n_dev = int(n * split_ratio[1])
        n_test = n - n_train - n_dev

        train_idx = idxs[:n_train]
        dev_idx = idxs[n_train:n_train + n_dev]
        test_idx = idxs[n_train + n_dev:]

        return (
            self.subset_from_indices(train_idx),
            self.subset_from_indices(dev_idx),
            self.subset_from_indices(test_idx),
        )


class _Batch:
    """使 batch.text 存在，并为 (padded_ids, lengths) 的 Tuple，和原 BucketIterator 行为一致。"""
    def __init__(self, text_tuple):
        self.text = text_tuple


class _BucketIterator:
    """
    轻量替身，提供静态方法 .splits(...)，签名与常用参数保持一致。
    返回三个可迭代的 DataLoader，每个迭代出的元素是 _Batch，且 batch.text=(padded, lengths)
    """
    @staticmethod
    def _collate_fn(text_field: _TextField, device: str, sort_within_batch: bool):
        pad_idx = text_field.vocab.pad_index

        def _fn(batch: List[SimpleNamespace]):
            # 取出 tokens
            sequences = [b.text for b in batch]
            # 数值化并追加 EOS
            ids_lists = [torch.tensor(text_field.numericalize(seq), dtype=torch.long) for seq in sequences]
            lengths = torch.tensor([len(x) for x in ids_lists], dtype=torch.long)

            # 按长度排序（降序），模仿 sort_within_batch
            if sort_within_batch:
                sorted_idx = torch.argsort(lengths, descending=True)
                ids_lists = [ids_lists[i] for i in sorted_idx]
                lengths = lengths[sorted_idx]

            # padding
            padded = pad_sequence(ids_lists, batch_first=text_field.batch_first, padding_value=pad_idx)

            # 放到目标设备
            padded = padded.to(device)
            lengths = lengths.to(device)

            return _Batch((padded, lengths))

        return _fn

    @staticmethod
    def _make_loader(ds: Dataset, batch_size: int, device: str, sort_within_batch: bool, shuffle: bool):
        text_field = ds.text_field  # 数据集里保存了 field
        collate = _BucketIterator._collate_fn(text_field, device, sort_within_batch)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            collate_fn=collate,
            drop_last=False,
        )

    @staticmethod
    def splits(datasets: Tuple[Dataset, Dataset, Dataset],
               batch_sizes: Tuple[int, int, int],
               device: str = "cpu",
               sort_key=None,
               sort_within_batch: bool = True,
               repeat: bool = False,
               shuffle: bool = True):
        """
        参数保留但内部用不上 repeat / sort_key；保持对外接口不变。
        训练集默认 shuffle=True，验证/测试集 shuffle=False。
        """
        train_ds, dev_ds, test_ds = datasets
        bs_train, bs_dev, bs_test = batch_sizes

        train_loader = _BucketIterator._make_loader(train_ds, bs_train, device, sort_within_batch, shuffle=True if shuffle else False)
        dev_loader   = _BucketIterator._make_loader(dev_ds,   bs_dev,   device, sort_within_batch, shuffle=False)
        test_loader  = _BucketIterator._make_loader(test_ds,  bs_test,  device, sort_within_batch, shuffle=False)
        return train_loader, dev_loader, test_loader


def data_loader(eos_token: str = "[EOS]", batch_size: int = 32, device: str = "cpu",
                data_path: str = 'data', max_length: int = 128):
    """
    对外接口与返回保持不变：
    - 返回 (train_iter, dev_iter, test_iter, TEXT)
      其中 iter 的 batch 具有 batch.text=(padded_ids, lengths)
      TEXT 提供 .build_vocab(...) 和 .vocab(stoi/itos/pad_index/unk_index)
    """
    TEXT = _TextField(eos_token=eos_token, batch_first=True, include_lengths=True)
    data_file = _resolve_data_file(data_path, "poetryFromTang.txt")
    # 可选：print(f"[data_loader] Using data file: {data_file}")
    data_set = PoetryDataset(TEXT, data_file, max_length)
    train_data, dev_data, test_data = data_set.split([0.8, 0.1, 0.1])

    # 与原版一致：先基于 train_data 构建词表
    TEXT.build_vocab(train_data)

    # 迭代器（DataLoader 替身），保持同名调用方式
    train_iter, dev_iter, test_iter = _BucketIterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(batch_size, batch_size, batch_size),
        device=device,
        sort_key=lambda x: len(x.text),   # 只是占位，内部未直接使用
        sort_within_batch=True,
        repeat=False,
        shuffle=True
    )
    return train_iter, dev_iter, test_iter, TEXT
