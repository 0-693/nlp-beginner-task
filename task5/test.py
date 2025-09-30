# -*- coding: utf-8 -*-

def read_data(path, max_length):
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


# 使用示例
if __name__ == "__main__":
    data = read_data('E:/project/nlp/nlp-beginner/task5/data/poetryFromTang.txt', max_length=512)
    # 可选：查看前两条
    print(data[:2])
