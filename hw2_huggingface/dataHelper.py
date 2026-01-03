# hw2_huggingface/dataHelper.py

import os
import json
import random
from datasets import Dataset, DatasetDict, load_dataset

## * You can add more helper functions or modify function arguments if needed


def restaurant(sep_token: str):
    '''Load the ABSA restaurant dataset.'''
    
    ## TODO: the ABSA restaurant dataset.
    data_dir = "./data/SemEval14-res"
    
    # 加载train和test数据
    with open(os.path.join(data_dir, "train.json"), "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(os.path.join(data_dir, "test.json"), "r", encoding="utf-8") as f:
        test_data = json.load(f)
    
    # 获取所有polarity标签并建立映射
    all_polarities = set()
    for data_dict in [train_data, test_data]:
        for item in data_dict.values():
            all_polarities.add(item["polarity"])
    polarity_to_label = {p: idx for idx, p in enumerate(sorted(all_polarities))}
    
    # 处理数据：将term和sentence组合，并转换标签
    def process_data(data_dict):
        texts = []
        labels = []
        for item in data_dict.values():
            # 使用sep_token连接term和sentence
            text = f"{item['term']}{sep_token}{item['sentence']}"
            label = polarity_to_label[item["polarity"]]
            texts.append(text)
            labels.append(label)
        return texts, labels
    
    train_texts, train_labels = process_data(train_data)
    test_texts, test_labels = process_data(test_data)
    
    # 创建DatasetDict
    dataset = DatasetDict({
        "train": Dataset.from_dict({"text": train_texts, "label": train_labels}),
        "test": Dataset.from_dict({"text": test_texts, "label": test_labels})
    })
    
    return dataset


def laptop(sep_token: str):
    '''Load the ABSA laptop dataset.'''
    
    ## TODO: the ABSA laptop dataset.
    data_dir = "./data/SemEval14-laptop"
    
    # 加载train和test数据
    with open(os.path.join(data_dir, "train.json"), "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(os.path.join(data_dir, "test.json"), "r", encoding="utf-8") as f:
        test_data = json.load(f)
    
    # 获取所有polarity标签并建立映射
    all_polarities = set()
    for data_dict in [train_data, test_data]:
        for item in data_dict.values():
            all_polarities.add(item["polarity"])
    polarity_to_label = {p: idx for idx, p in enumerate(sorted(all_polarities))}
    
    # 处理数据：将term和sentence组合，并转换标签
    def process_data(data_dict):
        texts = []
        labels = []
        for item in data_dict.values():
            # 使用sep_token连接term和sentence
            text = f"{item['term']}{sep_token}{item['sentence']}"
            label = polarity_to_label[item["polarity"]]
            texts.append(text)
            labels.append(label)
        return texts, labels
    
    train_texts, train_labels = process_data(train_data)
    test_texts, test_labels = process_data(test_data)
    
    # 创建DatasetDict
    dataset = DatasetDict({
        "train": Dataset.from_dict({"text": train_texts, "label": train_labels}),
        "test": Dataset.from_dict({"text": test_texts, "label": test_labels})
    })
    
    return dataset


def acl(sep_token: str):
    '''Load the ACL-ARC dataset.'''
    
    ## TODO: the ACL-ARC dataset.
    data_dir = "./data/acl_sup"
    
    # 加载train和test数据（JSONL格式）
    def load_jsonl(file_path):
        texts = []
        labels = []
        label_set = set()
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line.strip())
                texts.append(item["text"])
                labels.append(item["label"])
                label_set.add(item["label"])
        return texts, labels, label_set
    
    train_texts, train_labels_raw, train_label_set = load_jsonl(os.path.join(data_dir, "train.jsonl"))
    test_texts, test_labels_raw, test_label_set = load_jsonl(os.path.join(data_dir, "test.jsonl"))
    
    # 获取所有标签并建立映射（字符串标签转数字）
    all_labels = sorted(train_label_set | test_label_set)
    label_to_idx = {label: idx for idx, label in enumerate(all_labels)}
    
    # 转换标签为数字
    train_labels = [label_to_idx[label] for label in train_labels_raw]
    test_labels = [label_to_idx[label] for label in test_labels_raw]
    
    # 创建DatasetDict
    dataset = DatasetDict({
        "train": Dataset.from_dict({"text": train_texts, "label": train_labels}),
        "test": Dataset.from_dict({"text": test_texts, "label": test_labels})
    })
    
    return dataset


def agnews(sep_token: str):
    '''Load the AGNews dataset (test set onlys).'''
    
    ## TODO: the AGNews dataset.
    import csv
    
    data_file = "./data/agnews_sup/agnews_sup.csv"
    
    # 读取CSV文件：第一列是label（从1开始），第二列是title，第三列是description
    texts = []
    labels = []
    with open(data_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                # 使用description作为text（第三列），label是第一列（需要减1，因为标签从0开始）
                label = int(row[0]) - 1  # 转换为0-based索引
                description = row[2]
                texts.append(description)
                labels.append(label)
    
    # 创建完整数据集
    full_dataset = Dataset.from_dict({"text": texts, "label": labels})
    
    # 随机分割为训练集和测试集，比例9:1，随机种子2025
    dataset = full_dataset.train_test_split(test_size=0.1, seed=2025)
    
    # 创建DatasetDict
    dataset_dict = DatasetDict({
        "train": dataset["train"],
        "test": dataset["test"]
    })
    
    return dataset_dict


def get_fs(dataset_name: str, sep_token: str, sample_size: int):
    '''
    Get few-shot dataset. Call this function inside `get_dataset` if needed.
    dataset_name: str, the name of the dataset
	sep_token: str, the sep_token used by tokenizer(e.g. '<sep>')
    sample_size: int, total number of samples per split (train/test)
    '''

    ## TODO: your code for preparing the few-shot dataset
    # 如果传入的是带_fs后缀的名称，去掉后缀
    if dataset_name.endswith("_fs"):
        dataset_name = dataset_name[:-3]
    
    # 首先加载完整数据集
    if dataset_name == "restaurant":
        full_dataset = restaurant(sep_token)
    elif dataset_name == "laptop":
        full_dataset = laptop(sep_token)
    elif dataset_name == "acl":
        full_dataset = acl(sep_token)
    elif dataset_name == "agnews":
        full_dataset = agnews(sep_token)
    else:
        raise ValueError(f"Unsupported dataset name for few-shot: {dataset_name}")
    
    # 从每个split中采样few-shot样本
    def sample_few_shot(split_dataset, total_samples):
        """从数据集中采样few-shot样本，尽量保持类别平衡"""
        texts = split_dataset["text"]
        labels = split_dataset["label"]
        
        # 按类别分组
        label_to_indices = {}
        for idx, label in enumerate(labels):
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)
        
        # 计算每个类别应该采样的数量
        num_classes = len(label_to_indices)
        samples_per_class = total_samples // num_classes
        remainder = total_samples % num_classes
        
        # 从每个类别中采样
        sampled_indices = []
        random.seed(42)  # 固定随机种子以保证可复现性
        
        # 先按类别顺序采样，确保类别平衡
        sorted_labels = sorted(label_to_indices.keys())
        for i, label in enumerate(sorted_labels):
            indices = label_to_indices[label]
            # 每个类别至少采样samples_per_class个，前remainder个类别多采样1个
            class_samples = samples_per_class + (1 if i < remainder else 0)
            # 如果该类别样本不足，则全部使用，不足的部分从其他类别补充
            class_samples = min(class_samples, len(indices))
            sampled = random.sample(indices, class_samples)
            sampled_indices.extend(sampled)
        
        # 如果总样本数不足，从所有剩余样本中随机补充
        if len(sampled_indices) < total_samples:
            all_indices = set(range(len(texts)))
            remaining_indices = list(all_indices - set(sampled_indices))
            needed = total_samples - len(sampled_indices)
            if len(remaining_indices) >= needed:
                additional = random.sample(remaining_indices, needed)
                sampled_indices.extend(additional)
            else:
                # 如果剩余样本也不足，则全部使用
                sampled_indices.extend(remaining_indices)
        
        # 随机打乱
        random.shuffle(sampled_indices)
        
        # 提取采样后的数据（只取前total_samples个，确保总数正确）
        sampled_indices = sampled_indices[:total_samples]
        sampled_texts = [texts[i] for i in sampled_indices]
        sampled_labels = [labels[i] for i in sampled_indices]
        
        return Dataset.from_dict({"text": sampled_texts, "label": sampled_labels})
    
    # 对train和test分别采样
    train_fs = sample_few_shot(full_dataset["train"], sample_size)
    test_fs = sample_few_shot(full_dataset["test"], sample_size)
    
    return DatasetDict({
        "train": train_fs,
        "test": test_fs
    })

## ! DO NOT change the function name or arguments
def get_dataset(dataset_name: str, sep_token: str) -> DatasetDict:
    '''
	dataset_name: str, the name of the dataset
	sep_token: str, the sep_token used by tokenizer(e.g. '<sep>')
	'''
    dataset = None

    ## TODO: your code for preparing the dataset

    if isinstance(dataset_name, str):
        ## TODO: implement for single dataset and few-shot dataset
        # 判断是supervised还是few-shot版本
        if dataset_name.endswith("_sup"):
            # 加载supervised版本
            base_name = dataset_name[:-4]  # 去掉"_sup"后缀
            if base_name == "restaurant":
                dataset = restaurant(sep_token)
            elif base_name == "laptop":
                dataset = laptop(sep_token)
            elif base_name == "acl":
                dataset = acl(sep_token)
            elif base_name == "agnews":
                dataset = agnews(sep_token)
            else:
                raise ValueError(f"Unsupported dataset: {dataset_name}")
        elif dataset_name.endswith("_fs"):
            # 加载few-shot版本
            base_name = dataset_name[:-3]  # 去掉"_fs"后缀
            dataset = get_fs(base_name, sep_token, sample_size=32)
        else:
            raise ValueError(f"Unsupported dataset name format: {dataset_name}")

    elif isinstance(dataset_name, list):
        ## TODO: implement for aggregation
        # 加载所有数据集
        datasets = []
        for name in dataset_name:
            if name.endswith("_sup"):
                base_name = name[:-4]
                if base_name == "restaurant":
                    ds = restaurant(sep_token)
                elif base_name == "laptop":
                    ds = laptop(sep_token)
                elif base_name == "acl":
                    ds = acl(sep_token)
                elif base_name == "agnews":
                    ds = agnews(sep_token)
                else:
                    raise ValueError(f"Unsupported dataset: {name}")
            elif name.endswith("_fs"):
                base_name = name[:-3]
                ds = get_fs(base_name, sep_token, sample_size=32)
            else:
                raise ValueError(f"Unsupported dataset name format: {name}")
            datasets.append(ds)
        
        # 聚合数据集：重新标记标签以避免重叠
        label_offset = 0
        train_texts = []
        train_labels = []
        test_texts = []
        test_labels = []
        
        for ds in datasets:
            # 获取当前数据集的最大标签值
            max_label = max(max(ds["train"]["label"]), max(ds["test"]["label"]))
            
            # 重新标记train数据
            for text, label in zip(ds["train"]["text"], ds["train"]["label"]):
                train_texts.append(text)
                train_labels.append(label + label_offset)
            
            # 重新标记test数据
            for text, label in zip(ds["test"]["text"], ds["test"]["label"]):
                test_texts.append(text)
                test_labels.append(label + label_offset)
            
            # 更新标签偏移量
            label_offset += max_label + 1
        
        # 创建聚合后的DatasetDict
        dataset = DatasetDict({
            "train": Dataset.from_dict({"text": train_texts, "label": train_labels}),
            "test": Dataset.from_dict({"text": test_texts, "label": test_labels})
        })

    else:
        raise ValueError("Unsupported dataset!")

    return dataset