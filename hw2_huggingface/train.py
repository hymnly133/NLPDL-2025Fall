import os
import sys
import logging
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch

# import torch_npu ## Uncomment this line if you are using Ascend NPU

from datasets import Dataset, DatasetDict
import transformers
from transformers import (
    AutoConfig,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    ## TODO: import other classes you need
    HfArgumentParser,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)
import evaluate
import peft
import adapters
from adapters import AdapterConfig, SeqBnConfig
import wandb
import random
from .dataHelper import get_dataset

# os.environ["WANDB_MODE"] = "offline" ## Uncomment this line if you cannot connect to wandb server


@dataclass
class BaseArgs:
    """Base arguments for the training script."""

    ## TODO: define your arguments here and set default values or fields
    dataset: str = field(
        default=None,
        metadata={"help": "The name of the dataset to use for the training."},
    )
    model_name: str = field(
        default=None,
        metadata={"help": "The name of the model to use for the training."},
    )
    sep_token: str = field(
        default="<SEP>",
        metadata={"help": "The separator token to use for the dataset."},
    )  # default "<SEP>"
    peft: str = field(
        default=None, metadata={"help": "The PEFT method to use for the training."}
    )
    max_length: int = field(
        default=256, metadata={"help": "The maximum length of the input sequence."}
    )


@dataclass
class AdapterArgs:
    """Arguments for Adapter."""

    # rank: int
    # alpha: int
    # dropout: float


@dataclass
class LoraArgs:
    """Arguments for LoRA."""

    ## TODO: define your arguments here and set default values or fields
    rank: int = field(default=16, metadata={"help": "The rank of the LoRA modules."})
    alpha: int = field(default=16, metadata={"help": "The alpha of the LoRA modules."})
    dropout: float = field(
        default=0.1, metadata={"help": "The dropout of the LoRA modules."}
    )


logger = logging.getLogger(__name__)


def print_trainable_parameters(model):
    """
    Print out the number of trainable parameters in the model.
    transformers models have a `print_trainable_parameters` method, but not all models have it.
    """

    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params:,} || "
        f"all params: {all_params:,} || "
        f"trainable%: {100 * trainable_params / all_params:.2f}%"
    )


def parse_arguments() -> Tuple[BaseArgs, TrainingArguments, AdapterArgs, LoraArgs]:
    """Parse command line arguments into dataclasses."""

    ## TODO: parse arguments
    parser = HfArgumentParser((BaseArgs, TrainingArguments, AdapterArgs, LoraArgs))
    base_args, train_args, adapter_args, lora_args = (
        parser.parse_args_into_dataclasses()
    )
    # print(base_args)
    # print(train_args)
    # print(adapter_args)
    # print(lora_args)
    return base_args, train_args, adapter_args, lora_args


def set_random_seed(seed: int) -> None:
    """Set random seed for training."""

    ## TODO: set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_logger() -> None:
    """Set up the logger to print messages to stdout."""

    ## TODO: set up logging
    logger.setLevel(logging.DEBUG)

    # 创建文件处理器
    file_handler = logging.FileHandler("my_logger.log")
    file_handler.setLevel(logging.DEBUG)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 设置日志格式
    formatter = logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s]: %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 将处理器添加到日志记录器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.debug("Logger setup complete!")


def load_data(dataset_name: str, sep_token: str = "<SEP>") -> Tuple[DatasetDict, int]:
    """Load dataset and return the number of labels."""

    ## TODO: load dataset using `get_dataset()`
    raw_dataset = get_dataset(dataset_name, sep_token)
    # num_labels = None  # set the number of labels according to dataset
    # 获取标签数量：数据集使用 Dataset.from_dict 创建，label 是 Value 类型
    # 需要从数据中计算标签数量，使用 max(label) + 1（假设标签从0开始连续编号）
    train_max_label = max(raw_dataset["train"]["label"])
    if "test" in raw_dataset:
        test_max_label = max(raw_dataset["test"]["label"])
        num_labels = max(train_max_label, test_max_label) + 1
    else:
        num_labels = train_max_label + 1
    return raw_dataset, num_labels


def get_model(model_name: str, num_labels: int):
    """Load model and tokenizer."""

    ## TODO: get model and tokenizer
    config = AutoConfig.from_pretrained(model_name)
    config.num_labels = num_labels
    print(config)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, config=config
    )
    # model = None  # use AutoModelFor???

    ## TODO: set pad_token for tokenizer and model (Why?)
    # 设置 pad_token 的原因：
    # 1. 批处理时需要将不同长度的序列 padding 到相同长度
    # 2. 模型需要知道哪个 token 是 padding，以便在计算损失时忽略它
    # 3. 某些模型（如 GPT-2）默认没有 pad_token，需要手动设置
    if tokenizer.pad_token is None:
        # 如果 tokenizer 没有 pad_token，使用 eos_token 作为 pad_token
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 同步更新 model 的 config 中的 pad_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    return tokenizer, model


def tokenize_data(raw_dataset, tokenizer, max_length: int = 256):
    """Tokenize the dataset."""

    ## TODO: tokenize dataset using tokenizer and dataset.map()
    def tokenize_function(examples):
        # Tokenize text without padding (padding will be done by DataCollator)
        tokenized = tokenizer(
            examples["text"], padding=False, max_length=max_length, truncation=True
        )
        # Preserve the label field
        tokenized["label"] = examples["label"]
        return tokenized

    train_dataset = raw_dataset["train"].map(tokenize_function, batched=True)
    eval_dataset = raw_dataset["test"].map(tokenize_function, batched=True)
    return train_dataset, eval_dataset


def get_lora_model(model, lora_args):
    """Initialize the model with LoRA modules."""

    ## TODO: use LoRA to wrap your model
    config = peft.LoraConfig(
        r=lora_args.rank,
        lora_alpha=lora_args.alpha,
        lora_dropout=lora_args.dropout,
        task_type=peft.TaskType.SEQ_CLS,
    )
    model = peft.get_peft_model(model, config)
    print_trainable_parameters(model)
    return model


def get_adapter_model(model, adapter_args):
    """Initialize the model with Bottleneck Adapter modules."""

    ## TODO: use Adapter to wrap your model
    # 使用 SeqBnConfig 创建 Bottleneck Adapter 配置（适用于序列分类任务）
    # 使用默认配置，如果需要可以添加参数
    adapter_config = SeqBnConfig()

    # 添加 adapter 到模型
    model.add_adapter("bottleneck_adapter", config=adapter_config)

    # 激活 adapter
    model.set_active_adapters("bottleneck_adapter")

    # 只训练 adapter 参数，冻结其他参数
    model.train_adapter("bottleneck_adapter")

    print_trainable_parameters(model)
    return model


def get_data_collator(tokenizer, max_length: int = 256):
    """Define data collator for padding."""

    ## TODO: define data collator
    data_collator = DataCollatorWithPadding(
        tokenizer, padding="max_length", max_length=max_length
    )
    return data_collator


def compute_metrics(pred) -> Dict[str, float]:
    """Compute accuracy, macro F1 and micro F1."""

    ## TODO: compute metrics with `evaluate` package
    predictions = pred.predictions.argmax(axis=1)
    references = pred.label_ids

    # 计算 accuracy
    accuracy_metric = evaluate.load("accuracy")
    accuracy_result = accuracy_metric.compute(
        predictions=predictions, references=references
    )
    accuracy = accuracy_result["accuracy"]

    # 使用 precision 和 recall 计算不同的 F1 分数
    # F1 = 2 * (precision * recall) / (precision + recall)
    f1 = evaluate.load("f1")
    macro_f1 = f1.compute(
        predictions=predictions, references=references, average="macro"
    )["f1"]
    micro_f1 = f1.compute(
        predictions=predictions, references=references, average="micro"
    )["f1"]
    weighted_f1 = f1.compute(
        predictions=predictions, references=references, average="weighted"
    )["f1"]

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "weighted_f1": weighted_f1,
    }


def get_trainer(model, train_args, train_dataset, eval_dataset, data_collator):
    """Define Trainer for training and evaluation."""

    ## TODO: define Trainer with appropriate arguments
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    # trainer = None
    return trainer


def main():
    # Parse arguments
    base_args, train_args, adapter_args, lora_args = parse_arguments()

    # Set seed before initializing model.
    set_random_seed(train_args.seed)

    # Set up logging
    set_logger()

    # load dataset
    raw_dataset, num_labels = load_data(base_args.dataset, base_args.sep_token)

    # get model and tokenizer
    tokenizer, model = get_model(base_args.model_name, num_labels)

    # tokenize dataset
    train_result, eval_result = tokenize_data(
        raw_dataset, tokenizer, base_args.max_length
    )

    # peft method
    if base_args.peft != None:
        if base_args.peft.lower() == "lora":
            model = get_lora_model(model, lora_args)
        elif base_args.peft.lower() == "adapter":
            model = get_adapter_model(model, adapter_args)
        else:
            raise ValueError("Unsupported PEFT method!")

    data_collator = get_data_collator(tokenizer)

    ## TODO: initialize wandb and set config
    wandb_config = {
        "epoch": train_args.num_train_epochs,
        "batch_size": train_args.train_batch_size,
        "lr": train_args.learning_rate,
        "seed": train_args.seed,
        "max_length": base_args.max_length,
        "num_labels": num_labels,
        "peft": base_args.peft,
        "rank": lora_args.rank if base_args.peft == "lora" else None,
        "alpha": lora_args.alpha if base_args.peft == "lora" else None,
        "dropout": lora_args.dropout if base_args.peft == "lora" else None,
    }  # set your config
    wandb.init(
        project="NLPDL-2025Fall-HW2",
        name=f"{base_args.dataset}-{base_args.model_name}-{base_args.peft if base_args.peft else 'full'}",
        config=wandb_config,
    )

    trainer = get_trainer(
        model, train_args, train_result, eval_result, data_collator
    )  ## TODO: implement get_trainer() function
    if train_args.do_train:
        logger.info("*** Train ***")
        ## TODO: define Trainer and start training
        train_result = trainer.train()
        metrics = trainer.evaluate()

        ## TODO: save model, state and metricss
        trainer.save_model(train_args.output_dir)
        trainer.save_state()
        trainer.save_metrics(split="eval", metrics=metrics)

    if train_args.do_eval:
        logger.info("*** Evaluation ***")

        ## TODO: run evaluation and get metrics
        metrics = trainer.evaluate()

        ## TODO: log metrics
        wandb.log(metrics)

    if train_args.do_predict:
        logger.info("*** Predict ***")
        ## TODO: predict without checking, and save the results to `predict_results.txt`
        results = trainer.predict(eval_result)
        # wandb.log(metrics)
        with open(train_args.output_dir + "/predict_results.txt", "w") as f:
            f.write(str(results.predictions))


if __name__ == "__main__":
    main()
