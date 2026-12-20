
import os
import json
import inspect
import numpy as np
import torch

from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# =========================
# 1. 基本配置
# =========================

MODEL_NAME = "google-bert/bert-base-chinese"

DATA_PATH = "data/chnsenticorp"
MODEL_OUTPUT = "models/bert-chinese-sentiment"
RESULT_PATH = "results"

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-5

os.makedirs(MODEL_OUTPUT, exist_ok=True)
os.makedirs(RESULT_PATH, exist_ok=True)

print("=" * 50)
print("中文 BERT 情感分析模型微调")
print("=" * 50)

print("PyTorch版本:", torch.__version__)
print("运行设备:", "GPU" if torch.cuda.is_available() else "CPU")


# =========================
# 2. 加载数据集
# =========================

print("\n正在加载本地数据集...")

dataset = load_from_disk(DATA_PATH)

print("训练集:", len(dataset["train"]))
print("验证集:", len(dataset["validation"]))
print("测试集:", len(dataset["test"]))


# =========================
# 3. 加载分词器
# =========================

print("\n正在加载中文 BERT 分词器...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# =========================
# 4. 中文文本分词
# =========================

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH
    )


print("\n正在处理中文文本...")

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# =========================
# 5. 加载二分类模型
# =========================

print("\n正在加载 BERT 分类模型...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "负面",
        1: "正面"
    },
    label2id={
        "负面": 0,
        "正面": 1
    }
)


# =========================
# 6. 评价指标
# =========================

def compute_metrics(eval_pred):
    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            zero_division=0
        )
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }


# =========================
# 7. 配置训练参数
# =========================

training_kwargs = {
    "output_dir": MODEL_OUTPUT,
    "num_train_epochs": EPOCHS,
    "per_device_train_batch_size": BATCH_SIZE,
    "per_device_eval_batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": 0.01,
    "logging_steps": 50,
    "save_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "f1",
    "greater_is_better": True,
    "save_total_limit": 2,
    "report_to": "none",
    "dataloader_num_workers": 0,
    "seed": 42
}

# 兼容不同版本 Transformers 的参数名称
argument_parameters = inspect.signature(
    TrainingArguments.__init__
).parameters

if "eval_strategy" in argument_parameters:
    training_kwargs["eval_strategy"] = "epoch"
else:
    training_kwargs["evaluation_strategy"] = "epoch"

training_args = TrainingArguments(**training_kwargs)


# =========================
# 8. 创建 Trainer
# =========================

trainer_kwargs = {
    "model": model,
    "args": training_args,
    "train_dataset": tokenized_dataset["train"],
    "eval_dataset": tokenized_dataset["validation"],
    "data_collator": data_collator,
    "compute_metrics": compute_metrics
}

trainer_parameters = inspect.signature(
    Trainer.__init__
).parameters

if "processing_class" in trainer_parameters:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer

trainer = Trainer(**trainer_kwargs)


# =========================
# 9. 开始训练
# =========================

print("\n开始模型微调...")
print("训练轮数:", EPOCHS)
print("批次大小:", BATCH_SIZE)
print("学习率:", LEARNING_RATE)

train_result = trainer.train()

print("\n模型训练完成！")


# =========================
# 10. 保存最佳模型
# =========================

print("\n正在保存模型...")

trainer.save_model(MODEL_OUTPUT)
tokenizer.save_pretrained(MODEL_OUTPUT)


# =========================
# 11. 保存训练结果
# =========================

train_metrics = {
    key: float(value)
    for key, value in train_result.metrics.items()
    if isinstance(value, (int, float, np.number))
}

eval_metrics = trainer.evaluate(
    eval_dataset=tokenized_dataset["validation"]
)

eval_metrics = {
    key: float(value)
    for key, value in eval_metrics.items()
    if isinstance(value, (int, float, np.number))
}

with open(
    os.path.join(RESULT_PATH, "train_metrics.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(train_metrics, f, ensure_ascii=False, indent=4)

with open(
    os.path.join(RESULT_PATH, "validation_metrics.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(eval_metrics, f, ensure_ascii=False, indent=4)

with open(
    os.path.join(RESULT_PATH, "training_log.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        trainer.state.log_history,
        f,
        ensure_ascii=False,
        indent=4
    )

print("\n" + "=" * 50)
print("训练完成！验证集指标：")

for key, value in eval_metrics.items():
    print(f"{key}: {value:.4f}")

print("=" * 50)
print("模型保存位置:", MODEL_OUTPUT)
print("训练结果保存位置:", RESULT_PATH)
