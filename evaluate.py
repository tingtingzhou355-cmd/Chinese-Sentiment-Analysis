
import os
import json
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
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

MODEL_PATH = "models/bert-chinese-sentiment"
DATA_PATH = "data/chnsenticorp"
RESULT_PATH = "results"

os.makedirs(RESULT_PATH, exist_ok=True)

print("=" * 50)
print("中文情感分析模型测试集评估")
print("=" * 50)

print("PyTorch版本:", torch.__version__)
print("运行设备:", "GPU" if torch.cuda.is_available() else "CPU")

# 加载测试数据
print("\n正在加载测试集...")
dataset = load_from_disk(DATA_PATH)
test_dataset = dataset["test"]

print("测试样本数量:", len(test_dataset))

# 加载模型和分词器
print("\n正在加载微调后的模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

# 文本分词
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )

print("\n正在处理测试文本...")
tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 配置评估器
training_args = TrainingArguments(
    output_dir="results/evaluation",
    per_device_eval_batch_size=8,
    report_to="none",
    dataloader_num_workers=0
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    processing_class=tokenizer
)

# 执行预测
print("\n开始测试集预测...")
predictions = trainer.predict(tokenized_test)

logits = predictions.predictions
labels = predictions.label_ids
pred_labels = np.argmax(logits, axis=-1)

# 计算指标
accuracy = accuracy_score(labels, pred_labels)

precision, recall, f1, _ = (
    precision_recall_fscore_support(
        labels,
        pred_labels,
        average="binary",
        zero_division=0
    )
)

report = classification_report(
    labels,
    pred_labels,
    target_names=["负面", "正面"],
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(labels, pred_labels)

results = {
    "test_accuracy": float(accuracy),
    "test_precision": float(precision),
    "test_recall": float(recall),
    "test_f1": float(f1),
    "classification_report": report,
    "confusion_matrix": matrix.tolist()
}

# 保存结果
output_file = os.path.join(
    RESULT_PATH,
    "test_metrics.json"
)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=4)

# 显示结果
print("\n" + "=" * 50)
print("测试集评估完成")
print("=" * 50)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1       : {f1:.4f}")

print("\n混淆矩阵:")
print(matrix)

print("\n分类报告:")
print(classification_report(
    labels,
    pred_labels,
    target_names=["负面", "正面"],
    zero_division=0
))

print("\n结果保存位置:", output_file)
