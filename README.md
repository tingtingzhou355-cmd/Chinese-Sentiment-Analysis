
---
title: Chinese Sentiment Analysis
emoji: 😊
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
---

# 中文情感分析系统

## 一、项目简介

本项目基于 Transformer 深度学习架构，使用 BERT-base-chinese 预训练模型进行微调，实现中文文本情感二分类任务。

系统可以判断输入文本的情感倾向，将其分为正面情感和负面情感，并显示对应的预测概率。

## 二、技术环境

- Python
- PyTorch
- Transformers
- Hugging Face Datasets
- Scikit-learn
- Gradio

## 三、数据集

使用 ChnSentiCorp 中文情感分析数据集。

| 数据集 | 样本数量 |
|---|---:|
| 训练集 | 9600 |
| 验证集 | 1200 |
| 测试集 | 1200 |
| 总计 | 12000 |

## 四、模型训练

- 预训练模型：google-bert/bert-base-chinese
- 最大文本长度：128
- Batch Size：8
- 训练轮数：2
- 学习率：2e-5
- 运行设备：CPU

## 五、测试集评估结果

模型在独立测试集上的评估结果如下：

| 评价指标 | 测试结果 |
|---|---:|
| Accuracy | 94.42% |
| Precision | 95.62% |
| Recall | 93.26% |
| F1-score | 94.42% |

## 六、运行方法

安装依赖：

```bash
pip install -r requirements.txt
```

启动系统：

```bash
python app.py
```

浏览器访问：

```text
http://127.0.0.1:7860
```

## 七、系统功能

1. 输入中文文本。
2. 使用微调后的 BERT 模型进行预测。
3. 判断文本属于正面或负面情感。
4. 显示两种情感类别的预测概率。

## 八、项目结构

```text
Chinese-Sentiment-Analysis/
├── data/
│   └── chnsenticorp/
├── models/
│   └── bert-chinese-sentiment/
├── results/
│   ├── train_metrics.json
│   ├── validation_metrics.json
│   └── test_metrics.json
├── train.py
├── evaluate.py
├── app.py
├── requirements.txt
└── README.md
```
