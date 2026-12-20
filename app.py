
import gradio as gr
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# 模型路径
MODEL_PATH = "models/bert-chinese-sentiment"

# 运行设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("正在加载中文情感分析模型...")

# 加载分词器和模型
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(DEVICE)
model.eval()

print("模型加载完成！运行设备：", DEVICE)


# 情感预测函数
def predict_sentiment(text):
    if not text or not text.strip():
        return "请输入需要分析的中文文本。", {
            "负面": 0.0,
            "正面": 0.0
        }

    # 文本编码
    inputs = tokenizer(
        text.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # 模型预测
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    negative_score = float(probabilities[0])
    positive_score = float(probabilities[1])

    # 判断情感类别
    if positive_score >= negative_score:
        result = "正面情感 😊"
    else:
        result = "负面情感 😞"

    scores = {
        "负面": negative_score,
        "正面": positive_score
    }

    return result, scores


# Gradio网页界面
demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=5,
        label="输入中文文本",
        placeholder="例如：这部电影非常精彩，演员演技也很好！"
    ),
    outputs=[
        gr.Textbox(label="情感分析结果"),
        gr.Label(label="情感概率")
    ],
    title="中文情感分析系统",
    description=(
        "基于 BERT-base-chinese 微调模型的中文情感分类系统。"
        "输入一段中文文本，系统将判断其情感倾向。"
    ),
    examples=[
        ["这部电影非常精彩，演员演技也很好！"],
        ["服务态度太差了，再也不会来了。"],
        ["商品质量不错，物流速度也很快。"],
        ["这次购物体验很糟糕，非常失望。"]
    ]
)


if __name__ == "__main__":
    demo.launch()
