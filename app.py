
import streamlit as st
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ==============================
# 一、页面配置
# ==============================
st.set_page_config(
    page_title="中文情感分析系统",
    page_icon="😊",
    layout="centered"
)

# ==============================
# 二、模型配置
# ==============================
MODEL_PATH = "zaitiantang/chinese-sentiment-bert"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==============================
# 三、加载模型
# ==============================
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ==============================
# 四、情感预测函数
# ==============================
def predict_sentiment(text, tokenizer, model):

    if not text or not text.strip():
        return None, None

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

    with torch.no_grad():
        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    negative_score = float(probabilities[0])
    positive_score = float(probabilities[1])

    if positive_score >= negative_score:
        result = "正面情感 😊"
    else:
        result = "负面情感 😞"

    scores = {
        "负面": negative_score,
        "正面": positive_score
    }

    return result, scores


# ==============================
# 五、网页界面
# ==============================
st.title("😊 中文情感分析系统")

st.markdown(
    """
    基于 **BERT-base-chinese** 微调模型的中文情感分类系统。

    输入一段中文文本，系统将自动判断其情感倾向，
    并展示正面和负面情感的预测概率。
    """
)

st.divider()

# 加载模型
try:
    with st.spinner("正在加载中文情感分析模型，请稍候..."):
        tokenizer, model = load_model()

    st.success(f"模型加载成功！当前运行设备：{DEVICE}")

except Exception as e:
    st.error(f"模型加载失败：{e}")
    st.stop()


# 输入文本
text = st.text_area(
    "请输入需要分析的中文文本",
    placeholder="例如：这部电影非常精彩，演员演技也很好！",
    height=150
)

# 示例文本
st.markdown("**试试这些示例：**")

examples = [
    "这部电影非常精彩，演员演技也很好！",
    "服务态度太差了，再也不会来了。",
    "商品质量不错，物流速度也很快。",
    "这次购物体验很糟糕，非常失望。"
]

for example in examples:
    if st.button(example, use_container_width=True):
        st.session_state["sentiment_text"] = example
        st.rerun()

# 保留示例按钮选择的文本
if "sentiment_text" in st.session_state:
    text = st.session_state["sentiment_text"]

# 分析按钮
if st.button("开始情感分析", type="primary", use_container_width=True):

    if not text.strip():
        st.warning("请先输入需要分析的中文文本。")

    else:
        with st.spinner("正在分析文本情感..."):

            result, scores = predict_sentiment(
                text,
                tokenizer,
                model
            )

        st.divider()

        st.subheader("分析结果")

        if "正面" in result:
            st.success(result)
        else:
            st.error(result)

        st.subheader("情感预测概率")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "负面情感",
                f"{scores['负面'] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "正面情感",
                f"{scores['正面'] * 100:.2f}%"
            )

        st.bar_chart(scores)

st.divider()

st.caption(
    "中文情感分析系统 | Transformer + BERT-base-chinese"
)
