# -*- coding: utf-8 -*-
"""
中文短视频评论情感分析工具
功能：读取评论数据 -> 文本清洗 -> 中文分词 -> 情感词扫描打分（程度副词/否定词修饰）
      -> 情感标签输出 -> 统计与可视化（饼图/柱状图/高频词）
用法：python main_sentiment.py  （默认读取同目录 comments.csv）
"""
import os
import re
import sys
from collections import Counter

import jieba
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # 无图形界面环境也能出图
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ============ 1. 词典资源 ============
# 正向情感词（带权重）
POS_WORDS = {
    "喜欢": 1.0, "很棒": 1.2, "好看": 1.0, "优秀": 1.2, "给力": 1.1, "满意": 1.0,
    "精彩": 1.1, "赞": 1.0, "推荐": 1.0, "好用": 1.0, "感动": 1.1, "笑了": 0.9,
    "治愈": 1.0, "专业": 0.9, "清晰": 0.9, "有料": 1.0, "值得": 1.0, "收藏": 0.8,
    "支持": 0.9, "厉害": 1.1, "牛": 0.9, "完美": 1.2, "舒服": 0.9, "爱了": 1.2,
    "实用": 1.0, "干货": 1.1, "上头": 1.0, "好听": 1.0, "有用": 1.0, "惊艳": 1.3,
    "真香": 1.1, "满分": 1.3, "顶": 0.9, "笑死": 1.0, "涨知识": 1.0, "到位": 0.9,
    "细致": 0.8, "明快": 0.9, "自然": 0.8, "走心": 0.9, "有意思": 1.0, "巧妙": 0.9,
}
# 负向情感词（带权重）
NEG_WORDS = {
    "差": 1.0, "不好": 1.0, "失望": 1.2, "垃圾": 1.3, "烂": 1.2, "难受": 1.0,
    "讨厌": 1.1, "糟糕": 1.2, "拉胯": 1.1, "恶心": 1.3, "难看": 1.1, "敷衍": 1.1,
    "无聊": 0.9, "尴尬": 1.0, "骗": 1.1, "水": 0.8, "废话": 1.0, "劝退": 1.2,
    "差劲": 1.2, "翻车": 1.2, "吐槽": 0.8, "太假": 1.1, "划水": 1.0, "割韭菜": 1.2,
    "离谱": 1.0, "失望透顶": 1.4, "踩雷": 1.2, "后悔": 1.1, "无语": 0.9, "崩": 1.0,
    "差评": 1.1, "存疑": 1.1, "不对": 0.9, "一般": 0.7, "吵": 0.9, "偏长": 0.7,
    "累": 0.8, "看不懂": 1.0, "没看懂": 1.0, "对不上": 0.8, "生硬": 1.0, "糊": 0.8,
}
# 程度副词（放大/缩小情感强度）
DEGREE_WORDS = {
    "非常": 1.8, "特别": 1.8, "超级": 1.9, "太": 1.7, "极其": 2.0, "十分": 1.7,
    "很": 1.5, "挺": 1.3, "比较": 1.1, "还算": 1.0, "有点": 0.7, "稍微": 0.6,
    "略": 0.6, "真的": 1.4, "简直": 1.8, "巨": 1.8,
}
# 否定词（情感极性反转）
NEGATION_WORDS = {"不", "没", "没有", "别", "无", "未", "毫无", "并非"}
# 停用词
STOPWORDS = set("""
的 了 是 就 都 而 及 和 也 有 在 我 你 他 她 它 这 那 个 们 啊 呀 吧 呢 哦 嗯
一个 这个 那个 什么 怎么 还是 但是 因为 所以 如果 已经 可以 感觉 觉得 真的 就是
上 下 里 中 吧 哈 哈哈 么 之 与 把 被 让 给 对 从 到 又 再 才 只 更 最 没什么
""".split())


# ============ 2. 字体与清洗函数 ============
def set_chinese_font():
    """让 matplotlib 正常显示中文"""
    prefer = ["SimHei", "Microsoft YaHei", "WenQuanYi Zen Hei", "Noto Sans CJK SC",
              "Noto Sans CJK JP", "Source Han Sans SC", "PingFang SC", "Arial Unicode MS"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in prefer:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def clean_text(text):
    """文本清洗：去链接/@用户/话题符/表情与多余符号"""
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"http[s]?://\S+|www\.\S+", "", text)      # 链接
    text = re.sub(r"@[\w\u4e00-\u9fa5_-]+", "", text)         # @某人
    text = re.sub(r"[#【】\[\]（）()<>《》]", " ", text)        # 括号类符号
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9，。！？、,.!?]", " ", text)  # 表情/特殊符号
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_words(text):
    """分词并过滤停用词/标点，仅用于高频词统计"""
    kept = []
    for w in jieba.lcut(text):
        w = w.strip()
        if not w or w in STOPWORDS or not re.search(r"[\u4e00-\u9fa5a-zA-Z]", w):
            continue
        # 程度副词、否定词只参与打分，不计入高频词统计
        if w not in DEGREE_WORDS and w not in NEGATION_WORDS:
            kept.append(w)
    return kept


# ============ 3. 情感计算核心 ============
def find_hits(text):
    """
    在清洗后文本中扫描情感词，返回互不重叠的命中列表。
    用子串扫描而不是整词匹配，是为了避免 jieba 把「强烈推荐」「太有料」
    这类「修饰语 + 情感词」粘连成一个词而导致漏判。
    """
    hits = []
    for table, polar in ((POS_WORDS, 1), (NEG_WORDS, -1)):
        for word, wt in table.items():
            start = 0
            while True:
                idx = text.find(word, start)
                if idx < 0:
                    break
                hits.append({"s": idx, "e": idx + len(word),
                             "polar": polar, "wt": wt})
                start = idx + len(word)
    # 长词优先，避免「差评」被「差」重复计分
    hits.sort(key=lambda h: (-(h["e"] - h["s"]), h["s"]))
    chosen, occupied = [], []
    for h in hits:
        if any(not (h["e"] <= a or h["s"] >= b) for a, b in occupied):
            continue
        occupied.append((h["s"], h["e"]))
        chosen.append(h)
    return sorted(chosen, key=lambda h: h["s"])


def analyze_sentiment(text):
    """
    返回 (情感标签, 情感得分)
    规则：得分 = Σ(情感词权重 × 程度副词系数 × 否定修正系数)；>0 积极，<0 消极，=0 中性
    """
    score = 0.0
    for h in find_hits(text):
        # 取命中词前面两个字作为修饰窗口：「非常」「有点」「不」都是 1-2 字
        prefix = text[max(0, h["s"] - 2):h["s"]]
        factor, core = 1.0, prefix
        # 先剥离程度副词，再判断否定：否则「特别」里的「别」、「非常」里的「非」会被误当成否定词
        for dw, dv in DEGREE_WORDS.items():
            if dw in core:
                factor = dv
                core = core.replace(dw, "")
        negated = any(core.endswith(nw) for nw in NEGATION_WORDS)
        if negated:
            factor *= 0.8          # 否定语气通常弱于原句
            score -= h["polar"] * h["wt"] * factor
        else:
            score += h["polar"] * h["wt"] * factor

    # 兜底规则：「一点X都没有」「什么都没有」这类否定构式，整体判为负向
    if re.search(r"(一点|什么)[\u4e00-\u9fa5]{0,4}都没有", text) and score >= 0:
        score -= 1.0

    score = round(score, 2)
    if score > 0:
        label = "积极"
    elif score < 0:
        label = "消极"
    else:
        label = "中性"
    return label, score


# ============ 4. 可视化 ============
def plot_pie(stat, path="sentiment_pie.png"):
    colors = {"积极": "#4CAF50", "中性": "#BDBDBD", "消极": "#E53935"}
    labels = list(stat.index)
    plt.figure(figsize=(6, 4.5))
    plt.pie(stat.values, labels=labels, autopct="%.1f%%", startangle=90,
            colors=[colors.get(x, "#90A4AE") for x in labels],
            wedgeprops={"edgecolor": "white", "linewidth": 1.5},
            textprops={"fontsize": 11})
    plt.title("评论情感极性分布", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_top_words(top10, path="top_words_bar.png"):
    words = [w for w, _ in top10][::-1]
    counts = [c for _, c in top10][::-1]
    plt.figure(figsize=(7, 4.5))
    bars = plt.barh(words, counts, color="#42A5F5")
    plt.bar_label(bars, fontsize=9)
    plt.xlabel("出现次数")
    plt.title("评论高频词 Top10", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


# ============ 5. 主流程 ============
def main(csv_path="comments.csv"):
    if not os.path.exists(csv_path):
        sys.exit(f"未找到数据文件：{csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    if "content" not in df.columns:
        sys.exit("数据文件必须包含 content 列")

    # 把网络用语补进分词词典，避免被切开影响高频词统计
    for w in ["标题党", "割韭菜", "涨知识", "笑死", "划水", "踩雷", "摆拍", "劝退",
              "干货", "拉胯", "离谱", "爱了", "太假", "无语", "差评", "彩蛋"]:
        jieba.add_word(w)

    set_chinese_font()
    records, all_words = [], []
    for _, row in df.iterrows():
        text = clean_text(row["content"])
        label, score = analyze_sentiment(text)
        records.append({"原评论": str(row["content"]), "清洗后文本": text,
                        "情感标签": label, "情感得分": score})
        all_words.extend(split_words(text))

    out_df = pd.DataFrame(records)
    out_df.to_csv("result_out.csv", index=False, encoding="utf-8-sig")

    order = ["积极", "中性", "消极"]
    stat = out_df["情感标签"].value_counts().reindex(order).fillna(0).astype(int)
    stat_df = pd.DataFrame({"情感标签": stat.index, "评论数": stat.values,
                            "占比": [f"{v / len(out_df):.1%}" for v in stat.values]})
    stat_df.to_csv("sentiment_stat.csv", index=False, encoding="utf-8-sig")

    plot_pie(stat)
    top10 = Counter(all_words).most_common(10)
    plot_top_words(top10)

    print(f"共分析评论 {len(out_df)} 条")
    print(stat_df.to_string(index=False))
    print("高频词 Top10：")
    for w, c in top10:
        print(f"  {w}\t{c}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "comments.csv")