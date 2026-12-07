"""
微博AI关键词表（版本化）

V1 = 原 ai_content_extractor.py 中的 AI_KEYWORDS（已发表结果所用版本）
V2 = 审稿修订后的完整词表（2026-12 定稿）：V1 - DROPPED_V2 + ADDED_V2

匹配规则（与 ai_content_extractor.py 一致）：
- 文本与关键词都转小写
- 含中文的关键词：直接子串匹配
- 纯英文关键词：前后不能紧邻英文字母
因为 V2 从头重跑，被删除的词不在词表中，"只命中被删除词" 的帖子自然不会被选中；
同时命中被删除词和保留词的帖子仍会被保留。
"""

KEYWORDS_V1 = [
    "人工智能", "transformer", "agi", "llm", "大模型", "大语言模型", "openai",
    "deepmind", "anthropic", "nvidia", "英伟达", "cursor", "mistral", "perplexity",
    "gpt", "claude", "grok", "llama", "moonshot", "月之暗面", "deepseek", "sora",
    "通义千问", "千问", "火山引擎", "豆包", "腾讯元宝", "可灵ai", "qwen", "doubao",
    "kimi", "stable diffusion", "midjourney", "codex", "characterai", "replika",
    "chatgpt", "openrouter", "辛顿", "copilot", "李飞飞", "andrej karpathy",
    "lecun", "hinton", "杨立坤", "rlhf", "agent", "vibe coding", "rag", "prompt",
    "即梦", "智谱", "文心一言", "黄仁勋", "梁文锋", "智能体", "提示词", "glm",
]

# 通义千问：因"千问"仍在词表中，删除它不改变选中结果，仅为词表整洁
# prompt / 提示词：与 Twitter 侧同步删除（Twitter 不加 prompt，也不用 prompt engineering）
DROPPED_V2 = ["transformer", "rag", "sora", "通义千问", "prompt", "提示词"]

# NVDA 原计划新增，后决定两个平台都不加（2026-12-07：多为股票讨论）
ADDED_V2 = ["抵制AI", "反对AI", "奥尔特曼"]

KEYWORDS_V2 = [kw for kw in KEYWORDS_V1 if kw not in DROPPED_V2] + ADDED_V2
