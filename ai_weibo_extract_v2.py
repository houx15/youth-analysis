"""
微博 AI 帖子 V2 提取（审稿修订版，从头重跑）

与 ai_content_extractor.py（V1，已发表结果）相同的匹配与清洗规则：
    初筛：weibo_content 转小写后命中 V2 词表
    清洗：去转发链（// 之后）-> 去 URL -> 去 @，再次命中 V2 词表才保留
不同之处：
    - 词表为 configs/ai_weibo_keywords.py 的 KEYWORDS_V2（被删除的词自然只在"只命中删除词"时失效）
    - 保留帖子级 IP 属地（region_name），并给出 region_label：mainland / hmt / foreign / unknown
    - 记录命中的关键词、清洗后文本的哈希与长度（供机器人/重复内容稳健性检验）
    - 不在这一步按 IP 或机器人规则过滤：所有 V2 帖子都写出，过滤在下游进行

输出（不覆盖 V1 的 ai_attitudes/ai_weibo_text/）：
    ai_attitudes/ai_weibo_text_v2/{file_date}.parquet
    ai_attitudes/ai_weibo_text_v2/manifest_{file_date}.json   各阶段计数、IP 分布、词表指纹、代码版本
    file_date = 实际读取的日期（2024-03-01 -> 2024-02-29，2024-10-01 -> 2024-10-02），
    与 ai-attitudes-social-media 的 WEIBO_INPUT_DIR + DATE_SUBSTITUTIONS 直接对接

用法:
    python ai_weibo_extract_v2.py run --date_index 1        # SLURM 数组任务：第 1..39 个采样日
    python ai_weibo_extract_v2.py run --dates 2024-06-10
    python ai_weibo_extract_v2.py list_dates                # 打印 39 个采样日（含替代日期）
"""

import glob
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta

import fire
import pandas as pd

from ai_content_extractor import INPUT_DIR, extract_original_content, remove_mentions, remove_urls
from configs.ai_weibo_keywords import KEYWORDS_V2

OUTPUT_DIR = "ai_attitudes/ai_weibo_text_v2"

# 与 ai-attitudes-social-media 的 config 一致：每月 1/10/20 日；数据缺失日用相邻日替代
START_DATE = "2024-03-01"
END_DATE = "2025-03-20"
TARGET_DAYS = (1, 10, 20)
DATE_SUBSTITUTIONS = {"2024-03-01": "2024-02-29", "2024-10-01": "2024-10-02"}

READ_COLUMNS = [
    "weibo_id", "user_id", "user_type", "is_retweet", "weibo_content", "zhuan", "ping", "zan",
    "time_stamp", "r_weibo_content", "lat", "lon", "region_name",
]

MAINLAND = {
    "北京", "天津", "河北", "山西", "内蒙古", "辽宁", "吉林", "黑龙江", "上海", "江苏", "浙江",
    "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南", "广东", "广西", "海南", "重庆",
    "四川", "贵州", "云南", "西藏", "陕西", "甘肃", "青海", "宁夏", "新疆",
}
HMT = {"中国香港", "中国澳门", "中国台湾", "香港", "澳门", "台湾"}
UNKNOWN = {"", "中国", "nan", "none", "<na>"}  # "发布于 中国" 不能确定是否境内


def sample_dates():
    """[(目标日, 实际读取的文件日)]，共 39 个"""
    out, d = [], datetime.strptime(START_DATE, "%Y-%m-%d")
    end = datetime.strptime(END_DATE, "%Y-%m-%d")
    while d <= end:
        if d.day in TARGET_DAYS:
            target = d.strftime("%Y-%m-%d")
            out.append((target, DATE_SUBSTITUTIONS.get(target, target)))
        d += timedelta(days=1)
    return out


def keyword_regex(kw: str) -> str:
    """与 ai_content_extractor.build_keyword_pattern 相同：中文子串匹配，英文前后不能紧邻字母"""
    escaped = re.escape(kw.lower())
    if re.search(r"[一-鿿]", kw):
        return escaped
    return f"(?<![a-zA-Z]){escaped}(?![a-zA-Z])"


V2_PATTERN = "|".join(keyword_regex(kw) for kw in KEYWORDS_V2)
V2_COMPILED = {kw: re.compile(keyword_regex(kw)) for kw in KEYWORDS_V2}
KEYWORDS_FINGERPRINT = hashlib.sha1("\n".join(KEYWORDS_V2).encode("utf-8")).hexdigest()[:12]


def clean_content(content) -> str:
    return remove_mentions(remove_urls(extract_original_content(content)))


def region_of(raw) -> str:
    """'发布于 广东' -> '广东'；空值 -> ''"""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = str(raw).strip()
    return s[len("发布于"):].strip() if s.startswith("发布于") else s


def region_label(region: str) -> str:
    if region.lower() in UNKNOWN:
        return "unknown"
    if region in MAINLAND:
        return "mainland"
    if region in HMT:
        return "hmt"
    return "foreign"  # 含 "海外"


def matched_keywords(cleaned_lower: str) -> str:
    return "|".join(kw for kw, rx in V2_COMPILED.items() if rx.search(cleaned_lower))


def git_version():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "ai_weibo_extract_v2.py", "configs/ai_weibo_keywords.py", "ai_content_extractor.py"],
                                    capture_output=True, text=True).stdout.strip())
        return {"git_sha": sha, "dirty": dirty}
    except OSError:
        return {"git_sha": None, "dirty": None}


def extract_date(target: str, file_date: str, input_dir: str = INPUT_DIR, output_dir: str = OUTPUT_DIR) -> dict:
    start = time.time()
    temp_files = sorted(glob.glob(os.path.join(input_dir, f"{file_date}.parquet.temp_*")))
    if not temp_files:
        raise FileNotFoundError(f"未找到 {file_date} 的临时文件: {input_dir}")
    print(f"{target}（读取 {file_date}）：{len(temp_files)} 个临时文件")

    n_rows = n_stage1 = 0
    parts = []
    for temp_file in temp_files:
        df = pd.read_parquet(temp_file, columns=READ_COLUMNS, engine="fastparquet")
        n_rows += len(df)
        hit = df["weibo_content"].astype(str).str.lower().str.contains(V2_PATTERN, na=False, regex=True)
        cand = df[hit]
        del df
        n_stage1 += len(cand)
        if len(cand):
            cleaned = cand["weibo_content"].apply(clean_content).astype(str)
            keep = cleaned.str.lower().str.contains(V2_PATTERN, na=False, regex=True)
            sel = cand[keep]
            cleaned = cleaned[keep]
            parts.append(sel.assign(
                matched_keywords=cleaned.str.lower().apply(matched_keywords),
                cleaned_len=cleaned.str.len(),
                text_hash=cleaned.str.strip().apply(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()),
            ))
        print(f"  {os.path.basename(temp_file)}: 初筛 {len(cand)} 条")

    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=READ_COLUMNS + ["matched_keywords", "cleaned_len", "text_hash"])
    n_before_dedup = len(out)
    out = out.drop_duplicates(subset=["weibo_id"]).reset_index(drop=True)
    region = out["region_name"].apply(region_of)
    out = out.assign(region=region, region_label=region.apply(region_label))
    out = out.assign(**{
        col: out[col].astype(str).where(out[col].notna(), "")
        for col in READ_COLUMNS + ["matched_keywords", "region", "region_label", "text_hash"]
    })

    # 文件名用实际读取的日期（替代日 2024-02-29 / 2024-10-02），与 ai-attitudes-social-media 的
    # DATE_SUBSTITUTIONS 查找方式一致：它按替代日拼文件名
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"{file_date}.parquet")
    tmp_file = out_file + ".tmp"
    out.to_parquet(tmp_file, engine="fastparquet", index=False, compression="gzip")
    os.replace(tmp_file, out_file)  # 原子写入：中途失败不会留下残缺文件

    manifest = {
        "target_date": target,
        "file_date": file_date,
        "input_dir": input_dir,
        "temp_files": [os.path.basename(f) for f in temp_files],
        "keywords_version": "V2",
        "keywords_n": len(KEYWORDS_V2),
        "keywords_sha1": KEYWORDS_FINGERPRINT,
        **git_version(),
        "rows_all": int(n_rows),
        "rows_stage1": int(n_stage1),
        "rows_selected_before_id_dedup": int(n_before_dedup),
        "rows_selected": int(len(out)),
        "region_label_counts": {k: int(v) for k, v in out["region_label"].value_counts().items()},
        "is_retweet_counts": {k: int(v) for k, v in out["is_retweet"].value_counts().head(5).items()},
        "output": out_file,
        "elapsed_seconds": int(time.time() - start),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(output_dir, f"manifest_{file_date}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"  {target}: 选中 {len(out)} 条，IP {manifest['region_label_counts']}，耗时 {manifest['elapsed_seconds']} 秒 -> {out_file}")
    return manifest


def run(dates=None, date_index: int = None, input_dir: str = INPUT_DIR, output_dir: str = OUTPUT_DIR):
    """
    Args:
        dates: 逗号分隔的目标日（默认全部 39 个）
        date_index: 1..39，SLURM 数组任务用（与 dates 二选一）
    """
    plan = sample_dates()
    if date_index is not None:
        if not 1 <= int(date_index) <= len(plan):
            raise ValueError(f"date_index 必须在 1..{len(plan)}，得到 {date_index}")
        plan = [plan[int(date_index) - 1]]
    elif dates is not None:
        wanted = [str(d).strip() for d in dates] if isinstance(dates, (list, tuple)) else [d.strip() for d in str(dates).split(",") if d.strip()]
        lookup = dict(plan)
        unknown = [d for d in wanted if d not in lookup]
        if unknown:
            raise ValueError(f"不是采样日: {unknown}；用 list_dates 查看")
        plan = [(d, lookup[d]) for d in wanted]
    for target, file_date in plan:
        extract_date(target, file_date, input_dir=input_dir, output_dir=output_dir)


def list_dates():
    for i, (target, file_date) in enumerate(sample_dates(), 1):
        print(f"{i:2d}  {target}" + (f"  (读取 {file_date})" if file_date != target else ""))


if __name__ == "__main__":
    fire.Fire({"run": run, "list_dates": list_dates})
