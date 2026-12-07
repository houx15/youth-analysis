"""
微博AI关键词 V2 试点检查（只输出聚合统计，不输出任何微博正文或用户ID）

对少数几天的原始数据（INPUT_DIR 下的 {date}.parquet.temp_*）检查：
1. schema：是否有 region_name 列（帖子级IP属地，来自 ext）
2. region_name 的取值分布（全部帖子 / V2 命中帖子），用于确定"境内 / 境外 / 未知"的判定规则
3. V1 与 V2 词表命中差异：只命中被删除词而被剔除的帖子数、同时命中删除词与保留词而被保留的帖子数、新增词带来的帖子数
4. 每个关键词的命中帖子数
5. 机器人启发式：每用户每日发帖数分布、重复内容（清洗后全文相同）分布

匹配与清洗逻辑直接复用 ai_content_extractor.py（提取 + clean 两步），保证与正式提取一致。

用法:
    python ai_weibo_pilot.py run --dates 2024-06-10,2025-03-01

输出: ai_attitudes/pilot/pilot_{date}.json（可直接贴回给分析者）
"""

import glob
import hashlib
import json
import os
import re
import time
from collections import Counter
from datetime import datetime

import fastparquet
import fire
import pandas as pd

from ai_content_extractor import (
    INPUT_DIR,
    extract_original_content,
    remove_mentions,
    remove_urls,
)
from configs.ai_weibo_keywords import ADDED_V2, DROPPED_V2, KEYWORDS_V1, KEYWORDS_V2

OUTPUT_DIR = "ai_attitudes/pilot"
TOP_N_REGIONS = 80
POSTS_PER_DAY_THRESHOLDS = [3, 5, 10, 20, 50]
DUP_MIN_CHARS = 10  # 清洗后短于此长度的文本不计入重复内容统计
READ_COLUMNS = ["weibo_id", "user_id", "is_retweet", "weibo_content", "region_name"]


def keyword_regex(kw: str) -> str:
    """与 ai_content_extractor.build_keyword_pattern 相同的单词规则"""
    escaped = re.escape(kw.lower())
    if re.search(r"[一-鿿]", kw):
        return escaped
    return f"(?<![a-zA-Z]){escaped}(?![a-zA-Z])"


def build_pattern(keywords) -> str:
    return "|".join(keyword_regex(kw) for kw in keywords)


def clean_content(content) -> str:
    """与 ai_content_extractor.clean_single_date 相同的清洗顺序：去转发链 -> 去URL -> 去@"""
    return remove_mentions(remove_urls(extract_original_content(content)))


def label_region(series: pd.Series) -> pd.Series:
    s = series.astype("object")
    s = s.where(s.notna(), "<NA>")
    s = s.astype(str).str.strip()
    return s.where(s != "", "<EMPTY>")


def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def quantiles(series: pd.Series) -> dict:
    if len(series) == 0:
        return {}
    qs = series.quantile([0.5, 0.9, 0.99, 0.999]).to_dict()
    out = {f"p{round(q * 100, 1)}": float(v) for q, v in qs.items()}
    out["max"] = float(series.max())
    out["mean"] = round(float(series.mean()), 3)
    return out


def pilot_single_date(date_str: str) -> dict:
    start_time = time.time()
    temp_files = sorted(glob.glob(os.path.join(INPUT_DIR, f"{date_str}.parquet.temp_*")))
    if not temp_files:
        raise FileNotFoundError(f"未找到 {date_str} 的临时文件: {INPUT_DIR}")
    print(f"正在检查: {date_str}（{len(temp_files)} 个临时文件）")

    pf = fastparquet.ParquetFile(temp_files[0])
    schema = {col: str(dtype) for col, dtype in pf.dtypes.items()}
    missing = [c for c in READ_COLUMNS if c not in schema]
    if missing:
        raise KeyError(f"{temp_files[0]} 缺少列 {missing}；现有列: {list(schema)}")

    union_keywords = list(dict.fromkeys(KEYWORDS_V1 + KEYWORDS_V2))
    union_pattern = build_pattern(union_keywords)
    kw_regex = {kw: keyword_regex(kw) for kw in union_keywords}

    n_rows = 0
    region_all = Counter()
    n_stage1 = 0
    selected_parts = []
    hit_parts = []

    for temp_file in temp_files:
        df = pd.read_parquet(temp_file, columns=READ_COLUMNS, engine="fastparquet")
        n_rows += len(df)
        region_all.update(label_region(df["region_name"]).value_counts().to_dict())

        stage1 = (
            df["weibo_content"].astype(str).str.lower()
            .str.contains(union_pattern, na=False, regex=True)
        )
        cand = df[stage1].copy()
        del df
        n_stage1 += len(cand)
        if len(cand) == 0:
            continue

        cleaned = cand["weibo_content"].apply(clean_content).astype(str)
        cleaned_lower = cleaned.str.lower()
        hits = pd.DataFrame(
            {kw: cleaned_lower.str.contains(rx, na=False, regex=True) for kw, rx in kw_regex.items()},
            index=cand.index,
        )
        cand = cand.drop(columns=["weibo_content"]).assign(
            cleaned_len=cleaned.str.len(),
            text_hash=cleaned.str.strip().apply(text_hash),
        )
        selected_parts.append(cand)
        hit_parts.append(hits)
        print(f"  {os.path.basename(temp_file)}: 初筛 {len(cand)} 条")

    cand = pd.concat(selected_parts) if selected_parts else pd.DataFrame(columns=READ_COLUMNS)
    hits = pd.concat(hit_parts) if hit_parts else pd.DataFrame(columns=union_keywords, dtype=bool)
    cand = cand.reset_index(drop=True)
    hits = hits.reset_index(drop=True)

    v1_sel = hits[KEYWORDS_V1].any(axis=1)
    v2_sel = hits[KEYWORDS_V2].any(axis=1)
    dropped_hit = hits[DROPPED_V2].any(axis=1)
    added_hit = hits[ADDED_V2].any(axis=1)

    only_v1 = v1_sel & ~v2_sel
    only_v2 = v2_sel & ~v1_sel
    keyword_comparison = {
        "stage1_union_matched": int(n_stage1),
        "v1_selected_after_clean": int(v1_sel.sum()),
        "v2_selected_after_clean": int(v2_sel.sum()),
        "both": int((v1_sel & v2_sel).sum()),
        "removed_by_v2_only_dropped_words": int(only_v1.sum()),
        "removed_by_dropped_word": {kw: int((only_v1 & hits[kw]).sum()) for kw in DROPPED_V2},
        "kept_despite_dropped_word": int((dropped_hit & v2_sel).sum()),
        "kept_despite_dropped_word_by_word": {kw: int((hits[kw] & v2_sel).sum()) for kw in DROPPED_V2},
        "new_in_v2_from_added_words": int(only_v2.sum()),
        "added_word_hits_total": int(added_hit.sum()),
    }
    keyword_hits_v2_selected = {kw: int(hits.loc[v2_sel, kw].sum()) for kw in KEYWORDS_V2}
    keyword_hits_dropped = {kw: int(hits[kw].sum()) for kw in DROPPED_V2}

    sel = cand[v2_sel]
    n_sel_raw = len(sel)
    sel = sel.drop_duplicates(subset=["weibo_id"])
    sel = sel.assign(region_label=label_region(sel["region_name"]))
    region_sel = sel["region_label"].value_counts()

    posts_per_user = sel.groupby("user_id").size()
    n_sel = len(sel)
    volume = {
        "n_users": int(len(posts_per_user)),
        "posts_per_user_quantiles": quantiles(posts_per_user),
        "by_threshold": {
            str(t): {
                "n_users": int((posts_per_user >= t).sum()),
                "share_users": round(float((posts_per_user >= t).mean()), 5) if len(posts_per_user) else None,
                "share_posts": round(float(posts_per_user[posts_per_user >= t].sum() / n_sel), 5) if n_sel else None,
            }
            for t in POSTS_PER_DAY_THRESHOLDS
        },
    }

    long_text = sel[sel["cleaned_len"] >= DUP_MIN_CHARS]
    grp = long_text.groupby("text_hash").agg(n_posts=("weibo_id", "size"), n_users=("user_id", "nunique"))
    n_long = len(long_text)
    duplicates = {
        "min_chars": DUP_MIN_CHARS,
        "posts_shorter_than_min_chars": int(n_sel - n_long),
        "posts_considered": int(n_long),
        "groups_ge2_posts": int((grp["n_posts"] >= 2).sum()),
        "groups_ge5_posts": int((grp["n_posts"] >= 5).sum()),
        "groups_ge10_posts": int((grp["n_posts"] >= 10).sum()),
        "largest_group_posts": int(grp["n_posts"].max()) if len(grp) else 0,
        "share_posts_in_groups_ge2": round(float(grp.loc[grp["n_posts"] >= 2, "n_posts"].sum() / n_long), 5) if n_long else None,
        "share_posts_in_groups_by_ge2_users": round(float(grp.loc[grp["n_users"] >= 2, "n_posts"].sum() / n_long), 5) if n_long else None,
        "share_posts_in_groups_by_ge3_users": round(float(grp.loc[grp["n_users"] >= 3, "n_posts"].sum() / n_long), 5) if n_long else None,
        "share_posts_same_user_repeats": round(
            float(long_text.duplicated(subset=["user_id", "text_hash"]).sum() / n_long), 5
        ) if n_long else None,
    }

    result = {
        "date": date_str,
        "input_dir": INPUT_DIR,
        "n_temp_files": len(temp_files),
        "schema_first_file": schema,
        "n_rows_all": int(n_rows),
        "region_all_n_distinct": len(region_all),
        "region_all_top": dict(region_all.most_common(TOP_N_REGIONS)),
        "keyword_comparison": keyword_comparison,
        "keyword_hits_v2_selected": keyword_hits_v2_selected,
        "keyword_hits_dropped_all_candidates": keyword_hits_dropped,
        "v2_selected_rows_before_id_dedup": int(n_sel_raw),
        "v2_selected_posts": int(n_sel),
        "v2_is_retweet_values": {str(k): int(v) for k, v in sel["is_retweet"].astype(str).value_counts().head(5).items()},
        "v2_region_n_distinct": int(len(region_sel)),
        "v2_region_top": {str(k): int(v) for k, v in region_sel.head(TOP_N_REGIONS).items()},
        "v2_posting_volume": volume,
        "v2_duplicate_content": duplicates,
        "elapsed_seconds": int(time.time() - start_time),
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(OUTPUT_DIR, f"pilot_{date_str}.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(
        f"  {date_str}: 全部 {n_rows} 条，V1 {keyword_comparison['v1_selected_after_clean']} 条，"
        f"V2 {n_sel} 条，耗时 {result['elapsed_seconds']} 秒 -> {output_file}"
    )
    return result


def _short(text, n=140):
    text = str(text).replace("\n", " ").strip()
    return text if len(text) <= n else text[:n] + "…"


def inspect_single_date(date_str: str, top_groups: int = 10, top_users: int = 3, sora_samples: int = 30):
    """
    把可疑样本打印到作业日志（不写入任何 JSON）：重复文本最多的组、发帖最多的用户的全部 AI 帖子、
    以及被 V2 删除规则剔除的 sora 帖子样本。用户ID 以排名代替。
    """
    temp_files = sorted(glob.glob(os.path.join(INPUT_DIR, f"{date_str}.parquet.temp_*")))
    if not temp_files:
        raise FileNotFoundError(f"未找到 {date_str} 的临时文件: {INPUT_DIR}")
    union_pattern = build_pattern(list(dict.fromkeys(KEYWORDS_V1 + KEYWORDS_V2)))
    v2_pattern = re.compile(build_pattern(KEYWORDS_V2))
    v1_pattern = re.compile(build_pattern(KEYWORDS_V1))
    sora_pattern = re.compile(keyword_regex("sora"))
    cols = ["weibo_id", "user_id", "user_type", "is_retweet", "weibo_content", "time_stamp", "region_name"]

    # 同时写入作业日志与 ai_attitudes/pilot/inspect_{date}.txt（逐行刷新，进程被杀也不丢已写内容）
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_path = os.path.join(OUTPUT_DIR, f"inspect_{date_str}.txt")
    report = open(report_path, "w", encoding="utf-8")

    def say(text=""):
        print(text, flush=True)
        report.write(str(text) + "\n")
        report.flush()

    say(f"正在检查: {date_str}（{len(temp_files)} 个临时文件），输出同时写入 {report_path}")
    parts = []
    for temp_file in temp_files:
        df = pd.read_parquet(temp_file, columns=cols, engine="fastparquet")
        hit = df["weibo_content"].astype(str).str.lower().str.contains(union_pattern, na=False, regex=True)
        cand = df[hit]
        del df
        say(f"  {os.path.basename(temp_file)}: 初筛 {len(cand)} 条")
        if len(cand):
            parts.append(cand.assign(cleaned=cand["weibo_content"].apply(clean_content).astype(str).str.strip()))
    cand = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["weibo_id"])
    low = cand["cleaned"].str.lower()
    v2 = cand[low.apply(lambda s: bool(v2_pattern.search(s)))].copy()
    sora_only = cand[low.apply(lambda s: bool(sora_pattern.search(s)) and not v2_pattern.search(s))]

    def when(ts):
        try:
            return datetime.fromtimestamp(float(ts)).strftime("%H:%M")
        except (TypeError, ValueError):
            return "??:??"

    say(f"\n{'=' * 100}\n{date_str}: V2 帖子 {len(v2)} 条")

    long_text = v2[v2["cleaned"].str.len() >= DUP_MIN_CHARS]
    groups = long_text.groupby("cleaned").agg(
        n_posts=("weibo_id", "size"), n_users=("user_id", "nunique"),
        user_types=("user_type", lambda s: {k: int(v) for k, v in s.astype(str).value_counts().head(3).items()}),
        retweet_share=("is_retweet", lambda s: round(float((s.astype(str) == "1").mean()), 2)),
    ).sort_values("n_posts", ascending=False).head(top_groups)
    say(f"\n--- 重复文本最多的 {top_groups} 组 ---")
    for rank, (text, g) in enumerate(groups.iterrows(), 1):
        say(f"[{rank}] {g.n_posts} 条 / {g.n_users} 个用户 / 带评论转发比例 {g.retweet_share} / user_type {g.user_types}")
        say(f"    {_short(text, 300)}")

    counts = v2.groupby("user_id").size().sort_values(ascending=False).head(top_users)
    for rank, (uid, n) in enumerate(counts.items(), 1):
        posts = v2[v2["user_id"] == uid].sort_values("time_stamp")
        utype = posts["user_type"].astype(str).value_counts().index[0]
        region = posts["region_name"].astype(str).value_counts().index[0]
        say(f"\n--- 发帖第 {rank} 多的用户：{n} 条，user_type={utype}，IP={region} ---")
        for _, p in posts.iterrows():
            rt = "转" if str(p.is_retweet) == "1" else "原"
            say(f"  {when(p.time_stamp)} [{rt}] {_short(p.cleaned)}")

    say(f"\n--- 只命中 sora（V2 删除）的帖子：共 {len(sora_only)} 条，随机 {min(sora_samples, len(sora_only))} 条 ---")
    for _, p in sora_only.sample(min(sora_samples, len(sora_only)), random_state=0).iterrows():
        say(f"  {_short(p.cleaned)}")
    report.close()


def inspect(dates="2024-06-10,2025-03-01", top_groups=10, top_users=3, sora_samples=30):
    """打印可疑样本到作业日志（仅供在服务器上人工查看）"""
    date_list = [str(d).strip() for d in dates] if isinstance(dates, (list, tuple)) else [d.strip() for d in str(dates).split(",") if d.strip()]
    for date_str in date_list:
        inspect_single_date(date_str, top_groups=top_groups, top_users=top_users, sora_samples=sora_samples)


def run(dates="2024-06-10,2025-03-01"):
    """
    Args:
        dates: 逗号分隔的日期，格式 yyyy-mm-dd
    """
    if isinstance(dates, (list, tuple)):
        date_list = [str(d).strip() for d in dates]
    else:
        date_list = [d.strip() for d in str(dates).split(",") if d.strip()]
    for date_str in date_list:
        pilot_single_date(date_str)


if __name__ == "__main__":
    fire.Fire({"run": run, "inspect": inspect})
