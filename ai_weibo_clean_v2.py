"""
微博 AI 帖子 V2 清洗：ID 去重、IP 属地、疑似机器人（审稿修订版）

输入：ai_attitudes/ai_weibo_text_v2/{file_date}.parquet 与 manifest_{file_date}.json
      （ai_weibo_extract_v2.py 的输出，39 个日期）

规则（按顺序；每条帖子都打标记，主样本 = 全部规则同时满足）：
    1. ID 去重
       a. 日期内重复的 weibo_id：提取时已去重（drop_duplicates），条数从 manifest 读出记录
       b. 跨日期重复的 weibo_id：只保留第一次出现
       与 V1 一致：V1 的微博与推特流程都只按 ID 去重，不按文本去重，所以这里也不做文本去重
    2. IP：主样本只保留 region_label == mainland；hmt（港澳台）单独标记，用于稳健性检验；
       unknown / foreign 剔除。每类剔除的条数都按日期记录
    3. 疑似机器人：某用户当天 AI 帖子数 >= BOT_THRESHOLD，该用户当天全部剔除。
       50 条/天来自 Howard & Kollanyi (2016) 等牛津计算宣传项目的 "high automation" 定义
       （单个话题每天 >= 50 条）；我们的计数也是单一话题（AI）每天的帖子数。
       同时给出 20 / 10 / 不剔除 三个变体

输出：
    ai_attitudes/ai_weibo_clean_v2/main/{file_date}.parquet   主样本（列与输入相同），给打标签流程用
    ai_attitudes/ai_weibo_clean_v2/main_no_bot_filter/{file_date}.parquet   不做机器人过滤（稳健性检验）
    ai_attitudes/ai_weibo_clean_v2/flags.parquet              每条帖子的标记（weibo_id, file_date, 各规则），
                                                               用于标注后按任意变体筛选
    ai_attitudes/ai_weibo_clean_v2/report/
        steps_per_date.csv     逐步剔除：日期内 ID 去重 -> 跨日期 ID 去重 -> 大陆 IP（分 hmt/unknown/foreign）
                               -> 机器人 = 主样本
        variants_per_date.csv  各稳健性变体每天的帖子数
        per_keyword.csv        每个关键词：命中帖子数、只命中该词的帖子数（全部 V2 / 主样本）
        summary.json           总数、参数、代码版本
    报告只有计数，没有帖子内容，可以下载。

用法:
    python ai_weibo_clean_v2.py run
    python ai_weibo_clean_v2.py export_variant --name main_no_bot_filter   # 只补写一个变体目录
"""

import glob
import json
import os
import subprocess
from collections import Counter

import fire
import pandas as pd

from configs.ai_weibo_keywords import KEYWORDS_V2

INPUT_DIR = "ai_attitudes/ai_weibo_text_v2"
OUTPUT_DIR = "ai_attitudes/ai_weibo_clean_v2"

BOT_THRESHOLD = 50              # 主样本：用户当天 AI 帖子数 >= 50 视为疑似机器人（Howard & Kollanyi 2016）
BOT_VARIANTS = (20, 10)         # 稳健性变体
REGIONS_DROPPED = ("hmt", "unknown", "foreign")
VARIANT_DIRS = ("main_no_bot_filter",)  # 除 main/ 外也按日期写出的变体（稳健性检验用）


def build_flags(df: pd.DataFrame) -> pd.DataFrame:
    """纯函数：输入全部日期合并后的帖子（需有 weibo_id, user_id, file_date, region_label），
    返回同序的标记表。"""
    f = pd.DataFrame({"weibo_id": df["weibo_id"].astype(str), "file_date": df["file_date"]}, index=df.index)
    f["dup_id"] = f["weibo_id"].duplicated()
    live = ~f["dup_id"]
    key_ud = df["file_date"].astype(str) + "|" + df["user_id"].astype(str)
    f["user_day_posts"] = key_ud.map(key_ud[live].value_counts()).fillna(0).astype(int)
    f["region_label"] = df["region_label"].values
    return f


def masks(f: pd.DataFrame) -> dict:
    """各变体的保留掩码。主样本 = main。"""
    base = ~f["dup_id"]
    mainland = f["region_label"].eq("mainland")
    mhmt = f["region_label"].isin(["mainland", "hmt"])
    not_bot = {t: f["user_day_posts"].lt(t) for t in (BOT_THRESHOLD,) + BOT_VARIANTS}
    return {
        "main": base & mainland & not_bot[BOT_THRESHOLD],
        "main_plus_hmt": base & mhmt & not_bot[BOT_THRESHOLD],
        **{f"main_bot{t}": base & mainland & not_bot[t] for t in BOT_VARIANTS},
        "main_no_bot_filter": base & mainland,
        "all_v2": base,
    }


def steps(f: pd.DataFrame, before_within_date_dedup: dict = None) -> pd.DataFrame:
    """逐步剔除（顺序固定），按日期计数。before_within_date_dedup: {file_date: 提取时日期内去重前条数}"""
    g = f["file_date"]
    base = ~f["dup_id"]
    out = pd.DataFrame(index=sorted(g.unique()))
    if before_within_date_dedup is not None:
        out["raw_before_within_date_id_dedup"] = pd.Series(before_within_date_dedup)
    out["after_within_date_id_dedup"] = g.value_counts()
    out["after_cross_date_id_dedup"] = base.groupby(g).sum()
    for r in REGIONS_DROPPED:
        out[f"dropped_ip_{r}"] = (base & f["region_label"].eq(r)).groupby(g).sum()
    mainland = base & f["region_label"].eq("mainland")
    out["after_mainland_ip"] = mainland.groupby(g).sum()
    out["dropped_bot"] = (mainland & f["user_day_posts"].ge(BOT_THRESHOLD)).groupby(g).sum()
    out["after_bot_filter_main"] = (mainland & f["user_day_posts"].lt(BOT_THRESHOLD)).groupby(g).sum()
    out = out.fillna(0).astype(int)
    out.loc["TOTAL"] = out.sum()
    return out


def keyword_counts(kw_col: pd.Series, keep: dict) -> pd.DataFrame:
    rows = {kw: Counter() for kw in KEYWORDS_V2}
    for name, m in keep.items():
        for kws in kw_col[m]:
            words = [w for w in str(kws).split("|") if w]
            for w in words:
                rows.setdefault(w, Counter())[f"{name}_matching"] += 1
            if len(words) == 1:
                rows.setdefault(words[0], Counter())[f"{name}_only_this_keyword"] += 1
    cols = [f"{n}_{s}" for n in keep for s in ("matching", "only_this_keyword")]
    # 零命中的关键词也要出现在表里（pandas 2 的 from_dict 会丢掉空行，所以逐格构造）
    out = pd.DataFrame([[rows[kw].get(col, 0) for col in cols] for kw in rows], index=list(rows), columns=cols)
    return out.astype(int).rename_axis("keyword").reset_index()


def git_version():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "ai_weibo_clean_v2.py", "configs/ai_weibo_keywords.py"],
                                    capture_output=True, text=True).stdout.strip())
        return {"git_sha": sha, "dirty": dirty}
    except OSError:
        return {"git_sha": None, "dirty": None}


def write_variant(df: pd.DataFrame, mask: pd.Series, out_dir: str):
    """按日期写出某个变体的帖子（列与输入相同），供打标签和聚合流程读取"""
    os.makedirs(out_dir, exist_ok=True)
    for date, part in df[mask].groupby("file_date"):
        out = os.path.join(out_dir, f"{date}.parquet")
        part.drop(columns=["file_date"]).to_parquet(out + ".tmp", engine="fastparquet", index=False, compression="gzip")
        os.replace(out + ".tmp", out)


def load(input_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(input_dir, "*.parquet")))
    print(f"读取 {len(files)} 个日期文件")
    return pd.concat(
        [pd.read_parquet(p, engine="fastparquet").assign(file_date=os.path.basename(p)[:-len(".parquet")]) for p in files],
        ignore_index=True,
    )


def export_variant(name: str = "main_no_bot_filter", input_dir: str = INPUT_DIR, output_dir: str = OUTPUT_DIR):
    """只写出一个变体目录（不改动 main/、flags、report）。例：不做机器人过滤的稳健性检验"""
    df = load(input_dir)
    keep = masks(build_flags(df))
    write_variant(df, keep[name], os.path.join(output_dir, name))
    print(f"{name}: {int(keep[name].sum())} 条，{df.loc[keep[name], 'user_id'].nunique()} 个用户；"
          f"比 main 多 {int((keep[name] & ~keep['main']).sum())} 条")


def run(input_dir: str = INPUT_DIR, output_dir: str = OUTPUT_DIR):
    files = sorted(glob.glob(os.path.join(input_dir, "*.parquet")))
    df = load(input_dir)
    before = {}
    for d in df["file_date"].unique():
        mp = os.path.join(input_dir, f"manifest_{d}.json")
        if os.path.exists(mp):
            before[d] = json.load(open(mp, encoding="utf-8"))["rows_selected_before_id_dedup"]
    print(f"共 {len(df)} 条；{len(before)} 个日期有 manifest")
    f = build_flags(df)
    keep = masks(f)

    for name in ("main",) + VARIANT_DIRS:
        write_variant(df, keep[name], os.path.join(output_dir, name))
    os.makedirs(os.path.join(output_dir, "report"), exist_ok=True)
    f.to_parquet(os.path.join(output_dir, "flags.parquet"), engine="fastparquet", index=False)

    rep = os.path.join(output_dir, "report")
    st = steps(f, before if len(before) == len(files) else None)
    st.to_csv(os.path.join(rep, "steps_per_date.csv"), index_label="file_date")
    var = pd.DataFrame({k: v.groupby(f["file_date"]).sum() for k, v in keep.items()})
    var.loc["TOTAL"] = var.sum()
    var.astype(int).to_csv(os.path.join(rep, "variants_per_date.csv"), index_label="file_date")
    keyword_counts(df["matched_keywords"], {"all_v2": keep["all_v2"], "main": keep["main"]}).to_csv(
        os.path.join(rep, "per_keyword.csv"), index=False)

    live = ~f["dup_id"]
    summary = {
        "params": {"bot_threshold_ge": BOT_THRESHOLD, "bot_variants_ge": list(BOT_VARIANTS)},
        "dates": len(files),
        "steps_total": {k: int(v) for k, v in st.loc["TOTAL"].items()},
        "variants_total": {k: int(v.sum()) for k, v in keep.items()},
        "users_main": int(df.loc[keep["main"], "user_id"].nunique()),
        "user_days_at_or_over_threshold": {
            str(t): int(df.loc[live & f["user_day_posts"].ge(t), ["file_date", "user_id"]].drop_duplicates().shape[0])
            for t in (BOT_THRESHOLD,) + BOT_VARIANTS
        },
        "max_user_day_posts": int(f.loc[live, "user_day_posts"].max()) if live.any() else 0,
        **git_version(),
    }
    with open(os.path.join(rep, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(st.loc["TOTAL"].to_string())
    print(json.dumps({k: summary[k] for k in ("variants_total", "user_days_at_or_over_threshold", "max_user_day_posts")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    fire.Fire({"run": run, "export_variant": export_variant})
