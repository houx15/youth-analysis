"""
微博 AI 帖子 V2 清洗：IP 属地、重复内容、疑似机器人（审稿修订版）

输入：ai_attitudes/ai_weibo_text_v2/{file_date}.parquet（ai_weibo_extract_v2.py 的输出，39 个日期）

规则（每条帖子都打标记，主样本 = 全部规则同时满足）：
    1. ID 去重：跨日期重复的 weibo_id 只保留第一次出现（日期内已在提取时去重）
    2. IP：主样本只保留 region_label == mainland；hmt（港澳台）单独标记，用于稳健性检验；
       unknown / foreign 默认剔除
    3. 同一用户同一天重复发同一文本（清洗后 text_hash 相同）：只保留最早一条
    4. 同一天 >= DUP_USERS 个不同用户发同一文本（复制粘贴/水军）：整组只保留最早一条
       （清洗后少于 DUP_MIN_CHARS 字的短文本不参与 3、4，避免把"deepseek 好用"这类自然重复当成水军）
    5. 疑似机器人：某用户当天 AI 帖子数 > BOT_THRESHOLD（按去重前的发帖量计算），该用户当天全部剔除；
       同时给出 5 / 20 / 不剔除 三个变体

输出：
    ai_attitudes/ai_weibo_clean_v2/main/{file_date}.parquet   主样本（列与输入相同），给打标签流程用
    ai_attitudes/ai_weibo_clean_v2/flags.parquet              每条帖子的标记（weibo_id, file_date, 各规则），
                                                               用于标注后按任意变体筛选
    ai_attitudes/ai_weibo_clean_v2/report/
        steps_per_date.csv     逐步剔除：原始 -> ID 去重 -> 大陆 IP -> 同用户重复 -> 多用户重复 -> 机器人 = 主样本
        variants_per_date.csv  各稳健性变体每天的帖子数
        per_keyword.csv        每个关键词：命中帖子数、只命中该词的帖子数（原始 / 主样本）
        summary.json           总数、参数、代码版本
    报告只有计数，没有帖子内容，可以下载。

用法:
    python ai_weibo_clean_v2.py run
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

BOT_THRESHOLD = 10              # 主样本：用户当天 AI 帖子数 > 10 视为疑似机器人
BOT_VARIANTS = (5, 20)          # 稳健性变体
DUP_USERS = 3                   # 同一文本被 >= 3 个不同用户当天发布 -> 只保留一条
DUP_MIN_CHARS = 10              # 与试点一致


def build_flags(df: pd.DataFrame) -> pd.DataFrame:
    """纯函数：输入全部日期合并后的帖子（需有 weibo_id, user_id, file_date, time_stamp, region_label,
    text_hash, cleaned_len），返回同序的标记表。"""
    f = pd.DataFrame({"weibo_id": df["weibo_id"].astype(str), "file_date": df["file_date"]}, index=df.index)
    f["dup_id"] = f["weibo_id"].duplicated()

    order = df.assign(_ts=pd.to_numeric(df["time_stamp"], errors="coerce")).sort_values(["file_date", "_ts"], kind="stable").index
    long_text = pd.to_numeric(df["cleaned_len"], errors="coerce").fillna(0) >= DUP_MIN_CHARS
    live = ~f["dup_id"]

    key_user = df["file_date"].astype(str) + "|" + df["user_id"].astype(str) + "|" + df["text_hash"].astype(str)
    f["same_user_repeat"] = False
    m = (live & long_text).loc[order]
    f.loc[m[m].index, "same_user_repeat"] = key_user.loc[m[m].index].duplicated().values

    key_text = df["file_date"].astype(str) + "|" + df["text_hash"].astype(str)
    n_users = df[live & long_text].groupby(key_text[live & long_text])["user_id"].nunique()
    in_campaign = live & long_text & key_text.map(n_users).fillna(0).ge(DUP_USERS)
    f["in_multi_user_dup_group"] = in_campaign
    f["multi_user_dup_extra"] = False
    m = (in_campaign & ~f["same_user_repeat"]).loc[order]
    f.loc[m[m].index, "multi_user_dup_extra"] = key_text.loc[m[m].index].duplicated().values

    key_ud = df["file_date"].astype(str) + "|" + df["user_id"].astype(str)
    f["user_day_posts"] = key_ud.map(key_ud[live].value_counts()).fillna(0).astype(int)
    f["region_label"] = df["region_label"].values
    return f


def masks(f: pd.DataFrame) -> dict:
    """各变体的保留掩码。主样本 = main。"""
    base = ~f["dup_id"]
    dedup = base & ~f["same_user_repeat"] & ~f["multi_user_dup_extra"]
    mainland = f["region_label"].eq("mainland")
    mhmt = f["region_label"].isin(["mainland", "hmt"])
    bot = {t: f["user_day_posts"].le(t) for t in (BOT_THRESHOLD,) + BOT_VARIANTS}
    return {
        "main": dedup & mainland & bot[BOT_THRESHOLD],
        "main_plus_hmt": dedup & mhmt & bot[BOT_THRESHOLD],
        "main_plus_unknown_ip": dedup & f["region_label"].isin(["mainland", "unknown"]) & bot[BOT_THRESHOLD],
        **{f"main_bot{t}": dedup & mainland & bot[t] for t in BOT_VARIANTS},
        "main_no_bot_filter": dedup & mainland,
        "main_no_dedup": base & mainland & bot[BOT_THRESHOLD],
        "mainland_only": base & mainland,
        "all_v2": base,
    }


def steps(f: pd.DataFrame) -> pd.DataFrame:
    """逐步剔除（顺序固定），每一步的计数按日期。"""
    s = {"raw": pd.Series(True, index=f.index)}
    s["after_id_dedup"] = s["raw"] & ~f["dup_id"]
    s["after_mainland_ip"] = s["after_id_dedup"] & f["region_label"].eq("mainland")
    s["after_same_user_repeat"] = s["after_mainland_ip"] & ~f["same_user_repeat"]
    s["after_multi_user_dup"] = s["after_same_user_repeat"] & ~f["multi_user_dup_extra"]
    s["after_bot_filter"] = s["after_multi_user_dup"] & f["user_day_posts"].le(BOT_THRESHOLD)
    out = pd.DataFrame({k: v.groupby(f["file_date"]).sum() for k, v in s.items()})
    out.loc["TOTAL"] = out.sum()
    return out.astype(int)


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


def run(input_dir: str = INPUT_DIR, output_dir: str = OUTPUT_DIR):
    files = sorted(glob.glob(os.path.join(input_dir, "*.parquet")))
    print(f"读取 {len(files)} 个日期文件")
    df = pd.concat(
        [pd.read_parquet(p, engine="fastparquet").assign(file_date=os.path.basename(p)[:-len(".parquet")]) for p in files],
        ignore_index=True,
    )
    print(f"共 {len(df)} 条")
    f = build_flags(df)
    keep = masks(f)

    os.makedirs(os.path.join(output_dir, "main"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "report"), exist_ok=True)
    main = df[keep["main"]]
    for date, part in main.groupby("file_date"):
        out = os.path.join(output_dir, "main", f"{date}.parquet")
        part.drop(columns=["file_date"]).to_parquet(out + ".tmp", engine="fastparquet", index=False, compression="gzip")
        os.replace(out + ".tmp", out)
    f.to_parquet(os.path.join(output_dir, "flags.parquet"), engine="fastparquet", index=False)

    rep = os.path.join(output_dir, "report")
    st = steps(f)
    st.to_csv(os.path.join(rep, "steps_per_date.csv"), index_label="file_date")
    var = pd.DataFrame({k: v.groupby(f["file_date"]).sum() for k, v in keep.items()})
    var.loc["TOTAL"] = var.sum()
    var.astype(int).to_csv(os.path.join(rep, "variants_per_date.csv"), index_label="file_date")
    keyword_counts(df["matched_keywords"], {"all_v2": keep["all_v2"], "main": keep["main"]}).to_csv(
        os.path.join(rep, "per_keyword.csv"), index=False)

    summary = {
        "params": {"bot_threshold": BOT_THRESHOLD, "bot_variants": list(BOT_VARIANTS),
                   "dup_users": DUP_USERS, "dup_min_chars": DUP_MIN_CHARS},
        "dates": len(files),
        "steps_total": {k: int(v) for k, v in st.loc["TOTAL"].items()},
        "variants_total": {k: int(v.sum()) for k, v in keep.items()},
        "users_main": int(df.loc[keep["main"], "user_id"].nunique()),
        "user_days_over_threshold": {
            str(t): int(df.loc[~f["dup_id"] & f["user_day_posts"].gt(t), ["file_date", "user_id"]].drop_duplicates().shape[0])
            for t in (BOT_THRESHOLD,) + BOT_VARIANTS
        },
        **git_version(),
    }
    with open(os.path.join(rep, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(st.loc["TOTAL"].to_string())
    print(json.dumps(summary["variants_total"], indent=2))


if __name__ == "__main__":
    fire.Fire({"run": run})
