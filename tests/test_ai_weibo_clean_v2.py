import pandas as pd

import ai_weibo_clean_v2 as c


def post(i, user, date="2024-06-10", region="mainland", kws="人工智能"):
    return {"weibo_id": str(i), "user_id": str(user), "file_date": date, "region_label": region,
            "matched_keywords": kws}


def run(rows):
    df = pd.DataFrame(rows)
    f = c.build_flags(df)
    return df, f, c.masks(f)


def kept(df, m):
    return set(df.loc[m, "weibo_id"])


def test_threshold_is_the_sourced_50_with_20_and_10_variants():
    assert c.BOT_THRESHOLD == 50 and c.BOT_VARIANTS == (20, 10)


def test_region_rule_keeps_mainland_and_hmt_variant_only():
    df, f, m = run([post(1, "a"), post(2, "b", region="hmt"), post(3, "c", region="unknown"),
                    post(4, "d", region="foreign")])
    assert kept(df, m["main"]) == {"1"}
    assert kept(df, m["main_plus_hmt"]) == {"1", "2"}
    assert kept(df, m["all_v2"]) == {"1", "2", "3", "4"}
    assert "main_plus_unknown_ip" not in m


def test_cross_date_id_dedup_keeps_first():
    df, f, m = run([post(1, "a"), post(1, "a", date="2024-06-20")])
    assert list(f["dup_id"]) == [False, True]
    assert m["all_v2"].sum() == 1


def test_no_text_dedup_same_user_same_text_all_kept():
    # V1 deduped by ID only; identical texts from one user stay (no text_hash rule any more)
    df, f, m = run([post(i, "a") for i in range(5)])
    assert m["main"].sum() == 5


def test_bot_rule_is_at_or_above_threshold_and_drops_whole_user_day():
    heavy = [post(1000 + i, "bot") for i in range(50)]          # exactly 50 -> bot
    ok = [post(2000 + i, "ok") for i in range(49)]               # 49 -> kept
    other_day = [post(3000, "bot", date="2024-06-20")]
    df, f, m = run(heavy + ok + other_day)
    k = kept(df, m["main"])
    assert not k & {str(1000 + i) for i in range(50)}
    assert {str(2000 + i) for i in range(49)} <= k and "3000" in k
    assert not kept(df, m["main_bot20"]) & {str(2000 + i) for i in range(49)}
    assert kept(df, m["main_no_bot_filter"]) >= {str(1000 + i) for i in range(50)}


def test_bot_volume_counts_all_regions_of_the_user_day():
    rows = [post(i, "u", region="mainland" if i < 5 else "foreign") for i in range(20)]
    df, f, m = run(rows)
    assert m["main"].sum() == 5            # 20 < 50
    assert m["main_bot20"].sum() == 0      # 20 posts that day (any IP) -> bot at 20


def test_steps_record_each_drop_and_end_at_main():
    rows = ([post(1, "a"), post(1, "a", date="2024-06-20"), post(2, "b", region="unknown"),
             post(3, "c", region="hmt"), post(4, "d", region="foreign"), post(5, "e")]
            + [post(100 + i, "bot") for i in range(50)])
    df, f, m = run(rows)
    st = c.steps(f, {"2024-06-10": 57, "2024-06-20": 1})
    t = st.loc["TOTAL"]
    assert t["raw_before_within_date_id_dedup"] == 58
    assert t["after_within_date_id_dedup"] == 56
    assert t["after_cross_date_id_dedup"] == 55
    assert (t["dropped_ip_unknown"], t["dropped_ip_hmt"], t["dropped_ip_foreign"]) == (1, 1, 1)
    assert t["after_mainland_ip"] == 52
    assert t["dropped_bot"] == 50
    assert t["after_bot_filter_main"] == m["main"].sum() == 2
    assert t["after_cross_date_id_dedup"] - t[["dropped_ip_hmt", "dropped_ip_unknown", "dropped_ip_foreign"]].sum() == t["after_mainland_ip"]


def test_keyword_counts_matching_and_sole():
    df = pd.DataFrame([post(1, "a", kws="人工智能|deepseek"), post(2, "b", kws="deepseek"),
                       post(3, "c", kws="chatgpt", region="foreign")])
    f = c.build_flags(df)
    m = c.masks(f)
    kc = c.keyword_counts(df["matched_keywords"], {"all_v2": m["all_v2"], "main": m["main"]}).set_index("keyword")
    assert kc.loc["deepseek", "all_v2_matching"] == 2 and kc.loc["deepseek", "all_v2_only_this_keyword"] == 1
    assert kc.loc["chatgpt", "all_v2_matching"] == 1 and kc.loc["chatgpt", "main_matching"] == 0
    assert set(c.KEYWORDS_V2) <= set(kc.index)


def test_export_variant_no_bot_filter_adds_only_bot_posts(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    bot = [post(100 + i, "bot") for i in range(50)]
    rows = bot + [post(1, "a"), post(2, "b", region="foreign"), post(3, "c", date="2024-06-20")]
    for d, part in pd.DataFrame(rows).groupby("file_date"):
        part.drop(columns=["file_date"]).to_parquet(inp / f"{d}.parquet", engine="fastparquet", index=False)
    c.export_variant("main_no_bot_filter", input_dir=str(inp), output_dir=str(out))
    got = pd.concat([pd.read_parquet(p, engine="fastparquet") for p in sorted((out / "main_no_bot_filter").glob("*.parquet"))])
    assert set(got["weibo_id"]) == {"1", "3"} | {str(100 + i) for i in range(50)}
    assert "file_date" not in got.columns
    assert not (out / "main").exists()
