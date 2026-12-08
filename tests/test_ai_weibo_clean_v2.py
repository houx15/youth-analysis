import pandas as pd

import ai_weibo_clean_v2 as c

LONG = "这是一条足够长的关于人工智能的微博内容"   # >= 10 chars


def post(i, user, text="t", date="2024-06-10", ts=None, region="mainland", n=len(LONG), kws="人工智能"):
    return {"weibo_id": str(i), "user_id": str(user), "file_date": date, "time_stamp": str(ts if ts is not None else i),
            "region_label": region, "text_hash": text, "cleaned_len": n, "matched_keywords": kws}


def run(rows):
    df = pd.DataFrame(rows)
    f = c.build_flags(df)
    return df, f, c.masks(f)


def kept(df, m):
    return set(df.loc[m, "weibo_id"])


def test_region_rule():
    df, f, m = run([post(1, "a", "x1"), post(2, "b", "x2", region="hmt"), post(3, "c", "x3", region="unknown"),
                    post(4, "d", "x4", region="foreign")])
    assert kept(df, m["main"]) == {"1"}
    assert kept(df, m["main_plus_hmt"]) == {"1", "2"}
    assert kept(df, m["main_plus_unknown_ip"]) == {"1", "3"}
    assert kept(df, m["all_v2"]) == {"1", "2", "3", "4"}


def test_cross_date_id_dedup_keeps_first():
    df, f, m = run([post(1, "a", "x1"), post(1, "a", "x1", date="2024-06-20")])
    assert list(f["dup_id"]) == [False, True]
    assert m["all_v2"].sum() == 1


def test_same_user_repeat_keeps_earliest_and_ignores_short_text():
    df, f, m = run([
        post(1, "a", "same", ts=30), post(2, "a", "same", ts=10), post(3, "a", "same", ts=20),
        post(4, "a", "short", n=5), post(5, "a", "short", n=5),               # short -> both kept
        post(6, "a", "same", date="2024-06-20"),                               # other day -> kept
    ])
    assert kept(df, m["main"]) == {"2", "4", "5", "6"}
    assert kept(df, m["main_no_dedup"]) == {"1", "2", "3", "4", "5", "6"}


def test_multi_user_group_needs_three_users_and_keeps_one():
    two = [post(1, "a", "g2"), post(2, "b", "g2")]                              # 2 users -> both kept
    three = [post(3, "c", "g3", ts=50), post(4, "d", "g3", ts=40), post(5, "e", "g3", ts=60)]
    df, f, m = run(two + three)
    assert kept(df, m["main"]) == {"1", "2", "4"}
    assert f.set_index("weibo_id").loc[["3", "4", "5"], "in_multi_user_dup_group"].all()


def test_multi_user_group_counted_per_day():
    df, f, m = run([post(1, "a", "g", date="2024-06-10"), post(2, "b", "g", date="2024-06-10"),
                    post(3, "c", "g", date="2024-06-20")])
    assert kept(df, m["main"]) == {"1", "2", "3"}


def test_bot_threshold_counts_raw_volume_and_drops_whole_user_day():
    heavy = [post(100 + i, "bot", f"h{i}") for i in range(11)]                # 11 posts -> > 10
    ok = [post(200 + i, "ok", f"o{i}") for i in range(10)]                     # exactly 10 -> kept
    other_day = [post(300, "bot", "z", date="2024-06-20")]
    df, f, m = run(heavy + ok + other_day)
    k = kept(df, m["main"])
    assert not any(i.startswith("1") and len(i) == 3 for i in k)
    assert {f"{200 + i}" for i in range(10)} <= k and "300" in k
    assert kept(df, m["main_bot20"]) >= {f"{100 + i}" for i in range(11)}
    assert not (kept(df, m["main_bot5"]) & {f"{200 + i}" for i in range(10)})


def test_bot_volume_counts_repeats_before_dedup():
    rows = [post(i, "spam", "same", ts=i) for i in range(11)]
    df, f, m = run(rows)
    assert m["main"].sum() == 0                       # 11 copies -> bot, nothing kept
    assert m["main_bot20"].sum() == 1                 # without bot rule, dedup keeps one


def test_steps_are_monotone_and_end_at_main():
    rows = ([post(1, "a", "x1"), post(1, "a", "x1", date="2024-06-20"), post(2, "b", "x2", region="unknown"),
             post(3, "c", "r"), post(4, "c", "r"), post(5, "d", "g"), post(6, "e", "g"), post(7, "f", "g")]
            + [post(100 + i, "bot", f"h{i}") for i in range(11)])
    df, f, m = run(rows)
    st = c.steps(f).loc["TOTAL"]
    vals = list(st.values)
    assert vals == sorted(vals, reverse=True)
    assert st["after_bot_filter"] == m["main"].sum()
    assert list(st.values) == [19, 18, 17, 16, 14, 3]


def test_keyword_counts_matching_and_sole():
    df = pd.DataFrame([post(1, "a", "x1", kws="人工智能|deepseek"), post(2, "b", "x2", kws="deepseek"),
                       post(3, "c", "x3", kws="chatgpt", region="foreign")])
    f = c.build_flags(df)
    m = c.masks(f)
    kc = c.keyword_counts(df["matched_keywords"], {"all_v2": m["all_v2"], "main": m["main"]}).set_index("keyword")
    assert kc.loc["deepseek", "all_v2_matching"] == 2 and kc.loc["deepseek", "all_v2_only_this_keyword"] == 1
    assert kc.loc["chatgpt", "all_v2_matching"] == 1 and kc.loc["chatgpt", "main_matching"] == 0
    assert set(c.KEYWORDS_V2) <= set(kc.index)
