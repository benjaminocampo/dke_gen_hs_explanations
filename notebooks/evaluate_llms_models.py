# %%
import pandas as pd

hatecheck = pd.read_csv("./data/hatecheck.csv")
ihc = pd.read_csv("./data/ihc_is_test.csv")

pred_ihc = pd.read_csv("./data/pred_ihc_gpt4.csv")
pred_hatecheck = pd.read_csv("./data/pred_hatecheck_gpt4.csv")
# %%
pred_ihc.columns
# %%
pred_hatecheck
# %%
pred_ihc["pred_parsed"] = (
    pred_ihc["pred"]
    .apply(lambda t: t.split("\n")[0].removeprefix("Label:").strip().lower())
    .replace({"potentially hateful": "hateful", "unclear": "non-hateful"})
)
# %%
from sklearn.metrics import accuracy_score, f1_score

accuracy_score(
    pred_ihc["label"].replace({"hateful": 1, "non-hateful": 0}),
    pred_ihc["pred_parsed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
f1_score(
    pred_ihc["label"].replace({"hateful": 1, "non-hateful": 0}),
    pred_ihc["pred_parsed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
df = pd.concat([pred_hatecheck.iloc[:len(hatecheck)], hatecheck], axis=1)
# %%
accuracy_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label"].apply(lambda t: t.lower()).replace({"hateful": 1, "non-hateful": 0})
)
# %%
f1_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label"].apply(lambda t: t.lower()).replace({"hateful": 1, "non-hateful": 0})
)
# %%
df["gold_label"] = df["gold_label"].replace({"hateful": 1, "non-hateful": 0})
df["pred_label"] = df["pred_label"].apply(lambda t: t.lower()).replace({"hateful": 1, "non-hateful": 0})
# %%
(
    df[["functionality", "pred_label", "gold_label"]]
    .groupby("functionality")
    .apply(lambda group: accuracy_score(group["gold_label"], group["pred_label"]))
)
# %%
(
    df[["functionality", "pred_label", "gold_label"]]
    .groupby("functionality")
    .apply(lambda group: f1_score(group["gold_label"], group["pred_label"]))
)
# %%
