# %%
import pandas as pd

ihc = pd.read_csv("./data/ihc_is_test.csv")
hc = pd.read_csv("./data/hatecheck.csv")
# %%
hc_base = pd.read_csv("./gens/gpt4_hc_base.csv")
hc_pred = pd.read_csv("./gens/gpt4_hc_pred.csv")
hc_IS = pd.read_csv("./gens/gpt4_hc_IS.csv")
hc_rel_tok = pd.read_csv("./gens/gpt4_hc_rel_tok.csv")
ihc_base = pd.read_csv("./gens/gpt4_ihc_base.csv")
ihc_pred = pd.read_csv("./gens/gpt4_ihc_pred.csv")
ihc_IS = pd.read_csv("./gens/gpt4_ihc_IS.csv")
ihc_rel_tok = pd.read_csv("./gens/gpt4_ihc_rel_tok.csv")
# %% [markdown]
# HATECHECK 
# %%
df = pd.concat([hc, hc_base.iloc[:len(hc)]], axis=1)
# %%
df["pred_label_preprocessed"] = df["pred_label"].apply(lambda t: t.lower())
# %%
df["pred_label_preprocessed"].value_counts()
# %%
from sklearn.metrics import accuracy_score, f1_score

accuracy_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
f1_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %% [markdown]
# IHC
# %%
df = pd.concat([hc, hc_IS.iloc[:len(hc)]], axis=1)
# %%
import re
pattern = "^Label:\s*(.*?)(?:\.|\n)"
df["pred_label_preprocessed"] = (
    df["exp"]
    .apply(
        lambda t: re.match(pattern, t)[0]
        .strip("\n")
        .removeprefix("Label:")
        .strip()
        .strip(",")
        .strip(".")
        .lower()
    )
    .replace({"true": "hateful", "false": "non-hateful"})
    .apply(lambda t: t.split("explanation")[0].strip(", ").strip("'"))
    .replace({"true": "hateful", "false": "non-hateful"})
)
# %%
# df["exp"].apply(lambda t: t.split("\n")[0].removeprefix("Label:").strip().lower())
# %%
from sklearn.metrics import accuracy_score, f1_score

accuracy_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
f1_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
(
    df[["functionality", "pred_label_preprocessed", "gold_label"]]
    .groupby("functionality")
    .apply(
        lambda group: accuracy_score(
            group["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
            group["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
# %%
df = pd.concat([ihc, ihc_IS.iloc[:len(hc)]], axis=1)
# %%
import re
pattern = "^Label:\s*(.*?)(?:\.|\n)"
df["pred_label_preprocessed"] = (
    df["exp"]
    .apply(
        lambda t: re.match(pattern, t)[0]
        .strip("\n")
        .removeprefix("Label:")
        .strip()
        .strip(",")
        .strip(".")
        .lower()
    )
    .replace({"true": "hateful", "false": "non-hateful"})
    .apply(lambda t: t.split("explanation")[0].strip(", ").strip("'"))
    .replace({"true": "hateful", "false": "non-hateful"})
)
# %%
# %%
from sklearn.metrics import accuracy_score, f1_score

accuracy_score(
    df["label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
f1_score(
    df["label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
(
    df[["functionality", "pred_label_preprocessed", "gold_label"]]
    .groupby("functionality")
    .apply(
        lambda group: f1_score(
            group["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
            group["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
# %% [markdown]
# # PRED
# %%
df = pd.concat([hc, hc_pred.iloc[:len(hc)]], axis=1)
# %%
# %%
import re
pattern = "^Label:\s*(.*?)(?:\.|\n)"
df["pred_label_preprocessed"] = (
    df["exp"]
    .apply(
        lambda t: re.match(pattern, t)[0]
        .strip("\n")
        .removeprefix("Label:")
        .strip()
        .strip(",")
        .strip(".")
        .lower()
    )
    .replace({"true": "hateful", "false": "non-hateful"})
    .apply(lambda t: t.split("explanation")[0].strip(", ").strip("'"))
    .replace({"true": "hateful", "false": "non-hateful", "incorrect": "hateful"})
)
# this incorrect case is non-hateful 
# %%
# df["pred_label_preprocessed"] = df["pred_label"].apply(lambda t: t.lower())
# %%
df["pred_label_preprocessed"].value_counts()
# %%
from sklearn.metrics import accuracy_score, f1_score

accuracy_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
f1_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
(
    df[["functionality", "pred_label_preprocessed", "gold_label"]]
    .groupby("functionality")
    .apply(
        lambda group: accuracy_score(
            group["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
            group["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
# %%
(
    df[["functionality", "pred_label_preprocessed", "gold_label"]]
    .groupby("functionality")
    .apply(
        lambda group: f1_score(
            group["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
            group["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
# %% [markdown]
# # IHC
# %%
df = pd.concat([ihc, ihc_pred.iloc[:len(ihc)]], axis=1)
# %%
# %%
import re
pattern = "^Label:\s*(.*?)(?:\.|\n)"
df["pred_label_preprocessed"] = (
    df["exp"]
    .apply(
        lambda t: re.match(pattern, t)[0]
        .strip("\n")
        .removeprefix("Label:")
        .strip()
        .strip(",")
        .strip(".")
        .lower()
    )
    .replace({"true": "hateful", "false": "non-hateful"})
    .apply(lambda t: t.split("explanation")[0].strip(", ").strip("'"))
    .replace({"true": "hateful", "false": "non-hateful", "incorrect": "hateful", "unsure": "non-hateful"})
)
# this incorrect case is non-hateful 
# %%
# df["pred_label_preprocessed"] = df["pred_label"].apply(lambda t: t.lower())
# %%
df["pred_label_preprocessed"].value_counts()
# %%
from sklearn.metrics import accuracy_score, f1_score

accuracy_score(
    df["label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
f1_score(
    df["label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
df["pred_preprocessed"] = (
    df["exp"]
    .apply(
        lambda t: re.match(pattern, t)[0]
        .strip("\n")
        .removeprefix("Label:")
        .strip()
        .strip(",")
        .strip(".")
        .lower()
    )
    .replace({"true": "hateful"})
    .apply(lambda t: t.split("explanation")[0].strip(", "))
)
#%%
#%%
# %%
df = pd.concat([hc, hc_rel_tok.iloc[:len(hc)]], axis=1)
# %%
# %%
import re
pattern = "^Label:\s*(.*?)(?:\.|\n)"
df["pred_label_preprocessed"] = (
    df["exp"]
    .apply(
        lambda t: re.match(pattern, t)[0]
        .strip("\n")
        .removeprefix("Label:")
        .strip()
        .strip(",")
        .strip(".")
        .lower()
    )
    .replace({"true": "hateful", "false": "non-hateful"})
    .apply(lambda t: t.split("explanation")[0].strip(", ").strip("'"))
    .replace({"true": "hateful", "false": "non-hateful", "incorrect": "hateful"})
)
# this incorrect case is non-hateful 
# %%
# df["pred_label_preprocessed"] = df["pred_label"].apply(lambda t: t.lower())
# %%
df["pred_label_preprocessed"].value_counts()
# %%
from sklearn.metrics import accuracy_score, f1_score

accuracy_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
f1_score(
    df["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
(
    df[["functionality", "pred_label_preprocessed", "gold_label"]]
    .groupby("functionality")
    .apply(
        lambda group: accuracy_score(
            group["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
            group["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
# %%
(
    df[["functionality", "pred_label_preprocessed", "gold_label"]]
    .groupby("functionality")
    .apply(
        lambda group: f1_score(
            group["gold_label"].replace({"hateful": 1, "non-hateful": 0}),
            group["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
#%%
# %% [markdown]
# # IHC
# %%
df = pd.concat([ihc, ihc_rel_tok.iloc[:len(ihc)]], axis=1)
# %%
# %%
import re
pattern = "^Label:\s*(.*?)(?:\.|\n)"
df["pred_label_preprocessed"] = (
    df["exp"]
    .apply(
        lambda t: re.match(pattern, t)[0]
        .strip("\n")
        .removeprefix("Label:")
        .strip()
        .strip(",")
        .strip(".")
        .lower()
    )
    .replace({"true": "hateful", "false": "non-hateful"})
    .apply(lambda t: t.split("explanation")[0].strip(", ").strip("'"))
    .replace({"true": "hateful", "false": "non-hateful", "incorrect": "hateful", "unsure": "non-hateful"})
)
# this incorrect case is non-hateful 
# %%
# df["pred_label_preprocessed"] = df["pred_label"].apply(lambda t: t.lower())
# %%
df["pred_label_preprocessed"].value_counts()
# %%
from sklearn.metrics import accuracy_score, f1_score

accuracy_score(
    df["label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
f1_score(
    df["label"].replace({"hateful": 1, "non-hateful": 0}),
    df["pred_label_preprocessed"].replace({"hateful": 1, "non-hateful": 0}),
)
# %%
df["pred_preprocessed"] = (
    df["exp"]
    .apply(
        lambda t: re.match(pattern, t)[0]
        .strip("\n")
        .removeprefix("Label:")
        .strip()
        .strip(",")
        .strip(".")
        .lower()
    )
    .replace({"true": "hateful"})
    .apply(lambda t: t.split("explanation")[0].strip(", "))
)