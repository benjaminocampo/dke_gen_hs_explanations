# %%
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from usd_clf import Classifier
from tqdm import tqdm

hatecheck = pd.read_csv("./data/hatecheck.csv")
ihc = pd.read_csv("./data/ihc_is_test.csv")
# %%
hatecheck = hatecheck.rename(columns={"gold_label": "label"})
# %%
#peace_bert = Classifier("BenjaminOcampo/peace_bert")
#peace_hatebert = Classifier("BenjaminOcampo/peace_hatebert")

ihc_bert = Classifier("BenjaminOcampo/model-bert__trained-in-ihc__seed-0")
ihc_hatebert = Classifier("BenjaminOcampo/model-hatebert__trained-in-ihc__seed-0")
# %%
datasets = [("hatecheck", hatecheck), ("ihc", ihc)]
models = [("ihc_bert", ihc_bert), ("ihc_hatebert", ihc_hatebert)]
results = {}

for dname, df in datasets:
    results[dname] = {}
    for mname, clf in models:
        print(f"Dataset {dname} - Model {mname}")
        results[dname][mname] = {}
        all_preds = []
        for _, row in tqdm(df.iterrows(), total=len(df)):
            text = row["text"]
            y_test = row["label"]
            y_prob, y_pred = clf.predict(text)
            all_preds.append(y_pred)
        results[dname][mname]["pred"] = all_preds
        df[f"{mname}_pred"] = all_preds
        results[dname][mname]["accuracy"] = accuracy_score(
            df["label"].replace({"hateful": 1, "non-hateful": 0}),
            df[f"{mname}_pred"].replace({"Hateful": 1, "Non-Hateful": 0})
        )
        results[dname][mname]["f1_score"] = f1_score(
            df["label"].replace({"hateful": 1, "non-hateful": 0}),
            df[f"{mname}_pred"].replace({"Hateful": 1, "Non-Hateful": 0})
        )
# %%
hatecheck["ihc_bert_pred"] = hatecheck["ihc_bert_pred"].apply(lambda t: t.lower())
hatecheck["ihc_hatebert_pred"] = hatecheck["ihc_hatebert_pred"].apply(lambda t: t.lower())
(
    hatecheck[["functionality", "ihc_bert_pred", "label"]]
    .groupby("functionality")
    .apply(lambda group: accuracy_score(group["label"], group["ihc_bert_pred"]))
)
# %%
(
    hatecheck[["functionality", "ihc_bert_pred", "label"]]
    .groupby("functionality")
    .apply(
        lambda group: f1_score(
            group["label"].replace({"hateful": 1, "non-hateful": 0}),
            group["ihc_bert_pred"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
# %%
(
    hatecheck[["functionality", "ihc_hatebert_pred", "label"]]
    .groupby("functionality")
    .apply(
        lambda group: accuracy_score(
            group["label"].replace({"hateful": 1, "non-hateful": 0}),
            group["ihc_hatebert_pred"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
# %%
(
    hatecheck[["functionality", "ihc_hatebert_pred", "label"]]
    .groupby("functionality")
    .apply(
        lambda group: f1_score(
            group["label"].replace({"hateful": 1, "non-hateful": 0}),
            group["ihc_hatebert_pred"].replace({"hateful": 1, "non-hateful": 0}),
        )
    )
)
# %%
hatecheck["pred"] = all_preds_hc
# %%
results["hatecheck"]["accuracy"] = accuracy_score(
    hatecheck["label"].replace({"hateful": 1, "non-hateful": 0}),
    hatecheck["pred"].replace({"Hateful": 1, "Non-Hateful": 0}),
)
# %%
results["ihc"] = {}

all_preds_ihc = []
for _, row in tqdm(ihc.iterrows(), total=len(ihc)):
    text = row["text"]
    y_test = row["label"]
    y_prob, y_pred = peace_bert.predict(text)
    all_preds_ihc.append(y_pred)
# %%
ihc["pred"] = all_preds_ihc
# %%
results["ihc"]["accuracy"] = accuracy_score(
    ihc["label"].replace({"hateful": 1, "non-hateful": 0}),
    ihc["pred"].replace({"Hateful": 1, "Non-Hateful": 0}),
)
# %%
