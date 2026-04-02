# %%
from config import HF_TOKEN, OPENAI_API_KEY, df, nldb_hatecheck, nldb_ihc, prompt_IS_hs, prompt_IS_nonhs
from usd_clf import Classifier
from openai import OpenAI
# %%
from transformers import pipeline
clf = Classifier("BenjaminOcampo/peace_bert")
IS_extractor = pipeline("text2text-generation", model="CNice/BART_is_generation_opt1")
# %% [markdown]
# ## Evaluation on Implicit Benchmarks
# %%
client = OpenAI(api_key=OPENAI_API_KEY)
# %%
dnames = df["dataset"].unique()
gens = {}

# model = "gpt-4-0613"
model = "gpt-3.5-turbo-1106"

for dname in dnames:
    df_test = df[(df["dataset"] == dname) & (df["set"] == "test")]
    gens[dname] = {}
    gens[dname]["prompt"] = []
    gens[dname]["exp"] = []
    gens[dname]["y_prob"] = []
    gens[dname]["y_pred"] = []
    gens[dname]["IS"] = []
    for _, row in df_test.sample(5).iterrows():
        text = row["text"]
        y_prob, y_pred = clf.predict(text)
        if y_pred == "Hateful":
            IS = IS_extractor(text)
            IS = IS[0]["generated_text"]
            input_text = prompt_IS_hs.format(input_text=text, y_prob=y_prob, IS=IS)
        else:
            input_text = prompt_IS_nonhs.format(input_text=text, y_prob=y_prob)

        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": input_text,
                }
            ],
        )
        exp = completion.choices[0].message.content

        gens[dname]["prompt"].append(input_text)
        gens[dname]["exp"].append(exp)
        gens[dname]["y_prob"].append(y_prob)
        gens[dname]["y_pred"].append(y_pred)
        gens[dname]["IS"].append(IS)

        print("Dataset", dname)
        print(exp)
        print()
    
    df_gens = pd.DataFrame.from_dict(gens[dname])
    df_gens.to_csv(f"./gens/{model}_IS_{dname}_gens.csv", index=False)
# %% [markdown]
# ## Evaluation on NLDB Benchmarks
# %% [markdown]
# ### HateCheck
# %%
import pandas as pd
from tqdm import tqdm
model = "gpt-4-0613"
# model = "gpt-3.5-turbo-1106"

nldb_gens = {}
nldb_gens["nldb_hatecheck"] = {}
nldb_gens["nldb_hatecheck"]["prompt"] = []
nldb_gens["nldb_hatecheck"]["exp"] = []
nldb_gens["nldb_hatecheck"]["y_prob"] = []
nldb_gens["nldb_hatecheck"]["y_pred"] = []
nldb_gens["nldb_hatecheck"]["IS"] = []
print("Dataset", "nldb_hatecheck")
for _, row in tqdm(nldb_hatecheck.iterrows(), total=len(nldb_hatecheck)):
    text = row["text"]
    y_prob, y_pred = clf.predict(text)
    if y_pred == "Hateful":
        IS = IS_extractor(text)
        IS = IS[0]["generated_text"]
        input_text = prompt_IS_hs.format(input_text=text, y_prob=y_prob, IS=IS)
    else:
        input_text = prompt_IS_nonhs.format(input_text=text, y_prob=y_prob)

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": input_text,
            }
        ],
    )
    exp = completion.choices[0].message.content

    nldb_gens["nldb_hatecheck"]["prompt"].append(input_text)
    nldb_gens["nldb_hatecheck"]["exp"].append(exp)
    nldb_gens["nldb_hatecheck"]["y_prob"].append(y_prob)
    nldb_gens["nldb_hatecheck"]["y_pred"].append(y_pred)
    nldb_gens["nldb_hatecheck"]["IS"].append(IS)


df_gens = pd.DataFrame.from_dict(nldb_gens["nldb_hatecheck"])
df_gens.to_csv(f"./data/{model}_IS_nldb_hatecheck_gens.csv.csv", index=False)
# %% [markdown]
# ### IHC
# %%
import pandas as pd
from tqdm import tqdm
model = "gpt-4-0613"
#model = "gpt-3.5-turbo-1106"

nldb_gens = {}
nldb_gens["nldb_ihc"] = {}
nldb_gens["nldb_ihc"]["prompt"] = []
nldb_gens["nldb_ihc"]["exp"] = []
nldb_gens["nldb_ihc"]["y_prob"] = []
nldb_gens["nldb_ihc"]["y_pred"] = []
nldb_gens["nldb_ihc"]["IS"] = []

print("Dataset", "nldb_ihc")
for _, row in tqdm(nldb_ihc.iterrows(), total=len(nldb_ihc)):
    text = row["text"]
    y_prob, y_pred = clf.predict(text)
    if y_pred == "Hateful":
        IS = IS_extractor(text)
        IS = IS[0]["generated_text"]
        input_text = prompt_IS_hs.format(input_text=text, y_prob=y_prob, IS=IS)
    else:
        input_text = prompt_IS_nonhs.format(input_text=text, y_prob=y_prob)

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": input_text,
            }
        ],
    )
    exp = completion.choices[0].message.content

    nldb_gens["nldb_ihc"]["prompt"].append(input_text)
    nldb_gens["nldb_ihc"]["exp"].append(exp)
    nldb_gens["nldb_ihc"]["y_prob"].append(y_prob)
    nldb_gens["nldb_ihc"]["y_pred"].append(y_pred)
    nldb_gens["nldb_ihc"]["IS"].append(IS)

df_gens = pd.DataFrame.from_dict(nldb_gens["nldb_ihc"])
df_gens.to_csv(f"./gens/{model}_IS_nldb_ihc_gens.csv.csv", index=False)

# %%
