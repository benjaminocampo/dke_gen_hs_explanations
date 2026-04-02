# %%
from config import HF_TOKEN, OPENAI_API_KEY, df, nldb_hatecheck, nldb_ihc, prompt_base
from openai import OpenAI
# %% [markdown]
# ## Evaluation on Implicit Benchmarks
# %%
client = OpenAI(api_key=OPENAI_API_KEY)
# %%
dnames = df["dataset"].unique()
gens = {}

# model = "gpt-4-0613"
#model = "gpt-3.5-turbo-1106"

for dname in dnames:
    df_test = df[(df["dataset"] == dname) & (df["set"] == "test")]
    gens[dname] = {}
    gens[dname]["prompt"] = []
    gens[dname]["exp"] = []
    for _, row in df_test.iterrows():
        input_text = prompt_base.format(input_text=row["text"])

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

        print("Dataset", dname)
        print(exp)
        print()

    df_gens = pd.DataFrame.from_dict(gens[dname])
    df_gens.to_csv(f"./gens/{model}_base_{dname}_gens.csv", index=False)
# %% [markdown]
# ## Evaluation on NLDB Benchmarks
# %% [markdown]
# ### HateCheck
# %%
import pandas as pd
from tqdm import tqdm
# %%
model = "gpt-4-0613"
#model = "gpt-3.5-turbo-1106"

nldb_gens = {}
nldb_gens["nldb_hatecheck"] = {}
nldb_gens["nldb_hatecheck"]["prompt"] = []
nldb_gens["nldb_hatecheck"]["exp"] = []
for _, row in tqdm(nldb_hatecheck.iterrows(), total=len(nldb_hatecheck)):
    input_text = prompt_base.format(input_text=row["text"])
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

df_nldb_gens = pd.DataFrame.from_dict(nldb_gens["nldb_hatecheck"])
df_nldb_gens.to_csv(f"./gens/{model}_base_nldb_hatecheck_gens.csv", index=False)
# %% [markdown]
# ### IHC
# %%
# model = "gpt-4-0613"
model = "gpt-3.5-turbo-1106"

nldb_gens = {}
nldb_gens["nldb_ihc"] = {}
nldb_gens["nldb_ihc"]["prompt"] = []
nldb_gens["nldb_ihc"]["exp"] = []
for _, row in nldb_ihc.iterrows():
    input_text = prompt_base.format(input_text=row["text"])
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
    print(exp)
    print()

df_nldb_gens = pd.DataFrame.from_dict(nldb_gens["nldb_ihc"])
df_nldb_gens.to_csv(f"./gens/{model}_base_nldb_ihc_gens.csv", index=False)
