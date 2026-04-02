# %% [markdown]
# ## Imports and Tokens
# %%
from config import HF_TOKEN, OPENAI_API_KEY, df, nldb_hatecheck, nldb_ihc, prompt_with_pred
from usd_clf import Classifier
from mistralai import Mistral
# %%
clf = Classifier("BenjaminOcampo/peace_bert")
IS_extractor = pipeline("text2text-generation", model="CNice/BART_is_generation_opt1")
# %% [markdown]
# ## Evaluation on Implicit Benchmarks
# %%
client = Mistral(api_key=MISTRAL_API_KEY)
# %%
dnames = df["dataset"].unique()
gens = {}
model = "open-mistral-7b"

for dname in dnames:
    df_test = df[(df["dataset"] == dname) & (df["set"] == "test")]

    gens[dname] = {}
    gens[dname]["prompt"] = []
    gens[dname]["exp"] = []
    gens[dname]["y_prob"] = []
    gens[dname]["y_pred"] = []
    for _, row in df_test.sample(5).iterrows():
        text = row["text"]
        y_prob, y_pred = clf.predict(text)
        input_text = prompt_with_pred.format(
            input_text=text, y_prob=y_prob, y_pred=y_pred
        )

        chat_response = client.chat.complete(
            model=model,
            max_tokens=512,
            temperature=0.5,
            messages=[{"role": "user", "content": input_text}],
        )
        exp = chat_response.choices[0].message.content
        gens[dname]["prompt"].append(input_text)
        gens[dname]["exp"].append(exp)
        gens[dname]["y_prob"].append(y_prob)
        gens[dname]["y_pred"].append(y_pred)

        print("Dataset", dname)
        print(exp)
        print()

    df_gens = pd.DataFrame.from_dict(gens[dname])
    df_gens.to_csv(f"./gens/{model}_pred_{dname}_gens.csv", index=False)
# %% [markdown]
# ## Evaluation on NLDB Benchmarks
# %% [markdown]
# ### HateCheck
# %%
model = "open-mistral-7b"

nldb_gens = {}
nldb_gens["nldb_hatecheck"] = {}
nldb_gens["nldb_hatecheck"]["prompt"] = []
nldb_gens["nldb_hatecheck"]["exp"] = []
nldb_gens["nldb_hatecheck"]["y_prob"] = []
nldb_gens["nldb_hatecheck"]["y_pred"] = []
for _, row in nldb_hatecheck.sample(5).iterrows():
    text = row["text"]
    y_prob, y_pred = clf.predict(text)
    input_text = prompt_with_pred.format(input_text=text, y_prob=y_prob, y_pred=y_pred)

    chat_response = client.chat.complete(
        model=model,
        max_tokens=512,
        temperature=0.5,
        messages=[{"role": "user", "content": input_text}],
    )
    exp = chat_response.choices[0].message.content
    nldb_gens["nldb_hatecheck"]["prompt"].append(input_text)
    nldb_gens["nldb_hatecheck"]["exp"].append(exp)
    nldb_gens["nldb_hatecheck"]["y_prob"].append(y_prob)
    nldb_gens["nldb_hatecheck"]["y_pred"].append(y_pred)

    print("Dataset", "nldb_hatecheck")
    print(exp)
    print()

df_gens = pd.DataFrame.from_dict(nldb_gens["nldb_hatecheck"])
df_gens.to_csv(f"./data/{model}_pred_nldb_hatecheck_gens.csv.csv", index=False)
# %% [markdown]
# ### IHC
# %%
model = "open-mistral-7b"

nldb_gens = {}
nldb_gens["nldb_ihc"] = {}
nldb_gens["nldb_ihc"]["prompt"] = []
nldb_gens["nldb_ihc"]["exp"] = []
nldb_gens["nldb_ihc"]["y_prob"] = []
nldb_gens["nldb_ihc"]["y_pred"] = []

for _, row in nldb_ihc.sample(5).iterrows():
    text = row["text"]
    y_prob, y_pred = clf.predict(text)
    input_text = prompt_with_pred.format(input_text=text, y_prob=y_prob, y_pred=y_pred)

    chat_response = client.chat.complete(
        model=model,
        max_tokens=512,
        temperature=0.5,
        messages=[{"role": "user", "content": input_text}],
    )
    exp = chat_response.choices[0].message.content
    nldb_gens["nldb_ihc"]["prompt"].append(input_text)
    nldb_gens["nldb_ihc"]["exp"].append(exp)
    nldb_gens["nldb_ihc"]["y_prob"].append(y_prob)
    nldb_gens["nldb_ihc"]["y_pred"].append(y_pred)

    print("Dataset", "nldb_ihc")
    print(exp)
    print()

df_gens = pd.DataFrame.from_dict(nldb_gens["nldb_ihc"])
df_gens.to_csv(f"./data/{model}_pred_nldb_ihc_gens.csv.csv", index=False)