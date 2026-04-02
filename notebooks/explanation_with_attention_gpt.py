# %%
from config import HF_TOKEN, OPENAI_API_KEY, df, nldb_hatecheck, nldb_ihc, prompt_relevance
from usd_clf import Classifier
from openai import OpenAI
# %%
clf = Classifier("BenjaminOcampo/peace_bert")
# IS_extractor = pipeline("text2text-generation", model="CNice/BART_is_generation_opt1")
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
    gens[dname]["attention"] = []
    for _, row in df_test.sample(5).iterrows():
        text = row["text"]
        attention_scores = clf.get_attention_scores(text)
        input_text = prompt_IS_hs.format(input_text=text, attention_scores=attention_scores)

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
        gens[dname]["attention"].append(attention_scores)

        print("Dataset", dname)
        print(exp)
        print()
    
    df_gens = pd.DataFrame.from_dict(gens[dname])
    df_gens.to_csv(f"./gens/{model}_attention_{dname}_gens.csv", index=False)
# %% [markdown]
# ## Evaluation on NLDB Benchmarks
# %% [markdown]
# ### HateCheck
# %%
from transformers import pipeline
import shap
import numpy as np
import pandas as pd
from tqdm import tqdm


def aggregate_shap(xs, ys, shap_scores):
    """
    Aggregates SHAP scores from subwords (ys) to words (xs).
    
    Args:
        xs (list of str): List of original words.
        ys (list of str): List of subwords (aligned with `shap_scores`).
        shap_scores (list of float): SHAP scores for the subwords in `ys`.
        
    Returns:
        list of float: Aggregated SHAP scores for the words in `xs`.
    """
    aggregated_scores = []
    subword_index = 0  # Pointer for ys
    i = 0

    if len(xs) == len(ys):
        return shap_scores

    for word in xs:
        # Initialize the score for the current word
        word_score = 0
        i = subword_index
        # Aggregate SHAP scores for subwords corresponding to the current word
        while subword_index < len(ys):
            subword = ys[subword_index]
            
            # If subword belongs to the current word, add its score
            word_score += shap_scores[subword_index]
            
            # Move to the next subword
            subword_index += 1
            
            # Stop if all subwords for this word are processed
            if "".join(ys[i:subword_index]).replace(" ", "") == word.replace(" ", ""):
                i = subword_index
                break

        # Append the aggregated score for the word
        aggregated_scores.append(word_score)

    return aggregated_scores

model = "gpt-4-0613"
#model = "gpt-3.5-turbo-1106"

nldb_gens = {}
nldb_gens["nldb_hatecheck"] = {}
nldb_gens["nldb_hatecheck"]["prompt"] = []
nldb_gens["nldb_hatecheck"]["exp"] = []
nldb_gens["nldb_hatecheck"]["relevance"] = []

pipe = pipeline("text-classification", model="BenjaminOcampo/peace_bert")
explainer = shap.Explainer(pipe)

print("Dataset", "nldb_hatecheck")
for _, row in tqdm(nldb_hatecheck.iloc[1443:].iterrows(), total=len(nldb_hatecheck.iloc[1443:])):
    text = row["text"]
    shap_values = explainer([text])

    xs = text.split()
    ys = shap_values[0, :, "LABEL_1"].data[
        1 : (len(shap_values[0, :, "LABEL_1"].data) - 1)
    ]
    ys = [p.strip() for p in ys]
    shap_scores = shap_values[0, :, "LABEL_1"].values[
        1 : (len(shap_values[0, :, "LABEL_1"].values) - 1)
    ]

    aggregated_scores = aggregate_shap(xs, ys, shap_scores)
    #list(zip(xs, aggregated_scores))
    
    threshold = np.percentile(aggregated_scores, 90)  # Top 10% tokens
    predicted_tokens = [(xs[i], round(score, 4).item()) for i, score in enumerate(aggregated_scores) if score > threshold]

    input_text = prompt_relevance.format(input_text=text, relevance_scores=predicted_tokens)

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
    nldb_gens["nldb_hatecheck"]["relevance"].append(predicted_tokens)


df_gens = pd.DataFrame.from_dict(nldb_gens["nldb_hatecheck"])
df_gens.to_csv(f"./gens/{model}_attention_nldb_hatecheck_gens_rest.csv.csv", index=False)
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                # %% [markdown]
# ### IHC
# %%
import pandas as pd
from tqdm import tqdm

tqdm.pandas()
from transformers import pipeline
import shap
import numpy as np

def aggregate_shap(xs, ys, shap_scores):
    """
    Aggregates SHAP scores from subwords (ys) to words (xs).
    
    Args:
        xs (list of str): List of original words.
        ys (list of str): List of subwords (aligned with `shap_scores`).
        shap_scores (list of float): SHAP scores for the subwords in `ys`.
        
    Returns:
        list of float: Aggregated SHAP scores for the words in `xs`.
    """
    aggregated_scores = []
    subword_index = 0  # Pointer for ys
    i = 0

    if len(xs) == len(ys):
        return shap_scores

    for word in xs:
        # Initialize the score for the current word
        word_score = 0
        i = subword_index
        # Aggregate SHAP scores for subwords corresponding to the current word
        while subword_index < len(ys):
            subword = ys[subword_index]
            
            # If subword belongs to the current word, add its score
            word_score += shap_scores[subword_index]
            
            # Move to the next subword
            subword_index += 1
            
            # Stop if all subwords for this word are processed
            if "".join(ys[i:subword_index]).replace(" ", "") == word.replace(" ", ""):
                i = subword_index
                break

        # Append the aggregated score for the word
        aggregated_scores.append(word_score)

    return aggregated_scores


model = "gpt-4-0613"
#model = "gpt-3.5-turbo-1106"
nldb_gens = {}
nldb_gens["nldb_ihc"] = {}
nldb_gens["nldb_ihc"]["prompt"] = []
nldb_gens["nldb_ihc"]["exp"] = []
nldb_gens["nldb_ihc"]["relevance"] = []

pipe = pipeline("text-classification", model="BenjaminOcampo/peace_bert")
explainer = shap.Explainer(pipe)

print("Dataset", "nldb_ihc")
for _, row in tqdm(nldb_ihc.iterrows(), total=len(nldb_ihc)):
    text = row["text"]

    shap_values = explainer([text])

    xs = text.split()
    ys = shap_values[0, :, "LABEL_1"].data[
        1 : (len(shap_values[0, :, "LABEL_1"].data) - 1)
    ]
    ys = [p.strip() for p in ys]
    shap_scores = shap_values[0, :, "LABEL_1"].values[
        1 : (len(shap_values[0, :, "LABEL_1"].values) - 1)
    ]

    aggregated_scores = aggregate_shap(xs, ys, shap_scores)
    #list(zip(xs, aggregated_scores))
    
    threshold = np.percentile(aggregated_scores, 90)  # Top 10% tokens
    predicted_tokens = [(xs[i], round(score, 4).item()) for i, score in enumerate(aggregated_scores) if score > threshold]

    input_text = prompt_relevance.format(input_text=text, relevance_scores=predicted_tokens)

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
    nldb_gens["nldb_ihc"]["relevance"].append(predicted_tokens)

df_gens = pd.DataFrame.from_dict(nldb_gens["nldb_ihc"])
df_gens.to_csv(f"./gens/{model}_attention_nldb_ihc_gens.csv.csv", index=False)
# %%
nldb_gens["nldb_ihc"]["exp"]
# %%
import pandas as pd

start = pd.read_csv("./gens/gpt-4-0613_attention_nldb_hatecheck_gens_1443.csv")
end = pd.read_csv("./gens/gpt-4-0613_attention_nldb_hatecheck_gens_rest.csv")