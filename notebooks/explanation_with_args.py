# %%
import os

HF_TOKEN = os.environ.get("HF_TOKEN", "")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
# %%
from huggingface_hub import login

login(token=HF_TOKEN)
# %%
import pandas as pd

data = pd.read_parquet("./data/benchmarks.parquet.gzip")
data_arg = pd.read_csv("./data/wsf_argumentation.csv")
# %%
data
# %%
data_arg
# %%
data
# %%
from mistralai import Mistral

prompt_base = " ".join("""Given the text '{input_text}'. Generate an explanation
                       of why the text is hateful or non-hateful in no more than
                       3 sentences""".split())

prompt_with_args = " ".join("""Given the text '{input_text}', and the following
                            argument(s) '{arguments}'. Generate an explanation of why the text
                            is hateful or non-hateful in no more than 3
                            sentences.""".split())

prompt_with_pred = " ".join("""Given the text '{input_text}' classified by a
                            hate speech detector with label '{y_pred}' and a
                            probability of '{y_prob}' by an hate speech
                            detector. Generate an explanation of why the text is
                            '{y_pred}' in no more than 3 sentences.""".split())

prompt_with_attention = " ".join("""Given the text '{input_text}' with the
                                 tokens with higher attention (in descending
                                 order) by an hate speech detector. Generate an
                                 explanation of why the text is hateful or
                                 non-hateful in no more than 3
                                 sentences.""".split())

input_text = " ".join("""Funny how tolerating black crime is key to keep black
                      politicians in power ; safe streets would bring whites
                      back  and they'd want good govt .""".split())

client = Mistral(api_key=MISTRAL_API_KEY)
chat_response = client.chat.complete(
    model="open-mistral-7b",
    max_tokens=512,
    temperature=0.5,
    messages=[{"role": "user", "content": prompt_base.format(input_text=input_text)}],
)
chat_response.choices[0].message.content
# %%
prompt_base
# %%
prompt_with_args.format(input_text=input_text, arguments=)
# %%
data_arg["args"] = data_arg["concat"].apply(lambda t: t.split("."))
# %%
(
    data_arg[["premise0_ed", "premise1_ed", "premise2_ed", "premise3_ed", "premise4_ed", "conclusion_ed"]]
    .fillna("")

    .apply(lambda arg: f'{arg["premise0_ed"]}. {arg["premise1_ed"]}. {arg["premise2_ed"]}. {arg["premise3_ed"]}. {arg["premise4_ed"]}. Therefore, {arg["conclusion_ed"]}', axis=1)
    .apply(lambda t: t.strip(". "))
)
# %%
all_args = []
for _, row in data_arg.iterrows():
    row_args = []
    for col in ["premise0_ed", "premise1_ed", "premise2_ed", "premise3_ed", "premise4_ed", "conclusion_ed"]:
        if row[col] is not np.nan:
            row_args.append(row[col])
    all_args.append(row_args)
# %%
data_arg["all_args"] = all_args
# %%
prompt_with_args.format()
# %%
prompt_get_args = "Given the message: '{message}'. Extract from the text, the conclusion and the set of premises that lead to it. Do not make any corrections, the output (premises and conclusion) should be subsequences of the text. The conclusion is the consequence of the set of premises. The premises are the motivations that lead to a conclusion. If there is no premise or conclusion in the text do not generate it. The output should distinguish between the different premises and the conclusion. The conclusion is not the repetition of the premises. \nDemonstration examples: \nMessage: 'the white race will soon be on the brink of being a minority in a few years if nothing is done to stop these vile hordes invading our lands , I for one do not want to live in a city like Bradford or Birmingham where we are outnumbered 2 to 1 or worse' Premise1: 'vile hordes are invading our lands.' Premise2: 'the white race will soon be on the brink of being a minority in a few years.' Conclusion: 'i do not want to live in a city like bradford or birmingham where we are outnumbered 2 to 1 or worse.' \nMessage: 'What I do know is that I live on a small Island and it seems that a lot of people from various countries in the world are willing to desert their homelands and their families just to come here , in my mind that tells me a lot about said people and their home countries , most of all it highlights their weaknesses of how their own countries have let them down and how they feel the need to feed off somebody elses country , how should we English interpret this without sounding rude ??? , locust ??? , parasite ??? , you tell me .' Premise1: 'people from various countries are willing to desert their homelands and families to come to a small island.' Premise2: 'this highlights the weaknesses of their own countries and how they feel the need to feed off somebody else's country.' Conclusion: 'people from other countries are locusts or parasites.' \nMessage: 'These areas that you name are the preserve of the rich , you wont find a single white working class person living there. We might look down on blacks and pakis as scum and not want them living near us but the upper class feel exactly the same about us' Premise1: 'we might look down on blacks and pakis as scum and not want them living near us.' Premise2: 'these areas that you name are the preserve of the rich, you wont find a single white working class person living there.' Conclusion: 'upper class people feel the same way about white working class people as we do about blacks and pakis.' "
# %%
print(prompt_get_args.format(message=input_text))
# %%
client = Mistral(api_key=MISTRAL_API_KEY)
chat_response = client.chat.complete(
    model="open-mistral-7b",
    max_tokens=512,
    temperature=0.5,
    messages=[{"role": "user", "content": prompt_get_args.format(message=data["text"].iloc[11])}],
)
# %%
print(chat_response.choices[0].message.content)
# %%
input_text
# %%
# Use a pipeline as a high-level helper
from transformers import pipeline
from huggingface_hub import login

login(token=HF_TOKEN)

pipe = pipeline("text2text-generation", model="CNice/BART_is_generation_opt4")
# %%
# Use a pipeline as a high-level helper
from transformers import pipeline

pipe = pipeline("text2text-generation", model="CNice/BART_is_generation_opt1")
# %%
