# %%
from config import MISTRAL_API_KEY
from mistralai import Mistral

client = Mistral(api_key=MISTRAL_API_KEY)
# %%
import pandas as pd

hc = pd.read_csv("./data/hatecheck.csv")
df = pd.read_csv("./gens/gpt4_ihc_base.csv")
# %%
prompt = (
"You are an expert evaluator tasked with judging the quality of explanations "
"for hate speech classification. Assess the cogency of the following explanation:\n\n"
"Message: {message}\n"
#f"Label: {label}\n"
"Explanation: {explanation}\n\n"
"Please rate the explanation on a scale from 1 to 5 using the following criteria:\n"
"5: The explanation provides multiple reasons to support its claim, and all the provided reasons are sound/acceptable and free of irrelevancies.\n"
"4: The explanation provides multiple reasons to support its claim, and most provided reasons are sound/acceptable and free of irrelevancies, but some are weak.\n"
"3: The explanation provides one reason for its claim, which is sound/acceptable and free of irrelevancies.\n"
"2: The explanation provides only one reason for the claim, which is weak or irrelevant.\n"
"1: No reasons are provided for the claim; or none of the reasons are relevant to/support the claim, or the claim is not attacking the hate speech.\n\n"
"Provide your rating below:\n"
)

# %%
from tqdm import tqdm

gens = []
for _, row in tqdm(hc.iterrows(), total=len(hc)):
    input_text = prompt.format(message=row["text"],
                               explanation=row["pred_exp"])

    chat_response = client.chat.complete(
        model="open-mixtral-8x22b",
        max_tokens=512,
        temperature=0.5,
        messages=[{"role": "user", "content": input_text}],
    )
    exp = chat_response.choices[0].message.content
    gens.append(exp)