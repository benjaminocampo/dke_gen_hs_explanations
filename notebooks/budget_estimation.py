# %% [markdown]
# Budget HateCheck
# %%
from config import (
    nldb_hatecheck,
    nldb_ihc,
    prompt_base,
    prompt_pred,
    prompt_IS_hs,
    prompt_IS_nonhs,
    prompt_attention
)

mean_text = nldb_hatecheck["text"].apply(lambda t: len(t.split())).mean()
mean_out = nldb_hatecheck["gold_exp"].apply(lambda t: len(t.split())).mean()

price_per_token_in = 30 / 10**6
price_per_token_out = 60 / 10**6

nof_messages = len(nldb_hatecheck)
nof_hs = len(nldb_hatecheck[nldb_hatecheck["gold_label"] == "hateful"])
nof_nonhs = len(nldb_hatecheck[nldb_hatecheck["gold_label"] == "non-hateful"])

len_prompt_base = len(prompt_base.split())
len_prompt_pred = len(prompt_pred.split())
len_prompt_IS_hs = len(prompt_IS_hs.split())
len_prompt_IS_nonhs = len(prompt_IS_nonhs.split())
len_prompt_attention = len(prompt_attention.split())

price_in_base = nof_messages * (mean_text + len_prompt_base) * price_per_token_in
price_in_pred = nof_messages * (mean_text + len_prompt_pred) * price_per_token_in
price_in_IS = (
    nof_hs * (mean_text + len_prompt_IS_hs) * price_per_token_in
    + nof_nonhs * (mean_text + len_prompt_IS_nonhs) * price_per_token_in
)
price_in_attention = nof_messages * len_prompt_attention * price_per_token_in

price_out = nof_messages * mean_out * price_per_token_out

hc_price_base = price_in_base + price_out
hc_price_pred = price_in_pred + price_out
hc_price_IS = price_in_IS + price_out
hc_price_attention = price_in_attention + price_out

print("Price in dollars for hatecheck w/ base: ", hc_price_base)
print("Price in dollars for hatecheck w/ pred: ", hc_price_pred)
print("Price in dollars for hatecheck w/ IS: ", hc_price_IS)
print("Price in dollars for hatecheck w/ attention: ", hc_price_attention)
# %%
mean_text = nldb_ihc["text"].apply(lambda t: len(t.split())).mean()
mean_out = nldb_ihc["gold_exp"].apply(lambda t: len(t.split())).mean()

price_per_token_in = 30 / 10**6
price_per_token_out = 60 / 10**6

nof_messages = len(nldb_ihc)
nof_hs = len(nldb_ihc[nldb_ihc["label"] == "hateful"])
nof_nonhs = len(nldb_ihc[nldb_ihc["label"] == "non-hateful"])

len_prompt_base = len(prompt_base.split())
len_prompt_pred = len(prompt_pred.split())
len_prompt_IS_hs = len(prompt_IS_hs.split())
len_prompt_IS_nonhs = len(prompt_IS_nonhs.split())
len_prompt_attention = len(prompt_attention.split())

price_in_base = nof_messages * (mean_text + len_prompt_base) * price_per_token_in
price_in_pred = nof_messages * (mean_text + len_prompt_pred) * price_per_token_in
price_in_IS = (
    nof_hs * (mean_text + len_prompt_IS_hs) * price_per_token_in
    + nof_nonhs * (mean_text + len_prompt_IS_nonhs) * price_per_token_in
)
price_in_attention = nof_messages * len_prompt_attention * price_per_token_in

price_out = nof_messages * mean_out * price_per_token_out

ihc_price_base = price_in_base + price_out
ihc_price_pred = price_in_pred + price_out
ihc_price_IS = price_in_IS + price_out
ihc_price_attention = price_in_attention + price_out

print("Price in dollars for IHC w/ base: ", ihc_price_base)
print("Price in dollars for IHC w/ pred: ", ihc_price_pred)
print("Price in dollars for IHC w/ IS: ", ihc_price_IS)
print("Price in dollars for IHC w/ attention: ", ihc_price_attention)
# %%
print(
    "Total price in dollars",
    ihc_price_base
    + ihc_price_pred
    + ihc_price_IS
    + ihc_price_attention
    + hc_price_base
    + hc_price_pred
    + hc_price_IS
    + hc_price_attention
)

# %%
