from huggingface_hub import login
import pandas as pd
import os

# Env variables
HF_TOKEN = os.environ.get("HF_TOKEN", "")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# HF login
login(token=HF_TOKEN)

# Implicit datasets
df = pd.read_parquet("./data/benchmarks.parquet.gzip")

# NLDB datasets
nldb_hatecheck = pd.read_csv("./data/hatecheck.csv")
nldb_ihc = pd.read_csv("./data/ihc_is_test.csv")

# Prompts

## base
prompt_base = " ".join("""Given the text '{input_text}'. Label if it is
                       'hateful' or 'non-hateful', and generate an explanation
                       of why the text is 'hateful' or 'non-hateful' in no more
                       than 3 sentences. Output the answer in the following
                       structure. Label:, Explanation:.""".split())

## w/ implied statement
prompt_IS_hs = " ".join("""Given the text '{input_text}', the label
                       'hateful', probability '{y_prob}', and implied statement
                       '{IS}', check if the label 'hateful' is
                       true, and generate an explanation of why the text is
                       'hateful' or 'non-hateful' in no more than 3 sentences.
                       Output the answer in the following structure. Label:,
                       Explanation:.""".split())

prompt_IS_nonhs = " ".join("""Given the text '{input_text}', and the label
                           'non-hateful' and probability '{y_prob}' from a
                           detector, check if the label 'non-hateful' is true,
                           and generate an explanation of why the text is
                           'hateful' or 'non-hateful' in no more than 3
                           sentences. Output the answer in the following
                           structure. Label:, Explanation:.""".split())

## w/ prediction
prompt_pred = " ".join("""Given the text '{input_text}', and the label
                       {y_pred} and probability {y_prob} from a detector,
                       check if the label {y_pred} is true, and generate an
                       explanation of why the text is 'hateful' or
                       'non-hateful' in no more than 3 sentences. Output
                       the answer in the following structure. Label:,
                       Explanation:.""".split())

## w/ attention
prompt_relevance = " ".join("""Given the text '{input_text}', and the relevance
                            scores for each word in the text
                            '{relevance_scores}'. Label if it is 'hateful' or
                            'non-hateful', and generate an explanation of why
                            the text is 'hateful' or 'non-hateful' in no more
                            than 3 sentences. Output the answer in the following
                            structure. Label :, Explanation:.""".split())