# %%
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from usd_clf import Classifier, ContrastiveModel, ClassificationDataset
from tqdm import tqdm

hatecheck = pd.read_csv("./data/hatecheck.csv")
ihc = pd.read_csv("./data/ihc_is_test.csv")
# %%
hatecheck = hatecheck.rename(columns={"gold_label": "label"})
# %%
from transformers import AutoConfig, AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download
import torch

config = AutoConfig.from_pretrained("BenjaminOcampo/peace_cont_bert")
peace_cont_bert = ContrastiveModel(AutoModel.from_config(config))
peace_cont_bert_tokenizer = AutoTokenizer.from_pretrained("BenjaminOcampo/peace_cont_bert")
model_tmp_file = hf_hub_download(repo_id="BenjaminOcampo/peace_cont_bert", filename="model.pt")
state_dict = torch.load(model_tmp_file, map_location=torch.device('cpu'))
peace_cont_bert.load_state_dict(state_dict)

config = AutoConfig.from_pretrained("BenjaminOcampo/peace_cont_hatebert")
peace_cont_hatebert = ContrastiveModel(AutoModel.from_config(config))
peace_cont_hatebert_tokenizer = AutoTokenizer.from_pretrained("BenjaminOcampo/peace_cont_hatebert")
model_tmp_file = hf_hub_download(repo_id="BenjaminOcampo/peace_cont_hatebert", filename="model.pt")
state_dict = torch.load(model_tmp_file, map_location=torch.device('cpu'))
peace_cont_hatebert.load_state_dict(state_dict)
# %%
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

datasets = [("hatecheck", hatecheck), ("ihc", ihc)]
models = [
    ("peace_cont_bert", peace_cont_bert, peace_cont_bert_tokenizer),
    ("peace_cont_hatebert", peace_cont_hatebert, peace_cont_hatebert_tokenizer),
]
results = {}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for dname, df in datasets:
    results[dname] = {}
    for mname, clf, tokenizer in models:
        print(f"Dataset {dname} - Model {mname}")
        results[dname][mname] = {}
        all_preds = []

        test_texts = df["text"].tolist()
        inference_dataset = ClassificationDataset(test_texts, tokenizer)

        inference_batch_size = 16

        inference_data_loader = DataLoader(
            inference_dataset, batch_size=inference_batch_size, shuffle=False
        )

        clf.eval()

        all_predicted_labels = []

        # Perform inference
        with torch.no_grad():
            for batch in tqdm(inference_data_loader, total=len(inference_data_loader)):
                input_ids, attention_mask = batch
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                _, logits = clf(input_ids, attention_mask)
                probabilities = torch.softmax(logits, dim=1)
                _, predicted_labels = torch.max(probabilities, dim=1)

                all_predicted_labels.extend(predicted_labels.cpu().tolist())

        df["pred"] = all_predicted_labels
        results[dname][mname]["accuracy"] = accuracy_score(
            df["label"].replace({"hateful": 1, "non-hateful": 0}),
            df["pred"].replace({"Hateful": 1, "Non-Hateful": 0}),
        )
        results[dname][mname]["f1_score"] = f1_score(
            df["label"].replace({"hateful": 1, "non-hateful": 0}),
            df["pred"].replace({"Hateful": 1, "Non-Hateful": 0}),
        )
# %%
