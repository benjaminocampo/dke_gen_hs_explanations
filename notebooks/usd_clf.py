import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import pipeline, AutoTokenizer, AutoModel


class Classifier:
    def __init__(self, model_id):
        self.model_id = model_id
        self.model = None
        self.tokenizer = None
        self.model_no_pipe = None

    def _sanitize_output(self, hf_output):
        probs = np.array([l_["score"] for l_ in hf_output])
        id_highest_pred = np.argmax(probs)
        y_prob = hf_output[id_highest_pred]["score"]
        y_pred = hf_output[id_highest_pred]["label"]
        y_pred_text = "Hateful" if y_pred == "LABEL_1" else "Non-Hateful"
        return y_prob, y_pred_text

    def load_model(self):
        self.model = pipeline("text-classification", model=self.model_id, top_k=None)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model_no_pipe = AutoModel.from_pretrained(
            self.model_id, output_attentions=True
        )

    def predict(self, message):
        if self.model is None:
            self.load_model()
        output = self.model(message)[0]
        return self._sanitize_output(output)

    def get_attention_scores(self, message):
        if self.model is None:
            self.load_model()
        inputs = self.tokenizer(message, return_tensors="pt", add_special_tokens=True)
        outputs = self.model_no_pipe(**inputs)
        attentions = outputs.attentions
        token_importance = torch.zeros(inputs["input_ids"].size(1))
        import pdb; pdb.set_trace()
        for layer_attention in attentions:
            layer_attention_sum = layer_attention.sum(dim=1)
            cls_attention = layer_attention_sum[:, 0, :]
            token_importance += cls_attention.squeeze(0)
        token_importance = token_importance / token_importance.sum()
        token_importance = token_importance.detach().cpu().numpy()
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"].squeeze())

        word_importance = {}
        current_word = ""
        current_score = 0.0
        word_tokens = []
        for token, score in zip(tokens, token_importance):

            if token in self.tokenizer.all_special_tokens:
                continue

            if token.startswith("##"):
                current_word += token[2:]
            else:
                if current_word != "":

                    word_importance[current_word] = current_score / len(word_tokens)
                current_word = token
                current_score = 0.0
                word_tokens = []
            current_score += score
            word_tokens.append(token)

        if current_word != "":
            word_importance[current_word] = current_score / len(word_tokens)

        return word_importance


class ContrastiveModel(nn.Module):
    def __init__(self, model):
        super(ContrastiveModel, self).__init__()
        self.model = model
        self.embedding_dim = model.config.hidden_size
        self.fc = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.classifier = nn.Linear(self.embedding_dim, 2)  # Classification layer

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids, attention_mask)
        embeddings = outputs.last_hidden_state[
            :, 0
        ]  # Use the CLS token embedding as the representation
        embeddings = self.fc(embeddings)
        logits = self.classifier(embeddings)  # Apply classification layer

        return embeddings, logits


class ClassificationDataset(Dataset):
    def __init__(self, texts, tokenizer):
        self.texts = texts
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        message = self.texts[idx]

        encoding = self.tokenizer(
            message,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze()
        attention_mask = encoding["attention_mask"].squeeze()

        return input_ids, attention_mask
