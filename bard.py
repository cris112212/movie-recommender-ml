# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
bard.py — DistilBERT-based text encoder for movie description embeddings.

Wraps a fine-tuned DistilBERT classification model so that its intermediate
hidden states can be used as dense semantic embeddings for movie descriptions.
The last hidden state at the [CLS] token (position 0, final layer) is extracted
by the API at inference time.

The weights file is expected at ``./models/distilbert_model_weights.pth``.
"""

import torch
import torch.nn as nn
from transformers import DistilBertForSequenceClassification


class BertClf(nn.Module):
    """DistilBERT wrapper that exposes logits, hidden states, and attention weights.

    All layers except the final classifier head are frozen so this model is
    used purely for its learned representations, not for further fine-tuning.

    Parameters
    ----------
    distilbert : DistilBertForSequenceClassification
        Pre-trained / fine-tuned DistilBERT model to wrap.
    """

    def __init__(self, distilbert: DistilBertForSequenceClassification):
        super().__init__()
        self.distilbert = distilbert
        for name, param in distilbert.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False

    def forward(self, sent_id: torch.Tensor, mask: torch.Tensor):
        """Run a forward pass.

        Parameters
        ----------
        sent_id : Tensor of shape (batch, seq_len)
            Token IDs from the DistilBERT tokenizer.
        mask : Tensor of shape (batch, seq_len)
            Attention mask (1 = real token, 0 = padding).

        Returns
        -------
        logits : Tensor of shape (batch, num_labels)
        hidden_states : tuple of Tensors, one per transformer layer
        attentions : tuple of attention weight Tensors
        """
        out = self.distilbert(sent_id, attention_mask=mask)
        return out.logits, out.hidden_states, out.attentions


# Load fine-tuned weights
_distilbert = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=4,
    output_attentions=True,
    output_hidden_states=True,
)
model = BertClf(_distilbert)
model.load_state_dict(
    torch.load("./models/distilbert_model_weights.pth", map_location=torch.device("cpu"))
)
model.eval()