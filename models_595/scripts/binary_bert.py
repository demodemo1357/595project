"""BERT with one output logit and explicit binary cross-entropy classification."""
from common import ROOT  # Set up the project's pinned Transformers runtime first.
import torch
from transformers import BertForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput


class BertForBinaryClassification(BertForSequenceClassification):
    """One scalar logit represents P(False); targets are 0=True and 1=False."""

    def __init__(self, config):
        config.num_labels = 1
        config.id2label = {0: "false_logit"}
        config.label2id = {"false_logit": 0}
        config.binary_class_labels = {"0": "true", "1": "false"}
        config.binary_loss = "BCEWithLogitsLoss"
        config.positive_class = "false"
        config.probability_threshold = 0.5
        super().__init__(config)
        self.binary_loss_fn = torch.nn.BCEWithLogitsLoss()

    def forward(self, *args, labels=None, **kwargs):
        # The stock num_labels=1 default would infer MSE regression if given labels.
        # Always compute binary classification loss explicitly here instead.
        kwargs["return_dict"] = True
        output = super().forward(*args, labels=None, **kwargs)
        logits = output.logits
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise ValueError("Binary BERT must return exactly one logit per article.")
        loss = None
        if labels is not None:
            target = labels.to(device=logits.device, dtype=torch.float32).reshape(-1)
            if len(target) != len(logits):
                raise ValueError("Binary targets must have one value per article.")
            loss = self.binary_loss_fn(logits[:, 0].float(), target)
        return SequenceClassifierOutput(loss=loss, logits=logits,
            hidden_states=output.hidden_states, attentions=output.attentions)
