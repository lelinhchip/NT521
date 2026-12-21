"""Offline checks: padding invariance, legacy inference, learning and reload."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
from Model import Model
from experiments.week_1_2.metrics import diagnostics, checkpoint_key
from experiments.week_1_2.pilot import save_checkpoint, load_checkpoint


def settings(pooling='packed_last'):
    return dict(splicingMethod='cat', no_pretrain=False, freeze_bert=False,
                no_lstm=False, hidden_size=8, num_layers=2, dropout=0.0,
                num_classes=1, sequence_pooling=pooling)


def make_model(pooling='packed_last'):
    bert = BertModel(BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                               num_attention_heads=2, intermediate_size=24,
                               hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0))
    return Model(SimpleNamespace(input_size=16, **settings(pooling)), encoder=bert)


class RegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)

    def test_padding_width_and_padded_token_values_do_not_change_score(self):
        model = make_model().eval()
        left = torch.tensor([[2, 4, 3, 0], [2, 5, 6, 3]])
        right = torch.tensor([[2, 7, 3, 0], [2, 8, 3, 0]])
        lm, rm = left.ne(0).long(), right.ne(0).long()
        with torch.no_grad():
            short = model(left, lm, right, rm)
            # Masked tokens deliberately nonzero: BERT still emits vectors there.
            more = torch.full((2, 24), 19)
            zero = torch.zeros_like(more)
            padded = model(torch.cat((left, more), 1), torch.cat((lm, zero), 1),
                           torch.cat((right, more), 1), torch.cat((rm, zero), 1))
        torch.testing.assert_close(short, padded, atol=1e-6, rtol=1e-5)

    def test_unequal_pair_lengths_and_batch_order(self):
        model = make_model().eval()
        left = torch.tensor([[2, 4, 3, 0, 0], [2, 5, 6, 7, 3]])
        right = torch.tensor([[2, 8, 9, 3, 0], [2, 4, 3, 0, 0]])
        inputs = (left, left.ne(0).long(), right, right.ne(0).long())
        with torch.no_grad():
            batch = model(*inputs)
            for i in range(2):
                alone = model(*(t[i:i+1] for t in inputs))
                torch.testing.assert_close(alone[0], batch[i], atol=1e-6, rtol=1e-5)

    def test_legacy_default_matches_original_readout(self):
        model = make_model('legacy_last').eval()
        del model.config.sequence_pooling
        restored = Model(model.config, encoder=model.bert).eval()
        restored.load_state_dict(model.state_dict())
        x = torch.tensor([[2, 4, 3, 0, 0]])
        mask = x.ne(0).long()
        with torch.no_grad():
            out = model.bert(x, attention_mask=mask)[0]
            sequence, _ = model.lstm(torch.cat((out, out), dim=-1))
            expected = model.fc(sequence[:, -1]).squeeze(-1)
            torch.testing.assert_close(restored(x, mask, x, mask), expected)

    def test_model_can_learn_both_classes(self):
        model = make_model()
        x = torch.tensor([[2, 4, 3, 0, 0], [2, 5, 3, 0, 0]] * 4)
        y = torch.tensor([0., 1.] * 4)
        mask = x.ne(0).long()
        loss_fn = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        initial = loss_fn(model(x, mask, x, mask), y).item()
        for _ in range(80):
            optimizer.zero_grad()
            loss = loss_fn(model(x, mask, x, mask), y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(x, mask, x, mask)
        self.assertLess(loss_fn(logits, y).item(), initial * 0.2)
        self.assertTrue(torch.equal((logits >= 0).float(), y))
        self.assertIsNotNone(model.bert.embeddings.word_embeddings.weight.grad)

    def test_checkpoint_roundtrip_preserves_new_and_old_behavior(self):
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'[UNK]': 0}, unk_token='[UNK]')), unk_token='[UNK]')
        x = torch.tensor([[2, 4, 3, 0]])
        mask = x.ne(0).long()
        for pooling in ('packed_last', 'legacy_last'):
            model = make_model(pooling).eval()
            head = settings(pooling)
            if pooling == 'legacy_last':
                head.pop('sequence_pooling')
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'best.pt'
                save_checkpoint(path, model, tok, {'head': head})
                restored, _, _ = load_checkpoint(path)
                with torch.no_grad():
                    torch.testing.assert_close(model(x, mask, x, mask), restored(x, mask, x, mask))

    def test_macro_f1_does_not_reward_majority_collapse(self):
        labels = [0] * 6 + [1] * 4
        collapsed = diagnostics(labels, [0.4] * 10)
        useful = diagnostics(labels, [0.1] * 5 + [0.9] + [0.1] + [0.9] * 3)
        self.assertTrue(collapsed['single_class_prediction'])
        self.assertFalse(useful['single_class_prediction'])
        self.assertEqual(collapsed['balanced_accuracy'], 0.5)
        self.assertGreater(checkpoint_key({**useful, 'bce': 0.5}, 2, 'macro-f1'),
                           checkpoint_key({**collapsed, 'bce': 0.6}, 1, 'macro-f1'))


if __name__ == '__main__':
    unittest.main()
