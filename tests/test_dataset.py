import torch

from config import BaseConfig
from data.associative_recall import AssociativeRecallDataset
from data.copy_dataset import CopyDataset
from data.omniglot_dataset import OmniglotDataset


def make_cfg():
    cfg = BaseConfig()
    cfg.model.vocab_size = 16
    cfg.task.seq_len = 4
    cfg.task.delay_len = 3
    cfg.task.num_pairs = 4
    cfg.task.num_queries = 3
    cfg.task.num_classes = 4
    return cfg


def test_copy_dataset_shapes_and_targets():
    ds = CopyDataset(make_cfg(), "val")
    inputs, targets, write_mask, key_mask = ds[2]
    assert inputs.shape == targets.shape == write_mask.shape == key_mask.shape
    assert inputs.numel() == 4 + 3 + 1 + 4
    assert torch.equal(targets[-4:], inputs[:4])
    assert write_mask[:4].all()
    assert not write_mask[4:].any()
    assert not key_mask.any()


def test_associative_dataset_has_multiple_supervised_queries():
    cfg = make_cfg()
    ds = AssociativeRecallDataset(cfg, "val")
    inputs, targets, write_mask, key_mask = ds[5]
    assert inputs.shape == targets.shape == write_mask.shape == key_mask.shape
    assert (targets != -100).sum().item() == cfg.task.num_queries
    assert write_key_mask_count(key_mask) == cfg.task.num_pairs
    assert write_mask.sum().item() == cfg.task.num_pairs
    assert not write_mask[-2 * cfg.task.num_queries :].any()

    support_keys = inputs[: 2 * cfg.task.num_pairs : 2]
    support_values = inputs[1 : 2 * cfg.task.num_pairs : 2]
    query_start = 2 * cfg.task.num_pairs + cfg.task.delay_len
    for query_idx in range(cfg.task.num_queries):
        marker_position = query_start + 2 * query_idx
        query_key_position = marker_position + 1
        assert inputs[marker_position].item() == ds.query_marker
        query_key = inputs[query_key_position]
        expected = support_values[support_keys == query_key]
        assert expected.numel() == 1
        assert targets[query_key_position].item() == expected.item()


def write_key_mask_count(mask):
    return int(mask.sum().item())


def test_synthetic_omniglot_is_explicitly_a_token_task():
    ds = OmniglotDataset(make_cfg(), "val")
    inputs, targets, write_mask, key_mask = ds[0]
    assert inputs.shape == targets.shape == write_mask.shape == key_mask.shape
    assert (targets != -100).sum().item() == 1
    assert write_mask.sum().item() == 4 * 5
    assert key_mask.sum().item() == 4 * 5


def test_validation_samples_are_reproducible():
    ds = AssociativeRecallDataset(make_cfg(), "val")
    first = ds[7]
    second = ds[7]
    assert all(torch.equal(a, b) for a, b in zip(first, second))
