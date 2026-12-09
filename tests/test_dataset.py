import copy
from config import cfg as global_cfg
from data.copy_dataset import CopyDataset


def test_copy_dataset_shapes_and_targets():
    c = copy.deepcopy(global_cfg)
    c.model.vocab_size = 10
    c.task.seq_len = 3
    c.task.delay_len = 2
    ds = CopyDataset(c, split="val")
    inputs, targets = ds[0]
    assert len(inputs) == 3 + 2 + 1 + 3
    assert len(targets) == len(inputs)
    assert (targets[-3:] == inputs[:3]).all()
    assert (targets[:-3] == -100).all()
