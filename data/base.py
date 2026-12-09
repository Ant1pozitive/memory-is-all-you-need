from torch.utils.data import Dataset


class TaskDataset(Dataset):
    """Base class for finite synthetic memory tasks."""

    def __init__(self, vocab_size: int):
        if vocab_size < 4:
            raise ValueError("vocab_size must be at least 4 (two reserved markers)")
        self.vocab_size = vocab_size
        self.delim = vocab_size - 1
        self.query_marker = vocab_size - 2
