import torch
from torch.utils.data import DataLoader

def pad_collate_fn(batch):
    """
    Custom collate function to pad captions and stack video frames
    batch: list of (frames, caption_tensor, video_id)
    """
    frames, captions, video_ids = zip(*batch)

    # Stack frames: (batch_size, num_frames, 3, H, W)
    frames = torch.stack(frames)

    # Pad captions to max length in batch
    captions_padded = torch.nn.utils.rnn.pad_sequence(
        captions, batch_first=True, padding_value=0
    )

    return frames, captions_padded, video_ids


def get_dataloader(dataset, batch_size=4, shuffle=True, num_workers=2):
    """
    Returns a DataLoader for the given dataset
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=pad_collate_fn
    )
