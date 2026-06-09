# Code/dataset.py

import os
import random
from typing import List, Dict

import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

from torch.utils.data import DataLoader
from dataloader import pad_collate_fn   # make sure this path is correct!

def get_loader(root_dir, annotation_file, vocab, batch_size=4, shuffle=True, num_workers=2, num_frames=16, max_len=30, transform=None):
    """
    Utility to create DataLoader for MSVDDatasetFrames
    """
    dataset = MSVDDatasetFrames(
        root_dir=root_dir,
        annotation_file=annotation_file,
        vocab=vocab,
        num_frames=num_frames,
        transform=transform,
        max_len=max_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=pad_collate_fn
    )
    return loader, dataset.vocab

def default_frame_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


class MSVDDatasetFrames(Dataset):
    """
    Dataset for MSVD where each video is a folder containing multiple frame images.
    Returns:
      frames:  Tensor (T, 3, 224, 224)
      caption: LongTensor (max_len,)
    """
    def __init__(
        self,
        root_dir: str,
        annotation_file: str,
        vocab,
        num_frames: int = 16,
        transform=None,
        max_len: int = 30,
    ):
        self.root_dir = root_dir
        self.annotation_file = annotation_file
        self.vocab = vocab
        self.num_frames = num_frames
        self.transform = transform or default_frame_transform()
        self.max_len = max_len

        # Build mapping: video_id -> [captions...]
        raw_pairs = []
        with open(self.annotation_file, "r") as f:
            for line in f:
                parts = line.strip()
                if not parts:
                    continue
                # split only once: first token is video_id, the rest is caption
                vid, caption = parts.split(" ", 1)
                raw_pairs.append((vid, caption))

        # Keep only those video_ids that have a folder under root_dir
        available_ids = set(os.listdir(self.root_dir))
        self.captions_dict: Dict[str, List[str]] = {}
        for vid, caption in raw_pairs:
            if vid in available_ids and os.path.isdir(os.path.join(self.root_dir, vid)):
                self.captions_dict.setdefault(vid, []).append(caption)

        # Final list of video_ids
        self.video_ids = sorted(self.captions_dict.keys())
        if len(self.video_ids) == 0:
            raise RuntimeError(
                f"No matching video folders found in {self.root_dir} for the IDs in {self.annotation_file}"
            )

    def __len__(self):
        return len(self.video_ids)

    def _select_frame_paths(self, folder_path: str) -> List[str]:
        # Collect all image files
        files = sorted([
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        if len(files) == 0:
            raise RuntimeError(f"No frames found in {folder_path}")

        # Evenly sample self.num_frames frames
        if len(files) <= self.num_frames:
            # repeat last frame if fewer than required
            idxs = list(range(len(files))) + [len(files)-1] * (self.num_frames - len(files))
        else:
            # linspace indices
            idxs = torch.linspace(0, len(files)-1, steps=self.num_frames).long().tolist()

        return [os.path.join(folder_path, files[i]) for i in idxs]

    def _load_frames_tensor(self, frame_paths: List[str]) -> torch.Tensor:
        frames = []
        for p in frame_paths:
            img = Image.open(p).convert("RGB")
            img = self.transform(img)  # (3, 224, 224)
            frames.append(img)
        return torch.stack(frames, dim=0)  # (T, 3, 224, 224)

    def _numericalize_caption(self, caption: str) -> torch.Tensor:
        ids = [self.vocab.word2idx["<SOS>"]]
        ids += self.vocab.numericalize(caption)
        ids.append(self.vocab.word2idx["<EOS>"])
        # pad / trim
        if len(ids) < self.max_len:
            ids += [self.vocab.word2idx["<PAD>"]] * (self.max_len - len(ids))
        else:
            ids = ids[:self.max_len]
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx):   # <-- now indented properly inside class
        vid = self.video_ids[idx]
        folder = os.path.join(self.root_dir, vid)

        frame_paths = self._select_frame_paths(folder)
        frames = self._load_frames_tensor(frame_paths)

        caption = random.choice(self.captions_dict[vid])
        caption_ids = self._numericalize_caption(caption)

        return frames, caption_ids, vid
