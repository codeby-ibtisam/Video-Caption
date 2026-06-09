import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from config import Config
from vocab import Vocabulary
from dataset import MSVDDatasetFrames
from dataloader import get_dataloader


def test_dataloader():
    # Setup vocab
    vocab = Vocabulary(freq_threshold=Config.VOCAB_THRESHOLD)

    # Build vocab from captions
    with open(Config.ANNOTATION_FILE, "r") as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                _, caption = parts
                vocab.build_vocab([caption])   # ✅ fixed method name

    print(f"✅ Vocab size: {len(vocab)}")

    # Setup dataset
    dataset = MSVDDatasetFrames(
        root_dir=Config.TRAIN_DIR,
        annotation_file=Config.ANNOTATION_FILE,
        vocab=vocab,
        num_frames=12,
        max_len=25,
    )
    print(f"✅ Dataset size: {len(dataset)}")

    # Wrap with DataLoader
    dataloader = get_dataloader(dataset, batch_size=2, shuffle=True)

    # Get one batch
    for frames, captions, video_ids in dataloader:
        print("Frames batch shape:", frames.shape)      # (B, T, 3, 224, 224)
        print("Captions batch shape:", captions.shape)  # (B, max_len)
        print("Video IDs:", video_ids[:2])              # check IDs
        print("First caption IDs:", captions[0][:10])
        break


if __name__ == "__main__":
    test_dataloader()
