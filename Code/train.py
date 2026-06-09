# Code/train.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model.caption_model import CaptionModel
from dataset import get_loader, default_frame_transform
from vocab import Vocabulary

# ------------------ Hyperparameters ------------------
embed_size = 512
hidden_size = 512
num_layers = 3
num_epochs = 97
batch_size = 2
learning_rate = 2e-4
num_frames = 16
max_len = 30

# ------------------ Paths ------------------
train_root = "/home/dread/video_caption/data/train"
train_ann_file = "/home/dread/video_caption/data/annotations.txt"
checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

# ------------------ Device ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ------------------ Vocabulary ------------------
sentences = []
with open(train_ann_file, "r") as f:
    for line in f:
        parts = line.strip()
        if not parts:
            continue
        vid, caption = parts.split(" ", 1)
        sentences.append(caption)

vocab = Vocabulary(freq_threshold=1)
vocab.build_vocab(sentences)

PAD_IDX = vocab.word2idx["<PAD>"]
vocab_size = len(vocab)
print(f"✅ Vocab size: {vocab_size}")

# ------------------ DataLoader ------------------
train_loader, _ = get_loader(
    root_dir=train_root,
    annotation_file=train_ann_file,
    vocab=vocab,
    batch_size=batch_size,
    shuffle=True,
    num_workers=2,
    num_frames=num_frames,
    max_len=max_len,
    transform=default_frame_transform()
)

# ------------------ Model, Criterion, Optimizer ------------------
model = CaptionModel(embed_size, hidden_size, vocab_size, num_layers).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ------------------ Resume from checkpoint if available ------------------
start_epoch = 0
checkpoint_path = os.path.join(checkpoint_dir, "last_checkpoint.pth")

if os.path.exists(checkpoint_path):
    print(f"🔄 Resuming from checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = checkpoint["epoch"] + 1
    print(f"✅ Resumed from epoch {start_epoch}")

# ------------------ Training Loop ------------------
for epoch in range(start_epoch, num_epochs):
    model.train()
    total_loss = 0
    for i, (frames, captions, _) in enumerate(train_loader):
        frames = frames.to(device)
        captions = captions.to(device)

        # Forward pass
        outputs = model(frames, captions[:, :-1])
        outputs = outputs[:, :captions[:, 1:].size(1), :]  # align lengths

        # Compute loss
        loss = criterion(outputs.reshape(-1, vocab_size), captions[:, 1:].reshape(-1))

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)  # stabilize training
        optimizer.step()

        total_loss += loss.item()
        if (i + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    print(f"✅ Epoch [{epoch+1}/{num_epochs}] completed. Avg Loss: {avg_loss:.4f}")

    # ------------------ Save checkpoint ------------------
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "vocab_size": vocab_size
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"💾 Checkpoint saved at {checkpoint_path}")

# ------------------ Save final model ------------------
final_model_path = os.path.join(checkpoint_dir, "video_caption_model_final.pth")
torch.save(model.state_dict(), final_model_path)
print(f"🎉 Training completed. Final model saved at {final_model_path}")
