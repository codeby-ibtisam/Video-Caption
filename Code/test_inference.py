# Code/test_inference.py

import os
import torch
from PIL import Image
import torchvision.transforms as transforms
from model.caption_model import CaptionModel
from vocab import Vocabulary
from dataset import default_frame_transform

# ------------------ Config ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Paths
model_path = "/home/dread/video_caption/checkpoints/video_caption_model_final.pth"  # trained model
vocab_file = "/home/dread/video_caption/data/annotations.txt"  # same used for training
test_video_folder = "/home/dread/video_caption/data/train/_6OTzzK7t9Y_158_170"  # folder with frames

# ------------------ Hyperparameters ------------------
embed_size = 512   # must match training
hidden_size = 512
num_layers = 3     # must match training
num_frames = 16
max_len = 30

# ------------------ Load Vocabulary ------------------
sentences = []
with open(vocab_file, "r") as f:
    for line in f:
        parts = line.strip()
        if not parts:
            continue
        vid, caption = parts.split(" ", 1)
        sentences.append(caption)

vocab = Vocabulary(freq_threshold=1)
vocab.build_vocab(sentences)
vocab_size = len(vocab)

# ------------------ Load Model ------------------
model = CaptionModel(embed_size, hidden_size, vocab_size, num_layers).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print("✅ Model loaded.")

# ------------------ Preprocess Frames ------------------
def load_frames(folder, num_frames=num_frames, transform=None):
    transform = transform or default_frame_transform()
    files = sorted([f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
    if len(files) == 0:
        raise RuntimeError(f"No frames found in {folder}")

    # Sample frames evenly
    if len(files) <= num_frames:
        idxs = list(range(len(files))) + [len(files)-1]*(num_frames - len(files))
    else:
        idxs = torch.linspace(0, len(files)-1, steps=num_frames).long().tolist()

    frames = []
    for i in idxs:
        img_path = os.path.join(folder, files[i])
        img = Image.open(img_path).convert("RGB")
        frames.append(transform(img))

    frames = torch.stack(frames, dim=0).unsqueeze(0)  # (1, T, 3, 224, 224)
    return frames.to(device)

# ------------------ Generate Caption ------------------
def generate_caption(model, frames, vocab, max_len=max_len):
    with torch.no_grad():
        # Encoder
        features = model.encoder(frames)

        # Decoder greedy sampling
        sampled_ids = [vocab.word2idx["<SOS>"]]
        for _ in range(max_len):
            caption_tensor = torch.tensor([sampled_ids], dtype=torch.long).to(device)
            outputs = model.decoder(features, caption_tensor)
            next_word = outputs[0, -1, :].argmax(-1).item()
            sampled_ids.append(next_word)
            if next_word == vocab.word2idx["<EOS>"]:
                break

        # Convert indices to words
        words = [vocab.idx2word[idx] for idx in sampled_ids[1:-1]]  # remove <SOS> and <EOS>
        return " ".join(words)

# ------------------ Run ------------------
frames = load_frames(test_video_folder)
caption = generate_caption(model, frames, vocab)
print(f"Generated Caption: {caption}")
