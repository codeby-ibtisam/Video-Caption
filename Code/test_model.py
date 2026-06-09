# Code/test_model.py

import torch
from torch import nn
from dataset import get_loader
from vocab import Vocabulary         # make sure you have your Vocabulary class implemented
from model.encoder import EncoderCNNLSTM
from model.decoder import DecoderRNN

# -----------------------------
# 1️⃣ Create / load vocabulary
# -----------------------------
vocab = Vocabulary(freq_threshold=1)  # adjust threshold if needed
# Assume you have a function to build vocab from annotation file
vocab.build_vocab("data/annotations.txt")  # implement build_vocab method

print(f"✅ Vocab size: {len(vocab)}")

# -----------------------------
# 2️⃣ Create DataLoader
# -----------------------------
loader, vocab = get_loader(
    root_dir="data/train",              # folder with video frame subfolders
    annotation_file="data/annotations.txt",
    vocab=vocab,
    batch_size=2,
    shuffle=True,
    num_workers=0,                      # use 0 for debugging; change to 2+ for speed
    num_frames=12,
    max_len=25
)

print(f"✅ Dataset size: {len(loader.dataset)}")

# -----------------------------
# 3️⃣ Instantiate models
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

embed_size = 256
hidden_size = 512

encoder = EncoderCNNLSTM(embed_size=embed_size, hidden_size=hidden_size).to(device)
decoder = DecoderRNN(embed_size=embed_size, hidden_size=hidden_size, vocab_size=len(vocab)).to(device)

# -----------------------------
# 4️⃣ Test one batch
# -----------------------------
for frames, captions, video_ids in loader:
    frames = frames.to(device)      # (batch, num_frames, 3, 224, 224)
    captions = captions.to(device)  # (batch, max_len)
    
    # Forward pass
    features = encoder(frames)      # (batch, hidden_size)
    outputs = decoder(features, captions)
    
    print("Frames batch shape:", frames.shape)
    print("Captions batch shape:", captions.shape)
    print("Video IDs:", video_ids)
    print("Decoder outputs shape:", outputs.shape)
    break

print("✅ Test completed successfully!")
