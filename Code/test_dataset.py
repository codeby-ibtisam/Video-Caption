# Code/test_dataset.py
from vocab import Vocabulary
from dataset import MSVDDatasetFrames
from config import Config  # from your constants-based config.py

# 1) Build vocabulary from training captions
captions = []
with open(Config.ANNOTATION_FILE, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        _, cap = line.split(" ", 1)
        captions.append(cap)

vocab = Vocabulary(freq_threshold=5)
vocab.build_vocab(captions)
print("Vocab size:", len(vocab.word2idx))

# 2) Create dataset (frames)
dataset = MSVDDatasetFrames(
    root_dir=Config.TRAIN_DIR,
    annotation_file=Config.ANNOTATION_FILE,
    vocab=vocab,
    num_frames=12,
    max_len=25,
)

print("Dataset size:", len(dataset))

# 3) Fetch a sample
frames, caption_ids = dataset[0]
print("Frames tensor shape:", frames.shape)     # expected: (12, 3, 224, 224)
print("Caption ids length:", len(caption_ids))  # expected: 25

# Optional: decode a few tokens (skip PAD)
idx2word = vocab.idx2word
decoded = [idx2word.get(i.item(), "<UNK>") for i in caption_ids if i.item() != vocab.word2idx["<PAD>"]]
print("Decoded caption (truncated):", " ".join(decoded[:15]))
