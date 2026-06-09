from vocab import Vocabulary

# Create vocabulary with frequency threshold = 2
vocab = Vocabulary(freq_threshold=2)

# Some dummy captions for testing
sentences = [
    "A man is playing guitar.",
    "A woman is playing piano.",
    "The man is running.",
    "A dog is running fast."
]

# Build vocabulary
vocab.build_vocab(sentences)

# Print vocab size and mappings
print("Vocab size:", len(vocab))
print("Word2Idx:", vocab.word2idx)
print("Idx2Word (sample):", {k: vocab.idx2word[k] for k in range(len(vocab.idx2word))})

# Test numericalization
test_sentence = "A man is running."
print("Numericalized:", vocab.numericalize(test_sentence))
