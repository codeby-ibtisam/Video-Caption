# Code/vocab.py

import nltk
import re
from collections import Counter
from nltk.tokenize import word_tokenize

nltk.download('punkt')

class Vocabulary:
    def __init__(self, freq_threshold):
        self.freq_threshold = freq_threshold
        self.word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.idx2word = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.idx = 4

    def __len__(self):
        return len(self.word2idx)

    def tokenizer(self, text):
        text = text.lower()
        text = re.sub(r"[^a-zA-Z0-9]+", " ", text)
        return word_tokenize(text)

    def build_vocab(self, sentence_list):
        freqs = Counter()
        for sentence in sentence_list:
            tokens = self.tokenizer(sentence)
            freqs.update(tokens)

        for word, freq in freqs.items():
            if freq >= self.freq_threshold:
                self.word2idx[word] = self.idx
                self.idx2word[self.idx] = word
                self.idx += 1

    def numericalize(self, text):
        tokens = self.tokenizer(text)
        return [
            self.word2idx.get(token, self.word2idx["<UNK>"])
            for token in tokens
        ]
