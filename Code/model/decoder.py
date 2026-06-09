import torch
import torch.nn as nn

class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        embeddings = self.embedding(captions)  # (B, seq_len, embed_size)
        features = features.unsqueeze(1)  # (B, 1, hidden_size)
        # If hidden_size != embed_size, map it
        if features.size(2) != embeddings.size(2):
            linear_map = nn.Linear(features.size(2), embeddings.size(2)).to(features.device)
            features = linear_map(features)
        inputs = torch.cat((features, embeddings), dim=1)  # (B, seq_len+1, embed_size)
        outputs, _ = self.lstm(inputs)
        outputs = self.fc(outputs)
        return outputs
