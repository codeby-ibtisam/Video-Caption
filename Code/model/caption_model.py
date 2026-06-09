import torch.nn as nn
from model.encoder import EncoderCNNLSTM
from model.decoder import DecoderRNN

class CaptionModel(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super().__init__()
        self.encoder = EncoderCNNLSTM(embed_size, hidden_size, num_layers)
        self.encoder_to_embed = nn.Linear(hidden_size, embed_size)  # map encoder hidden → decoder embed
        self.decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers)

    def forward(self, frames, captions):
        features = self.encoder(frames)  # (B, hidden_size)
        features = self.encoder_to_embed(features)  # (B, embed_size)
        outputs = self.decoder(features, captions)
        return outputs
