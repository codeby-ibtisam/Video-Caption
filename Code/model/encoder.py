import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNNLSTM(nn.Module):
    def __init__(self, embed_size, hidden_size, num_layers=1, bidirectional=False):
        super().__init__()
        resnet = models.resnet152(pretrained=True)
        modules = list(resnet.children())[:-1]  # remove final fc
        self.cnn = nn.Sequential(*modules)
        for param in self.cnn.parameters():
            param.requires_grad = False
        
        # CNN → embedding
        self.fc = nn.Linear(resnet.fc.in_features, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True, bidirectional=bidirectional)

    def forward(self, frames):
        batch_size, num_frames, C, H, W = frames.shape
        frames = frames.view(batch_size * num_frames, C, H, W)

        with torch.no_grad():
            features = self.cnn(frames)  # (B*T, 2048, 1, 1)
        features = features.view(features.size(0), -1)  # flatten
        features = self.fc(features)  # (B*T, embed_size)
        features = features.view(batch_size, num_frames, -1)  # (B, T, embed_size)

        outputs, (h, c) = self.lstm(features)  # (B, T, hidden_size)
        return h[-1]  # (B, hidden_size)
