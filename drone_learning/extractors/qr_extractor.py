from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
import torch.nn as nn


class QRExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space,
                 cnn_output_dim=256,
                 direction_output_dim=64,
                 proprio_output_dim=32):
        super().__init__(
            observation_space,
            features_dim=cnn_output_dim + direction_output_dim + proprio_output_dim,
        )

        c, h, w = observation_space["image"].shape
        n_channels = c

        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        sample = torch.zeros(1, n_channels, h, w)
        cnn_flat = self.cnn(sample).shape[1]

        self.cnn_linear = nn.Sequential(
            nn.Linear(cnn_flat, cnn_output_dim),
            nn.ReLU(),
        )

        self.qr_net = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, direction_output_dim),
            nn.ReLU(),
        )

        proprio_dim = observation_space["proprio"].shape[0]
        self.proprio_net = nn.Sequential(
            nn.Linear(proprio_dim, 64),
            nn.ReLU(),
            nn.Linear(64, proprio_output_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        image = observations["image"].float() / 255.0
        qr_pos = observations["qr_pos"].float()
        proprio = observations["proprio"].float()

        cnn_features = self.cnn_linear(self.cnn(image))
        qr_features = self.qr_net(qr_pos)
        proprio_features = self.proprio_net(proprio)

        return torch.cat([cnn_features, qr_features, proprio_features], dim=1)