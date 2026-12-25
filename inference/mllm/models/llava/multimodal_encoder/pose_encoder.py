# Public release: keep the active transformer tower and pass the checkpoint path explicitly.
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=24):
        super(PositionalEncoding, self).__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model))

    def forward(self, x, start=0):
        x = x + self.pe[:, start:(start + x.size(1))]
        return x

class Encoder_TRANSFORMER(nn.Module):
    def __init__(self, njoints, nfeats, latent_dim=256,
                 ff_size=1024, num_layers=4, num_heads=4, dropout=0.1,
                  activation="gelu", **kargs):
        super().__init__()

        self.njoints = njoints
        self.nfeats = nfeats

        self.latent_dim = latent_dim
        self.ff_size = ff_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.activation = activation

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.latent_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.latent_dim))

        self.skelEmbedding = nn.Linear(self.nfeats, self.latent_dim)

        # 换成可学习的位置编码
        self.pos_embed = PositionalEncoding(self.latent_dim, max_len=24)

        seqTransEncoderLayer = nn.TransformerEncoderLayer(d_model=self.latent_dim,
                                                          nhead=self.num_heads,
                                                          dim_feedforward=self.ff_size,
                                                          dropout=self.dropout,
                                                          activation=self.activation,
                                                          batch_first=True)
        self.seqTransEncoder = nn.TransformerEncoder(seqTransEncoderLayer,
                                                     num_layers=self.num_layers)

    def forward(self, x):
        bs, njoints, nfeats  = x.shape # [B,N,C]
        # embedding of the skeleton
        x = self.skelEmbedding(x) # [B, N, latent_dim]
        pos = self.pos_embed(x)
        # xseq = [B, N+1, latent_dim]
        cls_tokens = self.cls_token.expand(bs, -1, -1)
        cls_pos = self.cls_pos.expand(bs, -1, -1)
        xseq = torch.cat((cls_tokens, x), dim=1)
        pos = torch.cat((cls_pos, pos), dim=1)
        x_embedding = xseq + pos
        final = self.seqTransEncoder(x_embedding)
        # mu = final[ :, :1]
        return final


class PoseTower(nn.Module):
    def __init__(self, args, delay_load=False):
        super().__init__()
        self.is_loaded = False
        self.pose_encoder = Encoder_TRANSFORMER(njoints=24, nfeats=6, latent_dim=512, num_layers=6)

    def load_model(self, pose_model_path):
        pose_tower_weights = torch.load(pose_model_path, map_location='cpu')
        def get_w(weights, keyword):
            out_dict = {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}
            if not out_dict:
                raise ValueError("The loading pose_tower weight is empty")
            return out_dict

        self.pose_encoder.load_state_dict(get_w(pose_tower_weights,'encoder'))
        self.pose_encoder.requires_grad_(False)
        self.is_loaded = True

    def forward(self, smpl_paramers):
        return self.pose_encoder(smpl_paramers)
