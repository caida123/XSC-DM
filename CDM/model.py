import torch.nn as nn
import torch
import math


class ChannelAttention(nn.Module):
    def __init__(self, channel, ratio=16):
        super(ChannelAttention, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # 全局最大池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // ratio, False),
            nn.ReLU(),
            nn.Linear(channel // ratio, channel, False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        out_max_pool = self.max_pool(x).view([b, c])
        out_avg_pool = self.avg_pool(x).view([b, c])
        out_fc_max = self.fc(out_max_pool)
        out_fc_avg = self.fc(out_avg_pool)
        out = out_fc_avg + out_fc_max
        out = self.sigmoid(out).view([b, c, 1, 1])
        return out * x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(2, 1, kernel_size, 1, padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out_avg = torch.mean(x, dim=1, keepdim=True)
        out_max, _ = torch.max(x, dim=1, keepdim=True)
        out_pool = torch.cat([out_max, out_avg], dim=1)
        out = self.conv1(out_pool)
        out = self.sigmoid(out)
        return out * x


class CBAM(nn.Module):
    def __init__(self, channel, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channel, ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        out_channel_attention = self.channel_attention(x)
        out_spatial_attention = self.spatial_attention(out_channel_attention)
        return out_spatial_attention


class MultiScaleContextPyramid(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, dilation=1, padding=1),
            CBAM(out_ch),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 5, dilation=1, padding=2),
            CBAM(out_ch),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 7, dilation=1, padding=3),
            CBAM(out_ch),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(out_ch * 3, out_ch, 1),
            CBAM(out_ch)
        )

    def forward(self, x):
        return self.fusion(torch.cat([
            self.branch1(x),
            self.branch2(x),
            self.branch3(x)
        ], dim=1))


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class TimeEmbedding(nn.Module):
    def __init__(self, T, d_model, dim):
        assert d_model % 2 == 0
        super().__init__()

        emb = torch.arange(0, d_model, step=2) / d_model * math.log(10000)
        emb = torch.exp(-emb)
        pos = torch.arange(T).float()
        emb = pos[:, None] * emb[None, :]
        assert list(emb.shape) == [T, d_model // 2]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        assert list(emb.shape) == [T, d_model // 2, 2]
        emb = emb.view(T, d_model)
        self.timembedding = nn.Sequential(
            nn.Embedding.from_pretrained(emb),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        emb = self.timembedding(t)
        return emb


class model(nn.Module):
    def __init__(self, T, in_channels=9, out_channels=3, init_features=32):
        super(model, self).__init__()
        features = init_features

        self.channel01_encoder1 = model._block(3, features)
        self.channel02_encoder1 = model._block(3, features)
        self.to3 = MultiScaleContextPyramid(features * 2, features)
        self.bottleneck_ = model._block(features, 6)

        self.time_embedding = TimeEmbedding(T, features, features * 4)

        self.temb_proj1 = nn.Sequential(Swish(), nn.Linear(features * 4, features))
        self.encoder1 = model._block(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.temb_proj2 = nn.Sequential(Swish(), nn.Linear(features * 4, features * 2))
        self.encoder2 = model._block(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.temb_proj3 = nn.Sequential(Swish(), nn.Linear(features * 4, features * 4))
        self.encoder3 = model._block(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.temb_proj4 = nn.Sequential(Swish(), nn.Linear(features * 4, features * 8))
        self.encoder4 = model._block(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.temb_proj_neck = nn.Sequential(Swish(), nn.Linear(features * 4, features * 16))
        self.bottleneck = model._block(features * 8, features * 16)

        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = model._block((features * 8) * 2, features * 8)

        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = model._block((features * 4) * 2, features * 4)

        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = model._block((features * 2) * 2, features * 2)

        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = model._block(features * 2, features)

        self.conv = nn.Conv2d(in_channels=features, out_channels=out_channels, kernel_size=1)

    def forward(self, bj, wjp, x, t):
        temb = self.time_embedding(t)
        time1 = self.temb_proj1(temb)
        time2 = self.temb_proj2(temb)
        time3 = self.temb_proj3(temb)
        time4 = self.temb_proj4(temb)
        time_neck = self.temb_proj_neck(temb)

        enc_bj = self.channel01_encoder1(bj)
        enc_wjp = self.channel02_encoder1(wjp)
        enc_middle = torch.cat((enc_bj, enc_wjp), dim=1)
        enc_middle = self.to3(enc_middle)
        bj_wjp = self.bottleneck_(enc_middle)
        input = torch.cat((bj_wjp, x), dim=1)

        enc1 = self.encoder1(input)
        enc1 = enc1 + time1[:, :, None, None]
        enc2 = self.encoder2(self.pool1(enc1))
        enc2 = enc2 + time2[:, :, None, None]
        enc3 = self.encoder3(self.pool2(enc2))
        enc3 = enc3 + time3[:, :, None, None]
        enc4 = self.encoder4(self.pool3(enc3))
        enc4 = enc4 + time4[:, :, None, None]
        bottleneck = self.bottleneck(self.pool4(enc4))
        bottleneck = bottleneck + time_neck[:, :, None, None]

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec4 = dec4 + time4[:, :, None, None]

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec3 = dec3 + time3[:, :, None, None]

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec2 = dec2 + time2[:, :, None, None]

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        dec1 = dec1 + time1[:, :, None, None]
        dec1 = self.conv(dec1)
        #    return torch.tanh(dec1)
        return dec1

    def _block(in_channels, features):
        return nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=features,
                kernel_size=3,
                padding=1,
                bias=False),
            nn.BatchNorm2d(num_features=features),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=features,
                out_channels=features,
                kernel_size=3,
                padding=1,
                bias=False),
            nn.BatchNorm2d(num_features=features),
            nn.ReLU(inplace=True))
