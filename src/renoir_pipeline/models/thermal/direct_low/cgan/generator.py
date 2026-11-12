import torch
import torch.nn as nn
import torch.nn.functional as F


def _align_feature(x, target_h, target_w):
    _, _, h, w = x.shape

    dh = target_h - h
    if dh > 0:
        pad_top = dh // 2
        pad_bottom = dh - pad_top
        x = F.pad(x, (0, 0, pad_top, pad_bottom))
    elif dh < 0:
        crop_top = (-dh) // 2
        crop_bottom = (-dh) - crop_top
        end_h = h - crop_bottom
        x = x[:, :, crop_top:end_h, :]

    dw = target_w - x.shape[3]
    if dw > 0:
        pad_left = dw // 2
        pad_right = dw - pad_left
        x = F.pad(x, (pad_left, pad_right, 0, 0))
    elif dw < 0:
        crop_left = (-dw) // 2
        crop_right = (-dw) - crop_left
        end_w = x.shape[3] - crop_right
        x = x[:, :, :, crop_left:end_w]

    return x


class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, normalize=True, dropout=0.0):
        super().__init__()

        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)]

        if normalize:
            layers.append(nn.InstanceNorm2d(out_channels)),

        layers.append(nn.LeakyReLU(0.2))

        if dropout:
            layers.append(nn.Dropout(dropout))

        self.down = nn.Sequential(*layers)

    def forward(self, x):
        return self.down(x)


class Decoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dropout=0.0):
        super().__init__()

        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU()
        ]

        if dropout:
            layers.append(nn.Dropout(dropout))

        self.up = nn.Sequential(*layers)

    def forward(self,x,skip):
        x = self.up(x)
        x = _align_feature(x, skip.shape[-2], skip.shape[-1])
        x = torch.cat((x,skip),1)
        return x


class DecoderUpsample(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, mode='nearest', dropout=0.0):
        super().__init__()

        self.mode = mode
        self.align = mode in ('bilinear', 'bicubic')
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU()
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.up = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode=self.mode, align_corners=False if self.align else None)
        x = self.up(x)
        x = torch.cat((x, skip), 1)
        return x


class DecoderUpsampleFinal(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, mode='nearest'):
        super().__init__()

        self.mode = mode
        self.align = mode in ('bilinear', 'bicubic')
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x, target_size):
        x = F.interpolate(x, size=target_size, mode=self.mode, align_corners=False if self.align else None)
        return torch.tanh(self.conv(x))


class Generator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()

        self.down1 = Encoder(in_channels=3, out_channels =64, kernel_size =(4,3), stride=(2,1), padding=1, normalize=False)
        self.down2 = Encoder(in_channels=64, out_channels =128, kernel_size =4, stride=(2,1), padding =1)
        self.down3 = Encoder(in_channels=128, out_channels =256, kernel_size =(4,3), stride=(2,2), padding =1)
        self.down4 = Encoder(in_channels=256, out_channels =256, kernel_size =(4,3), stride=2, padding =1, dropout=0.5)
        self.down5 = Encoder(in_channels=256, out_channels =256, kernel_size =(3,4), stride=2, padding =(0,1), dropout=0.5)
        self.down6 = Encoder(in_channels=256, out_channels =256, kernel_size =4, stride=2, padding =0, normalize=False,dropout=0.5)

        self.up1 = Decoder(in_channels=256, out_channels=256, kernel_size =4, stride=(2,2), padding =0,dropout=0.5)
        self.up2 = Decoder(in_channels=512, out_channels=256, kernel_size =(3,4), stride=(2,2), padding =(0,1),dropout=0.5)
        self.up3 = Decoder(in_channels=512, out_channels=256, kernel_size =(4,3), stride=2, padding =1,dropout=0.5)
        self.up4 = Decoder(in_channels=512, out_channels=128, kernel_size =(4,3), stride=2, padding =1,dropout=0.5)
        self.up5 = Decoder(in_channels=256, out_channels=64, kernel_size =4, stride=(2,1), padding =1,dropout=0.5)
        self.up6 = nn.Sequential(nn.ConvTranspose2d(in_channels=128, out_channels=3, kernel_size =(4,3), stride=(2,1), padding =1), nn.Tanh())

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        u1 = self.up1(d6,d5)
        u2 = self.up2(u1,d4)
        u3 = self.up3(u2,d3)
        u4 = self.up4(u3,d2)
        u5 = self.up5(u4,d1)
        u6 = self.up6(u5)

        return u6


class GeneratorUpsample(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, mode='nearest', up_kernel_size=3):
        super().__init__()

        self.down1 = Encoder(in_channels=3, out_channels =64, kernel_size =(4,3), stride=(2,1), padding=1, normalize=False)
        self.down2 = Encoder(in_channels=64, out_channels =128, kernel_size =4, stride=(2,1), padding =1)
        self.down3 = Encoder(in_channels=128, out_channels =256, kernel_size =(4,3), stride=(2,2), padding =1)
        self.down4 = Encoder(in_channels=256, out_channels =256, kernel_size =(4,3), stride=2, padding =1, dropout=0.5)
        self.down5 = Encoder(in_channels=256, out_channels =256, kernel_size =(3,4), stride=2, padding =(0,1), dropout=0.5)
        self.down6 = Encoder(in_channels=256, out_channels =256, kernel_size =4, stride=2, padding =0, normalize=False,dropout=0.5)

        self.up1 = DecoderUpsample(in_channels=256, out_channels=256, kernel_size=up_kernel_size, mode=mode, dropout=0.5)
        self.up2 = DecoderUpsample(in_channels=512, out_channels=256, kernel_size=up_kernel_size, mode=mode, dropout=0.5)
        self.up3 = DecoderUpsample(in_channels=512, out_channels=256, kernel_size=up_kernel_size, mode=mode, dropout=0.5)
        self.up4 = DecoderUpsample(in_channels=512, out_channels=128, kernel_size=up_kernel_size, mode=mode, dropout=0.5)
        self.up5 = DecoderUpsample(in_channels=256, out_channels=64, kernel_size=up_kernel_size, mode=mode, dropout=0.5)
        self.up6 = DecoderUpsampleFinal(in_channels=128, out_channels=3, kernel_size=up_kernel_size, mode=mode)

    def forward(self, x):
        in_h = x.shape[-2]
        in_w = x.shape[-1]

        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        u1 = self.up1(d6, d5)
        u2 = self.up2(u1, d4)
        u3 = self.up3(u2, d3)
        u4 = self.up4(u3, d2)
        u5 = self.up5(u4, d1)
        u6 = self.up6(u5, (in_h, in_w))

        return u6


class GeneratorBicubic(nn.Module):
    def __new__(cls, in_channels=3, out_channels=3):
        return GeneratorUpsample(in_channels=in_channels, out_channels=out_channels, mode='bicubic', up_kernel_size=3)


class GeneratorBicubic5(nn.Module):
    def __new__(cls, in_channels=3, out_channels=3):
        return GeneratorUpsample(in_channels=in_channels, out_channels=out_channels, mode='bicubic', up_kernel_size=5)
