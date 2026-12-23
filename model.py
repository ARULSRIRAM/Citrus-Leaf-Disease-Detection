import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ParallelAttentionModule(nn.Module):
    """Parallel channel + spatial attention used by the proposed model."""

    def __init__(self, channels, channel_kernel_size=3):
        super().__init__()
        padding = (channel_kernel_size - 1) // 2

        self.channel_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_conv = nn.Conv1d(
            1, 1, kernel_size=channel_kernel_size,
            padding=padding, bias=False
        )
        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=7, padding=3, bias=False
        )

    def forward(self, x):
        channel = self.channel_pool(x).squeeze(-1).transpose(1, 2)
        channel = torch.sigmoid(self.channel_conv(channel))
        channel = channel.transpose(1, 2).unsqueeze(-1)

        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map = torch.max(x, dim=1, keepdim=True).values
        spatial = torch.cat([avg_map, max_map], dim=1)
        spatial = torch.sigmoid(self.spatial_conv(spatial))

        return x * channel * spatial


class MultiScaleFeatureFusion(nn.Module):
    """3x3 and dilated 3x3 depthwise branches followed by projection."""

    def __init__(self, channels):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1,
                      groups=channels, bias=False),
            nn.GELU()
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2,
                      groups=channels, bias=False),
            nn.GELU()
        )
        self.project = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.norm = LayerNorm2d(channels)

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        fused = self.project(torch.cat([b1, b2], dim=1))
        fused = self.norm(fused)
        return x + fused


class Stage4FeatureEnhancement(nn.Module):
    """
    Proposed Stage-4 residual feature-enhancement module.

    The residual scale is initialized to 1e-3 rather than 1e-6 so the
    new branch can learn a useful contribution during fine-tuning while
    remaining close to an identity mapping at initialization.
    """

    def __init__(self, channels, expansion=2, gamma_init=1e-3):
        super().__init__()
        hidden = channels * expansion
        self.norm = LayerNorm2d(channels)
        self.depthwise = nn.Conv2d(
            channels, channels, 3, padding=1,
            groups=channels, bias=False
        )
        self.expand = nn.Conv2d(channels, hidden, 1)
        self.project = nn.Conv2d(hidden, channels, 1)
        self.activation = nn.GELU()
        self.gamma = nn.Parameter(
            torch.ones(1, channels, 1, 1) * gamma_init
        )

    def forward(self, x):
        identity = x
        out = self.norm(x)
        out = self.activation(self.depthwise(out))
        out = self.activation(self.expand(out))
        out = self.project(out)
        return identity + self.gamma * out


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x.div(keep) * random_tensor


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=7, padding=3, groups=dim
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.pam = ParallelAttentionModule(dim)
        self.gamma = nn.Parameter(
            layer_scale_init_value * torch.ones(dim)
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        identity = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        x = self.pam(x)
        x = x * self.gamma.view(1, -1, 1, 1)
        return identity + self.drop_path(x)


class ConvNeXtStage(nn.Module):
    def __init__(self, dim, depth, drop_path_rates):
        super().__init__()
        self.blocks = nn.Sequential(*[
            ConvNeXtBlock(dim, drop_path_rates[i])
            for i in range(depth)
        ])
        self.mff = MultiScaleFeatureFusion(dim)

    def forward(self, x):
        return self.mff(self.blocks(x))


class ImprovedConvNeXt(nn.Module):
    def __init__(
        self,
        num_classes=6,
        dims=(96, 192, 384, 768),
        depths=(3, 3, 9, 3),
        drop_path_rate=0.1,
        enhancement_gamma_init=1e-3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dims = dims
        self.depths = depths

        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0])
        )

        self.downsample_layers = nn.ModuleList()
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                LayerNorm2d(dims[i]),
                nn.Conv2d(
                    dims[i], dims[i + 1],
                    kernel_size=2, stride=2
                )
            ))

        total = sum(depths)
        drop_rates = torch.linspace(
            0, drop_path_rate, total
        ).tolist()

        self.stages = nn.ModuleList()
        start = 0
        for i in range(4):
            rates = drop_rates[start:start + depths[i]]
            self.stages.append(
                ConvNeXtStage(dims[i], depths[i], rates)
            )
            start += depths[i]

        self.stage4_feature_enhancement = Stage4FeatureEnhancement(
            dims[-1], expansion=2, gamma_init=enhancement_gamma_init
        )

        self.norm = nn.LayerNorm(dims[-1])
        self.head = nn.Linear(dims[-1], num_classes)

        self._init_new_weights()

    def _init_new_weights(self):
        # Only initialize the custom components. Pretrained backbone weights
        # are loaded separately when use_pretrained=True.
        for module in [
            self.stem,
            self.downsample_layers,
            self.stages,
            self.stage4_feature_enhancement,
            self.head,
        ]:
            for m in module.modules():
                if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward_features(self, x):
        x = self.stem(x)
        x = self.stages[0](x)
        x = self.downsample_layers[0](x)
        x = self.stages[1](x)
        x = self.downsample_layers[1](x)
        x = self.stages[2](x)
        x = self.downsample_layers[2](x)
        x = self.stages[3](x)
        x = self.stage4_feature_enhancement(x)
        x = x.mean(dim=(2, 3))
        return self.norm(x)

    def forward(self, x):
        return self.head(self.forward_features(x))


def load_imagenet_backbone(model):
    """
    Copy compatible ImageNet-pretrained ConvNeXt-Tiny weights into the
    standard ConvNeXt parts of this proposed model.

    PAM, MFF, S4-RFEM and the 6-class head remain randomly initialized.
    """
    tv_model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)

    with torch.no_grad():
        # Stem
        model.stem[0].weight.copy_(tv_model.features[0][0].weight)
        model.stem[0].bias.copy_(tv_model.features[0][0].bias)
        model.stem[1].norm.weight.copy_(tv_model.features[0][1].weight)
        model.stem[1].norm.bias.copy_(tv_model.features[0][1].bias)

        # Stages and downsampling
        for i in range(4):
            tv_stage = tv_model.features[1 + 2 * i]
            my_stage = model.stages[i]

            for j in range(len(my_stage.blocks)):
                tv_block = tv_stage[j]
                my_block = my_stage.blocks[j]

                my_block.dwconv.weight.copy_(tv_block.block[0].weight)
                my_block.dwconv.bias.copy_(tv_block.block[0].bias)

                my_block.norm.weight.copy_(tv_block.block[2].weight)
                my_block.norm.bias.copy_(tv_block.block[2].bias)

                my_block.pwconv1.weight.copy_(tv_block.block[3].weight)
                my_block.pwconv1.bias.copy_(tv_block.block[3].bias)
                my_block.pwconv2.weight.copy_(tv_block.block[5].weight)
                my_block.pwconv2.bias.copy_(tv_block.block[5].bias)

                my_block.gamma.copy_(tv_block.layer_scale.view(-1))

            if i < 3:
                tv_down = tv_model.features[2 + 2 * i]
                my_down = model.downsample_layers[i]

                my_down[0].norm.weight.copy_(tv_down[0].weight)
                my_down[0].norm.bias.copy_(tv_down[0].bias)
                my_down[1].weight.copy_(tv_down[1].weight)
                my_down[1].bias.copy_(tv_down[1].bias)

    return model


def create_model(num_classes=6, pretrained=True):
    model = ImprovedConvNeXt(num_classes=num_classes)
    if pretrained:
        model = load_imagenet_backbone(model)
    return model
