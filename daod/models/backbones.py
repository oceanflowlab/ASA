import os
import torch
import torchvision
import torchvision.ops.misc as misc
from torchvision.models import resnet18, resnet50, resnet101, mobilenet_v3_large
from torchvision.models._utils import IntermediateLayerGetter

from utils import is_main_process

torchvision.disable_beta_transforms_warning()


def _get_spatial_shapes(model, image_size, device):
    h, w = image_size
    dtype = [param.dtype for param in model.parameters()][0]
    pseudo_input = torch.zeros([1, 3, h, w], device=device, requires_grad=False, dtype=dtype)
    with torch.no_grad():
        out = model.intermediate_getter(pseudo_input)
    spatial_shapes = []
    for key, value in out.items():
        spatial_shapes.append([value.shape[-2], value.shape[-1], value.shape[-3]])
    return spatial_shapes


class ResNetMultiScale(torch.nn.Module):

    def __init__(self, model_name='resnet50', pretrained_dir=None):
        super().__init__()
        self.model_name = model_name
        backbone, self.num_channels = self.get_backbone()
        pretrained_weights = self.load_pretrained(pretrained_dir)
        if pretrained_weights is not None:
            backbone.load_state_dict(pretrained_weights)
        for name, parameter in backbone.named_parameters():
            if 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)
        self.num_outputs = 3
        return_layers = {"layer2": "0", "layer3": "1", "layer4": "2"}
        self.strides = [8, 16, 32]
        self.intermediate_getter = IntermediateLayerGetter(backbone, return_layers=return_layers)

    def get_backbone(self):
        model_cls_dict = {
            'resnet18': resnet18,
            'resnet50': resnet50,
            'resnet101': resnet101,
        }
        num_channels_dict = {
            'resnet18': [128, 256, 512],
            'resnet50': [512, 1024, 2048],
            'resnet101': [512, 1024, 2048],
        }
        backbone = model_cls_dict[self.model_name](
            replace_stride_with_dilation=[False, False, False],
            norm_layer=misc.FrozenBatchNorm2d
        )
        num_channels = num_channels_dict[self.model_name]
        return backbone, num_channels

    def load_pretrained(self, pretrained_dir=None):
        if pretrained_dir is not None:
            for file_name in os.listdir(pretrained_dir):
                if file_name.endswith('.pth') and file_name.startswith(self.model_name):
                    ckpt_path = os.path.join(pretrained_dir, file_name)
                    weights = torch.load(ckpt_path, map_location='cpu')
                    print(f'Load pretrained weights {ckpt_path}', flush=True)
                    return weights
            print(f'{self.model_name} checkpoints not found under {pretrained_dir}. Using random initialization.')

    def get_spatial_shapes(self, image_size, device):
        return _get_spatial_shapes(self, image_size, device)

    def forward(self, tensor):
        out = self.intermediate_getter(tensor)
        return [out['0'], out['1'], out['2']]


class MobileNetMultiScale(torch.nn.Module):

    def __init__(self, model_name='mobilenet_v3_large', pretrained_dir=None):
        super().__init__()
        self.model_name = model_name
        backbone = mobilenet_v3_large(norm_layer=misc.FrozenBatchNorm2d)
        pretrained_weights = self.load_pretrained(pretrained_dir)
        if pretrained_weights is not None:
            backbone.load_state_dict(pretrained_weights)
        backbone = backbone.features
        self.num_outputs = 3
        self.num_channels = [80, 160, 960]
        stage_indices = [0] + [i for i, b in enumerate(backbone) if getattr(b, "_is_cn", False)] + [len(backbone) - 1]
        returned_layers = [3, 4, 5]
        return_layers = {f"{stage_indices[k]}": str(v) for v, k in enumerate(returned_layers)}
        self.intermediate_getter = IntermediateLayerGetter(backbone, return_layers=return_layers)

    def load_pretrained(self, ckpt_root=None):
        if ckpt_root is not None:
            for file_name in os.listdir(ckpt_root):
                if file_name.endswith('.pth') and file_name.startswith(self.model_name):
                    ckpt_path = os.path.join(ckpt_root, file_name)
                    weights = torch.load(ckpt_path, map_location='cpu')
                    print(f'Load pretrained weights {ckpt_path}')
                    return weights
            print(f'{self.model_name} checkpoints not found under {ckpt_root}. Using random initialization.')

    def get_spatial_shapes(self, image_size, device):
        return _get_spatial_shapes(self, image_size, device)

    def forward(self, tensor):
        out = self.intermediate_getter(tensor)
        return [out['0'], out['1'], out['2']]
