"""ProsGaitNet: multiscale CNN + dilated residual blocks + GRU + temporal attention, with domain-specific BN and GRL.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import torch
from torch import nn
from torch.nn import functional as F


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 7, `ResidualBlock` (verbatim)
class ResidualBlock(nn.Module):
    def __init__(self, input_channels, output_channels,
                 dilation=1, dropout=0.2):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv1d(
                input_channels, output_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation
            ),
            nn.BatchNorm1d(output_channels),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(
                output_channels, output_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation
            ),
            nn.BatchNorm1d(output_channels)
        )

        self.skip = (
            nn.Conv1d(input_channels, output_channels, 1)
            if input_channels != output_channels
            else nn.Identity()
        )

    def forward(self, x):
        return torch.relu(self.layers(x) + self.skip(x))


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 7, `DomainBatchNormV23` (verbatim)
class DomainBatchNormV23(nn.Module):
    """One shared gamma/beta, two running-statistic sets. No domain parameters."""
    def __init__(self, original):
        super().__init__()
        self.eps=original.eps;self.momentum=original.momentum;self.domain='target'
        self.affine=original.affine
        if self.affine:
            self.weight=nn.Parameter(original.weight.detach().clone())
            self.bias=nn.Parameter(original.bias.detach().clone())
        else:self.register_parameter('weight',None);self.register_parameter('bias',None)
        for domain in ('source','target'):
            for suffix,value in [('mean',original.running_mean),('var',original.running_var),('count',original.num_batches_tracked)]:
                self.register_buffer(domain+'_'+suffix,value.detach().clone())
    def forward(self,x):
        if self.domain not in ('source','target'):raise ValueError(self.domain)
        count=getattr(self,self.domain+'_count')
        if self.training:count.add_(1)
        factor=(1./float(count)) if self.momentum is None else self.momentum
        return F.batch_norm(x,getattr(self,self.domain+'_mean'),getattr(self,self.domain+'_var'),
            self.weight,self.bias,self.training,factor,self.eps)


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 7, `replace_bn_v23` (verbatim)
def replace_bn_v23(module):
    for name,child in list(module.named_children()):
        if isinstance(child,nn.BatchNorm1d):setattr(module,name,DomainBatchNormV23(child))
        else:replace_bn_v23(child)


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 7, `ReverseGradientV23` (verbatim)
class ReverseGradientV23(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,strength):ctx.strength=float(strength);return x.view_as(x)
    @staticmethod
    def backward(ctx,gradient):return -ctx.strength*gradient,None


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 7, `EventEncoderV31` (verbatim)
class EventEncoderV31(nn.Module):
    def __init__(self, forecast_steps):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.stem = nn.Sequential(nn.Conv1d(16, 24, 3, padding=1),
                                  nn.BatchNorm1d(24), nn.ReLU())
        self.multiscale = nn.ModuleList([
            nn.Conv1d(24, 16, kernel, padding=kernel // 2)
            for kernel in (3, 5, 7)
        ])
        self.multiscale_norm = nn.BatchNorm1d(48)
        self.residual = nn.Sequential(ResidualBlock(48, 32, dilation=1, dropout=.2),
                                      ResidualBlock(32, 32, dilation=2, dropout=.2))
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Dropout(.2),
                                       nn.Linear(64, 1))
        self.dropout = nn.Dropout(.2)
        self.event_head = nn.Linear(32, forecast_steps * 6)

    def forward(self, x):
        x = self.stem(x.transpose(1, 2))
        x = torch.cat([branch(x) for branch in self.multiscale], dim=1)
        x = self.dropout(self.residual(torch.relu(self.multiscale_norm(x))))
        states, _ = self.gru(x.transpose(1, 2))
        weights = torch.softmax(self.attention(states), dim=1)
        context = (weights * states).sum(dim=1)
        logits = self.event_head(self.dropout(context)).reshape(len(x), self.forecast_steps, 6)
        return {'event_logits': logits, 'features': context}


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 7, `EventForecastV31` (verbatim)
class EventForecastV31(nn.Module):
    def __init__(self, forecast_steps, proposed=False):
        super().__init__()
        self.net = EventEncoderV31(forecast_steps)
        self.inference_domain = 'source'
        self.proposed = proposed
        if proposed:
            replace_bn_v23(self.net)
            with torch.random.fork_rng(devices=[]):
                self.domain_head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x, domain=None):
        if self.proposed:
            active_domain = self.inference_domain if domain is None else domain
            for layer in self.net.modules():
                if isinstance(layer, DomainBatchNormV23):
                    layer.domain = active_domain
        return self.net(x)


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 7, `PublicationEncoder` (verbatim)
class PublicationEncoder(EventEncoderV31):
    """Use the original convolutional front end and one of three temporal readouts."""

    def __init__(self, architecture):
        super().__init__(forecast_steps=10)
        if architecture not in {'cnn', 'cnn_gru', 'cnn_gru_attention'}:
            raise ValueError(f'Unknown architecture: {architecture}')
        self.architecture = architecture
        # Build shared layers in the same seeded order, then remove unused layers.
        if architecture == 'cnn':
            del self.gru
        if architecture != 'cnn_gru_attention':
            del self.attention

    def forward(self, imu):
        x = self.stem(imu.transpose(1, 2))
        x = torch.cat([branch(x) for branch in self.multiscale], dim=1)
        x = self.dropout(self.residual(torch.relu(self.multiscale_norm(x))))
        sequence = x.transpose(1, 2)
        if self.architecture != 'cnn':
            sequence, _ = self.gru(sequence)
        if self.architecture == 'cnn_gru_attention':
            weights = torch.softmax(self.attention(sequence), dim=1)
            features = (weights * sequence).sum(dim=1)
        else:
            features = sequence[:, -1]
        logits = self.event_head(self.dropout(features)).reshape(len(imu), 10, 6)
        return {'event_logits': logits, 'features': features}


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 7, `PublicationForecast` (verbatim)
class PublicationForecast(EventForecastV31):
    """Source-only forecaster with independently selectable population BN and GRL."""

    def __init__(self, architecture):
        nn.Module.__init__(self)
        self.net = PublicationEncoder(architecture)
        self.inference_domain = 'source'
        self.proposed = False
        self._adaptation_enabled = False
        self._freeze_target_batch_norm = False

    def enable_adaptation(self, *, population_bn=True, gradient_reversal=True):
        if self._adaptation_enabled:
            raise ValueError('Adaptation has already been enabled.')
        if not (population_bn or gradient_reversal):
            raise ValueError('Enable population BN, gradient reversal, or both.')
        if population_bn:
            replace_bn_v23(self.net)
        if gradient_reversal:
            with torch.random.fork_rng(devices=[]):
                self.domain_head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
        self.proposed = population_bn
        self._adaptation_enabled = True
        self._freeze_target_batch_norm = gradient_reversal and not population_bn

    def forward(self, x, domain=None):
        active_domain = self.inference_domain if domain is None else domain
        if not (self.training and self._freeze_target_batch_norm and active_domain == 'target'):
            return super().forward(x, domain)

        # GRL-only target features use source running statistics, with gradients
        # through the target features and shared BN affine parameters.
        layers = [layer for layer in self.net.modules()
                  if isinstance(layer, nn.BatchNorm1d) and layer.training]
        for layer in layers:
            layer.eval()
        try:
            return super().forward(x, domain)
        finally:
            for layer in layers:
                layer.train()


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `PublicationHorizonForecast` (verbatim)
class PublicationHorizonForecast(PublicationForecast):
    """CNN–GRU–attention forecaster with one logit per event and future sample."""

    def __init__(self, forecast_steps):
        if forecast_steps not in (10, 20, 30, 50):
            raise ValueError('Use 10, 20, 30, or 50 forecast steps at 100 Hz.')
        nn.Module.__init__(self)
        # EventEncoderV31 is exactly the CNN–GRU–attention path of PublicationEncoder.
        self.net = EventEncoderV31(forecast_steps)
        self.inference_domain = 'source'
        self.proposed = False
        self._adaptation_enabled = False
        self._freeze_target_batch_norm = False
