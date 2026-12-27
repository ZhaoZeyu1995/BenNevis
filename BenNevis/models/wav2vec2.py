"""
This file contains the code for building Wav2VecModel based on a pre-trained model from torchaudio.
This is especially designed for fine-tuning the pre-trained model on a new dataset.
Currently, we support the following pre-trained models:
    * "WAV2VEC2_BASE"
    * "WAV2VEC2_LARGE"
    * "WAV2VEC2_LARGE_LV60K"
    * "WAV2VEC2_XLSR53"
    * "WAV2VEC2_XLSR_300M"
    * "WAV2VEC2_XLSR_1B"
    * "WAV2VEC2_XLSR_2B"
Note that, "WAV2VEC2_BASE" and "WAV2VEC2_LARGE" are not already wrapped, so we need to wrap them
with the _Wav2Vec2Model class as other models.
Authors:
    * Zeyu Zhao (The University of Edinburgh) 2024
"""

import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from BenNevis.core.augment import SpecAugment


def masked_group_norm(
    x: torch.Tensor, xlens: torch.Tensor, norm: nn.GroupNorm
) -> torch.Tensor:
    """
    A one-channel-a-group `GroupNorm` over the valid frames alone.

    The base models normalise their first layer over time, and torchaudio
    counts the padding, so an utterance's features depended on how long its
    batch was.

    Arguments
    ---------
    x: torch.Tensor
        The input of shape `(B, C, T)`.
    xlens: torch.Tensor
        The valid frames of each utterance, of shape `(B,)`.
    norm: nn.GroupNorm
        The pretrained layer, for its weight, bias and epsilon.

    Returns
    -------
    x: torch.Tensor
        The normalised input, same shape.
    """
    assert norm.num_groups == norm.num_channels == x.size(1)
    x = x.float()
    keep = torch.arange(x.size(2), device=x.device) < xlens.to(x.device)[:, None]
    keep = keep[:, None].to(x.dtype)
    count = keep.sum(-1, keepdim=True).clamp(min=1)
    mean = (x * keep).sum(-1, keepdim=True) / count
    var = ((x - mean).square() * keep).sum(-1, keepdim=True) / count
    x = (x - mean) / torch.sqrt(var + norm.eps)
    return x * norm.weight[:, None] + norm.bias[:, None]


class Wav2Vec2Model(torch.nn.Module):
    def __init__(
        self,
        from_pretrained: str,
        wav2vec2_odim: int,
        finetune_last_n_layers: int,
        odim: int,
        mask: Optional[Dict[str, Any]] = None,
    ):
        """
        Wav2Vec2Model constructor.

        Arguments
        ---------
        from_pretrained : str
            The name of the pre-trained model to load. This should be one of the models
            listed in torchaudio.pipelines._wav2vec2.impl.__all__.
        wav2vec2_odim : int
            The output dimension of the wav2vec2 model.
        finetune_last_n_layers : int
            The number of transformer layers to fine-tune at the end of the wav2vec2 encoder.
        odim : int
            The output dimension of the model.
        mask : Optional[Dict[str, Any]]
            `SpecAugment` arguments for masking the encoder's input in
            training, where a frame is 20ms and a channel is one of its
            dimensions. None, the default, masks nothing.
        """

        super(Wav2Vec2Model, self).__init__()

        self.odim = odim
        self.from_pretrained = from_pretrained
        self.wav2vec2_odim = wav2vec2_odim
        self.finetune_last_n_layers = finetune_last_n_layers

        if dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
        else:
            self.rank = 0

        if self.rank == 0:
            bundle = getattr(torchaudio.pipelines, from_pretrained)
            os.makedirs("exp/downloads", exist_ok=True)
            wav2vec2 = bundle.get_model(dl_kwargs={"model_dir": "exp/downloads"})
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        logging.info(
            f"RANK {self.rank}: Loading the pre-trained model {from_pretrained}"
        )
        bundle = getattr(torchaudio.pipelines, from_pretrained)
        wav2vec2 = bundle.get_model(dl_kwargs={"model_dir": "exp/downloads"})
        # If the model is not an instance of torchaudio.models.wav2vec2.Wav2Vec2Model, wrap it
        # with the _Wav2Vec2Model class
        # It seems that "WAV2VEC2_BASE" and "WAV2VEC2_LARGE" models are not already wrapped
        if isinstance(wav2vec2, torchaudio.models.wav2vec2.Wav2Vec2Model):
            wav2vec2 = torchaudio.pipelines._wav2vec2.utils._Wav2Vec2Model(
                wav2vec2,
                normalize_waveform=False,
                apply_log_softmax=False,
                append_star=False,
            )
        elif isinstance(wav2vec2, torchaudio.pipelines._wav2vec2.utils._Wav2Vec2Model):
            wav2vec2.normalize_waveform = False
            wav2vec2.apply_log_softmax = False
            wav2vec2.append_star = False

        # `normalize_waveform` is off because torchaudio normalises the padded
        # batch as one, which ties an utterance to its neighbours. `Dataset`
        # normalises each utterance, as the large models were pretrained. The
        # base models were not, and their first layer removes scale and offset.
        self.wav2vec2 = wav2vec2
        self.wav2vec2.model.aux = (
            None  # get rid of the output linear layer in wav2vec2 model
        )
        # LayerDrop leaves a skipped layer without a gradient, which DDP
        # refuses, and each rank would skip a different one.
        self.wav2vec2.model.encoder.transformer.layer_drop = 0.0
        self.mask = SpecAugment(**mask) if mask else None

        self.olayer = nn.Sequential(
            nn.Linear(self.wav2vec2_odim, self.wav2vec2_odim),
            nn.LeakyReLU(),
            nn.Linear(self.wav2vec2_odim, self.wav2vec2_odim),
            nn.LeakyReLU(),
            nn.Linear(self.wav2vec2_odim, self.odim),
        )
        self.freeze_and_init()

    def freeze_and_init(self):
        # By default, only fine-tune the encoder part of the wav2vec2 model
        self.wav2vec2.model.feature_extractor.requires_grad_(False)
        self.wav2vec2.model.encoder.requires_grad_(False)
        logging.info(
            f"RANK {self.rank}: Fine-tuning the last {self.finetune_last_n_layers} "
            f"transformer layers of the wav2vec2 encoder."
        )
        if self.finetune_last_n_layers > 0:
            assert self.finetune_last_n_layers <= len(
                self.wav2vec2.model.encoder.transformer.layers
            ), (
                f"RANK {self.rank}: finetune_last_n_layers should be less than or equal to "
                f"the number of transformer layers in the wav2vec2 encoder"
                f" but got {self.finetune_last_n_layers} and "
                f"{len(self.wav2vec2.model.encoder.transformer.layers)} respectively."
            )
            self.wav2vec2.model.encoder.transformer.layers[
                -self.finetune_last_n_layers :
            ].requires_grad_(True)

    def extract(
        self, x: torch.Tensor, xlens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        torchaudio's `FeatureExtractor.forward`, normalising valid frames only.

        Arguments
        ---------
        x : torch.Tensor
            The waveforms, of shape (B, T).
        xlens : torch.Tensor
            Their lengths in samples.

        Returns
        -------
        x : torch.Tensor
            The features, of shape (B, T*, C).
        xlens : torch.Tensor
            Their lengths in frames.
        """
        x = x.unsqueeze(1)
        for layer in self.wav2vec2.model.feature_extractor.conv_layers:
            x = layer.conv(x)
            xlens = xlens - layer.kernel_size
            xlens = torch.div(xlens, layer.stride, rounding_mode="floor") + 1
            xlens = xlens.clamp(min=0)
            if isinstance(layer.layer_norm, nn.GroupNorm):
                x = masked_group_norm(x, xlens, layer.layer_norm)
            elif layer.layer_norm is not None:
                x = layer.layer_norm(x)
            x = F.gelu(x)
        return x.transpose(1, 2), xlens

    def encode(self, x: torch.Tensor, xlens: torch.Tensor) -> torch.Tensor:
        """
        The Transformer encoder, with `mask` applied to its input in training.

        Arguments
        ---------
        x : torch.Tensor
            The features, of shape (B, T, C).
        xlens : torch.Tensor
            Their lengths in frames.

        Returns
        -------
        x : torch.Tensor
            The encodings, of shape (B, T, wav2vec2_odim).
        """
        x, attention_mask = self.wav2vec2.model.encoder._preprocess(x, xlens)
        if self.mask is not None:
            x = self.mask(x, xlens)
        return self.wav2vec2.model.encoder.transformer(x, attention_mask=attention_mask)

    def forward(self, x, xlens):
        """
        Forward pass of the Wav2Vec2Model.

        Arguments
        ---------
        x : torch.Tensor
            The input tensor of shape (B, T).
        xlens : torch.Tensor
            The length of each input sequence in the batch.

        Returns
        -------
        x : torch.Tensor
            The output tensor of shape (B, T, odim).
        xlens : torch.Tensor
            The length of each output sequence in the batch.
        """
        x, xlens = self.extract(x, xlens)
        x = self.encode(x, xlens)
        x = self.olayer(x)
        x = F.log_softmax(x, dim=-1)
        return x, xlens
