"""
This file contains the Trainer class which is responsible for training the model.
Basically, it is a wrapper around the model, optimizer and the data loader, etc.
It supports distributed training using PyTorch's DistributedDataParallel (DDP) module.
Even though the code is written to support distributed training, it can also be used for single GPU training
by simply setting --nproc_per_node=1 in the torchrun command.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2024
"""

import contextlib
import logging
import math
import os
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
import torch.distributed as dist
import wandb
from kaldiio import WriteHelper
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchinfo import summary
from tqdm import tqdm

from BenNevis.samplers.dynamic import DistributedSyncDynamicBatchSampler
from BenNevis.utils.memory import MemoryReporter, trim_malloc
from BenNevis.utils.platform import link_or_copy, resolve_device, supports_ddp

if TYPE_CHECKING:
    # Imported for typing only. BenNevis.core.losses imports k2, and the
    # Trainer itself never touches it, so importing it eagerly would make k2 a
    # requirement just to import this module.
    from BenNevis.core.losses import GraphLoss

#: The log probability of a token that must not be decoded. Finite, because
#: a search that subtracts costs cannot take an infinity.
BLOCKED_LOG_PROB = -1000.0


class Trainer:
    """
    This class is used to train models.
    It supports distributed training using PyTorch's DistributedDataParallel (DDP) module.

    Arguments
    ---------
    model: torch.nn.Module
        The model to be trained.
    optimizers: Optional[List[torch.optim.Optimizer]]
        A list of optimizers to be used for training.
    schedulers: Optional[List[torch.optim.lr_scheduler._LRScheduler]]
        A list of learning rate schedulers to be used for training.
    loss_func: Optional[GraphLoss]
        The loss function to be used for training.
        Currently, this should be an instance of GraphLoss.
    exp_dir: Optional[str]
        The directory where the experiment logs and checkpoints will be saved.
    save_every_n_epochs: Optional[float]
        The model will be saved every n epochs.
        Example: if save_every_n_epochs=0.5, the model will be saved every 0.5 epochs.
    save_every_n_steps: Optional[int]
        The model will be saved every n steps.
        Note that this will be ignored if save_every_n_epochs is set.
    save_top_k: Optional[int]
        The top k models will be saved based on the validation loss.
    max_epochs: Optional[int]
        The maximum number of epochs to train the model.
    max_steps: Optional[int]
        The maximum number of steps to train the model.
    log_every_n_steps: Optional[int]
        The training logs will be logged every n steps.
    accum_grad_steps: Optional[int]
        The number of gradient accumulation steps, default is 1.
    grad_max_norm: Optional[float]
        The maximum norm of the gradients, default is None.
        torch.nn.utils.clip_grad_norm_ will be used if this is set.
    amp: bool
        Whether to run the **encoder's forward pass** in mixed
        precision, with the graph loss still computed in fp32. Off by
        default; see `_autocast` for what it does and does not cover.
    inter_weight: float
        The share of the training loss given to the mean of a model's
        intermediate losses. Used only by a model that returns intermediate
        predictions, which `ConformerModel` does with `inter_layers`.
    frame_phases: int
        Start each training utterance at a random one of this many frames,
        default 1 for the first. See `BenNevis.core.augment.shift_phase`.
    warmup_steps: Optional[int]
        Raise the learning rate linearly from zero to the configured one
        over this many **optimiser updates**, default None for no
        warmup. See `_warm_up` for why this is not a scheduler.
    config: Optional[Dict[str, Any]]
        A dictionary containing the arguments for the whole training setting.
        This is useful for several aspects, such as logging, saving, and resuming the training.
    device: Optional[torch.device]
        The device to place the model and batches on. By default this is
        `cuda:{rank}` when CUDA is available and CPU otherwise, which is what
        distributed training wants; pass it explicitly only to override that.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizers: Optional[List[torch.optim.Optimizer]] = None,
        schedulers: Optional[List[torch.optim.lr_scheduler._LRScheduler]] = None,
        warmup_steps: Optional[int] = None,
        amp: bool = False,
        inter_weight: float = 0.5,
        frame_phases: int = 1,
        loss_func: Optional["GraphLoss"] = None,
        spec_augment: Optional[Dict[str, Any]] = None,
        exp_dir: Optional[str] = None,
        save_every_n_epochs: Optional[float] = 1.0,
        save_every_n_steps: Optional[int] = None,
        save_top_k: Optional[int] = 5,
        max_epochs: Optional[int] = 100,
        max_steps: Optional[int] = None,
        log_every_n_steps: Optional[int] = 50,
        accum_grad_steps: Optional[int] = 1,
        grad_max_norm: Optional[float] = None,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ):
        self.gpu_id = dist.get_rank()
        self.world_size = dist.get_world_size()
        # The global rank decides who writes checkpoints and logs; the device
        # index is the rank *within the node*, which torchrun publishes as
        # LOCAL_RANK. They coincide on a single node but not across several,
        # where using the global rank would select a device that does not
        # exist.
        self.local_rank = int(os.environ.get("LOCAL_RANK", self.gpu_id))
        # `torch.device(rank)` resolves to whichever accelerator torch treats
        # as default, which is cuda on a training node but mps on an Apple
        # machine and so is not portable. Choose explicitly instead.
        if device is not None:
            self.device = device
        else:
            self.device = resolve_device(
                local_rank=self.local_rank,
                warn=self.gpu_id == 0,
            )

        # Placed on the chosen device here rather than left to the caller.
        # The entry points already do this, but a Trainer whose `device` does
        # not match where its model lives fails much later, with a device
        # mismatch raised from inside the first linear layer, so it is not
        # something to leave implicit. `.to` is a no-op when the model is
        # already there.
        self.model = model.to(self.device)
        self.optimizers = optimizers
        self.schedulers = schedulers
        self.warmup_steps = warmup_steps or 0
        # **Initialised here as well as in `fit`.** They were created
        # only once `fit` ran, so every other method -- and every test --
        # touching `self.step` before training began raised
        # `AttributeError`. That is the shape the dynamic samplers
        # already cost this project: `num_batches` existed only inside
        # `__iter__`, so a caller reading it got nothing and the
        # mid-epoch save schedule silently stopped firing. `fit` still
        # resets both, and a resume reloads them from the checkpoint
        # afterwards, so this changes no run's behaviour.
        self.epoch = 0
        self.step = 0
        # Set by `predict`, for a model with tokens it must not emit.
        self.blocked_tokens = None
        # Captured before training touches anything, because the warmup
        # scales *these* rather than whatever the rate happens to be when
        # it runs -- reading the live rate would compound the scale every
        # update and warm up to a fraction of the configured rate.
        self._base_lrs = {
            id(opt): [group["lr"] for group in opt.param_groups]
            for opt in (optimizers or [])
        }
        self.loss_func = loss_func
        if not 0.0 <= inter_weight < 1.0:
            raise ValueError(f"inter_weight must be in [0, 1), got {inter_weight}")
        self.inter_weight = inter_weight
        if frame_phases < 1:
            raise ValueError(f"frame_phases must be at least 1, got {frame_phases}")
        self.frame_phases = frame_phases
        # SpecAugment, built from the configuration rather than passed in
        # already constructed, so that `conf/trainer/*.yaml` is the only
        # place it is described. None means off, which is what every
        # recipe did before it existed.
        self.spec_augment = None
        if spec_augment:
            from BenNevis.core.augment import SpecAugment

            self.spec_augment = SpecAugment(**spec_augment)
            if self.gpu_id == 0:
                logging.info(f"RANK 0: SpecAugment: {self.spec_augment}")
        self.config = config

        if self.gpu_id == 0:
            summary(self.model, depth=6, verbose=1)

        self.exp_dir = exp_dir
        if self.exp_dir:
            os.makedirs(self.exp_dir, exist_ok=True)
        else:
            logging.warning(
                "No experiment directory is provided. Please make sure to only do prediction with the model."
            )

        if save_every_n_epochs:

            def check_valid(save_every_n_epochs):
                if isinstance(save_every_n_epochs, int):
                    if save_every_n_epochs >= 1:
                        return True
                    else:
                        return False
                elif isinstance(save_every_n_epochs, float):
                    if 0 < save_every_n_epochs and save_every_n_epochs < 1.0:
                        return True
                    elif (
                        save_every_n_epochs.is_integer() and save_every_n_epochs >= 1.0
                    ):
                        return True
                    else:
                        return False
                else:
                    return False

            if not check_valid(save_every_n_epochs):
                raise ValueError(
                    "save_every_n_epochs should be a positive float number smaller than 1.0. \
                        Otherwise it must be a positive integer."
                )

            self.save_every_n_epochs = save_every_n_epochs
            self.save_every_n_steps = None
            logging.info(
                f"RANK {self.gpu_id}: Model will be saved every {self.save_every_n_epochs} epochs"
            )
            if save_every_n_steps is not None:
                logging.warning(
                    f"RANK {self.gpu_id}: Both save_every_n_epochs and save_every_n_step are set. \
                            Ignoring save_every_n_step."
                )
        else:
            self.save_every_n_epochs = None
            self.save_every_n_steps = save_every_n_steps
            if save_every_n_steps:
                logging.info(
                    f"RANK {self.gpu_id}: Model will be saved every {self.save_every_n_steps} steps"
                )
            else:
                self.save_every_n_epochs = 1
                logging.warning(
                    f"RANK {self.gpu_id}: No save_every_n_epochs or save_every_n_steps is set. \
                        Model will be saved every 1 epoch by default."
                )

        if save_top_k:
            assert (
                isinstance(save_top_k, int) and save_top_k > 0
            ), "save_top_k should be a positive integer."
        else:
            save_top_k = None
        self.save_top_k = save_top_k

        self.max_epochs = max_epochs
        self.max_steps = max_steps

        self.log_every_n_steps = log_every_n_steps
        self.accum_grad_steps = accum_grad_steps
        self.grad_max_norm = grad_max_norm

        #: Where the last training epoch's time went. Empty until one
        #: has run, so a caller reads a shape rather than a crash.
        self.last_epoch_timing: Dict[str, float] = {}

        # **Mixed precision is CUDA-only here, and asked for rather than
        # detected.** `torch.autocast` accepts a CPU device type and
        # would run the encoder in bfloat16 there, which is slower than
        # fp32 on every machine this project has measured; MPS has no
        # autocast at all. So a request on another device is refused
        # loudly rather than downgraded silently -- the rule
        # `resolve_device` already follows, because a run that asked for
        # something and quietly got something else wastes hours before
        # anyone notices.
        self.amp = bool(amp)
        if self.amp and self.device.type != "cuda":
            raise ValueError(
                f"amp=True needs a CUDA device and this Trainer is on "
                f"{self.device}; autocast on the CPU is bfloat16 and "
                f"slower than fp32, and MPS has no autocast"
            )
        # `GradScaler` only where it does something: fp16 gradients
        # underflow without it, and it is a no-op when disabled.
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

        # DDP is applied wherever the device supports it, including at
        # world_size 1, so that a single-process run exercises the same code
        # path as a distributed one. It is skipped only where it *cannot*
        # work: MPS does not implement the collective operators DDP needs.
        #
        # Skipping it used to change the checkpoint format, because DDP adds a
        # `module.` prefix to every `state_dict` key. That is no longer true:
        # checkpoints are saved from, and loaded into, the unwrapped module
        # (see `_unwrapped_model`), so the format does not record whether DDP
        # was used. An earlier attempt at this change was reverted for exactly
        # that reason.
        #
        # `device_ids` is accepted only for single-device CUDA modules; a CPU
        # module requires it to be unset.
        if not supports_ddp(self.device):
            if self.world_size > 1:
                raise RuntimeError(
                    f"Distributed training was requested with world_size "
                    f"{self.world_size}, but device {self.device} cannot take "
                    f"part in it: DistributedDataParallel does not implement "
                    f"the required collective operators for it. Use a single "
                    f"process, or train on CUDA or the CPU."
                )
            logging.info(
                f"RANK {self.gpu_id}: Not wrapping the model in "
                f"DistributedDataParallel, because device {self.device} does "
                f"not support it. This run is single-process."
            )
        elif self.device.type == "cuda":
            self.model = DDP(self.model, device_ids=[self.local_rank])
        else:
            self.model = DDP(self.model)

    @property
    def _unwrapped_model(self) -> torch.nn.Module:
        """
        The underlying model, with any DDP wrapper removed.

        Checkpoints are saved from and loaded into this, so that the stored
        keys never record whether the run that produced them used DDP. A
        checkpoint from a four-GPU run therefore loads into a single-process
        CPU or MPS run, and the other way round.

        Returns
        -------
        torch.nn.Module
            `self.model.module` when wrapped in DDP, and `self.model`
            otherwise.
        """
        return self.model.module if isinstance(self.model, DDP) else self.model

    @staticmethod
    def _strip_ddp_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove DDP's `module.` key prefix, if it is present.

        Needed only for checkpoints written by a version that saved the
        wrapper's `state_dict` rather than the module's. The prefix is
        recognised only when *every* key carries it, which is DDP's signature;
        a model with a submodule genuinely named `module` alongside others is
        therefore left alone.

        Arguments
        ---------
        state_dict: Dict[str, Any]
            The state dict as found in the checkpoint.

        Returns
        -------
        Dict[str, Any]
            The state dict with the prefix removed, or unchanged.
        """
        prefix = "module."
        if state_dict and all(key.startswith(prefix) for key in state_dict):
            return {key[len(prefix) :]: value for key, value in state_dict.items()}
        return state_dict

    def _load_model_state(self, state_dict: Dict[str, Any]):
        """
        Load model weights from a checkpoint, whichever way they were saved.

        Arguments
        ---------
        state_dict: Dict[str, Any]
            The MODEL_STATE entry of a checkpoint.
        """
        self._unwrapped_model.load_state_dict(self._strip_ddp_prefix(state_dict))

    def _load_best_checkpoint(self):
        """
        Load the best checkpoint based on the validation loss.
        """
        best_ckpt_path = os.path.join(self.ckpt, "best.ckpt")
        self._load_checkpoint(best_ckpt_path)

    def _torch_load(self, ckpt_path: str) -> Dict[str, Any]:
        """
        Load a checkpoint file written by `_save_checkpoint`.

        `weights_only=True` is passed explicitly, which has been the torch
        default since 2.6 and refuses to unpickle arbitrary Python objects.
        Everything `_save_checkpoint` writes is a tensor, a plain scalar or a
        string, so the safe path is sufficient. A checkpoint that stored the
        configuration as a pickled object rather than YAML will fail here, and
        the error says so rather than surfacing a bare UnpicklingError.

        Arguments
        ---------
        ckpt_path: str
            The path to the checkpoint file.

        Returns
        -------
        ckpt: Dict[str, Any]
            The loaded checkpoint.
        """
        try:
            return torch.load(ckpt_path, map_location=self.device, weights_only=True)
        except Exception as e:
            raise RuntimeError(
                f"Could not load {ckpt_path} with weights_only=True. BenNevis "
                "stores the configuration as a YAML string so that the safe "
                "loading path is sufficient; a checkpoint holding a pickled "
                "object predates that and must be re-saved, or loaded "
                "deliberately with weights_only=False."
            ) from e

    def _load_checkpoint(self, ckpt_path: str):
        """
        Load the checkpoint from the given path.

        The configuration found in the checkpoint is kept separately, as
        `self.ckpt_config`, rather than replacing `self.config`. The live
        configuration is the one this run was launched with, so overwriting it
        would silently discard changes made when resuming, such as a different
        max_epochs or learning rate.

        Arguments
        ---------
        ckpt_path: str
            The path to the checkpoint file.
        """
        logging.info(f"RANK {self.gpu_id}: Loading checkpoint from {ckpt_path}")
        ckpt = self._torch_load(ckpt_path)
        self._load_model_state(ckpt["MODEL_STATE"])
        self.epoch = ckpt["EPOCH"]
        self.step = ckpt["STEP"]
        self.valid_loss = ckpt["VALID_LOSS"]
        self.ckpt_config = OmegaConf.create(ckpt["CONFIG"])
        for i, optimizer in enumerate(self.optimizers):
            optimizer.load_state_dict(ckpt[f"OPTIMIZER_{i}"])
        for i, scheduler in enumerate(self.schedulers):
            scheduler.load_state_dict(ckpt[f"SCHEDULER_{i}"])

    def _save_checkpoint(self, valid_loss: float):
        """
        Save the checkpoint.
        The checkpoint will be saved in the {self.ckpt_dir} directory.
        It has a name of the format:
        epoch_{epoch:d}_step_{step:d}_val_loss_{valid_loss:.4f}.pt
        Besides, keep a symbol link to the best checkpoint according to the validation loss.
        That said, the best checkpoint will be always accessible as {self.ckpt_dir}/best.pt.

        There are the following keys in the checkpoint:
            - CONFIG: the configuration dictionary.
            - MODEL_STATE: the state of the model.
            - EPOCH: the current epoch.
            - STEP: the current step.
            - VALID_LOSS: the current validation loss.
            - OPTIMIZER_{i}: the state of the i-th optimizer.
            - SCHEDULER_{i}: the state of the i-th scheduler.
        Note that the configuration is actually redundant, as it is also saved by WandB and Hydra.
        However, we would like to keep it here for the sake of completeness.
        It allows us to load a model with the checkpoint only, as it has the information for us to
        initiate a model and load the dict_state of the parameters.
        This is useful especially when we want to do prediction with the model.

        Arguments
        ---------
        valid_loss: float
            The current validation loss.
        """
        ckpt_name = (
            f"epoch_{self.epoch:d}_step_{self.step:d}_val_loss_{valid_loss:.4f}.pt"
        )
        best_ckpt = os.path.join(self.ckpt_dir, "best.pt")
        best_loss = self.top_k[0][0] if self.top_k else float("inf")
        last_ckpt = None
        if self.save_top_k:
            last_ckpt = self.top_k[-1] if len(self.top_k) == self.save_top_k else None
            self.top_k.append((valid_loss, ckpt_name))
            self.top_k = sorted(self.top_k, key=lambda x: x[0])[: self.save_top_k]
            if (valid_loss, ckpt_name) not in self.top_k:
                return
        snapshot = {
            # Stored as YAML text rather than the live object: this keeps the
            # checkpoint loadable with weights_only=True and makes the
            # configuration readable without constructing a Trainer.
            "CONFIG": OmegaConf.to_yaml(self.config),
            # Saved from the unwrapped module, so that the keys do not carry
            # DDP's `module.` prefix and the checkpoint is interchangeable
            # between single-process and distributed runs.
            "MODEL_STATE": self._unwrapped_model.state_dict(),
            "EPOCH": self.epoch,
            "STEP": self.step,
            "VALID_LOSS": valid_loss,
        }
        for i, optimizer in enumerate(self.optimizers):
            snapshot[f"OPTIMIZER_{i}"] = optimizer.state_dict()
        for i, scheduler in enumerate(self.schedulers):
            snapshot[f"SCHEDULER_{i}"] = scheduler.state_dict()
        torch.save(snapshot, os.path.join(self.ckpt_dir, ckpt_name))
        logging.debug(
            f"RANK {self.gpu_id}: Saved checkpoint at {os.path.join(self.ckpt_dir, ckpt_name)}"
        )
        # delete the last checkpoint
        if last_ckpt is not None:
            os.remove(os.path.join(self.ckpt_dir, last_ckpt[1]))
        # update the best checkpoint
        if valid_loss < best_loss:
            # A symlink where the platform has them, a copy where it does not,
            # so that the checkpoint directory looks the same on Windows.
            link_or_copy(ckpt_name, best_ckpt)
            logging.debug(
                f"RANK {self.gpu_id}: Updated the best checkpoint at {best_ckpt}"
            )

    def _load_weights(self, ckpt_path: str):
        """
        Load the weights from the given checkpoint.

        Arguments
        ---------
        ckpt_path: str
            The path to the checkpoint file.
        """
        ckpt = self._torch_load(ckpt_path)
        self._load_model_state(ckpt["MODEL_STATE"])

    def _compute_loss(
        self, batch: Dict[str, Any], pin_memory: bool = False
    ) -> torch.Tensor:
        """
        Compute the loss for the given batch.

        Arguments
        ---------
        batch: Dict[str, Any]
            The batch of data.
        pin_memory: bool
            Whether `batch` comes from a DataLoader with pin_memory=True.

        Returns
        -------
        loss: torch.Tensor
            The computed loss.
        """
        assert self.loss_func.reduction in [
            "mean",
            "sum",
        ], "Currently GraphLoss.reduction must \
                be either 'mean' or 'sum', but got {self.loss_func.reduction}"
        if "feats" in batch:
            inputs = batch["feats"].to(self.device, non_blocking=pin_memory)
            input_lens = batch["feats_lens"].to(self.device, non_blocking=pin_memory)
        elif "wavs" in batch:
            inputs = batch["wavs"].to(self.device, non_blocking=pin_memory)
            input_lens = batch["wav_lens"].to(self.device, non_blocking=pin_memory)
        else:
            raise ValueError(
                f"RANK {self.gpu_id}: Expected 'feats' or 'wavs' in batch, got {batch.keys()}"
            )

        # Augmentation goes here and nowhere else: `_train_batch` calls
        # `model.train()` and `_valid_batch` calls `model.eval()` before
        # reaching this, so `SpecAugment` being a no-op outside training
        # is what keeps the validation loss comparable across epochs --
        # a validation loss computed on masked features would wander with
        # the mask draw rather than with the model.
        #
        # Only on features. For `Wav2Vec2Model` the input is a waveform,
        # where masking mel channels is meaningless.
        if self.frame_phases > 1 and self.model.training and "feats" in batch:
            from BenNevis.core.augment import shift_phase

            inputs = shift_phase(inputs, input_lens, self.frame_phases)
        if self.spec_augment is not None and "feats" in batch:
            inputs = self.spec_augment(inputs, input_lens)

        with self._autocast():
            outputs = self.model(inputs, input_lens)
        log_probs, log_prob_lens = outputs[0], outputs[1]
        # **The fp32 boundary, and it is the whole of what makes mixed
        # precision safe here.** CLAUDE.md's rule is exact: "Do not put
        # the k2 graph loss inside `torch.autocast`. FST intersection and
        # score accumulation are numerically delicate; autocast the
        # encoder forward and compute the loss in fp32." The cast is
        # explicit rather than left to autocast's own fp32 list, because
        # whether the encoder's last operation upcasts depends on the
        # encoder -- a log_softmax does and a bare linear does not -- so
        # relying on it would make the boundary a property of the model
        # rather than of this line. It is a no-op when `amp` is off,
        # `log_probs` already being fp32, so nothing changes for a run
        # that did not ask for this.
        #
        # **`_predict_batch` is deliberately not autocast**, which is the
        # other half of the boundary. It writes the posteriors the
        # decoder reads, so running it in fp16 would move every WER in
        # both ledgers -- and this project has already paid once for a
        # prediction path that silently differed from what was intended,
        # when `F.dropout` left dropout on at decode time for 0.96
        # points. Inference precision is its own decision, taken at
        # `run/predict.py`, not inherited from a training flag.
        log_probs = log_probs.float()

        target_lengths = batch["target_lengths"].to(
            self.device, non_blocking=pin_memory
        )
        loss = self.loss_func(
            log_probs,
            log_prob_lens,
            batch["word_ids"],
            target_lengths,
        )
        # A model with intermediate predictions returns them third, and only
        # in training, so a validation loss is the final layer's alone. The
        # model has to declare them, because `rnnp` returns its hidden states
        # third.
        inter_layers = getattr(self._unwrapped_model, "inter_layers", ())
        if inter_layers and len(outputs) > 2:
            inter = [
                self.loss_func(
                    each.float(), log_prob_lens, batch["word_ids"], target_lengths
                )
                for each in outputs[2]
            ]
            weight = self.inter_weight
            loss = (1.0 - weight) * loss + weight * sum(inter) / len(inter)
        return loss

    def _autocast(self):
        """
        The encoder's forward pass in mixed precision, or nothing.

        **What it covers is deliberately narrow.** `torch.autocast` is
        entered around the model's forward and left before the loss, so
        the k2 intersection and the score accumulation stay in fp32.

        It is reached from `_compute_loss`, so training, validation and
        the test pass run the encoder at the same precision -- a
        validation loss computed at a different precision from the
        training forward would wander against the model rather than with
        it. `_predict_batch` is **not** covered, deliberately: see the
        boundary comment there.

        **fp16 rather than bfloat16**, because the free GPU this project
        measures on is a T4: Turing has fp16 tensor cores and no native
        bfloat16, so bf16 there is emulated and slower than the fp32 it
        would replace. That makes `GradScaler` necessary rather than
        optional, fp16 gradients underflowing without it.

        Returns
        -------
        context: ContextManager
            `torch.autocast` when `amp` is on, else a null context, so
            the call site carries no branch.
        """
        if not self.amp:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    def _mean_over_ranks(self, loss: torch.Tensor) -> float:
        """
        One batch's loss, averaged over the ranks, as a float.

        **A one-rank sum is the identity, so the collective is skipped
        rather than performed on a single process.** That is exactly
        equivalent -- `SUM` over one rank returns what it was given, bit
        for bit -- and it takes a collective and the device
        synchronisation it implies off every batch of every single-GPU
        run, which is what the GPU lane uses when a loss curve is the
        measurement, and off every CPU run including the whole test
        suite.
        What is deliberately **not** done here is defer the multi-rank
        reduction to the end of an accumulation group or an epoch. That
        would be a real saving and it would change the arithmetic of the
        loss this epoch reports -- and a validation loss is the ledger's
        own `training` curve, recorded to six decimals and the signal
        `best.pt` is chosen by. A speed change that moves it is a
        re-anchoring rather than an optimisation.

        Three call sites had this written out identically, which is how
        two of them come to differ; the guard belongs in one place.

        Arguments
        ---------
        loss: torch.Tensor
            This rank's loss. Reduced in place where there is anything
            to reduce, as the three call sites already did.

        Returns
        -------
        loss_item: float
            The loss averaged over the world.
        """
        if self.world_size > 1:
            dist.all_reduce(loss, op=dist.ReduceOp.SUM)
        return loss.item() / self.world_size

    def _warm_up(self) -> None:
        """
        Raise the learning rate linearly over the first updates.

        **Why this is a mechanism rather than a scheduler in the config.**
        `fit` steps every entry of `self.schedulers` once an epoch, and a
        warmup has to act per *update*: there are 894 batches in a
        mini-librispeech epoch and a warmup is over within one or two.

        **It counts optimiser updates, not batches**, because
        `accum_grad_steps` makes those different: at four accumulation
        steps a warmup of 500 updates spans 2,000 batches. Counting
        batches would silently shorten the warmup by that factor, which
        is the kind of off-by-a-constant that looks like a tuning
        failure.

        **It stops writing once warm, which is what lets
        `ReduceLROnPlateau` own the rate afterwards.** The last warmup
        update sets exactly the configured rate, and nothing here touches
        a parameter group again -- so a later reduction is not overwritten
        on the next batch. Those two cannot both hold if warmup keeps
        writing a scale of 1.0 forever, and this is the interaction to
        check first if a learning rate ever stops falling.

        Note the plateau scheduler can in principle step *during* a
        warmup that spans more than one epoch. With the recipes' patience
        of 4 it cannot act that early, and a warmup long enough to
        overlap would be a configuration to question rather than a case
        to handle here.
        """
        if not self.warmup_steps:
            return
        updates = (self.step + 1) // self.accum_grad_steps
        if updates > self.warmup_steps:
            return
        scale = updates / self.warmup_steps
        for opt in self.optimizers:
            for group, base in zip(opt.param_groups, self._base_lrs[id(opt)]):
                group["lr"] = base * scale

    def _train_batch(self, batch: Dict[str, Any], pin_memory: bool = False) -> float:
        """
        Train the model on the given batch.

        Arguments
        ---------
        batch: Dict[str, Any]
            The batch of data.
        pin_memory: bool
            Whether `batch` comes from a DataLoader with pin_memory=True.

        Returns
        -------
        loss_item: float
            The computed loss averaged on all GPUs.
        """
        self.model.train()
        loss = self._compute_loss(batch, pin_memory=pin_memory)
        # **The last micro-batch of an accumulation group is the only one
        # whose backward needs to talk to the other ranks.** DDP reduces
        # the gradient buffers as the backward produces them and those
        # buffers hold the running accumulation, so reducing on every
        # micro-batch sends every parameter `accum_grad_steps` times and
        # discards all but the last result. The recipes set four, so
        # three quarters of a mini-librispeech run's gradient traffic
        # was being paid for nothing.
        # `no_sync` is torch's own documented form of this, and the
        # gradients it leaves are the ones syncing every time leaves --
        # asserted rather than taken on trust, in
        # `tests/core/test_trainer.py::TestGradientSynchronisation`.
        # `hasattr` rather than an isinstance check on DDP, because
        # `Trainer` deliberately does not wrap the model on MPS, where
        # `c10d::allgather_` is unimplemented.
        last_of_group = (self.step + 1) % self.accum_grad_steps == 0
        if last_of_group or not hasattr(self.model, "no_sync"):
            holding = contextlib.nullcontext()
        else:
            holding = self.model.no_sync()
        # Scale the loss so that accumulating over `accum_grad_steps` micro-batches
        # yields the same gradient magnitude as a single batch of the same total
        # size. Without this the effective learning rate scales with
        # accum_grad_steps.
        with holding:
            # `scale` multiplies the loss by a large constant so that
            # fp16 gradients do not underflow to zero on the way back.
            # It is the identity when `amp` is off.
            self.scaler.scale(loss / self.accum_grad_steps).backward()
        if last_of_group:
            if self.grad_max_norm:
                # **Unscaled first, or the clip is applied to the scaled
                # gradient and so against a threshold thousands of times
                # the configured one** -- not an error, just a
                # `grad_max_norm` that silently stops binding, which on
                # this recipe is the setting that makes its learning
                # rate usable at all.
                for opt in self.optimizers:
                    self.scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_max_norm
                )
            # Before the update, not after: the first update must already
            # be at the warmed rate or there is nothing being warmed up.
            self._warm_up()
            for opt in self.optimizers:
                # `scaler.step` skips the update entirely on a step whose
                # gradients overflowed and `update` then lowers the
                # scale; both are no-ops when `amp` is off.
                self.scaler.step(opt)
                opt.zero_grad(set_to_none=True)
            self.scaler.update()
            # A model may constrain its weights, as `TdnnfModel` does.
            after_update = getattr(self._unwrapped_model, "after_update", None)
            if after_update is not None:
                after_update()
        return self._mean_over_ranks(loss)

    def _valid_batch(self, batch: Dict[str, Any], pin_memory: bool = False) -> float:
        """
        Validate the model on the given batch.

        Arguments
        ---------
        batch: Dict[str, Any]
            The batch of data.
        pin_memory: bool
            Whether `batch` comes from a DataLoader with pin_memory=True.

        Returns
        -------
        loss_item: float
            The computed loss averaged on all GPUs.
        """
        self.model.eval()
        with torch.no_grad():
            loss = self._compute_loss(batch, pin_memory=pin_memory)

        return self._mean_over_ranks(loss)

    def _test_batch(self, batch: Dict[str, Any], pin_memory: bool = False) -> float:
        """
        Test the model on the given batch.

        Arguments
        ---------
        batch: Dict[str, Any]
            The batch of data.
        pin_memory: bool
            Whether `batch` comes from a DataLoader with pin_memory=True.

        Returns
        -------
        loss_item: float
            The computed loss averaged on all GPUs.
        """
        self.model.eval()
        with torch.no_grad():
            loss = self._compute_loss(batch, pin_memory)

        return self._mean_over_ranks(loss)

    def _predict_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict the model on the given batch.

        Arguments
        ---------
        batch: Dict[str, Any]
            The batch of data.

        Returns
        -------
        prediction: Dict[str, Any]
            The prediction.
            Note that some keys in the dictionary are actually read directly from the batch.
            This is useful especially when we need to keep track of the original data.
            Here is the list of keys in the dictionary:
                - "log_probs": np.ndarray, of shape (batch_size, max_len, token_size)
                - "log_prob_lens": np.ndarray, of shape (batch_size,)
                - "names": List[str], of length batch_size, the utterance ids
                - "spks": List[str], of length batch_size, the speaker ids
                - "texts": List[str], of length batch_size, the original transcriptions
                - "batch_size": int, the batch size of the prediction,
                    which can be read from log_probs.shape[0] easily, but we keep it here for convenience
        """
        self.model.eval()
        if "feats" in batch:
            inputs = batch["feats"].to(self.device)
            input_lens = batch["feats_lens"].to(self.device)
        elif "wavs" in batch:
            inputs = batch["wavs"].to(self.device)
            input_lens = batch["wav_lens"].to(self.device)
        else:
            raise ValueError(
                f"RANK {self.gpu_id}: Expected 'feats' or 'wavs' in batch, got {batch.keys()}"
            )
        names = batch["names"]
        spks = batch["spks"]
        texts = batch["texts"]
        batch_size = batch["batch_size"]
        with torch.inference_mode():
            outputs = self.model(inputs, input_lens)
        log_probs, log_prob_lens = outputs[0], outputs[1]
        if self.blocked_tokens is not None:
            index = self.blocked_tokens.to(log_probs.device)
            log_probs = log_probs.index_fill(-1, index, BLOCKED_LOG_PROB)
        return {
            "log_probs": log_probs.cpu().detach().numpy(),
            "log_prob_lens": log_prob_lens.cpu().detach().numpy(),
            "names": names,
            "spks": spks,
            "texts": texts,
            "batch_size": batch_size,
        }

    def _train_epoch(self):
        """
        Train the model for one epoch.
        """
        # Set the epoch for the sampler or batch sampler
        self.train_sampler.set_epoch(self.epoch)

        num_steps = 0
        loss_value_sum = 0
        if self.gpu_id == 0:
            progress_bar = tqdm(
                total=self.num_samples,
                position=0,
                unit="samples",
                # None, not False: tqdm then disables itself when
                # stderr is not a terminal. In a CI log a bar writes a
                # fresh line per update, which buries the epoch
                # boundaries under thousands of near-identical lines
                # and makes a healthy run indistinguishable from a
                # hung one.
                disable=None,
            )
            progress_bar.set_description(f"Epoch {self.epoch}/{self.max_epochs-1}")
            progress_bar.set_postfix(self.metrics_dict)
            progress_bar.refresh()

        # A fixed-size sampler knows its batch count up front. A dynamic one
        # does not: it forms the batches in `__iter__`, from the durations of
        # the samples this rank was given, so the count is only available once
        # iteration has begun. Reading it before the loop is what broke the
        # first real training run in CI -- the attribute did not exist yet.
        epoch_num_batches = None
        if isinstance(self.train_sampler, DistributedSampler):
            epoch_num_batches = len(self.train_dl.batch_sampler)

        # **Where an epoch's time goes, because the arithmetic did not
        # close.** `tools/profile/train_step_probe.py` puts a training
        # step at 106.6ms on a T4 at this recipe's batch, and 448 of
        # those is 48 seconds against epochs measured at 81 -- so about
        # 40% of an epoch was outside the thing every optimisation so
        # far has aimed at, and nothing measured it. These two counters
        # are the cheapest instrument that closes it: `waiting` is the
        # time the loop sits on the dataloader, which is feature reading
        # and collation not overlapped with compute, and `computing` is
        # the time inside `_train_batch`. A `malloc_trim`, a mid-epoch
        # validation and a checkpoint save all fall outside both and so
        # show up as the remainder.
        #
        # **`perf_counter` and not `monotonic`**, which is a platform fact
        # rather than a preference: Windows's monotonic clock has about
        # 15.6ms of granularity, so an interval shorter than that reads as
        # exactly zero elapsed. That is how this arrived -- `computing`
        # measured 0.0 on `windows-latest` against a toy model whose step
        # is under a millisecond, and positive on every other platform.
        # `perf_counter` is the highest-resolution clock available
        # everywhere, and is what `train_step_probe.py` already used.
        waiting = 0.0
        computing = 0.0
        arrived = time.perf_counter()

        for batch in self.train_dl:
            waiting += time.perf_counter() - arrived
            if epoch_num_batches is None:
                epoch_num_batches = getattr(self.train_sampler, "num_batches", None)
            batch_size = batch["batch_size"]
            started = time.perf_counter()
            loss_value = self._train_batch(batch, pin_memory=self.train_dl.pin_memory)
            computing += time.perf_counter() - started
            num_steps += 1
            if self.gpu_id == 0:
                progress_bar.update(batch_size * self.world_size)
                self.metrics_dict["loss"] = loss_value
                progress_bar.set_postfix(self.metrics_dict)
                loss_value_sum += loss_value
                if self.step % self.log_every_n_steps == 0:
                    wandb.log(
                        {"loss_step": loss_value, "step": self.step}, step=self.step
                    )
                    for opt in self.optimizers:
                        wandb.log(
                            {
                                # `nickname` is attached by run/train.py's
                                # get_opt, so a Trainer built anywhere else
                                # -- a test, a script, a notebook -- used to
                                # crash here rather than anywhere
                                # informative. The class name is a fine
                                # label when nobody has given one.
                                "lr_"
                                + getattr(
                                    opt, "nickname", type(opt).__name__
                                ): opt.param_groups[0]["lr"],
                                "step": self.step,
                            },
                            step=self.step,
                        )

            # Save the model every n epochs, where n can be a float number.
            # self.save_every_n_epochs is None when saving is driven by
            # save_every_n_steps instead, in which case this is skipped.
            # `epoch_num_batches` is None only if the sampler never reported
            # one, in which case there is no epoch length to schedule
            # against and the save is left to save_every_n_steps.
            if (
                self.save_every_n_epochs
                and epoch_num_batches
                and num_steps % math.ceil(epoch_num_batches * self.save_every_n_epochs)
                == 0
                and num_steps != epoch_num_batches
            ):
                valid_loss = self._valid_epoch()
                if self.gpu_id == 0:
                    self._save_checkpoint(valid_loss)
                    wandb.log(
                        {"valid.loss_epoch": valid_loss, "step": self.step},
                        step=self.step,
                    )

            self.step += 1
            if self.max_steps:
                if self.step > self.max_steps:
                    logging.info(
                        f"RANK {self.gpu_id}: Reached maximum number of steps, exiting..."
                    )
                    self._exit()
            if self.save_every_n_steps:
                if self.step % self.save_every_n_steps == 0 and self.gpu_id == 0:
                    valid_loss = self._valid_epoch()
                    self._save_checkpoint(valid_loss)
                    wandb.log(
                        {"valid.loss_epoch": valid_loss, "step": self.step},
                        step=self.step,
                    )

            arrived = time.perf_counter()

        train_loss = loss_value_sum / num_steps
        # Recorded on the instance rather than returned, so the epoch
        # line in `fit` can report it without changing this method's
        # signature -- which `_train_epoch`'s three callers would all
        # have to learn about for a figure only one of them prints.
        self.last_epoch_timing = {
            "waiting": waiting,
            "computing": computing,
            "batches": num_steps,
        }
        if self.gpu_id == 0:
            self.metrics_dict["loss_epoch"] = train_loss
            progress_bar.set_postfix(self.metrics_dict)
            progress_bar.close()
        return train_loss

    def _valid_epoch(self):
        """
        Validate the model for one epoch.

        **The epoch's loss is the mean over utterances, not the mean over
        batches, and the difference is a defect this used to have.**
        `GraphLoss`'s `mean` reduction returns the mean over the batch's
        utterances, so averaging those means over batches weights an
        utterance by the reciprocal of *its batch's* size. That is the
        mean over utterances only while every batch is the same size, and
        the last batch is almost never full: `egs/yesno/asr` validates
        29 utterances at `val_batch_size: 2`, which is fourteen pairs and
        a single, and that single was counted for 1/15 of the epoch where
        it is 1/29 of the data -- double weight on whichever utterance
        happens to fall last.
        Weighting each batch by how many utterances it holds makes the
        number **invariant to `val_batch_size`**, which is what licenses
        validating in batches at all: at the mini-librispeech recipe's
        `val_batch_size: 1` it is arithmetically identical to what this
        did before, so that recipe's recorded curves are unaffected.
        """
        num_utterances = 0
        loss_value_sum = 0.0
        if self.gpu_id == 0:
            valid_progress_bar = tqdm(
                disable=None,
                total=self.num_val_samples,
                desc="Validating",
                position=1,
                unit="samples",
            )

        for batch in self.valid_dl:
            batch_size = batch["batch_size"]
            loss_value = self._valid_batch(batch, pin_memory=self.valid_dl.pin_memory)
            # Weighted by the batch's own utterance count, so the result
            # is the mean over utterances whatever the batching. The
            # rank's own count is the right weight for the same reason
            # the all-reduce in `_valid_batch` is: `DistributedSampler`
            # gives every rank the same number of samples, padding the
            # tail to do so.
            num_utterances += batch_size
            loss_value_sum += loss_value * batch_size
            if self.gpu_id == 0:
                valid_progress_bar.update(batch_size * self.world_size)

        valid_loss = loss_value_sum / max(num_utterances, 1)
        if self.gpu_id == 0:
            self.metrics_dict["val_loss"] = valid_loss
            valid_progress_bar.close()
        return valid_loss

    def _test_epoch(self):
        """
        Test the model for one epoch.
        """
        num_steps = 0
        loss_value_sum = 0
        if self.gpu_id == 0:
            test_progress_bar = tqdm(
                disable=None,
                total=self.num_test_samples,
                desc="Testing",
                position=1,
                unit="samples",
            )

        for batch in self.test_dl:
            batch_size = batch["batch_size"]
            loss_value = self._test_batch(batch)
            num_steps += 1
            loss_value_sum += loss_value
            if self.gpu_id == 0:
                test_progress_bar.update(batch_size * self.world_size)

        test_loss = loss_value_sum / num_steps
        if self.gpu_id == 0:
            self.metrics_dict["test_loss"] = test_loss
            test_progress_bar.set_postfix(self.metrics_dict)
            test_progress_bar.close()
        return test_loss

    def _predict_epoch(self, output_dir) -> None:
        """
        Predict the model for one epoch.

        Arguments
        ---------
        output_dir : str
            The directory to save the predictions.
        """
        if self.gpu_id == 0:
            progress_bar = tqdm(
                disable=None,
                total=self.num_predict_samples,
                desc="Predicting",
                position=0,
                unit="samples",
            )

        if self.world_size > 1:
            predicted = set()
            with open(
                os.path.join(output_dir, "ref.wrd.%d.trn" % (self.gpu_id + 1)), "w"
            ) as y:
                yc = ""
                with WriteHelper(
                    "ark,scp:%s,%s"
                    % (
                        os.path.join(
                            os.getcwd(), output_dir, "output.%d.ark" % (self.gpu_id + 1)
                        ),
                        os.path.join(
                            os.getcwd(), output_dir, "output.%d.scp" % (self.gpu_id + 1)
                        ),
                    )
                ) as writer:
                    for batch in self.predict_dl:
                        prediction = self._predict_batch(batch)
                        if self.gpu_id == 0:
                            progress_bar.update(batch["batch_size"] * self.world_size)
                        log_probs = prediction["log_probs"]
                        log_prob_lens = prediction["log_prob_lens"]
                        names = prediction["names"]
                        spks = prediction["spks"]
                        texts = prediction["texts"]
                        batch_size = prediction["batch_size"]
                        for i in range(batch_size):
                            if names[i] in predicted:
                                continue
                            predicted.add(names[i])
                            log_prob = log_probs[i, : log_prob_lens[i], :]
                            writer(names[i], log_prob)
                            yc += "%s (%s-%s)\n" % (texts[i], spks[i], names[i])

                y.write(yc)
            logging.info(f"RANK {self.gpu_id}: Predicted {len(predicted)} samples")
        else:
            with open(os.path.join(output_dir, "ref.wrd.trn"), "w") as y:
                yc = ""
                with WriteHelper(
                    "ark,scp:%s,%s"
                    % (
                        os.path.join(os.getcwd(), output_dir, "output.ark"),
                        os.path.join(os.getcwd(), output_dir, "output.scp"),
                    )
                ) as writer:
                    for batch in self.predict_dl:
                        prediction = self._predict_batch(batch)
                        if self.gpu_id == 0:
                            progress_bar.update(batch["batch_size"])
                        log_probs = prediction["log_probs"]
                        log_prob_lens = prediction["log_prob_lens"]
                        names = prediction["names"]
                        spks = prediction["spks"]
                        texts = prediction["texts"]
                        batch_size = prediction["batch_size"]
                        for i in range(batch_size):
                            log_prob = log_probs[i, : log_prob_lens[i], :]
                            writer(names[i], log_prob)
                            yc += "%s (%s-%s)\n" % (texts[i], spks[i], names[i])

                y.write(yc)
            logging.info(f"Predicted {self.num_predict_samples} samples")

    def fit(
        self,
        train_dl: DataLoader,
        valid_dl: DataLoader,
        checkpoint: str = None,
        load_weights_only: bool = False,
    ):
        """
        Train the model.

        Arguments
        ---------
        train_dl : DataLoader
            The training DataLoader.
        valid_dl : DataLoader
            The validation DataLoader.
        checkpoint : str
            The path to the checkpoint to load.
        load_weights_only : bool
            Whether to load only the weights of the model.
        """
        self.train_dl = train_dl
        self.valid_dl = valid_dl

        if isinstance(
            self.train_dl.batch_sampler, (DistributedSyncDynamicBatchSampler)
        ):
            self.num_samples = len(self.train_dl.batch_sampler) * self.world_size
            self.train_sampler = self.train_dl.batch_sampler
        elif isinstance(self.train_dl.sampler, DistributedSampler):
            self.num_samples = len(self.train_dl.sampler) * self.world_size
            self.train_sampler = self.train_dl.sampler
        else:
            raise ValueError(
                f"RANK {self.gpu_id}: Unsupported sampler for training. \
                Please make sure that the sampler is in [torch.utils.data.distributed.DistributedSampler, \
                BenNevis.samplers.dynamic.DistributedSyncDynamicBatchSampler]"
            )

        if isinstance(
            self.valid_dl.batch_sampler, (DistributedSyncDynamicBatchSampler)
        ):
            self.num_val_samples = len(self.valid_dl.batch_sampler) * self.world_size
        elif isinstance(self.valid_dl.sampler, DistributedSampler):
            self.num_val_samples = len(self.valid_dl.sampler) * self.world_size
        else:
            raise ValueError(
                f"RANK {self.gpu_id}: Unsupported sampler for validation. \
                Please make sure that the sampler is in [torch.utils.data.distributed.DistributedSampler, \
                BenNevis.samplers.dynamic.DistributedSyncDynamicBatchSampler]"
            )

        self.top_k = []
        self.best_valid_loss = 1e10
        self.ckpt_dir = os.path.join(self.exp_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)

        self._check_validation_sanity()

        self.epoch = 0
        self.step = 0

        if self.gpu_id == 0:
            self.wandb_dir = os.path.join(self.exp_dir)
            os.makedirs(self.wandb_dir, exist_ok=True)
            wandb.init(
                dir=self.wandb_dir,
                project=(
                    "BenNevis-%s-%s"
                    % (
                        os.path.basename(os.path.dirname(os.getcwd())),
                        os.path.basename(os.getcwd()),
                    )
                    if self.config.logger["project"] is None
                    else self.config.logger["project"]
                ),
                name=self.config.logger["name"],
                config=dict(self.config),
            )
            self.metrics_dict = {}

        dist.barrier()

        if checkpoint:
            if load_weights_only:
                self._load_weights(checkpoint)
            else:
                self._load_checkpoint(checkpoint)

        # One reporter for the whole run, not one per epoch: the reading is
        # a difference against the previous epoch, and a fresh reporter has
        # nothing to difference against.
        memory = MemoryReporter()
        if self.gpu_id == 0:
            logging.info(memory.report("before training"))

        while self.epoch < self.max_epochs:
            self.model.train()
            for opt in self.optimizers:
                opt.zero_grad(set_to_none=True)
            train_loss = self._train_epoch()

            self.epoch += 1

            self.model.eval()
            validating = time.perf_counter()
            with torch.no_grad():
                valid_loss = self._valid_epoch()
            validating = time.perf_counter() - validating

            # One line per epoch, which is what a log needs: with the bars
            # disabled there is otherwise nothing between "training started"
            # and "training finished", and with them enabled there is far too
            # much. This is how a reader tells a slow run from a stuck one.
            if self.gpu_id == 0:
                timing = self.last_epoch_timing
                logging.info(
                    f"Epoch {self.epoch}/{self.max_epochs}: "
                    f"train loss {train_loss:.6f}, valid loss {valid_loss:.6f}, "
                    f"step {self.step}"
                )
                # **Beside it rather than in it**, because the loss line
                # is parsed: `tools/kaggle/train.py` selects on "valid
                # loss" and the ledger's curve is read out of it, so
                # widening that line would be a change to a format two
                # things depend on. A second line costs nothing and says
                # where the epoch went -- which the arithmetic could not,
                # 448 steps at 106.6ms being 48 seconds against epochs
                # measured at 81.
                if timing:
                    total = timing["computing"] + timing["waiting"] + validating
                    logging.info(
                        f"Epoch {self.epoch} timing: "
                        f"{timing['computing']:.1f}s computing, "
                        f"{timing['waiting']:.1f}s waiting on data, "
                        f"{validating:.1f}s validating, over "
                        f"{timing['batches']} batches "
                        f"({1000 * timing['computing'] / max(timing['batches'], 1):.0f}"
                        f"ms a step, {100 * timing['waiting'] / max(total, 1e-9):.0f}% "
                        f"of this accounting spent waiting)"
                    )
            # Beside the loss line, because a run that is killed leaves
            # only its log: three mini-librispeech runs were SIGKILLed on a
            # 15.6GiB runner with the trainer at 9.3GiB, and nothing in the
            # log said what was holding it.
            #
            # The trim is the remedy as well as the reading, and the two
            # are separated here on purpose. Nothing in this trainer
            # leaks: run 45554764613 ended epoch 1 at 6030MiB and epoch 2
            # at 6645MiB, and `malloc_trim(0)` took both back to the same
            # 1058MiB, releasing 4972MiB and 5588MiB. Every byte of the
            # growth was free heap glibc had not returned to the kernel,
            # which it will not do of its own accord for a block in a
            # secondary arena -- and a workload that allocates and frees
            # large arrays across threads, as k2's intersection and
            # torch's CPU kernels both do, fills those arenas. So the
            # growth is bounded at one epoch's worth rather than
            # accumulating towards the runner's limit.
            #
            # Every rank trims, not only the one that logs: rank 0 is the
            # only process that reports, and a four-rank run where three
            # of them never gave the heap back would be the same failure
            # with three quarters of the evidence missing.
            if self.gpu_id == 0:
                logging.info(memory.report(f"after epoch {self.epoch}", trim=True))
            else:
                trim_malloc()

            for lrs in self.schedulers:
                # Every other scheduler would read the loss as an epoch.
                if isinstance(lrs, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    lrs.step(valid_loss)
                else:
                    lrs.step()

            if self.gpu_id == 0:
                wandb.log(
                    {
                        "train.loss_epoch": train_loss,
                        "valid.loss_epoch": valid_loss,
                        "epoch": self.epoch,
                        "step": self.step,
                    },
                    step=self.step,
                )

                self._save_checkpoint(valid_loss)
        logging.info(f"RANK {self.gpu_id}: Training finished")
        if self.gpu_id == 0:
            wandb.finish()

    def predict(
        self,
        predict_dl: DataLoader,
        output_dir: str = None,
        checkpoint: str = None,
        blocked_tokens: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Perform prediction on the given DataLoader on each device (GPU).
        There are three files which will be saved in the output_dir:
            - ref.wrd.%d.trn: The reference transcriptions with the pattern
              "text (speaker-name)" for each sample, produced by device %d-1.
            - output.%d.scp: The scp file of the log probabilities for each sample predicted by device %d-1.
            - output.%d.ark: The log probabilities for each sample predicted by device %d-1 in Kaldi's ark format.
        Note that the deivce ids are 0-based but the scp and ark files are 1-based.

        Arguments
        ---------
        predict_dl: DataLoader
            The DataLoader to predict on.
        output_dir: str
            The directory to save the predictions.
        checkpoint: str
            The path to the checkpoint to load.
        blocked_tokens: Optional[torch.Tensor]
            Indices of tokens to write as `BLOCKED_LOG_PROB` whatever the
            model says. See `BenNevis.core.losses.untrained_tokens`.
        """
        self.predict_dl = predict_dl
        self.blocked_tokens = blocked_tokens
        assert isinstance(
            self.predict_dl.sampler, DistributedSampler
        ), f"RANK {self.gpu_id}: Unsupported sampler for prediction. \
            Please make sure that the sampler is torch.utils.data.distributed.DistributedSampler."
        self.num_predict_samples = len(self.predict_dl.sampler) * self.world_size
        if checkpoint:
            logging.info(f"RANK {self.gpu_id}: Loading checkpoint from {checkpoint}")
            self._load_weights(checkpoint)
        else:
            logging.warning(
                f"RANK {self.gpu_id}: No checkpoint is provided. \
                        Using the current model. Please make sure this is intended."
            )
        if self.world_size > 1:
            output_dir = os.path.join(output_dir, "split%d" % self.world_size)
        os.makedirs(output_dir, exist_ok=True)
        self._predict_epoch(output_dir)

    def _check_validation_sanity(self):
        """
        Check the validation set for sanity.
        This is to make sure that everything works as expected.
        """
        check_steps = 2
        if self.gpu_id == 0:
            progress_bar = tqdm(
                disable=None,
                total=check_steps,
                unit="steps",
                position=1,
            )
            progress_bar.set_description("Sanity check on validation set")
        for batch in self.valid_dl:
            _ = self._valid_batch(batch, pin_memory=self.valid_dl.pin_memory)
            check_steps -= 1
            if self.gpu_id == 0:
                progress_bar.update(1)
            if check_steps <= 0:
                if self.gpu_id == 0:
                    progress_bar.close()
                return

    def _exit(self):
        """
        Clean up the distributed environment and stop training.
        """
        if self.gpu_id == 0:
            wandb.finish()
        dist.destroy_process_group()
        raise SystemExit(0)
