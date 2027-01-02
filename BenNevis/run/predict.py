"""
This script is used to conduct prediction given a checkpoint, a dataset, a language directory and an output directory.

Usage:
    torchrun --standalone --nproc_per_node=<ngpu> predict.py <data_dir> <lang_dir> <ckpt_path> <output_dir> [--not_pin_memory] [--batch_size <batch_size>] [--num_workers <num_workers>]

Arguments:
    data_dir: str
        The directory of the dataset to predict on
    lang_dir: str
        The directory of the language directory
    ckpt_path: str
        The path to the checkpoint
    output_dir: str
        The directory to save the predictions.
    --not_pin_memory: bool
        Whether to pin memory when loading data. By default, we pin memory.
    --batch_size: int
        The batch size for the prediction dataloader, by default 4.
    --num_workers: int
        The number of workers for the prediction dataloader, by default 4.
    --device: str
        The device to predict on, such as "cuda", "cuda:1", "mps" or "cpu".
        By default the best available device is detected.
Example:
    torchrun --standalone --nproc_per_node=4 predict.py /path/to/data /path/to/lang /path/to/ckpt /path/to/output --not_pin_memory --batch_size 4 --num_workers 4

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2024
"""

import argparse
import logging
import os
from typing import Optional

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data.distributed import DistributedSampler

from BenNevis.core.dataset import CollateFunc, Dataset
from BenNevis.core.lang import Lang
from BenNevis.core.trainer import Trainer
from BenNevis.utils.misc import dynamic_import
from BenNevis.utils.platform import (
    describe_platform,
    resolve_device,
    resolve_dist_backend,
)


def blocked_tokens(conf, lang_dir: str) -> Optional[torch.Tensor]:
    """
    The tokens an MMI model was never trained on, or None for any other model.

    Arguments
    ---------
    conf: DictConfig
        The checkpoint's configuration.
    lang_dir: str
        The language directory, whose `k2/phone_lm.txt` stands for the
        training machine's.

    Returns
    -------
    Optional[torch.Tensor]
        Indices into the network's output.
    """
    if OmegaConf.select(conf, "loss.kwargs.den_lm") is None:
        return None
    phone_lm = os.path.join(lang_dir, "k2", "phone_lm.txt")
    if not os.path.exists(phone_lm):
        raise FileNotFoundError(
            f"{phone_lm} is missing. The checkpoint was trained with MMI, and "
            "without that file the tokens it was never trained on cannot be "
            "told from the rest. The recipe's stage 3 writes it."
        )
    # Imported here because only an MMI checkpoint needs k2 to predict.
    from BenNevis.core.losses import untrained_tokens

    lang = Lang(lang_dir, load_topo=True)
    blocked = untrained_tokens(lang.topo, phone_lm, lang.num_nn_output)
    logging.info(f"Blocking {len(blocked)} of {lang.num_nn_output} untrained tokens")
    return blocked


def main(args):
    # LOCAL_RANK is the device index within the node; RANK is the global
    # index and only coincides with it on a single node. Selecting a device by
    # global rank picks a nonexistent one on multi-node runs.
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", 0)))
    # Chosen before the process group is initialised, since it determines the
    # backend. NCCL is CUDA-only; gloo is the only option elsewhere.
    device = resolve_device(args.device, local_rank=local_rank)
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=resolve_dist_backend(device))
    gpu_id = dist.get_rank()
    world_size = dist.get_world_size()
    if local_rank == 0:
        logging.info(f"Platform: {describe_platform()}")
        logging.info(f"Predicting on device {device}")

    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=True)
    # The checkpoint stores the configuration as YAML text so that it loads
    # without unpickling arbitrary objects; parse it back here.
    conf = OmegaConf.create(ckpt["CONFIG"])

    predict_ds = Dataset(
        args.data_dir,
        args.lang_dir,
        load_wav=conf.data.load_wav,
        load_feats=conf.data.load_feats,
    )
    collate_fn = CollateFunc(
        load_wav=predict_ds.load_wav,
        load_feats=predict_ds.load_feats,
        ctc_target=predict_ds.ctc_target,
    )
    predict_dl = torch.utils.data.DataLoader(
        predict_ds,
        pin_memory=args.pin_memory,
        shuffle=False,
        batch_size=args.batch_size,
        sampler=DistributedSampler(predict_ds, shuffle=False),
        collate_fn=collate_fn,
        num_workers=args.num_workers,
    )

    model_class = dynamic_import(conf.model.module, conf.model.name)
    model = model_class(
        **conf.model["kwargs"],
    )
    model.to(device)

    trainer = Trainer(
        model,
        device=device,
    )

    trainer.predict(
        predict_dl,
        output_dir=args.output_dir,
        checkpoint=args.ckpt_path,
        blocked_tokens=blocked_tokens(conf, args.lang_dir),
    )

    if world_size > 1:
        dist.barrier()
        if gpu_id == 0:
            logging.info("Merging predictions from multiple GPUs")
            # Was `cat <glob> | awk '!seen[$N]++'`. The deduplication is
            # the same -- first occurrence wins -- but the order is not: a
            # shell glob is lexicographic, so eleven ranks merged as
            # 1, 10, 11, 2, 3 ... Nothing downstream depended on it,
            # because both files are keyed by utterance, but it was wrong.
            from pathlib import Path

            from BenNevis.utils.merge import FIRST_FIELD, merge_unique, rank_sorted

            split = Path(args.output_dir) / f"split{world_size}"
            Path(f"{args.output_dir}/ref.wrd.trn").write_text(
                merge_unique(rank_sorted(split.glob("ref.wrd.*.trn"))),
                encoding="utf-8",
            )
            Path(f"{args.output_dir}/output.scp").write_text(
                merge_unique(rank_sorted(split.glob("output.*.scp")), key=FIRST_FIELD),
                encoding="utf-8",
            )
            with open(f"{args.output_dir}/ref.wrd.trn") as file:
                num_ref = len(file.readlines())
            with open(f"{args.output_dir}/output.scp") as file:
                num_scp = len(file.readlines())
            assert (
                num_ref == num_scp
            ), f"Number of lines in {args.output_dir}/ref.wrd.trn ({num_ref}) and {args.output_dir}/output.scp ({num_scp}) do not match"
            logging.info(f"Finally got {num_ref} samples in ref.wrd.trn and output.scp")

    dist.destroy_process_group()


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s",
        level=logging.INFO,
    )
    parser = argparse.ArgumentParser(
        description="""
            Conduct prediction given a checkpoint, a dataset, a language directory and an output directory.
            Usage:
            torchrun --standalone --nproc_per_node=<ngpu> predict.py <data_dir> <lang_dir> <ckpt_path> <output_dir> [--not_pin_memory] [--batch_size <batch_size>] [--num_workers <num_workers>]

            Example:
            torchrun --standalone --nproc_per_node=4 predict.py /path/to/data /path/to/lang /path/to/ckpt /path/to/output --not_pin_memory --batch_size 4 --num_workers 4
            """
    )
    parser.add_argument(
        "data_dir", type=str, help="The directory of the dataset to predict on"
    )
    parser.add_argument(
        "lang_dir", type=str, help="The directory of the language directory"
    )
    parser.add_argument("ckpt_path", type=str, help="The path to the checkpoint")
    parser.add_argument(
        "output_dir", type=str, help="The directory to save the predictions."
    )
    parser.add_argument(
        "--not_pin_memory",
        action="store_false",
        dest="pin_memory",
        help="Whether to pin memory when loading data",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="The batch size for the prediction dataloader",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="The number of workers for the prediction dataloader",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=(
            "The device to predict on, such as 'cuda', 'cuda:1', 'mps' or "
            "'cpu'. By default the best available device is detected."
        ),
    )
    args = parser.parse_args()

    main(args)
