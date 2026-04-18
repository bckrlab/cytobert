import os
import sys
import argparse
import json
import time
from datetime import timedelta
import matplotlib.pyplot as plt

# Lists to store per-epoch metrics for plotting
train_mse_history: list = []
train_mre_history: list = []
val_mse_history: list = []
val_mre_history: list = []

train_loss_history: list = []
val_loss_history: list = []

train_gen_history: list = []
val_gen_history: list = []

train_mvc_history: list = []
val_mvc_history: list = []

from pathlib import Path
from typing import List, Tuple, Dict, Union, Optional

import scanpy as sc
import numpy as np
import torch
import transformers
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader, BatchSampler, RandomSampler, SequentialSampler
from datasets import Dataset, load_dataset, concatenate_datasets

sys.path.insert(0, "../")
import scgpt as scg
from scgpt.model import TransformerModel
from scgpt.loss import masked_mse_loss, masked_relative_error
from scgpt.tokenizer import GeneVocab, random_mask_value
from scgpt.scbank import DataBank
from scgpt.utils import MainProcessOnly
from scgpt import logger
from tqdm import tqdm

sc.set_figure_params(figsize=(4, 4))
sc.settings.verbosity = "debug"
scg.utils.set_seed(42)

# argparse
parser = argparse.ArgumentParser()
parser.add_argument(
    "-d",
    "--data-source",
    type=str,
    required=True,
    help='The name of the data source (currently support "scvi" datasets), or the path to the data file.',
)
parser.add_argument(
    "-s",
    "--save-dir",
    type=str,
    required=True,
    help="The directory to save the trained model and the results.",
)
parser.add_argument(
    "--load-model",
    type=str,
    default=None,
    help="The directory containing the model and configs to load and continue training.",
)
# settings for data
parser.add_argument(
    "--n-hvg",
    type=int,
    default=None,
    help="The number of highly variable genes to select. If set to 0, will use all genes. Default is None (auto determine).",
)
parser.add_argument(
    "--valid-size-or-ratio",
    type=float,
    default=0.1,
    help="The ratio or size of the validation set. If between 0 and 1, it's a fraction; if >1 (int), it's the count. If 0, no validation split.",
)
parser.add_argument(
    "--grad-accu-steps",
    type=int,
    default=1,
    help="The number of gradient accumulation steps. Default is 1.",
)
# settings for tokenizer
parser.add_argument(
    "--pad-token",
    type=str,
    default="<pad>",
    help="The token to use for padding. Default is <pad>.",
)
parser.add_argument(
    "--input-style",
    type=str,
    choices=["normed_raw", "log1p", "binned"],
    default="binned",
    help="The style of the input data. Default is binned.",
)
parser.add_argument(
    "--input-emb-style",
    type=str,
    choices=["category", "continuous", "scaling"],
    default="category",
    help="The style of the input value embedding. Default is category.",
)
parser.add_argument(
    "--training-tasks",
    type=str,
    default="pcpt",
    choices=["pcpt", "gen", "both"],
    help="The training tasks to use. 'pcpt' for masked value prediction (perception), 'gen' for generative, 'both' for combined. Default is pcpt.",
)
parser.add_argument(
    "--n-bins",
    type=int,
    default=10,
    help="The number of bins to use for the binned input style. Default is 10.",
)
if torch.cuda.is_available():
    parser.add_argument(
        "--local-rank",
        type=int,
        default=-1,
        help="Local rank for distributed training. Provided by launch utility. Default is -1 (single GPU or CPU).",
    )
else:
    parser.add_argument(
        "--local-rank",
        type=int,
        default=-1,
        help="Local rank for distributed training. Ignored on CPU.",
    )
parser.add_argument(
    "--mask-ratio",
    type=float,
    default=0.25,
    help="The proportion of gene expression values to mask for pretraining. Default is 0.25.",
)
parser.add_argument(
    "--trunc-by-sample",
    action="store_true",
    help="Whether to truncate the input by sampling genes (instead of cutting off) if sequence length > max_seq_len. Default is False.",
)
parser.add_argument(
    "--vocab-path",
    type=str,
    help="Path to a gene vocabulary file (JSON or pickle). If not provided, a default vocab will be built or loaded.",
)
# settings for training
parser.add_argument(
    "--batch-size",
    type=int,
    default=32,
    help="The batch size for training. Default is 32.",
)
parser.add_argument(
    "--eval-batch-size",
    type=int,
    default=32,
    help="The batch size for evaluation. Default is 32.",
)
parser.add_argument(
    "--epochs",
    type=int,
    default=10,
    help="The number of epochs for training. Default is 10.",
)
parser.add_argument(
    "--lr",
    type=float,
    default=1e-3,
    help="The learning rate for training. Default is 1e-3.",
)
parser.add_argument(
    "--scheduler-interval",
    type=int,
    default=100,
    help="The interval (in iterations) for updating the learning rate when no warmup is used. Default is 100.",
)
parser.add_argument(
    "--scheduler-factor",
    type=float,
    default=0.99,
    help="The factor for multiplicative learning rate decay (if no warmup). Default is 0.99.",
)
parser.add_argument(
    "--warmup-ratio-or-step",
    type=float,
    default=0.1,
    help="Warmup steps ratio or absolute number. If <1, treated as fraction of total steps; if >=1, treated as fixed step count. Default is 0.1.",
)
parser.add_argument(
    "--no-cls",
    action="store_true",
    help="If set, do NOT use the classification (CLS) loss. (Fine-tuning tasks will be disabled during pretraining.)",
)
parser.add_argument(
    "--no-cce",
    action="store_true",
    help="If set, do NOT use the contrastive cell embedding objective.",
)
parser.add_argument(
    "--fp16",
    action="store_true",
    help="Whether to train with automatic mixed precision (fp16). Default is False.",
)
parser.add_argument(
    "--fast-transformer",
    type=bool,
    default=True,
    help="Whether to use the fast Transformer implementation (requires flash-attn). Default is True.",
)
# settings for model architecture
parser.add_argument(
    "--nlayers",
    type=int,
    default=4,
    help="The number of Transformer encoder layers. Default is 4.",
)
parser.add_argument(
    "--nheads",
    type=int,
    default=4,
    help="The number of attention heads per Transformer layer. Default is 4.",
)
parser.add_argument(
    "--embsize",
    type=int,
    default=64,
    help="The embedding dimension (d_model) for the Transformer. Default is 64.",
)
parser.add_argument(
    "--d-hid",
    type=int,
    default=64,
    help="The hidden dimension (feedforward layer size) in the Transformer. Default is 64.",
)
parser.add_argument(
    "--dropout",
    type=float,
    default=0.2,
    help="The dropout rate. Default is 0.2.",
)
parser.add_argument(
    "--n-layers-cls",
    type=int,
    default=3,
    help="The number of layers for the classification head, including the output layer. Default is 3.",
)
# settings for logging and checkpoints
parser.add_argument(
    "--log-interval",
    type=int,
    default=100,
    help="How many iterations between logging training status. Default is 100.",
)
parser.add_argument(
    "--save-interval",
    type=int,
    default=1000,
    help="How many iterations between saving model checkpoints. Default is 1000.",
)
parser.add_argument(
    "--value-transform",
    type=str,
    default="none",
    choices=["none", "arcsinh"],
    help="Transformation applied to expression values before tokenization. 'arcsinh' for cytometry data. Default is none.",
)
parser.add_argument(
    "--arcsinh-cofactor",
    type=float,
    default=5.0,
    help="Cofactor used for arcsinh transformation (if value-transform=arcsinh). Default is 5.0.",
)

args = parser.parse_args()

# Validate settings
assert args.input_style in ["normed_raw", "log1p", "binned"]
assert args.input_emb_style in ["category", "continuous", "scaling"]
if args.input_style == "binned":
    if args.input_emb_style == "scaling":
        raise ValueError("input_emb_style 'scaling' is not supported for binned input.")
elif args.input_style in ["log1p", "normed_raw"]:
    if args.input_emb_style == "category":
        raise ValueError("input_emb_style 'category' is not supported for non-binned input.")

# Determine mask and pad values for expression tokens based on embedding style
if args.input_emb_style == "category":
    args.mask_value = args.n_bins + 1
    args.pad_value = args.n_bins
    n_input_bins = args.n_bins + 2
else:
    args.mask_value = -1
    args.pad_value = -2
    n_input_bins = args.n_bins

if args.training_tasks in ["gen", "both"]:
    args.mask_ratio = [0.25, 0.50, 0.75]

print(args)

special_tokens = [args.pad_token, "<cls>", "<eoc>"]
USE_CLS = False
USE_CCE = False
MVC = False
USE_GENERATIVE_TRAINING = True if args.training_tasks in ["gen", "both"] else False

IS_DATA_PARALLEL = args.local_rank != -1
if IS_DATA_PARALLEL:
    # Setup for distributed training if needed
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.local_rank)
    torch.distributed.init_process_group(
        backend="nccl",
        rank=args.local_rank,
        timeout=timedelta(hours=10),
    )
    device = torch.device("cuda:0")
    n_gpu = torch.cuda.device_count()
    world_size = torch.distributed.get_world_size()
    logger.info(
        f"device: {device} in world size {world_size}, "
        f"visible gpu(s): {os.environ['CUDA_VISIBLE_DEVICES']}/{n_gpu}"
    )
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

save_dir = Path(args.save_dir)
if args.local_rank in [0, -1]:
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    os.system(
        f"git diff > {str(save_dir / ('git_diff_' + scg.utils.get_git_commit() + '.diff'))}"
    )
if IS_DATA_PARALLEL:
    torch.distributed.barrier()

scg.utils.add_file_handler(logger, save_dir / "run.log")
logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")
logger.info(f"Current git commit: {scg.utils.get_git_commit()}")

writer = SummaryWriter(log_dir=save_dir / "tensorboard")
if IS_DATA_PARALLEL:
    writer = MainProcessOnly(writer)

# Load and prepare data
def _map_append_cls(dataset: Dataset) -> Dataset:
    logger.info(f"Rank {args.local_rank}: Appending <cls> to each sequence")
    dataset = dataset.map(
        lambda example: {
            "genes": [vocab["<cls>"]] + example["genes"],
            "expressions": [args.pad_value] + example["expressions"],
        },
        num_proc=min(len(os.sched_getaffinity(0)), 8),
    )
    return dataset

# Load dataset
if args.data_source.endswith("human"):
    TISSUE_LIST = [
        "heart", "blood", "brain", "lung", "kidney", "intestine", "pancreas", "others"
    ]
    root_data_source = Path(args.data_source).parent
    raw_dataset_list = []
    vocab = GeneVocab.from_file(Path(args.vocab_path))
    for tissue in TISSUE_LIST:
        tissue_data_path = root_data_source / tissue
        cls_prefix_datatable = tissue_data_path / "all_counts" / "cls_prefix_data.parquet"
        cache_dir = tissue_data_path / "cache"
        tissue_dataset = load_dataset(
            "parquet",
            data_files=str(cls_prefix_datatable),
            split="train",
            cache_dir=str(cache_dir),
        )
        logger.info(f"Loaded {len(tissue_dataset)} cells from {cls_prefix_datatable}")
        raw_dataset_list.append(tissue_dataset)
    logger.info("Merging tissue datasets...")
    raw_dataset = concatenate_datasets(raw_dataset_list)
    if args.value_transform == "arcsinh":
        logger.info(f"Applying arcsinh transform with cofactor={args.arcsinh_cofactor}")
        raw_dataset = raw_dataset.map(
            lambda ex: {
                "expressions": np.arcsinh(np.array(ex["expressions"], dtype=np.float32) / args.arcsinh_cofactor).tolist()
            },
            num_proc=min(len(os.sched_getaffinity(0)), 8),
        )
        if args.local_rank in [0, -1]:
            x = np.asarray(raw_dataset[0]["expressions"], dtype=np.float32)
            logger.info(f"Post-transform stats: min={x.min():.3f}, max={x.max():.3f}")
    for s in special_tokens:
        if s not in vocab:
            vocab.append_token(s)
elif Path(args.data_source).is_dir() and args.data_source.endswith(".scb"):
    db = DataBank.from_path(args.data_source)
    raw_dataset = db.main_data.data
    if args.value_transform == "arcsinh":
        logger.info(f"Applying arcsinh transform with cofactor={args.arcsinh_cofactor}")
        raw_dataset = raw_dataset.map(
            lambda ex: {
                "expressions": np.arcsinh(np.array(ex["expressions"], dtype=np.float32) / args.arcsinh_cofactor).tolist()
            },
            num_proc=min(len(os.sched_getaffinity(0)), 8),
        )
        if args.local_rank in [0, -1]:
            x = np.asarray(raw_dataset[0]["expressions"], dtype=np.float32)
            logger.info(f"Post-transform stats: min={x.min():.3f}, max={x.max():.3f}")
    vocab = GeneVocab.from_file(Path(args.vocab_path)) if args.vocab_path else db.gene_vocab
    for s in special_tokens:
        if s not in vocab:
            vocab.append_token(s)
else:
    # If data_source is a single file path (like .h5ad), handle appropriately
    raise ValueError(f"Unrecognized data source: {args.data_source}")

# Optionally append <cls> token at start of each sequence (if not already included in data)
if args.input_style == "binned":
    raw_dataset = _map_append_cls(raw_dataset)

raw_dataset = raw_dataset.with_format("torch")

raw_dataset = raw_dataset.train_test_split(
    test_size=args.valid_size_or_ratio, shuffle=True
)
train_dataset = raw_dataset["train"]
valid_dataset = raw_dataset["test"]
logger.info(f"Number of training cells: {len(train_dataset)}")
logger.info(f"Number of validation cells: {len(valid_dataset)}")

# Data collator for dynamic padding and masking
collator = scg.DataCollator(
    do_padding=True if args.max_seq_len is not None else False,
    pad_token_id=vocab[args.pad_token],
    pad_value=args.pad_value,
    do_mlm=True,
    do_binning=True if args.input_style == "binned" else False,
    mlm_probability=args.mask_ratio,
    mask_value=args.mask_value,
    max_length=args.max_seq_len,
    sampling=args.trunc_by_sample,
    data_style=args.training_tasks,
)

train_sampler = DistributedSampler(train_dataset) if IS_DATA_PARALLEL else RandomSampler(train_dataset)
train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    sampler=train_sampler,
    collate_fn=collator,
    drop_last=False,
    num_workers=min(len(os.sched_getaffinity(0)), args.batch_size),
    pin_memory=True,
    prefetch_factor=4,
)
valid_sampler = DistributedSampler(valid_dataset, shuffle=False) if IS_DATA_PARALLEL else SequentialSampler(valid_dataset)
valid_loader = DataLoader(
    valid_dataset,
    batch_size=args.eval_batch_size,
    sampler=valid_sampler,
    collate_fn=collator,
    drop_last=False,
    num_workers=min(len(os.sched_getaffinity(0)), args.eval_batch_size),
    pin_memory=True,
)

# Build the Transformer model
ntokens = len(vocab)  # size of gene vocabulary
try:
    padding_idx = vocab[args.pad_token]
except Exception:
    padding_idx = None

model = TransformerModel(
    ntokens,
    d_model=args.embsize,
    nhead=args.nheads,
    d_hid=args.d_hid,
    nlayers=args.nlayers,
    nlayers_cls=args.n_layers_cls,
    n_cls=1,  # No classification head during pretraining
    padding_idx=padding_idx,
    dropout=args.dropout,
    pad_token=args.pad_token,
    pad_value=args.pad_value,
    do_mvc=MVC,
    do_dab=False,
    use_batch_labels=False,
    input_emb_style=args.input_emb_style,
    n_input_bins=n_input_bins,
    use_generative_training=USE_GENERATIVE_TRAINING,
    use_fast_transformer=args.fast_transformer,
    fast_transformer_backend="flash",
)
if args.load_model is not None:
    model_file = Path(args.load_model) / "pytorch_model.bin"
    try:
        model.load_state_dict(torch.load(model_file, map_location=device))
    except Exception:
        from collections import OrderedDict
        params = OrderedDict()
        for key, value in torch.load(model_file, map_location=device).items():
            params[key.replace("module.", "")] = value
        model.load_state_dict(params)
model.to(device)
logger.info(model)
if IS_DATA_PARALLEL:
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[device] if device.type == "cuda" else None,
        output_device=device if device.type == "cuda" else None,
        find_unused_parameters=False,
    )

criterion = masked_mse_loss
criterion_cls = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

# Setup LR scheduler
if args.warmup_ratio_or_step > 0:
    total_num_batches = len(train_loader) * args.epochs
    warmup_steps = (
        int(total_num_batches * args.warmup_ratio_or_step)
        if args.warmup_ratio_or_step < 1
        else int(args.warmup_ratio_or_step)
    )
    scheduler = transformers.get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_num_batches,
        last_epoch=-1,
    )
else:
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, args.scheduler_interval, gamma=args.scheduler_factor
    )

scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

def train(model: nn.Module, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
    """
    Train the model for one epoch.
    Returns a dictionary of average training metrics for the epoch.
    """
    model.train()
    total_loss = total_mse = total_cls = total_gen = total_mvc = 0.0
    total_error = 0.0
    sum_mse_epoch = sum_mre_epoch = sum_loss_epoch = sum_gen_epoch = sum_mvc_epoch = 0.0
    log_interval = args.log_interval
    start_time = time.time()

    num_batches = len(train_loader)
    for batch, data_dict in enumerate(train_loader):
        loss_mvc = torch.tensor(0.0, device=device)
        loss_gen = torch.tensor(0.0, device=device)
        loss_cls = torch.tensor(0.0, device=device)
        global_iter = epoch * num_batches + batch

        data_dict = {k: v.to(device) for k, v in data_dict.items()}
        if USE_GENERATIVE_TRAINING:
            pcpt_gene = data_dict["pcpt_gene"]
            pcpt_expr = data_dict["pcpt_expr"]
            pcpt_key_padding_mask = pcpt_gene.eq(vocab[args.pad_token])
            gen_gene = data_dict["gen_gene"]
            gen_expr_target = target_values = data_dict["gen_expr_target"]
            gen_key_padding_mask = gen_gene.eq(vocab[args.pad_token])
        else:
            input_gene_ids = data_dict["gene"]
            input_values = data_dict["masked_expr"]
            target_values = data_dict["expr"]
            src_key_padding_mask = input_gene_ids.eq(vocab[args.pad_token])

        with torch.cuda.amp.autocast(enabled=args.fp16):
            if USE_GENERATIVE_TRAINING:
                output_dict = model(
                    pcpt_gene,
                    pcpt_expr,
                    pcpt_key_padding_mask,
                    gen_gene,
                    gen_key_padding_mask,
                    CLS=USE_CLS,
                    CCE=USE_CCE,
                    MVC=MVC,
                    generative_training=True,
                )
                gen_expr_preds = output_values = output_dict["gen_preds"]

                positions_to_match = ~gen_key_padding_mask
                loss = loss_mse = criterion(gen_expr_preds, gen_expr_target, positions_to_match)
                writer.add_scalar("train/mse", loss_mse, global_iter)

                if MVC:
                    loss_mvc = criterion(output_dict["mvc_output"][:, pcpt_gene.shape[1] :],
                                          gen_expr_target, positions_to_match)
                    loss = loss + loss_mvc
                    writer.add_scalar("train/mvc", loss_mvc, global_iter)
                    sum_mvc_epoch += loss_mvc.item()
            else:
                output_dict = model(
                    input_gene_ids,
                    input_values,
                    src_key_padding_mask=src_key_padding_mask,
                    CLS=USE_CLS,
                    CCE=USE_CCE,
                    MVC=MVC,
                    generative_training=False,
                )
                output_values = output_dict["mlm_output"]

                positions_to_match = input_values.eq(args.mask_value)  # masked positions
                loss = loss_mse = criterion(output_values, target_values, positions_to_match)
                writer.add_scalar("train/mse", loss_mse, global_iter)

                if USE_CLS:
                    target_labels = data_dict["celltypes"]
                    loss_cls = criterion_cls(output_dict["cls_output"], target_labels)
                    loss = loss + loss_cls
                    writer.add_scalar("train/cls", loss_cls, global_iter)
                if USE_CCE:
                    loss_cce = 10 * output_dict["loss_cce"]
                    loss = loss + loss_cce
                    writer.add_scalar("train/cce", loss_cce, global_iter)
                if MVC:
                    loss_mvc = criterion(output_dict["mvc_output"], target_values, positions_to_match)
                    loss = loss + loss_mvc
                    writer.add_scalar("train/mvc", loss_mvc, global_iter)
                sum_mvc_epoch += loss_mvc.item()
            writer.add_scalar("train/loss", loss, global_iter)

            if USE_GENERATIVE_TRAINING and global_iter > 1000:
                previous_cell_embs = output_dict["cell_emb"].detach()
                preds = model(
                    pcpt_gene,
                    pcpt_expr,
                    pcpt_key_padding_mask,
                    gen_gene,
                    gen_key_padding_mask,
                    CLS=False,
                    MVC=MVC,
                    input_cell_emb=previous_cell_embs,
                    generative_training=True,
                )["gen_preds"]
                loss_gen = criterion(preds, gen_expr_target, positions_to_match)
                loss = loss + loss_gen
                writer.add_scalar("train/gen", loss_gen, global_iter)
                writer.add_scalar("train/mvc", loss_mvc, global_iter)

        if args.grad_accu_steps > 1:
            loss = loss / args.grad_accu_steps
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if args.grad_accu_steps > 1:
            if batch % args.grad_accu_steps == 0 or batch == num_batches - 1:
                scheduler.step()
                optimizer.zero_grad()
        else:
            scheduler.step()
            optimizer.zero_grad()

        with torch.no_grad():
            mre = masked_relative_error(output_values, target_values, positions_to_match)
            writer.add_scalar("train/mre", mre, global_iter)

        # accumulate metrics
        sum_loss_epoch += loss.item()
        sum_mse_epoch += loss_mse.item()
        sum_mre_epoch += mre.item()
        if 'loss_gen' in locals():
            sum_gen_epoch += loss_gen.item()

        total_loss += loss.item()
        total_mse += loss_mse.item()
        total_cls += loss_cls.item() if USE_CLS else 0.0
        total_gen += loss_gen.item() if 'loss_gen' in locals() else 0.0
        total_mvc += loss_mvc.item() if MVC else 0.0
        total_error += mre.item()

        if batch % log_interval == 0 and batch > 0:
            elapsed = time.time() - start_time
            avg_loss = sum_loss_epoch / (batch + 1)
            avg_mse = sum_mse_epoch / (batch + 1)
            avg_mre = sum_mre_epoch / (batch + 1)
            logger.info(
                f"| epoch {epoch:3d} | {batch:5d}/{num_batches:5d} batches "
                f"| ms/batch {elapsed * 1000 / log_interval:.2f} | "
                f"loss {avg_loss:.4f} | mse {avg_mse:.4f} | mre {avg_mre:.4f}"
            )
            start_time = time.time()

    # Epoch-end averages
    epoch_metrics = {
        "loss": sum_loss_epoch / num_batches,
        "mse": sum_mse_epoch / num_batches,
        "mre": sum_mre_epoch / num_batches,
        "gen": sum_gen_epoch / num_batches if USE_GENERATIVE_TRAINING else 0.0,
        "mvc": sum_mvc_epoch / num_batches if MVC else 0.0,
    }
    return epoch_metrics

def evaluate(model: nn.Module, valid_loader: DataLoader) -> Dict[str, float]:
    """
    Evaluate the model on the validation set.
    Returns a dictionary of average validation metrics.
    """
    model.eval()
    total_loss = total_mse = total_mre = total_cls = total_gen = total_mvc = 0.0
    num_batches = len(valid_loader)
    with torch.no_grad():
        for data_dict in valid_loader:
            data_dict = {k: v.to(device) for k, v in data_dict.items()}
            if USE_GENERATIVE_TRAINING:
                pcpt_gene = data_dict["pcpt_gene"]
                pcpt_expr = data_dict["pcpt_expr"]
                pcpt_key_padding_mask = pcpt_gene.eq(vocab[args.pad_token])
                gen_gene = data_dict["gen_gene"]
                gen_expr_target = target_values = data_dict["gen_expr_target"]
                gen_key_padding_mask = gen_gene.eq(vocab[args.pad_token])
                output_dict = model(
                    pcpt_gene,
                    pcpt_expr,
                    pcpt_key_padding_mask,
                    gen_gene,
                    gen_key_padding_mask,
                    CLS=False,
                    CCE=False,
                    MVC=False,
                    generative_training=True,
                )
                gen_expr_preds = output_dict["gen_preds"]
                positions_to_match = ~gen_key_padding_mask
                loss_mse = masked_mse_loss(gen_expr_preds, gen_expr_target, positions_to_match)
                mre = masked_relative_error(gen_expr_preds, gen_expr_target, positions_to_match)
            else:
                input_gene_ids = data_dict["gene"]
                input_values = data_dict["masked_expr"]
                target_values = data_dict["expr"]
                src_key_padding_mask = input_gene_ids.eq(vocab[args.pad_token])
                output_dict = model(
                    input_gene_ids,
                    input_values,
                    src_key_padding_mask=src_key_padding_mask,
                    CLS=False,
                    CCE=False,
                    MVC=False,
                    generative_training=False,
                )
                output_values = output_dict["mlm_output"]
                positions_to_match = input_values.eq(args.mask_value)
                loss_mse = masked_mse_loss(output_values, target_values, positions_to_match)
                mre = masked_relative_error(output_values, target_values, positions_to_match)
            total_mse += loss_mse.item()
            total_mre += mre.item()
            total_loss += loss_mse.item()  # In pretraining, overall loss equals MSE (no other losses used)

    avg_loss = total_loss / num_batches
    avg_mse = total_mse / num_batches
    avg_mre = total_mre / num_batches
    metrics = {"loss": avg_loss, "mse": avg_mse, "mre": avg_mre}
    return metrics

# Main training loop
best_val_loss = float("inf")
for epoch in range(1, args.epochs + 1):
    train_metrics = train(model, train_loader, epoch)
    val_metrics = evaluate(model, valid_loader)
    logger.info(
        f"End of epoch {epoch:3d} | Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f} "
        f"| Val MSE: {val_metrics['mse']:.4f}, Val MRE: {val_metrics['mre']:.4f}"
    )

    # Save the best model
    if val_metrics["loss"] < best_val_loss and args.local_rank in [0, -1]:
        best_val_loss = val_metrics["loss"]
        model_path = save_dir / "pytorch_model.bin"
        torch.save(model.module.state_dict() if IS_DATA_PARALLEL else model.state_dict(), model_path)
        logger.info(f"Saved best model to {model_path}")

    # Logging to TensorBoard
    writer.add_scalar("val/loss", val_metrics["loss"], epoch)
    writer.add_scalar("val/mse", val_metrics["mse"], epoch)
    writer.add_scalar("val/mre", val_metrics["mre"], epoch)

logger.info("Training complete.")
