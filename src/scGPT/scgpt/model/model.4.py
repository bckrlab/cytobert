import gc
import math
from typing import Dict, Mapping, Optional, Tuple, Any, Union
import warnings

import torch
import numpy as np
from torch import nn, Tensor
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.distributions import Bernoulli
from tqdm import trange

try:
    from flash_attn.flash_attention import FlashMHA
    from .flash_layers import FlashscGPTLayer, FlashscGPTGenerator
except ImportError:
    import warnings
    warnings.warn("flash_attn is not installed")

from .dsbn import DomainSpecificBatchNorm1d
from .grad_reverse import grad_reverse

class TransformerModel(nn.Module):
    def __init__(
        self,
        ntoken: int,
        d_model: int,
        nhead: int,
        d_hid: int,
        nlayers: int,
        nlayers_cls: int = 3,
        n_cls: int = 1,
        padding_idx: Any = None,
        dropout: float = 0.5,
        pad_token: str = "<pad>",
        pad_value: int = 0,
        do_mvc: bool = False,
        do_dab: bool = False,
        use_batch_labels: bool = False,
        num_batch_labels: Optional[int] = None,
        domain_spec_batchnorm: Union[bool, str] = False,
        input_emb_style: str = "category",
        n_input_bins: Optional[int] = None,
        cell_emb_style: str = "cls",
        mvc_decoder_style: str = "inner product",
        ecs_threshold: float = 0.3,
        explicit_zero_prob: bool = False,
        use_generative_training: bool = False,
        use_fast_transformer: bool = False,
        fast_transformer_backend: str = "flash",
        pre_norm: bool = False,
        use_sim_decoder: bool = False,
    ):
        super().__init__()
        self.model_type = "Transformer"
        self.d_model = d_model
        self.do_dab = do_dab
        self.ecs_threshold = ecs_threshold
        self.use_batch_labels = use_batch_labels
        self.domain_spec_batchnorm = domain_spec_batchnorm
        self.input_emb_style = input_emb_style
        self.cell_emb_style = cell_emb_style
        self.explicit_zero_prob = explicit_zero_prob
        self.norm_scheme = "pre" if pre_norm else "post"
        if self.input_emb_style not in ["category", "continuous", "scaling"]:
            raise ValueError(
                f"input_emb_style should be one of category, continuous, scaling, "
                f"got {input_emb_style}"
            )
        if cell_emb_style not in ["cls", "avg-pool", "w-pool"]:
            raise ValueError(f"Unknown cell_emb_style: {cell_emb_style}")

        # TODO: add dropout in the GeneEncoder
        self.encoder = GeneEncoder(ntoken, d_model, padding_idx=padding_idx)
        self.flag_encoder = nn.Embedding(2, d_model)

        # Value Encoder
        if input_emb_style == "continuous":
            self.value_encoder = ContinuousValueEncoder(d_model, dropout)
        elif input_emb_style == "category":
            assert n_input_bins > 0
            self.value_encoder = CategoryValueEncoder(
                n_input_bins, d_model, padding_idx=pad_value
            )
        else:
            self.value_encoder = nn.Identity()  # identity (for "scaling" style)

        # Batch Encoder (for batch labels, if used)
        if use_batch_labels:
            self.batch_encoder = BatchLabelEncoder(num_batch_labels, d_model)

        if domain_spec_batchnorm:
            use_affine = True if domain_spec_batchnorm == "do_affine" else False
            print(f"Use domain specific batchnorm with affine={use_affine}")
            self.dsbn = DomainSpecificBatchNorm1d(
                d_model, num_batch_labels, eps=6.1e-5, affine=use_affine
            )
        # else:
        #     print("Using simple batchnorm instead of domain specific batchnorm")
        #     self.bn = nn.BatchNorm1d(d_model, eps=6.1e-5)

        if use_generative_training:
            encoder_layers = FlashscGPTLayer(
                d_model,
                nhead,
                d_hid,
                dropout,
                batch_first=True,
                norm_scheme=self.norm_scheme,
            )
            self.transformer_encoder = FlashscGPTGenerator(encoder_layers, nlayers)
        elif use_fast_transformer:
            if fast_transformer_backend == "linear":
                self.transformer_encoder = FastTransformerEncoderWrapper(
                    d_model, nhead, d_hid, nlayers, dropout
                )
            elif fast_transformer_backend == "flash":
                encoder_layers = FlashTransformerEncoderLayer(
                    d_model,
                    nhead,
                    d_hid,
                    dropout,
                    batch_first=True,
                    norm_scheme=self.norm_scheme,
                )
                self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        else:
            encoder_layers = TransformerEncoderLayer(
                d_model, nhead, d_hid, dropout, batch_first=True
            )
            self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)

        self.decoder = ExprDecoder(
            d_model,
            explicit_zero_prob=explicit_zero_prob,
            use_batch_labels=use_batch_labels,
        )

        # if n_cls > 1:
        #     if use_sim_decoder:
        #         self.cls_decoder = SimDecoder(d_model, n_cls, nlayers=nlayers_cls)
        #     else:
        #         self.cls_decoder = ClsDecoder(d_model, n_cls, nlayers=nlayers_cls)

        # if do_mvc:
        #     self.mvc_decoder = MVCDecoder(
        #         d_model,
        #         arch_style=mvc_decoder_style,
        #         explicit_zero_prob=explicit_zero_prob,
        #         use_batch_labels=use_batch_labels,
        #     )

        if do_dab:
            self.grad_reverse_discriminator = AdversarialDiscriminator(
                d_model,
                n_cls=num_batch_labels,
                reverse_grad=True,
            )

        # self.sim = Similarity(temp=0.5)  # TODO: auto set temp
        # self.criterion_cce = nn.CrossEntropyLoss()

        self.init_weights()

    def init_weights(self) -> None:
        initrange = 0.1
        # TODO: check if this initialization is helpful and shall we apply to all?
        self.encoder.embedding.weight.data.uniform_(-initrange, initrange)

    def _encode(
        self,
        src: Tensor,
        values: Tensor,
        src_key_padding_mask: Tensor,
        batch_labels: Optional[Tensor] = None,  # (batch,)
    ) -> Tensor:
        """
        Encode the input gene tokens and value tokens through the Transformer encoder.

        Args:
            src: Tensor of gene token IDs (batch_size, seq_len)
            values: Tensor of corresponding expression values or value tokens (batch_size, seq_len)
            src_key_padding_mask: Boolean mask for padded positions (batch_size, seq_len)
            batch_labels: Optional Tensor of batch labels for domain-specific batch norm.

        Returns:
            Tensor of shape (batch_size, seq_len, d_model) representing encoded token embeddings.
        """
        # Gene token embeddings
        gene_emb = self.encoder(src)  # (batch, seq_len, d_model)
        # Value embeddings (continuous or categorical)
        value_emb = self.value_encoder(values)  # (batch, seq_len, d_model) or (batch, seq_len) if Identity
        # Sum gene and value embeddings
        x = gene_emb + value_emb

        # If using batch-specific batch normalization
        if self.domain_spec_batchnorm:
            # Separate the cell embedding (e.g., CLS token at index 0) from gene embeddings if needed
            if self.cell_emb_style == "cls":
                # Apply DSBN only to gene embeddings (exclude first token)
                cls_token = x[:, 0:1, :]
                gene_tokens = x[:, 1:, :]
                gene_tokens = gene_tokens.permute(0, 2, 1)  # (batch, d_model, seq_len-1)
                gene_tokens = self.dsbn(gene_tokens, batch_labels)
                gene_tokens = gene_tokens.permute(0, 2, 1)
                x = torch.cat([cls_token, gene_tokens], dim=1)
            else:
                x = x.permute(0, 2, 1)
                x = self.dsbn(x, batch_labels)
                x = x.permute(0, 1, 2)

        # Pass through Transformer encoder
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        return x  # (batch, seq_len, d_model)

    def forward(
        self,
        *args,
        **kwargs,
    ) -> Mapping[str, Tensor]:
        """
        Wrapper to call either generative_forward or perceptual_forward, depending
        on the value of the "generative_training" kwarg.
        """
        if "generative_training" not in kwargs:
            warnings.warn(
                "generative_training kwarg is required but not provided! "
                "Using False and calling perceptual_forward instead"
            )
            return self.perceptual_forward(*args, **kwargs)

        # get the generative training flag and pop it out
        do_generative_training = kwargs.pop("generative_training")
        if do_generative_training:
            return self.generative_forward(*args, **kwargs)
        else:
            return self.perceptual_forward(*args, **kwargs)

    def generative_forward(
        self,
        pcpt_genes: Tensor,
        pcpt_values: Tensor,
        pcpt_key_padding_mask: Tensor,
        gen_genes: Tensor,
        gen_key_padding_mask: Tensor,
        batch_labels: Optional[Tensor] = None,
        CLS: bool = False,
        CCE: bool = False,
        MVC: bool = False,
        ECS: bool = False,
        do_sample: bool = False,
        input_cell_emb: Optional[Tensor] = None,
    ) -> Mapping[str, Tensor]:
        """
        Args:
            pcpt_genes (Tensor): token ids of the perceptual part, shape [batch_size, seq_len]
            pcpt_values (Tensor): token values of the perceptual part, shape [batch_size, seq_len]
            pcpt_key_padding_mask (Tensor): mask for pcpt_genes, shape [batch_size, seq_len]
            gen_genes (Tensor): token ids of the generative part, shape [batch_size, seq_len]
            gen_key_padding_mask (Tensor): mask for gen_genes, shape [batch_size, seq_len]
            batch_labels (Tensor): batch labels, shape [batch_size]
            do_sample (bool): whether to do sampling from Bernoulli for generated zero predictions.
            input_cell_emb (Tensor): cell embeddings from a previous forward pass (for sequential generation).
        Returns:
            Mapping[str, Tensor]:
                - pcpt_preds: predicted expression values for perceptual part (batch, seq_len_pcpt)
                - gen_preds: predicted expression values for generative part (batch, seq_len_gen)
                - (optional) zero_probs: probabilities of zero expression if explicit_zero_prob True
                - (optional) other fields from _extend_output (CLS, MVC, etc.)
        """

        pcpt_output, gen_output = self.transformer_generate(
            pcpt_genes,
            pcpt_values,
            pcpt_key_padding_mask,
            gen_genes,
            gen_key_padding_mask,
            batch_labels,
            input_cell_emb=input_cell_emb,
        )
        if gen_output is None:
            transformer_output = pcpt_output
        else:
            transformer_output = torch.cat([pcpt_output, gen_output], dim=1)
        if self.use_batch_labels:
            batch_emb = self.batch_encoder(batch_labels)

        output = {}
        decoder_output = self.decoder(
            transformer_output
            if not self.use_batch_labels
            else torch.cat(
                [
                    transformer_output,
                    batch_emb.unsqueeze(1).repeat(1, transformer_output.shape[1], 1),
                ],
                dim=2,
            ),
        )
        if self.explicit_zero_prob and do_sample:
            bernoulli = Bernoulli(probs=decoder_output["zero_probs"])
            full_preds = bernoulli.sample() * decoder_output["pred"]
            output["pcpt_preds"] = full_preds[:, : pcpt_genes.shape[1]]
            output["gen_preds"] = full_preds[:, pcpt_genes.shape[1] :]
        else:
            full_preds = decoder_output["pred"]  # (batch, seq_len)
            output["pcpt_preds"] = full_preds[:, : pcpt_genes.shape[1]]
            output["gen_preds"] = full_preds[:, pcpt_genes.shape[1] :]
        if self.explicit_zero_prob:
            output["zero_probs"] = decoder_output["zero_probs"]

        output = self._extend_output(
            output,
            transformer_output,
            batch_emb=batch_emb if self.use_batch_labels else None,
            CLS=CLS,
            MVC=MVC,
            ECS=ECS,
            do_sample=do_sample,
        )

        return output

    def perceptual_forward(
        self,
        src: Tensor,
        values: Tensor,
        src_key_padding_mask: Tensor,
        batch_labels: Optional[Tensor] = None,
        CLS: bool = False,
        CCE: bool = False,
        MVC: bool = False,
        ECS: bool = False,
        do_sample: bool = False,
    ) -> Mapping[str, Tensor]:
        """
        Args:
            src (Tensor): token ids, shape [batch_size, seq_len]
            values (Tensor): token values (binned or continuous), shape [batch_size, seq_len]
            src_key_padding_mask (Tensor): mask for src, shape [batch_size, seq_len]
            batch_labels (Tensor): batch labels, shape [batch_size]
            CLS (bool): if True, return the cell-type classification (CLS) output
            CCE (bool): if True, return the contrastive cell embedding (CCE) output
            MVC (bool): if True, return the masked value prediction for cell embedding (MVC) output
            ECS (bool): if True, return the elastic cell similarity (ECS) output.
        Returns:
            dict of output Tensors.
        """
        transformer_output = self._encode(
            src, values, src_key_padding_mask, batch_labels
        )
        if self.use_batch_labels:
            batch_emb = self.batch_encoder(batch_labels)  # (batch, embsize)

        output = {}
        mlm_output = self.decoder(
            transformer_output
            if not self.use_batch_labels
            else torch.cat(
                [
                    transformer_output,
                    batch_emb.unsqueeze(1).repeat(1, transformer_output.shape[1], 1),
                ],
                dim=2,
            ),
        )
        if self.explicit_zero_prob and do_sample:
            bernoulli = Bernoulli(probs=mlm_output["zero_probs"])
            output["mlm_output"] = bernoulli.sample() * mlm_output["pred"]
        else:
            output["mlm_output"] = mlm_output["pred"]  # (batch, seq_len)
        if self.explicit_zero_prob:
            output["zero_probs"] = mlm_output["zero_probs"]

        output = self._extend_output(
            output,
            transformer_output,
            batch_emb=batch_emb if self.use_batch_labels else None,
            CLS=CLS,
            MVC=MVC,
            ECS=ECS,
            do_sample=do_sample,
        )
        return output

    def _extend_output(
        self,
        output: Dict[str, Tensor],
        transformer_output: Tensor,
        batch_emb: Optional[Tensor] = None,
        CLS: bool = False,
        MVC: bool = False,
        CCE: bool = False,
        ECS: bool = False,
        do_sample: bool = False,
    ) -> Dict[str, Tensor]:
        """
        Extend the output dictionary with optional objectives (CLS, MVC, CCE, ECS) if requested.
        """
        # Cell embedding (for CLS or CCE tasks) - typically the first token if using "cls" style
        if self.cell_emb_style == "cls":
            cell_emb = transformer_output[:, 0, :]  # first token embedding
        elif self.cell_emb_style == "avg-pool":
            cell_emb = transformer_output.mean(dim=1)  # average pooling
        else:  # "w-pool" (weighted pool, perhaps using attention mechanism)
            # (Implementation for weighted pool can be added if needed)
            cell_emb = transformer_output.mean(dim=1)

        if CLS:
            # Classification output (for cell type, etc.)
            output["cls_output"] = self.cls_decoder(cell_emb)
        if CCE:
            # Contrastive cell embedding loss (for unsupervised embedding similarity)
            # Using SimCLR style projection head if available
            if hasattr(self, "cls_decoder") and isinstance(self.cls_decoder, SimDecoder):
                # If using similarity-based decoder
                sim_matrix = self.cls_decoder(cell_emb)
                # Compute contrastive loss here if needed (not directly returned)
                output["loss_cce"] = self.sim_matrix_loss(sim_matrix)
            else:
                # If no specific contrastive decoder, return normalized cell_emb for potential contrastive loss
                output["loss_cce"] = F.normalize(cell_emb, dim=1)
        if MVC:
            # Masked Value prediction for cell embedding (e.g., predict aggregated cell properties)
            mvc_out = self.mvc_decoder(cell_emb if batch_emb is None else torch.cat([cell_emb, batch_emb], dim=1))
            output["mvc_output"] = mvc_out
        if ECS:
            # Elastic Cell Similarity output (if implemented elsewhere)
            output["ecs_output"] = cell_emb  # (placeholder for ECS output)

        if CLS or CCE or MVC or ECS:
            output["cell_emb"] = cell_emb  # provide cell embedding for further use if needed

        return output
