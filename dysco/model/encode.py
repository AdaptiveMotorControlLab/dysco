from abc import ABC
from typing import Dict, List, Literal, Tuple

import torch
import torch.nn as nn
from einops import pack, unpack
from einops.layers.torch import Rearrange

from dysco.model.layers import ConvNd, Gauge, Skip
from dysco.model.registry import get_layer, register_encoder
from dysco.utils.model import build_mlp


class Encoder(ABC, nn.Module):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        dropout: float = 0.0,
        use_bias: bool = True,
        activation: str = "ReLU",
        input_norm: Literal[
            "none", "yeo-johnson", "poisson-norm", "gaussian-norm", "gauss-norm"
        ] = "none",
        output_norm: Literal["none", "sphere"] = "none",
        **kwargs: dict,
    ):
        """
        Base class for encoder modules.

        Args:
            inp_dim (int): Input dimension.
            out_dim (int): Output dimension.
            dropout (float, optional): Dropout rate. Defaults to 0.0.
            use_bias (bool, optional): Whether to use bias in layers. Defaults to True.
            last_bias (bool, optional): Whether to use bias in the last layer. Defaults to True.
            activation (str, optional): Activation function to use. Defaults to 'ReLU'.
            input_norm (Literal['none', 'yeo-johnson', 'poisson-norm', 'gaussian-norm', 'gauss-norm'], optional):
                Input normalization method. Defaults to 'none'.
            output_norm (Literal['none', 'sphere'], optional): Output normalization method.
                Defaults to 'none'.
        """
        super().__init__()

        self.inp_dim = inp_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self.use_bias = use_bias
        self.activation = activation
        self.input_norm = input_norm
        self.output_norm = output_norm
        self.body: nn.Module

        self.inp_norm: nn.Module = get_layer(self.input_norm, inp_dim, **kwargs)
        self.out_norm: nn.Module = get_layer(self.output_norm, out_dim, **kwargs)
        self.prj_inp = nn.Identity()
        self.prj_out = nn.Identity()

    def forward(self, x: torch.Tensor, gauge: Gauge | None = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (*batch, seq_length, inp_dim), where *batch
            can be any number of leading dimensions (usually they are batch and the
            optional trial_view dimension).
            gauge: Optional gauge to apply after encoding.

        Returns:
            Encoded tensor of shape (*batch, seq_length, out_dim)
        """
        x, ps = pack([x], "* t c")  # (batch, seq_length, inp_dim)

        x = self.inp_norm(x)
        x = self.prj_inp(x)
        x = self.body(x)
        x = self.prj_out(x)
        x = self.out_norm(x)

        if gauge is not None:
            x = gauge(x)

        x, *_ = unpack(x, ps, "* t c")

        return x

    def get_dims(self, seq_len: int) -> Dict[str, int]:
        """Get the corresponding dimensions of input, output and sequence length
        of the tensor produced by the encoder when fed an input sequence of length seq_len.

        Args:
            seq_len (int): Input sequence length.

        Returns:
            Dict[str, int]: Encoder dimensions.
        """
        return {
            "inp": self.inp_dim,
            "out": self.out_dim,
            "seq": seq_len,
        }


@register_encoder("mlp")
class MlpEncoder(Encoder):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        hid_dim: Tuple[int, ...] | None = None,
        last_bias: bool = True,
        **kwargs,
    ):
        """Encoder module that applies a series of linear layers with skip connections,
        batch normalization, and activation functions to encode input data.

        Args:
            inp_dim (int): Input dimension.
            out_dim (int): Output dimension.
            hid_dim (Tuple[int, ...], optional): Hidden dimensions for intermediate layers.
            head_dim (int, Tuple[int, ...], optional): MLP dimensions of the head layer(s).
                Defaults to None.
            dropout (float, optional): Dropout rate. Defaults to 0.0.
            use_bias (bool, optional): Whether to use bias in layers. Defaults to True.
            last_bias (bool, optional): Whether to use bias in the last layer. Defaults to True.
            activation (str, optional): Activation function to use. Defaults to 'ReLU'.
        """
        super().__init__(inp_dim, out_dim, **kwargs)

        dims = [inp_dim, *(hid_dim or []), out_dim]
        embed, *body = build_mlp(
            dims,
            self.activation,
            self.dropout,
            self.use_bias,
            last_bias=last_bias,
        )

        self.body = nn.Sequential(*body)

        self.prj_inp = embed


@register_encoder("conv")
class ConvEncoder(Encoder):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        hid_dim: Tuple[int, ...] | None = None,
        kernels: Tuple[int, ...] | None = None,
        causal: bool = True,
        normalize: bool = False,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        **kwargs,
    ):
        """
        Encoder module that applies a series of convolutional layers with skip connections,
        batch normalization, and activation functions to encode input data.

        Args:
            inp_dim (int): Input dimension.
            out_dim (int): Output dimension.
            hid_dim (Tuple[int, ...], optional): Hidden dimensions for intermediate layers.
            kernels (Tuple[int, ...], optional): Kernel sizes for convolutional layers.
            causal (bool, optional): Whether to use causal convolutions. Defaults to True.
            normalize (bool, optional): Whether to apply batch normalization. Defaults to True.
            use_bias (bool, optional): Whether to use bias in convolutional layers. Defaults to False.
            dropout (float, optional): Dropout rate. Defaults to 0.0.
            activation (str, optional): Activation function to use. Defaults to 'ReLU'.
            out_proj (Literal['linear', 'spherical'], optional): Output projection type. Defaults to None.
        """
        super().__init__(inp_dim, out_dim, **kwargs)

        self.normalize = normalize

        ActFn = getattr(nn, self.activation, nn.GELU)

        def get_block(inp: int, out: int, ker: int) -> list:
            return [
                ConvNd(
                    1,
                    inp,
                    out,
                    kernel_size=ker,
                    causal=causal,
                    bias=self.use_bias,
                    padding_mode=padding_mode,
                ),
                # NOTE: We need to set `track_running_stats=False` to avoid in-place operations
                # that breaks the jvp computation for consistency loss.
                nn.BatchNorm1d(out, track_running_stats=False)
                if normalize
                else nn.Identity(),
                ActFn(),
            ]

        dims = [inp_dim, *(hid_dim or [])]
        kernels = kernels or (3,) * (len(dims) - 1)
        layers: List[nn.Module] = []
        for i, (inp, out, ker) in enumerate(zip(dims[:-1], dims[1:], kernels)):
            block = get_block(inp, out, ker)
            layers.append(
                Skip(
                    *block,
                )
                if i > 0
                else nn.Sequential(*block)
            )
            layers.append(nn.Dropout(self.dropout)) if self.dropout > 0 else None
        layers.append(
            nn.Conv1d(dims[-1], out_dim, kernel_size=3, padding=1, bias=self.use_bias)
        )

        embed, *body = layers

        shape_in = Rearrange("b l c -> b c l")
        shape_out = Rearrange("b c l -> b l c")

        self.body = nn.Sequential(*body)

        self.prj_inp = nn.Sequential(shape_in, embed)
        self.prj_out = shape_out

    def get_dims(self, seq_len: int) -> Dict[str, int]:
        """Get the corresponding dimensions of input, output and sequence length
        of the tensor produced by the encoder when fed an input sequence of length seq_len.

        Args:
            seq_len (int): Input sequence length.

        Returns:
            Dict[str, int]: Output shape (seq_length, out_dim)
        """

        inp = torch.zeros(1, seq_len, self.inp_dim)
        out = self.forward(inp)
        _, out_len, out_dim = out.shape
        return {
            "inp": self.inp_dim,
            "out": out_dim,
            "seq": out_len,
        }


@register_encoder("transformer")
class TransformerEncoder(Encoder):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        hid_dim: int | None = None,
        num_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        **kwargs,
    ):
        """
        Transformer-based encoder module.

        Args:
            inp_dim (int): Input dimension.
            out_dim (int): Output dimension.
            num_layers (int): Number of transformer layers.
            num_heads (int): Number of attention heads.
            dropout (float, optional): Dropout rate. Defaults to 0.1.
        """
        super().__init__(inp_dim, out_dim, **kwargs)

        hid_dim = hid_dim or out_dim

        self.body = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=inp_dim,
                nhead=num_heads,
                dropout=self.dropout,
                batch_first=True,
                activation=self.activation.lower(),
                dim_feedforward=dim_feedforward,
            ),
            num_layers=num_layers,
        )

        self.prj_inp = nn.Linear(inp_dim, hid_dim)
        self.prj_out = nn.Linear(hid_dim, out_dim)
