import logging
import math
from abc import abstractmethod
from functools import cache, cached_property
from itertools import chain, combinations_with_replacement, product
from typing import List, Tuple

import torch
import torch.nn as nn
from einops import pack, rearrange, unpack
from sympy import (
    Derivative,
    Equality,
    Float,
    Function,
    hessian,
    lambdify,
    Matrix,
    Symbol,
)
from sympy.core.numbers import One, Zero
from sympy.functions.elementary.trigonometric import cos, sin
from torch.nn.functional import sigmoid

from dysco.model.layers import Gauge
from dysco.model.registry import register_basis
from dysco.utils.misc import bblock_diag, expand_as, parse_dtype, prettify, ridge_solve
from dysco.utils.model import build_mlp

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class BasisMeta(type):
    """Metaclass to add a __model_init__ and a __post_init__ hook
    called at the end of __init__().
    """

    def __call__(cls, *args, **kwargs):
        instance = type.__call__(cls, *args, **kwargs)
        if hasattr(instance, "__model_init__") and not getattr(
            instance, "composite", False
        ):
            instance.__model_init__()
        if hasattr(instance, "__post_init__"):
            instance.__post_init__()
        return instance


class Basis(nn.Module, metaclass=BasisMeta):
    """
    Abstract base class for all basis functions.
    This class defines the interface for basis functions, including methods
    for computing the coefficients and representation of the basis.
    """

    def __init__(self, n_dim: int):
        super().__init__()
        self.n_dim = n_dim

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the ode rhs given an input data."""
        raise NotImplementedError("Basis is an abstract class.")

    @abstractmethod
    def step(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the one-step rhs based on current basis.
        This is a convenience method that allows the basis to be
        used in conjunction with the odeint function from torchdiffeq.
        Args:
            t (torch.Tensor): Time tensor of shape (seq_len).
            x (torch.Tensor): Input tensor of shape (seq_len, lat_dim).

        Returns:
            torch.Tensor: Functional basis representation of the input data.
        """
        raise NotImplementedError("Basis is an abstract class.")

    @abstractmethod
    def feature_transport(
        self,
        linear: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the feature transport operator associated to a gauge.
        Args:
            linear (torch.Tensor): Linear gauge matrix of shape (*batch, n_dim, n_dim).
            bias (torch.Tensor): Bias vector of shape (*batch, n_dim).

        Returns:
            torch.Tensor: Feature transport operator of shape (*batch, basis_dim, basis_dim).
        """
        # Sanitize input dimensions
        *b, n, m = linear.shape
        if (n, m) != (self.n_dim, self.n_dim):
            raise ValueError(
                f"Linear must be of shape ({self.n_dim}, {self.n_dim}), got {(n, m)}."
            )
        *_, n = bias.shape
        if n != self.n_dim:
            raise ValueError(f"Bias must be of shape ({self.n_dim},), got {(n,)}.")


class NeuralBasis(Basis):
    """
    A neural network based basis function.
    This class defines a neural network that can be used as a basis function.
    It is a subclass of the Basis class and implements the forward method.
    """

    def __init__(
        self,
        n_dim: int,
        hid_dim: List[int] | None = None,
        dropout: float = 0.0,
        activation: str = "ReLU",
        use_bias: bool = True,
    ):
        super().__init__(n_dim)

        self.activation = activation

        ActFn = getattr(nn, activation, nn.GELU)

        self.hid_dim = hid_dim or []

        dims = [n_dim, *self.hid_dim]
        layers = []
        for inp, out in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(inp, out, bias=use_bias))
            if activation:
                layers.append(ActFn())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], n_dim, bias=use_bias))

        self._net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the neural basis representation of an input data.

        Args:
            x (torch.Tensor): data tensor with shape (*any, n_dim).

        Returns:
            torch.Tensor: Neural basis representation of the input data (*any, n_dim).
        """
        return self._net(x)

    def step(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the one-step rhs based on current functional basis.
        This is a convenience method that allows the functional basis to be
        used in conjunction with the odeint function from torchdiffeq.
        Args:
                        t (torch.Tensor): Time tensor of shape (seq_len).
                        x (torch.Tensor): Input tensor of shape (seq_len, lat_dim).

        Returns:
                        torch.Tensor: Functional basis representation of the input data.
        """
        x = torch.atleast_2d(x)  # (1, n_dim) if x is 1D

        return self.forward(x).squeeze(0)  # (n_dim,)


class SymbolicBasis(Basis):
    def __init__(
        self,
        n_dim: int,
        lat_dim: int | None = None,
        hid_dim: List[int] | None = None,
        composite: bool = False,
        use_l0: bool = False,
        p_init: float = 0.05,
        beta: float = 0.667,
        dtype: str | torch.dtype = torch.float32,
        stretch: Tuple[float, float] = (-0.1, 1.1),
    ):
        """Symbolic basis for a given number of input dimensions (i.e.
        number of variables/equations).

        Args:
            num_dim (int): Number of input dimensions.
            lat_dim (int): Number of dimensions for latent variable z from
                which the basis coefficients are generated via an MLP.
                If None, a trivial 1-dimensional latent variable is used
                and the coefficients are directly represented as a matrix.
            hid_dim (list[int] | None): List of hidden dimensions for the MLP.
                If None, no hidden layers are used.
            use_l0 (bool): Whether to use L0 regularization on the basis coefficients.
            p_init (float): Initial probability of each coefficient being zero.
                This is used in the concrete distribution to sample the coefficients.
            beta (float): Temperature parameter for the concrete distribution.
                A higher temperature results in a smoother distribution.
            stretch (Tuple[float, float]): Parameters for the hard-concrete
                distribution to stretch the samples.
        """
        super().__init__(n_dim)

        self.basis_dim = len(self)
        self.param_dim = self.num_params
        self.composite = composite
        self.dtype = parse_dtype(dtype)

        self.lat_dim = lat_dim or 1
        self.hid_dim = hid_dim or []

        self.rhs: Matrix  # Deferred to subclasses
        self.vars: Matrix  # Deferred to subclasses
        self.items: Matrix  # Deferred to subclasses
        self._param: Matrix  # Deferred to subclasses
        self._print_precision = 2

        # Initialize the symbolic coefficients, while actual basis elements
        # are deferred to the subclasses to properly implement
        self._coeff = Matrix(
            [
                [Symbol(f"c_{{{j},{i}}}") for i in range(self.basis_dim)]
                for j in range(self.n_dim)
            ]
        )

        self.beta = beta
        self.p_init = p_init
        self.use_l0 = use_l0
        self.lo, self.hi = stretch

    def __model_init__(self):
        """Optional hook called at the end of __init__ to initialize the
        torch model. We defer initialization of model to this hook to avoid
        spurious creation for composite bases such as RationalBasis.
        """
        p_dims = [self.lat_dim, *self.hid_dim, self.param_dim]
        c_dims = [self.lat_dim, *self.hid_dim, self.basis_dim * self.n_dim]
        unflat = nn.Unflatten(dim=-1, unflattened_size=(self.basis_dim, self.n_dim))
        self._c_lat = nn.Parameter(torch.randn(self.lat_dim))  # type: ignore
        self._p_lat = nn.Parameter(torch.randn(self.lat_dim)) if self.param_dim > 0 else None  # type: ignore
        *c_body, c_head = build_mlp(
            c_dims,
            act_fn="ReLU",
            use_bias=True,
            last_bias=False,
        )

        self.body = nn.Sequential(*c_body)
        self.head = nn.Sequential(c_head, unflat)

        if self.param_dim > 0:
            p_net = build_mlp(p_dims, act_fn="ReLU", use_bias=True, last_bias=False)
            self._par = nn.Sequential(*p_net)
        else:
            self._par = None

        if self.use_l0:
            # Log-alpha are the expected log-odds of each coefficient being non-zero
            p_init = max(
                min(self.p_init, 1 - 1e-6), 1e-6
            )  # clamp to avoid numerical issues
            logit_open = math.log(
                (1 - p_init) / p_init
            )  # logit of the open probability
            offset = self.beta * math.log(-self.lo / self.hi)
            init = logit_open + offset
            self.log_alpha = nn.Parameter(
                torch.full((self.basis_dim, self.n_dim), init)
            )
        else:
            # If not using L0 regularization, use a fixed mask of ones
            self._mask = nn.Buffer(torch.ones(self.basis_dim, self.n_dim))

    def __post_init__(self):
        # NOTE: At this point, all subclass attributes should be initialized
        # Move all parameters to the specified dtype
        self.to(dtype=self.dtype)

        # * Construct the lambdified functions for fast evaluation
        args = (self.vars, self._param, self._coeff)
        self.__at = [
            lambdify((self.vars, self._param), f, modules="torch") for f in self.items
        ]
        self.__rhs = [lambdify(args, f, modules="torch") for f in self.rhs]
        self.__jacob = [lambdify(args, f, modules="torch") for f in self.jacob]
        self.__hess = [
            [lambdify(args, f_ij, modules="torch") for f_ij in f] for f in self.hess
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(n_dim={self.n_dim}, basis_dim={len(self)})"

    def __str__(self) -> str:
        return self.items.__str__()

    def __or__(self, other) -> "CombinedBasis":
        """Combine two functional bases into one."""
        if not isinstance(other, SymbolicBasis):
            raise NotImplementedError("Can only combine SymbolicBasis instances.")

        # Flatten any nested CombinedBases to avoid deep trees
        bases = []
        for b in (self, other):
            if isinstance(b, CombinedBasis):
                bases.extend(b.bases)
            else:
                bases.append(b)
        return CombinedBasis(*bases)

    @property
    def variables(self) -> List[str]:
        """Return the string representation of variables of the basis."""
        return [prettify(str(var)) for var in self.vars]

    @property
    def elements(self) -> List[str]:
        """Return the string representation of elements of the basis."""
        return [prettify(str(item)) for item in self.items]

    @property
    def param(self) -> torch.Tensor:
        """
        Returns the parameters of the functional basis.
        """
        if self._par is not None:
            return self._par(self._p_lat)
        return torch.empty(0)

    @property
    def core(self) -> torch.Tensor:
        """
        Returns the unmasked coefficients of the functional basis of shape (basis_dim, n_dim).
        """
        out = self.body(self._c_lat)
        out = self.head(out)  # (basis_dim, n_dim)
        return out

    @property
    def mask(self) -> torch.Tensor:
        # No L0 regularization -> use fixed mask buffer
        if not self.use_l0:
            return self._mask

        # L0 regularization -> sample the mask from a hard-concrete
        # distribution following Louizos et al. (2018):
        # "Learning Sparse Neural Networks through L_0 Regularization"
        if self.training:
            u = torch.rand_like(self.log_alpha)  # type: ignore
            logit = (torch.log(u) - torch.log1p(-u) + self.log_alpha) / self.beta
        else:  # deterministic in eval()
            logit = self.log_alpha
        s = sigmoid(logit) * (self.hi - self.lo) + self.lo
        z = s.clamp(0, 1)

        mask = z.detach() + (s - s.detach())

        return mask  # (basis_dim, n_dim)

    @property
    def coeff(self) -> torch.Tensor:
        """
        Returns the masked coefficients of the functional basis of shape (basis_dim, n_dim).
        """
        mask = self.mask  # (basis_dim, n_dim)
        core = self.core  # (basis_dim, n_dim)
        coeff = core * mask  # (basis_dim, n_dim)

        return coeff

    @property
    def num_params(self) -> int:
        """
        Returns the number of parameters used by the functional basis.
        """
        return len(self._param)

    @property
    def jacob(self) -> Matrix:
        """Return the symbolic Jacobian matrix of the basis functions."""
        return self.rhs.jacobian(self.vars)

    @property
    def hess(self) -> List[Matrix]:
        """Return the symbolic Hessian matrices of the basis functions."""
        return [hessian(f, self.vars) for f in self.rhs]

    def _get_args(
        self,
        x: torch.Tensor,
        coeff: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor, Tuple]:
        x, ps = pack([x], "* d")
        b, d = x.shape

        vars = x.unbind(dim=-1)
        param = self.param if param is None else param
        coeff = self.coeff if coeff is None else coeff
        coeff = rearrange(coeff, "b d -> (d b)")

        return vars, param, coeff, (b, d, ps)

    def at(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Evaluate the basis functional representation at a given point x.

        Args:
            x (torch.Tensor): data tensor with shape (*any, n_dim).
        Returns:
            torch.Tensor: Evaluated basis representation with shape (*any, basis_dim).
        """
        x, ps = pack([x], "* d")
        b, d = x.shape

        # NOTE: Not using _get_args here as it tries to request coeff which:
        # 1. Is not needed for computing the basis representation
        # 2. It can potentially cause an infinite loop if subclass does not
        # override the feature_transport method, which is called by coeff but
        # in turn it calls the at method.
        vars = x.unbind(dim=-1)
        param = self.param

        # Add support for batched inputs
        out = torch.stack(
            [expand_as(f(vars, param), b, device=x.device) for f in self.__at]
        )
        out = rearrange(out, "i ... -> ... i")
        return unpack(out, ps, "* i")[0]

    def rhs_at(
        self,
        x: torch.Tensor,
        coeff: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the right-hand side of the ODE at a given point x.

        Args:
            x (torch.Tensor): Input tensor with shape (*any, n_dim).
        Returns:
            torch.Tensor: Evaluated right-hand side with shape (*any, n_dim).
        """
        *args, (b, d, ps) = self._get_args(x, coeff=coeff, param=param)

        # Add support for batched inputs
        out = torch.stack([expand_as(f(*args), b, device=x.device) for f in self.__rhs])
        out = rearrange(out, "i ... -> ... i")
        return unpack(out, ps, "* i")[0]

    def jacobian(
        self,
        x: torch.Tensor,
        coeff: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the Jacobian matrix of the basis functions at a given point x.

        Args:
            x (torch.Tensor): Input tensor with shape (*any, n_dim).
        Returns:
            torch.Tensor: Evaluated Jacobian matrix with shape (*any, n_dim, n_dim).
        """
        *args, (b, d, ps) = self._get_args(x, coeff=coeff, param=param)

        # Edge case: x was batch but Jacobian was independent of x, e.g. constant basis
        # In this case, we add dummy repeats at the end to match the expected shape
        out = torch.stack(
            [expand_as(j(*args), b, device=x.device) for j in self.__jacob]
        )
        out = rearrange(out, "(i j) ... -> ... i j", i=d, j=d)
        return unpack(out, ps, "* i j")[0]

    def hessian(
        self,
        x: torch.Tensor,
        coeff: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the Hessian matrices of the basis functions at a given point x.
        Args:
            x (torch.Tensor): Input tensor with shape (*any, n_dim).
        Returns:
            torch.Tensor: Evaluated Hessian matrices with shape (*any, n_dim, n_dim, n_dim).
        """
        *args, (b, d, ps) = self._get_args(x, coeff=coeff, param=param)

        # Add support for batched inputs
        out = torch.stack(
            [
                torch.stack([expand_as(h(*args), b, device=x.device) for h in H_i])
                for H_i in self.__hess
            ]
        )  # (n_dim, n_dim, n_dim, *any)

        # Edge case: x was batch but Hessian was independent of x, e.g. linear basis
        # In this case, we add dummy dimensions at the end to match the expected shape
        out = rearrange(out, "i (j k) ... -> ... i j k", i=d, j=d, k=d)
        return unpack(out, ps, "* i j k")[0]

    def print(self, coeff: torch.Tensor | None = None, thr: float = 0.0) -> Matrix:
        """Return a Matrix representing the right-hand side of the ODE equation.

        Args:
            coeff (torch.Tensor, optional): Coefficients to use for printing.
                If None, use the current coefficients of the basis. Defaults to None.
            thr (float, optional): Threshold below which coefficients are considered zero.
                Defaults to 0.0.
        Returns:
            Matrix: Matrix representing the right-hand side of equation
        """
        assert (
            coeff is None or coeff.squeeze().shape == self.coeff.squeeze().shape
        ), f"Expected coeff of shape {self.coeff.shape}, got {coeff.shape}."
        coeff = self.coeff if coeff is None else coeff
        coeff = rearrange(coeff, "b d -> (d b)")  # flatten

        coeff = {
            c: Float(val.item(), self._print_precision) if abs(val) > thr else Zero()
            for c, val in zip(self._coeff, coeff)  # type: ignore
        }
        param = {
            p: Float(val.item(), self._print_precision)
            for p, val in zip(self._param, self.param)  # type: ignore
        }

        return self.rhs.subs(param).subs(coeff)

    def log(self, coeff: torch.Tensor | None = None, thr: float = 0.0) -> str:
        """Return a string representation of the basis functions with current coefficients."""
        eqs = map(str, self.print(coeff=coeff, thr=thr).tolist())

        return "\n".join(
            prettify(f"dx_{i}/dt = {eq[1:-1]}") for i, eq in enumerate(eqs)
        )

    def ode(self, coeff: torch.Tensor | None = None, thr: float = 0) -> List[Equality]:
        """Return a list of sympy.Equality representing the ODE defined by the basis."""
        t = Symbol("t")
        F = {i: Function(f"x_{i}")(t) for i in range(self.n_dim)}

        # Parse the string representation of the ODE
        rhs = self.print(coeff=coeff, thr=thr)
        return [
            Equality(Derivative(F[i], t), rhs).simplify()
            for i, rhs in enumerate(rhs)  # type: ignore
        ]

    def coeff_transport(
        self,
        coeff: torch.Tensor,
        linear: torch.Tensor | None = None,
        const: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transport the given coefficients to a specific gauge, i.e. given an affine gauge
        (a linear and a constant part), this function returns:

        \\tilde{C}(A) = T(A)^T C A, where T(A) is the feature-transport operator
        associated to the gauge A, defined such that: \\Phi(z) T(A).T = \\Phi(z A^{-1})

        Args:
            coeff (torch.Tensor): Coefficients to transport of shape (basis_dim, n_dim).
            linear (torch.Tensor | None): Optional linear gauge matrix A of shape (*batch, n_dim, n_dim).
            const (torch.Tensor | None): Optional bias vector b of shape (*batch, n_dim).

        Returns:
            torch.Tensor: Coefficients in the gauge A of shape (*batch, basis_dim, n_dim).
        """
        # Early exit if no gauge is set
        if linear is None and const is None:
            return coeff

        # Sanitize inputs
        b = torch.zeros((self.n_dim,), dtype=self.dtype, device=coeff.device)
        L = torch.eye(self.n_dim, dtype=self.dtype, device=coeff.device)
        b = b if const is None else const
        L = L if linear is None else linear

        feat = self.feature_transport(L, b)  # (*batch, basis_dim, basis_dim)

        coeff = feat @ coeff @ L  # (*batch, basis_dim, n_dim)
        return coeff  # (*b, basis_dim, n_dim)

    def feature_transport(
        self,
        linear: torch.Tensor,
        const: torch.Tensor,
        span: float = 5,
    ) -> torch.Tensor:
        """Compute the feature transport operator T(A) associated to a gauge A.
        NOTE: This implementation is generic and may be suboptimal for specific bases.
            as it relies on least-squares fitting to estimate the operator.
        Args:
            linear (torch.Tensor): Linear matrix A of shape (*batch, n_dim, n_dim).
            const (torch.Tensor): Constant vector b of shape (n_dim,).
            span (float): Scale of the random samples used to estimate the operator.

        Returns:
            torch.Tensor: Feature transport operator T(A) of shape (basis_dim, basis_dim).
        """
        # Super handles input shapes checks
        super().feature_transport(linear, const)
        logger.warning(
            "Using abstract SymbolicBasis feature_transport. This is suboptimal."
        )

        *b, n, m = linear.shape
        device = linear.device
        dtype = linear.dtype

        # Generate sample points in the input space
        num_samples = max(len(self) * 10, self.n_dim * 10)
        z = span * torch.randn(*(*b, num_samples, self.n_dim), dtype=dtype).to(
            device=device
        )

        x = z + const  # Original sample points
        x = x @ linear  # Apply the linear transformation

        # Evaluate the basis at the original and transformed sample points
        P_z = self.at(z)  # (*batch, num_samples, basis_dim)
        P_x = self.at(x)  # (*batch, num_samples, basis_dim)

        # Solve for the feature transformation matrix using least squares
        feat = torch.linalg.lstsq(P_z, P_x).solution.to(dtype)

        return feat  # (*batch, basis_dim, basis_dim)

    def forward(
        self,
        t: torch.Tensor,
        z_t: torch.Tensor,
        coeff: torch.Tensor | None = None,
        gauge: Gauge | None = None,
        channel_last: bool = True,
    ) -> torch.Tensor:
        """Compute the gauge-equivariant representation of the ODE
        represented by the symbolic basis at the given input.

        Args:
            t (torch.Tensor): Time tensor of shape (*any).
            z_t (torch.Tensor): data tensor with shape (*any, n_dim)
                representing the latent coordinates.
            coeff (torch.Tensor | None): Optional coefficients to use
                for the basis of shape (basis_dim, n_dim). If None, the
                current coefficients of the basis are used.
            gauge (Gauge | None): Optional gauge to apply to the basis.
                If None, no gauge is applied.
            channel_last (bool): Whether the last dimension of z_t
                corresponds to the n_dim dimension. If False, the second
                last dimension is assumed to be n_dim.

        Returns:
            torch.Tensor: Right-hand side of the ODE with shape (*any, n_dim),
                i.e. returns f(z) in dz/dt = f(z).
        """
        if not channel_last:
            z_t = z_t.transpose(-1, -2)

        dtype = z_t.dtype
        z_t = z_t.to(dtype=self.dtype)

        coeff = self.coeff if coeff is None else coeff
        if gauge is not None:
            coeff = self.coeff_transport(
                coeff,
                linear=gauge.linear,
                const=gauge.bias,
            )  # (*batch, basis_dim, n_dim)
        f_z = self.rhs_at(z_t, coeff=coeff)  # (*any, n_dim)

        if not channel_last:
            f_z = f_z.transpose(-1, -2)

        return f_z.to(dtype=dtype)

    def step(self, t: torch.Tensor, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Compute the one-step rhs based on current functional basis.
        This is a convenience method that allows the functional basis to be
        used in conjunction with the odeint function from torchdiffeq.
        Args:
            t (torch.Tensor): Time tensor of shape (seq_len).
            x (torch.Tensor): Input tensor of shape (seq_len, lat_dim).
            *kwargs: Additional keyword arguments passed to forward().

        Returns:
            torch.Tensor: Functional basis representation of the input data.
        """
        x = torch.atleast_2d(x)  # (1, lat_dim) if x is 1D

        rhs = self.forward(t, x, **kwargs)  # both (*any, n_dim)

        return rhs.squeeze(0)  # (n_dim,)

    @torch.no_grad()
    def set_core(
        self,
        core: torch.Tensor | None = None,
        eps: float = 1e-18,
    ) -> None:
        """Initialise internal core coefficient to match the provided ones.
        NOTE: If no coefficients are provided, the current coefficients of the basis are used,
            which results in the gauge being incorporated into the core coefficients.

        Args:
            core  (torch.Tensor | None): Coefficients to set, of shape (basis_dim, n_dim).
                If None, use the current coefficients of the basis. Defaults to None.
            eps (float): Small value to avoid division by zero when normalizing. Defaults to 1e-18.
        """
        # Default to current coefficients
        coeff = self.coeff if core is None else core

        # Compute the last hidden state representation
        device = next(self.parameters()).device
        coeff = torch.as_tensor(coeff, device=device)
        assert coeff.shape == (
            len(self),
            self.n_dim,
        ), f"Expected coeff of shape {(len(self), self.n_dim)}, got {coeff.shape}."

        # Identify last linear layer idx in the _net
        hid: torch.Tensor = self.body(self._c_lat)  # (hidden_dim,)

        flat = coeff.flatten()
        norm = hid.dot(hid).clamp_min(eps)
        weight = torch.outer(flat, hid) / norm  # (hidden_dim, basis_dim * n_dim)
        bias = flat - weight @ hid  # (basis_dim * n_dim,)

        # Update the last layer weights directly
        self.head[0].weight.data = weight
        self.head[0].bias.data = bias

    @torch.no_grad()
    def set_coeff(
        self,
        coeff: torch.Tensor,
        linear: torch.Tensor | None = None,
        const: torch.Tensor | None = None,
    ) -> None:
        """Directly set the basis coefficients to the provided values.

        Args:
            coeff (torch.Tensor): Coefficients to set, of shape (basis_dim, n_dim).
        """
        device = next(self.parameters()).device
        coeff = torch.as_tensor(coeff, device=device)
        assert coeff.shape == (
            len(self),
            self.n_dim,
        ), f"Expected coeff of shape {(len(self), self.n_dim)}, got {coeff.shape}."

        # If no gauge is set, we can directly set the core coefficients
        if linear is None and const is None:
            core = coeff
        else:
            # If a gauge is set, we need to invert the gauge transformation
            b = torch.zeros((self.n_dim,), dtype=self.dtype, device=device)
            L = torch.eye(self.n_dim, dtype=self.dtype, device=device)
            linear = L if linear is None else linear
            const = b if const is None else const
            feat = self.feature_transport(linear, const=const)  # (basis_dim, basis_dim)
            feat_inv = torch.linalg.pinv(feat)  # (basis_dim, basis_dim)
            linear_inv = torch.linalg.pinv(linear)  # (n_dim, n_dim)

            core = feat_inv @ coeff @ linear_inv  # (basis_dim, n_dim)

        self.set_core(core=core)

    @torch.no_grad()
    def set_mask(self, mask: torch.Tensor) -> None:
        """Directly set the basis mask to the provided values.

        Args:
            mask (torch.Tensor): Mask to set, of shape (basis_dim, n_dim).
        """
        device = next(self.parameters()).device
        mask = torch.as_tensor(mask, device=device)
        assert mask.shape == (
            len(self),
            self.n_dim,
        ), f"Expected mask of shape {(len(self), self.n_dim)}, got {mask.shape}."

        if self.use_l0:
            # Inverse of the hard-concrete transformation to get log_alpha
            s = mask.clamp(1e-6, 1 - 1e-6)
            logit = (s - self.lo) / (self.hi - self.lo)
            logit = torch.clamp(logit, 1e-6, 1 - 1e-6)
            logit = torch.log(logit) - torch.log1p(-logit)
            log_alpha = logit * self.beta  # type: ignore

            self.log_alpha.data = log_alpha
        else:
            # If not using L0 regularization, update the fixed mask buffer
            self._mask.data = mask > 0

    @torch.no_grad()
    def fit(
        self,
        z_t: torch.Tensor,
        f_z: torch.Tensor,
        reg_param: float = 1e-12,
    ) -> torch.Tensor:
        """Estimate the basis coefficients from latent states and their derivatives.

        Args:
            z_t (torch.Tensor): Latent states with shape (*any, num_samples, lat_dim).
            f_z (torch.Tensor): Time derivatives of latent states with shape (*any, num_samples, lat_dim).
            reg_param (float): Regularization parameter for ridge regression.
        """
        assert z_t.shape == f_z.shape, "z_t and f_z must have the same shape"

        *b, n, d = z_t.shape  # (*batch, num_samples, lat_dim)

        if not len(b):
            z_t = z_t.unsqueeze(0)
            f_z = f_z.unsqueeze(0)

        P = self.at(z_t)  # (*batch, num_samples, basis_dim)

        col_scale: torch.Tensor = P.norm(dim=-2, keepdim=True).clamp_min(1e-8).detach()
        Pn = P / col_scale  # Normalize the columns of P to improve conditioning

        # Ridge scaled by mean diagonal of P^T P (optional)
        G = Pn.transpose(-2, -1) @ Pn

        *_, f, _ = G.shape

        lam = reg_param * torch.diagonal(G, dim1=-2, dim2=-1).mean(dim=-1)
        lam = lam.view(*lam.shape, 1, 1).clamp_min(1e-6)  # (*batch, 1, 1)

        Cn: torch.Tensor = ridge_solve(Pn, f_z, lam.detach())  # type: ignore

        C = Cn / col_scale.transpose(-2, -1)  # Rescale back
        return C if len(b) else C.squeeze(0)  # (*any, basis_dim, lat_dim)

    @torch.no_grad()
    def fit_lstsq(
        self,
        z_t: torch.Tensor,
        f_z: torch.Tensor,
        reg_param: float = 1e-12,
        dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        """Estimate basis coefficients from (z_t, f_z) robustly using least squares,
        which is more realiable when given non-zero-mean coordinates.
        Solves ridge on a centered design to decouple the intercept, then reconstructs it.

        Args:
            z_t: (*any, num_samples, lat_dim)
            f_z: (*any, num_samples, lat_dim)
            reg_param: ridge strength (scaled by mean diag of Gram, as before)

        Returns:
            (*any, basis_dim, lat_dim)
        """
        assert z_t.shape == f_z.shape, "z_t and f_z must have the same shape"

        orig_dtype = z_t.dtype
        z_t = z_t.to(dtype)
        f_z = f_z.to(dtype)

        *b, n, d = z_t.shape
        if not b:
            z_t = z_t.unsqueeze(0)
            f_z = f_z.unsqueeze(0)

        # Design matrix: P = [1, X] with the constant column FIRST
        P = self.at(z_t).to(torch.float64)  # (B, n, F)
        Bsz, _, F = P.shape

        # Identify constant column (assumed index 0).
        _ = P[..., :1]  # (B, n, 1) — ideally all ones
        X = P[..., 1:]  # (B, n, F-1)
        Y = f_z  # (B, n, d)

        # Sanity: if 'ones' is not exactly ones due to numerical noise, treat it as weights ~1.
        # We use simple (unweighted) centering since your samples are uniformly drawn.
        X_mean = X.mean(dim=-2, keepdim=True)  # (B, 1, F-1)
        Y_mean = Y.mean(dim=-2, keepdim=True)  # (B, 1, d)

        Xc = X - X_mean
        Yc = Y - Y_mean

        # Optional column scaling to improve conditioning (on centered X only)
        col_scale = (
            Xc.norm(dim=-2, keepdim=True).clamp_min(1e-12).detach()
        )  # (B, 1, F-1)
        Xcs = Xc / col_scale

        # Ridge parameter scaled as before (based on normalized Gram)
        G = Xcs.transpose(-2, -1) @ Xcs  # (B, F-1, F-1)
        lam = reg_param * torch.diagonal(G, dim1=-2, dim2=-1).mean(-1)  # (B,)
        sqrt_lam = lam.clamp_min(0).sqrt().view(Bsz, 1, 1)

        I = torch.eye(G.shape[-1], dtype=Xcs.dtype, device=Xcs.device).expand(
            Bsz, -1, -1
        )
        A = torch.cat([Xcs, sqrt_lam * I], dim=-2)  # (B, n+F-1, F-1)
        B_rhs = torch.cat(
            [Yc, torch.zeros(Bsz, G.shape[-1], d, dtype=Yc.dtype, device=Yc.device)],
            dim=-2,
        )

        # Solve batched least squares for slopes on the centered, scaled system.
        B_sol = torch.linalg.lstsq(A, B_rhs).solution  # (B, F-1, d)

        # Undo column scaling
        B_sol = B_sol / col_scale.transpose(-2, -1)  # (B, F-1, d)

        # Reconstruct intercept (constant term) per output dim
        c0 = Y_mean - X_mean @ B_sol  # (B, 1, d)

        # Pack back into coefficient matrix in the original basis order
        C = torch.empty(Bsz, F, d, dtype=P.dtype, device=P.device)
        C[..., :1, :] = c0
        C[..., 1:, :] = B_sol

        return C.to(orig_dtype) if b else C.squeeze(0).to(orig_dtype)

    def l0_loss(self, strict: bool = True) -> torch.Tensor:
        if not self.use_l0 or self.log_alpha is None:
            if strict:
                raise ValueError("L0 regularization is not enabled for this basis.")
            return torch.tensor(torch.nan, device=next(self.parameters()).device)

        logit = self.log_alpha - self.beta * math.log(-self.lo / self.hi)
        q_open = sigmoid(logit)  # P(z ≠ 0)
        return q_open.sum()

    def update_mask(
        self,
        atol: float = 1e-1,
    ) -> None:
        """Update the mask buffer to permanently remove coefficients that
        have stayed roughly constant and are below the threshold.
        Args:
            atol (float): Absolute tolerance below which coefficients are masked.
        """
        if not hasattr(self, "_mask"):
            raise ValueError(
                "Direct masking is not enabled for this basis. Likely L0 regularization is in use."
            )

        # We mask coefficients that:
        # 1. Stayed roughly constant
        # 2. Are below the threshold
        value = torch.abs(self.coeff) < atol

        self._mask *= ~value

    def clean_mask(self, atol: float = 1e-1) -> None:
        """Reset the mask to all ones."""
        if not hasattr(self, "_mask"):
            raise ValueError(
                "Direct masking is not enabled for this basis. Likely L0 regularization is in use."
            )
        # Reset all the previously masked coefficients to the minimum value
        masked = self._mask == 0
        self.coeff[masked] = atol * torch.randn_like(self.coeff[masked])
        self._mask = torch.ones_like(self._mask)


@register_basis("polynomial")
class PolynomialBasis(SymbolicBasis):
    name = "polynomial"

    def __init__(self, n_dim: int, order: int, bias: bool = True, **kwargs):
        """Polynomial basis for a given number of dimensions and order.
        Args:
            n_dim (int): Number of input dimensions.
            order (int): Order of the polynomial basis.
        """
        self.n_dim = n_dim
        self.order = order
        self.bias = bias

        # * Initialize the symbolic basis elements
        # NOTE: The polynomial terms are generated using combinations with
        # replacement of the indices of the input dimensions.
        # The first term '1' (if bias is enabled), which represents the constant term.
        # The remaining terms are generated by taking combinations of the input
        # dimensions and multiplying them together to get the different degrees.
        _vars = [Symbol(f"x_{i}") for i in range(n_dim)]
        _expr = [
            math.prod(terms, start=One())  # type: ignore
            for terms in combinations_with_replacement([One()] + _vars, r=self.order)
        ]
        _expr = _expr[not self.bias :]  # Remove constant term if no bias
        self.vars = Matrix(_vars)
        self.items = Matrix(_expr)
        self._param = Matrix.zeros(0, 1)  # No extra parameters

        # Initialize the coefficients
        super().__init__(n_dim=n_dim, **kwargs)

        # Build the function expressions for each output dimension
        coeffs = [
            self._coeff[slice(chunk, chunk + len(_expr))]
            for chunk in range(0, self.n_dim * len(_expr), len(_expr))
        ]
        self.rhs = Matrix([sum(c * x for c, x in zip(coeff, self.items)) for coeff in coeffs])  # type: ignore

    def __repr__(self) -> str:
        return f"{self.name}({self.n_dim}, {self.order})"

    @cache
    def _degree_struct(
        self, degree: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute structures needed for exact symmetric power mapping."""
        idxs = self.get_idxs(degree)
        exps = self.exponents[idxs]  # (sym_dim, n_dim)

        full_tuples = torch.tensor(
            list(product(range(self.n_dim), repeat=degree)),
            dtype=torch.long,
            device=device,
        )  # (full_dim, degree)

        exp_to_row = {tuple(exp): i for i, exp in enumerate(exps.tolist())}

        counts = torch.stack(
            [(full_tuples == i).sum(dim=-1) for i in range(self.n_dim)], dim=-1
        )  # (full_dim, n_dim)
        rows = torch.tensor(
            [exp_to_row[tuple(cnt.tolist())] for cnt in counts],
            dtype=torch.long,
            device=device,
        )  # (full_dim,)

        slots = []
        for beta in exps:
            slots.append(torch.repeat_interleave(torch.arange(self.n_dim), beta))
        slots = torch.stack(slots).to(device)  # (sym_dim, degree)

        return full_tuples, rows, slots

    def _block_deg(
        self,
        degree: int,
        linear: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute the block-diagonal feature transport matrix for a specific polynomial degree.

        Args:
            degree (int): The polynomial degree for which to compute the block.
            g_inv (torch.Tensor): A (*batch, n_dim, n_dim) tensor representing the inverse
                of the linear transformation to be applied to the input features.
        Returns:
            torch.Tensor: A (num_terms, num_terms) tensor representing the block-diagonal
                feature transport matrix for the specified polynomial degree.
        """
        *b, n, m = linear.shape

        match degree:
            case 0:
                block = torch.ones(*b, 1, 1, device=device, dtype=dtype)
            case 1:
                block = linear.to(device=device, dtype=dtype)
            case _:
                full_idxs, rows, sym_idxs = self._degree_struct(degree, device=device)
                sym_dim = len(sym_idxs)

                L = linear.to(device=device, dtype=dtype)
                block_cols = []
                for sym_idx in sym_idxs:
                    coeffs = L[..., full_idxs, sym_idx]  # (*b, full_dim, degree)
                    coeffs = coeffs.prod(dim=-1)  # (*b, full_dim)

                    # Build batched vectors so vmap treats each example independently
                    vec = coeffs.new_zeros((*coeffs.shape[:-1], sym_dim))
                    vec = vec.scatter_add(
                        -1, rows.expand(*coeffs.shape[:-1], -1), coeffs
                    )
                    block_cols.append(vec)

                block = torch.stack(block_cols, dim=-1).to(dtype=dtype)

        return block

    @cached_property
    def exponents(self) -> torch.Tensor:
        """The exponents for each monomial in the basis, shape (basis_dim, n_dim)."""
        idxs = []
        start_deg = 0 if self.bias else 1
        for deg in range(start_deg, self.order + 1):
            for comb in combinations_with_replacement(range(self.n_dim), deg):
                exp = [0] * self.n_dim
                for i in comb:
                    exp[i] += 1
                idxs.append(exp)
        return torch.tensor(idxs, dtype=torch.long)

    @cache
    def _derivative_ops(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return derivative operator D of shape (n_dim, basis_dim, basis_dim),
        where the operator is defined as: (∂/∂x_i) Φ(x) = Φ(x) @ D[i].
        """
        exps = self.exponents.to(device=device)
        basis_dim, n_dim = exps.shape
        D = torch.zeros(n_dim, basis_dim, basis_dim, device=device, dtype=dtype)
        idx_map = {tuple(exp.tolist()): i for i, exp in enumerate(exps)}
        for j, alpha in enumerate(exps):
            alpha = alpha.tolist()
            for i in range(n_dim):
                if alpha[i] > 0:
                    beta = list(alpha)
                    beta[i] -= 1
                    k = idx_map[tuple(beta)]
                    D[i, k, j] = float(alpha[i])
        return D

    def _linear_transport(
        self, linear: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Compute the linear part of the feature transport matrix.

        Args:
            linear (torch.Tensor): A (n_dim, n_dim) tensor representing the linear transformation
                to be applied to the input features.
            device (torch.device): The device on which to create the tensors.

        Returns:
            torch.Tensor: A (basis_dim, basis_dim) tensor representing the linear part
                of the feature transport matrix.
        """
        *b, n, m = linear.shape

        # NOTE: For polynomial bases, the linear feature transport is block-diagonal, so
        # we first compute the transport for each degree separately and then combine them.
        blocks = [
            self._block_deg(deg, linear, device=device, dtype=linear.dtype)
            for deg in range(not self.bias, self.order + 1)
        ]  # each block has shape (*batch, num_terms_deg, num_terms_deg)

        return bblock_diag(*blocks)  # (*batch, basis_dim, basis_dim)

    def _translation_transport(
        self, const: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Matrix T(bias) with Φ(x + bias) = Φ(x) @ T(bias). The translation
        operator is build as the (truncated) exponential of the directional derivative operator.

        Args:
            const: (*batch, n_dim,) translation vector in the same coordinates as x.
        Returns:
            (basis_dim, basis_dim) matrix.
        """
        *b, n = const.shape

        const = rearrange(const, "... n -> ... n 1 1")  # (*batch, n_dim, 1, 1)

        der_op = self._derivative_ops(device, dtype)  # (n_dim, basis_dim, basis_dim)

        # Compute the dot-product between the translation vector and the derivative operators
        exp = (const * der_op).sum(dim=-3)  # (*batch, basis_dim, basis_dim)

        trs_op = torch.eye(len(self), device=device, dtype=dtype)
        term = torch.eye(len(self), device=device, dtype=dtype)
        for r in range(1, self.order + 1):
            term = term @ exp / r
            trs_op = trs_op + term

        # NOTE: We return the transposed operator to satisfy the convention
        # of operator acting from the right: Φ(x + b) = Φ(x) @ T
        # return trs_op.transpose(-2, -1)  # (*batch, basis_dim, basis_dim)
        return trs_op  # (*batch, basis_dim, basis_dim)

    def feature_transport(
        self,
        linear: torch.Tensor,
        const: torch.Tensor,
    ) -> torch.Tensor:
        """Transport the polynomial basis features according to a linear gauge transformation.

        Args:
            linear (torch.Tensor): A (n_dim, n_dim) tensor representing the linear transformation
                to be applied to the input features.
            const (torch.Tensor): (n_dim,) tensor representing the translation
                to be applied to the input features.

        Returns:
            torch.Tensor: A (basis_dim, basis_dim) tensor representing the transformation
                of the polynomial basis features.
        """
        # Super handles shape checks
        super(SymbolicBasis, self).feature_transport(linear, const)
        device = linear.device
        dtype = linear.dtype

        inv_linear = torch.linalg.pinv(linear)

        linear = self._linear_transport(inv_linear, device=device, dtype=dtype)

        inv_const = torch.einsum("... i, ... ij -> ... j", -const, inv_linear)
        offset = self._translation_transport(inv_const, device=device, dtype=dtype)

        return linear @ offset

    def get_idxs(self, degree: int) -> List[int]:
        """Get the indices of the coefficients corresponding to a specific polynomial degree.

        Args:
            degree (int): The polynomial degree for which to get the coefficient indices.

        Returns:
            list[int]: A list of indices corresponding to the specified polynomial degree.
        """
        if degree < 0 or degree > self.order:
            raise ValueError(
                f"Degree must be between 0 and {self.order}, got {degree}."
            )

        idxs = chain.from_iterable(
            combinations_with_replacement(range(self.n_dim), r=r)
            for r in range(not self.bias, self.order + 1)
        )

        deg_idxs = [i for i, idx in enumerate(idxs) if len(idx) == degree]  # type: ignore

        return deg_idxs  # List[Tuple[int, ...]]

    def get_coeff(self, degree: int) -> torch.Tensor:
        """Get the indices of the coefficients corresponding to a specific polynomial degree.

        Args:
            degree (int): The polynomial degree for which to get the coefficient indices.

        Returns:
            torch.Tensor: A (num_coeffs, n_dim) tensor containing the coefficients
                corresponding to the specified polynomial degree.
        """
        deg_idxs = self.get_idxs(degree)

        return self.coeff[deg_idxs]  # (num_coeffs, n_dim)

    def get_core(self, degree: int) -> torch.Tensor:
        """Get the core coefficients corresponding to a specific polynomial degree.

        Args:
            degree (int): The polynomial degree for which to get the core coefficient indices.

        Returns:
            torch.Tensor: A (num_coeffs, n_dim) tensor containing the core coefficients
                corresponding to the specified polynomial degree.
        """
        deg_idxs = self.get_idxs(degree)

        return self.core[deg_idxs]  # (num_coeffs, n_dim)


@register_basis("fourier")
class FourierBasis(SymbolicBasis):
    name = "fourier"

    def __init__(self, n_dim: int, n_freq: int, bias: bool = True, **kwargs):
        """Fourier basis for a given number of dimensions and order.
        Args:
            n_dim (int): Number of input dimensions.
            n_freq (int): Number of frequencies for each dimension.
        """
        self.n_dim = n_dim
        self.n_freq = n_freq

        # * Initialize the symbolic basis elements
        # NOTE: The polynomial terms are generated using combinations with
        # replacement of the indices of the input dimensions.
        # The first term '1' (if bias is enabled), which represents the constant term.
        # The remaining terms are generated by taking combinations of the input
        # dimensions and multiplying them together to get the different degrees.
        _vars = [Symbol(f"x_{i}") for i in range(n_dim)]
        _wpar = [Symbol(f"w_{i}") for i in range(n_freq)]
        _expr = (
            [One()]
            + [cos(w * v) for v in _vars for w in _wpar]  # type: ignore
            + [sin(w * v) for v in _vars for w in _wpar]  # type: ignore
        )
        _expr = _expr[not bias :]  # Remove constant term if no bias
        self.vars = Matrix(_vars)
        self.items = Matrix(_expr)
        self._param = Matrix(_wpar)

        # Initialize the coefficients
        super().__init__(n_dim=n_dim, **kwargs)

        # Build the function expressions for each output dimension
        coeffs = [
            self._coeff[slice(chunk, chunk + len(_expr))]
            for chunk in range(0, self.n_dim * len(_expr), len(_expr))
        ]
        self.rhs = Matrix([sum(c * x for c, x in zip(coeff, self.items)) for coeff in coeffs])  # type: ignore


@register_basis(("affine_fourier", "fourier_affine"))
class AffineFourierBasis(SymbolicBasis):
    """Fourier basis with directional frequencies and explicit phases.

    This family is closed under affine reparameterizations when the gauge action
    is applied jointly to:
    1) output coefficients C -> C A
    2) wavevectors/phases (k, phi) -> (k A^{-T}, phi - k A^{-T} b)

    where z = x A + b and x = (z - b) A^{-1}.
    """

    name = "affine_fourier"

    def __init__(
        self,
        n_dim: int,
        n_freq: int,
        bias: bool = True,
        use_phase: bool = True,
        **kwargs,
    ):
        self.n_dim = n_dim
        self.n_freq = n_freq
        self.use_phase = use_phase

        _vars = [Symbol(f"x_{i}") for i in range(n_dim)]

        # Directional frequencies k_j in R^n_dim, j=0..n_freq-1
        _wpar = [[Symbol(f"w_{j}_{i}") for i in range(n_dim)] for j in range(n_freq)]
        _ppar = [Symbol(f"p_{j}") for j in range(n_freq)] if use_phase else []

        _expr = [One()] if bias else []
        for j in range(n_freq):
            arg = sum(_wpar[j][i] * _vars[i] for i in range(n_dim))
            if use_phase:
                arg = arg + _ppar[j]
            _expr.extend([cos(arg), sin(arg)])  # type: ignore

        self.vars = Matrix(_vars)
        self.items = Matrix(_expr)
        self._param = Matrix([p for row in _wpar for p in row] + _ppar)

        super().__init__(n_dim=n_dim, **kwargs)

        coeffs = [
            self._coeff[slice(chunk, chunk + len(_expr))]
            for chunk in range(0, self.n_dim * len(_expr), len(_expr))
        ]
        self.rhs = Matrix([sum(c * x for c, x in zip(coeff, self.items)) for coeff in coeffs])  # type: ignore

    def _split_param(self, param: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split flattened params into wavevectors and phases."""
        if param.ndim == 0:
            param = param.unsqueeze(0)
        kdim = self.n_freq * self.n_dim
        wav = param[..., :kdim].reshape(*param.shape[:-1], self.n_freq, self.n_dim)

        if self.use_phase:
            phi = param[..., kdim : kdim + self.n_freq].reshape(
                *param.shape[:-1], self.n_freq
            )
        else:
            phi = torch.zeros(
                *param.shape[:-1],
                self.n_freq,
                device=param.device,
                dtype=param.dtype,
            )
        return wav, phi

    def _join_param(self, wav: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Flatten wavevectors and phases to the SymbolicBasis param layout."""
        flat = [wav.reshape(*wav.shape[:-2], -1)]
        if self.use_phase:
            flat.append(phi.reshape(*phi.shape[:-1], -1))
        return torch.cat(flat, dim=-1)

    def param_transport(
        self,
        linear: torch.Tensor,
        const: torch.Tensor,
        param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transport (k, phi) under z = x A + b.

        For each atom sin(k^T x + phi), in z-coordinates:
            sin(k^T ((z - b) A^{-1}) + phi)
          = sin((k A^{-T})^T z + (phi - (k A^{-T})^T b)).
        """
        super(SymbolicBasis, self).feature_transport(linear, const)

        param = self.param if param is None else param
        linear = linear.to(dtype=param.dtype, device=param.device)
        const = const.to(dtype=param.dtype, device=param.device)

        wav, phi = self._split_param(param)
        inv_linear = torch.linalg.pinv(linear)

        # Row-vector convention: z = x A + b, so k transforms as k A^{-T}
        wav_t = torch.einsum(
            "... f i, ... i j -> ... f j", wav, inv_linear.transpose(-2, -1)
        )
        phi_t = phi - torch.einsum("... f i, ... i -> ... f", wav_t, const)

        return self._join_param(wav_t, phi_t)

    def coeff_transport(
        self,
        coeff: torch.Tensor,
        linear: torch.Tensor | None = None,
        const: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transport only the output map C -> C A.

        Input-side transport (A, b) is handled via `param_transport` in `forward`.
        """
        if linear is None:
            return coeff
        linear = linear.to(dtype=coeff.dtype, device=coeff.device)
        return coeff @ linear

    def forward(
        self,
        t: torch.Tensor,
        z_t: torch.Tensor,
        coeff: torch.Tensor | None = None,
        gauge: Gauge | None = None,
        channel_last: bool = True,
    ) -> torch.Tensor:
        if not channel_last:
            z_t = z_t.transpose(-1, -2)

        dtype = z_t.dtype
        z_t = z_t.to(dtype=self.dtype)

        coeff = self.coeff if coeff is None else coeff
        param = self.param

        if gauge is not None:
            coeff = self.coeff_transport(
                coeff,
                linear=gauge.linear,
                const=gauge.bias,
            )
            param = self.param_transport(
                linear=gauge.linear,
                const=gauge.bias,
                param=param,
            )

        f_z = self.rhs_at(z_t, coeff=coeff, param=param)

        if not channel_last:
            f_z = f_z.transpose(-1, -2)

        return f_z.to(dtype=dtype)


class CombinedBasis(SymbolicBasis):
    """
    A Composite that wraps multiple SymbolicBasis modules,
    treating them as one big basis. Basis functions are summed.
    """

    def __init__(self, *bases: SymbolicBasis):
        # Sanity check: they must all agree on n_dim
        n_dims = {b.n_dim for b in bases}
        if len(n_dims) != 1:
            raise ValueError(f"All bases must have same n_dim, got {n_dims}")

        self.bases: Tuple[SymbolicBasis, ...] = bases

        super().__init__(n_dims.pop(), composite=True)

        # Manually register parameters & buffers from sub-bases
        for i, b in enumerate(self.bases):
            self.add_module(f"basis_{i}", b)

        self.use_l0 = any(b.use_l0 for b in self.bases)

    def __post_init__(self):
        """
        Skip the parent symbolic lambdification to avoid symbol clashes across child bases.
        Child bases already ran their own __post_init__, so we only ensure dtype alignment.
        """
        self.to(dtype=self.dtype)

    def __len__(self):
        # Total number of basis functions
        return sum(len(b) for b in self.bases)

    def __getitem__(self, idx: int) -> SymbolicBasis:
        # Get the sub-basis at the given index
        return self.bases[idx]

    @property
    def num_params(self) -> int:
        """
        Returns the number of parameters used by the functional basis.
        """
        return sum(b.num_params for b in self.bases)

    @property
    def elements(self) -> List[str]:
        # Concatenate all the elements in order
        out = []
        for b in self.bases:
            out.extend(b.elements)
        return out

    @property
    def vars(self) -> Matrix:
        # We assume all the bases share the same variables
        return self.bases[0].vars

    @property
    def items(self) -> Matrix:
        # Concatenate all the symbolic items in order
        out = [b.items for b in self.bases]
        return Matrix.vstack(*out)

    @property
    def _param(self) -> Matrix:
        # Concatenate all the symbolic parameters in order
        out = [b._param for b in self.bases]
        return Matrix.vstack(*out)

    @property
    def param(self) -> torch.Tensor:
        # Concatenate all the numeric parameters in order
        out = [b.param for b in self.bases]
        return torch.cat(out, dim=0)

    @property
    def core(self) -> torch.Tensor:
        # Concatenate all the core coefficients in order
        out = [b.core for b in self.bases]
        return torch.cat(out, dim=0)

    @property
    def coeff(self) -> torch.Tensor:
        # Concatenate all the numeric coefficients in order
        out = [b.coeff for b in self.bases]
        return torch.cat(out, dim=0)

    @property
    def body(self) -> nn.ModuleList:
        return nn.ModuleList([b.body for b in self.bases])

    @property
    def head(self) -> nn.ModuleList:
        return nn.ModuleList([b.head for b in self.bases])

    @property
    def rhs(self) -> Matrix:
        # Concatenate all the symbolic functions in order
        out = [b.rhs for b in self.bases]
        return sum(out, start=Matrix.zeros(self.n_dim, 1))  # type: ignore

    def print(self, *args, **kwargs) -> Matrix:
        # build the string repr per output dim
        out = [b.print(*args, **kwargs) for b in self.bases]
        return sum(out, start=Matrix.zeros(self.n_dim, 1))  # type: ignore

    def forward(self, *args, **kwargs) -> torch.Tensor:
        # Sum the predictions from each basis
        out = [b(*args, **kwargs) for b in self.bases]
        return sum(out)  # type: ignore

    def at(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate feature maps from each child basis."""
        feats = [b.at(x) for b in self.bases]
        return torch.cat(feats, dim=-1)

    def _delegate(
        self,
        x: torch.Tensor,
        method_name: str,
        *,
        coeff: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        coeff_splits = self._coeff_split_(coeff)
        param_splits = self._param_split_(param)

        out = None
        for i, b in enumerate(self.bases):
            c_i = coeff_splits[i] if coeff_splits else None
            p_i = param_splits[i] if param_splits else None

            y = getattr(b, method_name)(x, coeff=c_i, param=p_i)
            out = y if out is None else out + y

        # If there are no bases, return a sane zero on x's device/dtype.
        if out is None:
            return x.new_zeros(())
        return out

    def rhs_at(
        self,
        x: torch.Tensor,
        coeff: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the rhs by delegating to children"""
        return self._delegate(x, "rhs_at", coeff=coeff, param=param)

    def jacobian(
        self,
        x: torch.Tensor,
        coeff: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the jacobian by delegating to children"""
        return self._delegate(x, "jacobian", coeff=coeff, param=param)

    def hessian(
        self,
        x: torch.Tensor,
        coeff: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the hessian by delegating to children"""
        return self._delegate(x, "hessian", coeff=coeff, param=param)

    def set_core(self, core: torch.Tensor, idx: int = 0) -> None:
        # Set the core of the idx-th sub-basis
        self.bases[idx].set_core(core)

    def coeff_transport(
        self,
        coeff: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # propagate to each sub‐basis and build block-diagonal transport
        coeff_splits: List[torch.Tensor] = self._coeff_split_(coeff)  # type: ignore

        coeffs = [
            b.coeff_transport(c, **kwargs) for b, c in zip(self.bases, coeff_splits)
        ]  # each coeff has shape (*batch, basis_dim_b, n_dim)
        return torch.cat(coeffs, dim=-2)  # (*batch, total_basis_dim, n_dim)

    def feature_transport(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        # propagate to each sub‐basis and build block-diagonal transport
        feats = [
            b.feature_transport(*args, **kwargs) for b in self.bases
        ]  # each feat has shape (*batch, basis_dim_b, basis_dim_b)
        return bblock_diag(*feats)  # (*batch, total_basis_dim, total_basis_dim)

    def l0_loss(self) -> torch.Tensor:
        # Sum the l0 losses from each sub-basis
        losses = [b.l0_loss() for b in self.bases if b.use_l0]
        return sum(losses, start=torch.tensor(0.0))

    def update_mask(self, atol: float = 1e-1):
        # propagate to each sub‐basis
        for b in self.bases:
            b.update_mask(atol=atol)

    def clean_mask(self, atol: float = 1e-1):
        # propagate to each sub‐basis
        for b in self.bases:
            b.clean_mask(atol=atol)

    def _coeff_split_(self, coeff: torch.Tensor | None) -> list[torch.Tensor | None]:
        coeff_splits: list[torch.Tensor | None] = []
        if coeff is not None:
            coeff_splits = list(
                torch.split(coeff, [len(b) for b in self.bases], dim=-2)
            )

        return coeff_splits

    def _param_split_(self, param: torch.Tensor | None) -> list[torch.Tensor | None]:
        param_splits: list[torch.Tensor | None] = []
        if param is not None:
            start = 0
            for b in self.bases:
                width = b.num_params
                param_splits.append(
                    param[..., start : start + width] if width else None
                )
                start += width

        return param_splits

    def __repr__(self):
        names = ", ".join(repr(b) for b in self.bases)
        return f"CombinedBasis({names})"

    def __str__(self) -> str:
        """
        Return a string representation of the combined basis by concatenating
        each child basis's string representation.
        """
        # Each child __str__ outputs its basis items in braces, so join them with " + "
        return " + ".join(str(b) for b in self.bases)


@register_basis("rational")
class RationalBasis(CombinedBasis):
    def __init__(self, num: SymbolicBasis, denom: SymbolicBasis):
        """Rational basis representing the ratio of two symbolic bases.
        Args:
            num (SymbolicBasis): The numerator basis.
            denom (SymbolicBasis): The denominator basis.
        """
        if num.n_dim != denom.n_dim:
            raise ValueError(
                f"Numerator and denominator must have the same n_dim, got {num.n_dim} and {denom.n_dim}."
            )

        super().__init__(num, denom)

    def __repr__(self):
        num, denom = self.bases
        return f"RationalBasis(num={num}, denom={denom})"

    def __str__(self) -> str:
        num, denom = self.bases
        return f"({num}) / ({denom})"

    @property
    def rhs(self) -> Matrix:
        # Compute the ratio of the numerator and denominator functions
        num, denom = self.bases
        return Matrix([n / d for n, d in zip(num.rhs, denom.rhs)])  # type: ignore

    def print(self, *args, **kwargs) -> Matrix:
        # build the string repr per output dim
        num, denom = self.bases
        num = num.print(*args, **kwargs)
        denom = denom.print(*args, **kwargs)

        # Compute the ratio for each output dimension
        return Matrix([n / d for n, d in zip(num, denom)])  # type: ignore

    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Compute the rational basis representation of an input data."""
        num, denom = self.bases
        p = num(*args, **kwargs)
        q = denom(*args, **kwargs)

        return p / q


class IdentityBasis(SymbolicBasis):
    def __init__(self, n_dim: int, *args, **kwargs):
        """Identity basis for a given number of dimensions.
        Args:
                        n_dim (int): Number of input dimensions.
        """
        self.n_dim = n_dim

        super().__init__(n_dim=n_dim, lat_dim=0)

    def __len__(self) -> int:
        return self.n_dim

    def __repr__(self) -> str:
        return f"{self.name}({self.n_dim})"

    def __str__(self) -> str:
        return f"{{{', '.join(self.elements)}}}"

    @property
    def elements(self) -> List[str]:
        """Return a list of strings representing the identity basis.

        The identity basis is represented as a list of strings, where each string
        represents an input dimension. The first term is always '1', which represents
        the constant term. The remaining terms are simply the input dimensions.

        Returns:
            list[str]: List of strings representing the identity basis.
        """
        return [f"x_{i}" for i in range(self.n_dim)]

    def print(self) -> List[str]:
        """Return a list of strings representing the right-hand side of equation
        represented in the identity basis.

        Returns:
            list[str]: List of strings representing the right-hand side of equation
            represented in the identity basis.
        """
        return self.elements

    def eval(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the identity basis representation of an input data.
        NOTE: This function returns a zero-tensor because the identity basis
        represents an ODE with constant solution, i.e., dx/dt = 0.

        Args:
            x (torch.Tensor): data tensor with shape (*any, n_dim).

        Returns:
            torch.Tensor: Identity basis representation of the input data.
        """
        return torch.zeros_like(x)
