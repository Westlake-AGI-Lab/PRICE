"""PRICE: Propagation-Risk-Informed Dynamic Diffusion Caching under Exact Compute Budgets.

Notation follows the paper. For a T-step sampler and a budget of B full evaluations:

    L_i   median adjacent secant ||v_i - v_{i-1}|| / ||x_i - x_{i-1}||  (offline)
    w_i   downstream propagation, prod_{j>i} (1 + |h_j| L_j)            (offline)
    R^(B) risks of K calibration prompts under a uniform schedule        (offline)
    d_i   displacement ||x_i - x_q|| from the last full step q           (online)
    R_i   terminal risk L_i * d_i * |h_i| * w_i                          (online)

A step reuses the cached residual of the whole block stack when R_i is at most the m/n
quantile of the bank over the remaining steps, where m cache actions are still owed and
n eligible steps are left.
"""

import functools

import torch
import torch.nn as nn

# Steps that always run the full block stack. Negative indices count from the last step.
FORCED_FULL = (0, 1, 2, -1)
EPS = 1e-8


def eligible_steps(T):
    """Steps at which the cache may be reused."""
    forced = {i % T for i in FORCED_FULL}
    return [i for i in range(T) if i not in forced]


def uniform_schedule(T, B):
    """Evenly spaced cache steps that leave exactly B full evaluations."""
    E, M = eligible_steps(T), T - B
    return {E[(2 * r + 1) * len(E) // (2 * M)] for r in range(M)}


def propagation_weights(L, h):
    """w_{T-1} = 1 and w_i = (1 + |h_{i+1}| L_{i+1}) w_{i+1}."""
    w = [1.0] * len(L)
    for i in range(len(L) - 2, -1, -1):
        w[i] = (1 + h[i + 1] * L[i + 1]) * w[i + 1]
    return w


def suffix_threshold(bank, j, m):
    """Smallest a with F(a) >= m/n, where F pools the last n = |E| - j columns of the bank.

    The pool holds K * n risks, so this is its (K * m)-th smallest value.
    """
    return bank[:, j:].flatten().kthvalue(bank.shape[0] * m).values.item()


def l2(x):
    return torch.linalg.vector_norm(x).item()


class BlockStack(nn.Module):
    """All D transformer blocks as one module: y^D = y^0 + r, with r computed or reused."""

    def __init__(self, blocks, returns_text):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.returns_text = returns_text
        self.reset()

    def reset(self):
        self.residuals = {}  # one residual per conditioning branch
        self.branch = 0
        self.reuse = False

    def forward(self, hidden_states, encoder_hidden_states, *args, **kwargs):
        y0 = hidden_states
        if self.reuse:
            hidden_states = y0 + self.residuals[self.branch]
        else:
            for block in self.blocks:
                out = block(hidden_states, encoder_hidden_states, *args, **kwargs)
                if self.returns_text:
                    encoder_hidden_states, hidden_states = out
                else:
                    hidden_states = out
            self.residuals[self.branch] = hidden_states - y0
        self.branch += 1
        return (encoder_hidden_states, hidden_states) if self.returns_text else hidden_states


class PRICE:
    """Attach PRICE to a diffusers pipeline (FLUX, Qwen-Image, or Wan2.1).

    The pipeline is called as usual, one sample at a time. The input embedding, output head,
    and solver always run; only the block stack is skipped.
    """

    def __init__(self, pipe):
        self.scheduler = pipe.scheduler
        self.stack = self._merge_blocks(pipe.transformer)
        self.table = None
        self.disable()

        pipe.transformer.register_forward_pre_hook(self._before_transformer, with_kwargs=True)
        set_timesteps, step = self.scheduler.set_timesteps, self.scheduler.step

        @functools.wraps(set_timesteps)
        def set_timesteps_and_start(*args, **kwargs):
            set_timesteps(*args, **kwargs)
            self._start()

        @functools.wraps(step)
        def step_and_advance(model_output, timestep, sample, *args, **kwargs):
            if self.mode == "sensitivity":
                self._record_secant(sample.float(), model_output.float())
            out = step(model_output, timestep, sample, *args, **kwargs)
            self._advance()
            return out

        self.scheduler.set_timesteps = set_timesteps_and_start
        self.scheduler.step = step_and_advance

    @staticmethod
    def _merge_blocks(transformer):
        if hasattr(transformer, "blocks"):  # Wan
            stack = BlockStack(transformer.blocks, returns_text=False)
            transformer.blocks = nn.ModuleList([stack])
        else:  # FLUX has a second, single-stream list; Qwen-Image does not
            blocks = [*transformer.transformer_blocks]
            if hasattr(transformer, "single_transformer_blocks"):
                blocks += transformer.single_transformer_blocks
                transformer.single_transformer_blocks = nn.ModuleList()
            stack = BlockStack(blocks, returns_text=True)
            transformer.transformer_blocks = nn.ModuleList([stack])
        return stack

    # ---------------------------------------------------------------- public API

    def enable(self, budget, table):
        """Run every following sample with exactly `budget` full evaluations."""
        if str(budget) not in table["banks"]:
            raise ValueError(f"no risk bank for B={budget}; calibrated: {list(table['banks'])}")
        self.table = table
        self.bank = torch.tensor(table["banks"][str(budget)], dtype=torch.float64)
        self.mode, self.budget = "price", budget

    def disable(self):
        """Run the original sampler without caching."""
        self.mode, self.budget = "full", None

    def calibrate(self, generate, prompts, budgets):
        """Offline stage. `generate(k, prompt)` must sample calibration prompt k."""
        self.mode, self.budget = "sensitivity", None
        secants = []
        for k, prompt in enumerate(prompts):
            generate(k, prompt)
            secants.append(self.secants)
        # There is no secant at step 0, and no w_i depends on L_0.
        L = [0.0] + torch.tensor(secants, dtype=torch.float64).quantile(0.5, dim=0).tolist()
        self.table = {"h": self.h, "L": L, "w": propagation_weights(L, self.h), "banks": {}}

        for budget in budgets:
            self.mode, self.budget = "uniform", budget
            bank = []
            for k, prompt in enumerate(prompts):
                generate(k, prompt)
                bank.append(self.risks)
            self.table["banks"][str(budget)] = bank

        self.disable()
        return self.table

    # ------------------------------------------------------------ one trajectory

    def _start(self):
        self.h = self.scheduler.sigmas.cpu().double().diff().abs().tolist()
        self.T = len(self.h)
        self.E = eligible_steps(self.T)
        self.B = self.T if self.budget is None else self.budget
        self.m = self.T - self.B  # cache actions still owed
        if not 0 <= self.m <= len(self.E):
            raise ValueError(f"B must be in [{self.T - len(self.E)}, {self.T}], got {self.B}")

        if self.mode in ("uniform", "price"):
            h = self.table["h"]
            if len(h) != self.T or max(abs(a - b) for a, b in zip(h, self.h)) > 1e-5:
                raise ValueError("the calibration table was built for a different solver grid")
        if self.mode == "uniform":
            self.uniform = uniform_schedule(self.T, self.B)
        if self.mode == "price" and self.bank.shape[1] != len(self.E):
            raise ValueError("the risk bank was built for a different FORCED_FULL")

        self.i = 0
        self.x_q = None  # state at the last full step
        self.prev = None  # previous (x, v), for the secants
        self.actions, self.risks, self.secants = [], [], []
        self.stack.reset()

    def _before_transformer(self, module, args, kwargs):
        """Choose Full or Cache before the block stack runs; CFG branches share the choice."""
        if self.stack.branch > 0:
            return
        x = kwargs["hidden_states"].float()
        if x.shape[0] != 1:
            raise ValueError("PRICE makes one decision per sample; use batch size 1")
        self.stack.reuse = self._decide(x)
        self.actions.append("Cache" if self.stack.reuse else "Full")
        if not self.stack.reuse:
            self.x_q = x

    def _decide(self, x):
        """Return True to reuse the cache at step i."""
        i = self.i
        if self.mode in ("full", "sensitivity") or i not in self.E:
            return False

        S = self.table["L"][i] * l2(x - self.x_q)
        R = S * self.h[i] * self.table["w"][i]
        if self.mode == "uniform":
            self.risks.append(R)
            return i in self.uniform

        j = self.E.index(i)
        n = len(self.E) - j
        if self.m == 0:
            reuse = False
        elif self.m == n:
            reuse = True
        else:
            reuse = R <= suffix_threshold(self.bank, j, self.m)
        self.m -= int(reuse)
        return reuse

    def _record_secant(self, x, v):
        if self.prev is not None:
            x_prev, v_prev = self.prev
            self.secants.append(l2(v - v_prev) / max(l2(x - x_prev), EPS))
        self.prev = (x, v)

    def _advance(self):
        self.i += 1
        self.stack.branch = 0
        if self.i == self.T:
            assert self.actions.count("Full") == self.B
