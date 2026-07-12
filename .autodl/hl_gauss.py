"""
hl_gauss.py — HL-Gauss categorical value loss (PyTorch)

Reference: Farebrother et al., "Stop Regressing: Training Value Functions via
Classification for Scalable Deep RL", ICML 2024 (arXiv:2403.03950).
HL-Gauss itself is from Imani & White (2018), "Improving Regression Performance
with Distributional Losses".

WHAT THIS DOES
--------------
Instead of training a value head with MSE against a scalar TD target y:
  1. give the head `num_bins` logits over a fixed support [v_min, v_max];
  2. turn the scalar target y into a *soft* categorical label by integrating a
     Gaussian N(y, sigma^2) over each bin (the "histogram loss");
  3. train with categorical cross-entropy;
  4. read the scalar value back as the expectation over bin centers.

It is a drop-in replacement for the critic regression loss in DQN / SAC / TD3 /
IMPALA, etc. The paper's key finding: the improvement comes specifically from the
*cross-entropy* (not merely from having a categorical/distributional head), and
the gain grows as the network gets larger.

HOW TO PLUG IT IN
-----------------
DQN (discrete actions):
    # network outputs (batch, num_actions, num_bins) instead of (batch, num_actions)
    online_logits = q_net(obs)                       # (B, A, num_bins)
    with torch.no_grad():
        next_logits = target_net(next_obs)           # (B, A, num_bins)
        next_q = hl.logits_to_value(next_logits)     # (B, A)
        a_star = next_q.argmax(dim=-1)               # (B,)
        next_v = next_q.gather(-1, a_star[:, None]).squeeze(-1)
        td_target = reward + gamma * (1 - done) * next_v          # (B,) scalar
    taken_logits = online_logits.gather(
        1, action[:, None, None].expand(-1, 1, hl.num_bins)).squeeze(1)  # (B, num_bins)
    loss = hl(taken_logits, td_target)

SAC / TD3 (continuous actions): identical idea — the Q-network outputs
`num_bins` logits, the scalar Q used for the actor/target is `hl.logits_to_value(logits)`,
and the critic loss is `hl(logits, td_target)` instead of F.mse_loss.

HYPERPARAMETERS
---------------
- [v_min, v_max]: bracket the *return* (discounted) range of your task. Too narrow
  clips targets; too wide wastes bins. For reward-clipped Atari the C51 default
  [-10, 10] is a reasonable start; for a dense-reward MuJoCo/DMControl task,
  estimate from the max achievable return (e.g. set v_max a bit above it, v_min
  at/below 0). The paper's exact Atari support/bins are in its Appendix Table C.3.
- num_bins: 51 (C51 default) to ~101 works well; more bins => finer resolution.
- sigma_to_bin_ratio: the one knob worth tuning. The paper recommends sigma to be
  ~0.75 of the bin width (so the Gaussian spreads mass over a few neighbouring
  bins). 0.5-1.0 is the useful range.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class HLGaussLoss(nn.Module):
    def __init__(
        self,
        v_min: float,
        v_max: float,
        num_bins: int = 101,
        sigma_to_bin_ratio: float = 0.75,
    ):
        super().__init__()
        assert v_max > v_min and num_bins >= 2
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.num_bins = int(num_bins)
        bin_width = (self.v_max - self.v_min) / self.num_bins
        self.sigma = sigma_to_bin_ratio * bin_width
        edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1)  # num_bins+1 edges
        centers = (edges[:-1] + edges[1:]) / 2                             # num_bins centers
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)

    def target_to_probs(self, target: torch.Tensor) -> torch.Tensor:
        """Scalar target (...) -> soft categorical label (..., num_bins).

        Integrates N(target, sigma^2) over each bin via the Gaussian CDF, then
        renormalises by the mass that falls inside [v_min, v_max] so the tails
        that spill over the support are redistributed rather than lost.
        """
        t = target.unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - t) / (self.sigma * math.sqrt(2.0))))
        z = (cdf[..., -1] - cdf[..., 0]).clamp_min(1e-8)
        probs = (cdf[..., 1:] - cdf[..., :-1]) / z.unsqueeze(-1)
        return probs

    def probs_to_value(self, probs: torch.Tensor) -> torch.Tensor:
        """Categorical distribution (..., num_bins) -> scalar value (...)."""
        return (probs * self.centers).sum(dim=-1)

    def logits_to_value(self, logits: torch.Tensor) -> torch.Tensor:
        """Raw head logits (..., num_bins) -> scalar value (...). Use for Q/V."""
        return self.probs_to_value(F.softmax(logits, dim=-1))

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Cross-entropy between the predicted distribution and the HL-Gauss target.

        logits: (..., num_bins) raw head output.
        target: (...) scalar TD target (detach it upstream; we also stop grad here).
        reduction: 'mean' | 'sum' | 'none' ('none' returns per-sample loss, handy
                   for prioritised-experience-replay importance weights).
        """
        with torch.no_grad():
            target_probs = self.target_to_probs(target)
        loss = -(target_probs * F.log_softmax(logits, dim=-1)).sum(dim=-1)
        if reduction == "mean":
            return loss.mean()
        if reduction == "sum":
            return loss.sum()
        return loss


if __name__ == "__main__":
    # --- Sanity check 1: round-trip. Value in ~= value out. ---
    torch.manual_seed(0)
    hl = HLGaussLoss(v_min=-10.0, v_max=10.0, num_bins=101, sigma_to_bin_ratio=0.75)
    y = torch.tensor([-7.3, -1.0, 0.0, 4.2, 9.0])
    probs = hl.target_to_probs(y)
    recovered = hl.probs_to_value(probs)
    print("targets:  ", [round(v, 3) for v in y.tolist()])
    print("recovered:", [round(v, 3) for v in recovered.tolist()])
    err = (y - recovered).abs().max().item()
    print("max abs round-trip error:", round(err, 5))
    assert err < 0.1, "round-trip error too large -- check support/num_bins"

    # --- Sanity check 2: probabilities sum to 1. ---
    assert torch.allclose(probs.sum(-1), torch.ones(len(y)), atol=1e-5)

    # --- Sanity check 3: gradients flow through the loss. ---
    logits = torch.zeros(len(y), 101, requires_grad=True)
    loss = hl(logits, y)
    loss.backward()
    print("loss:", round(loss.item(), 4), "| grad flows:", logits.grad is not None)

    # --- Sanity check 4: training the logits drives the predicted value to the target. ---
    logits = torch.zeros(1, 101, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.05)
    tgt = torch.tensor([3.0])
    for _ in range(300):
        opt.zero_grad()
        hl(logits, tgt).backward()
        opt.step()
    print("fit a single target 3.0 -> predicted:", round(hl.logits_to_value(logits).item(), 3))
    print("OK")
