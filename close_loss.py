import torch
import torch.nn.functional as F

def charbonnier(x, eps=1e-3, reduction="mean"):
    y = torch.sqrt(x * x + eps * eps)
    if reduction == "mean":
        return y.mean()
    if reduction == "sum":
        return y.sum()
    return y

def divergence_hutchinson(v, x, mask=None):
    """
    Estimate div_x v(x) via Hutchinson: div v ≈ eps^T J_v eps.
    Supports any channel count: x,v,mask are [B,C,H,W].
    returns: [B]
    """
    eps = (torch.randint(0, 2, x.shape, device=x.device, dtype=torch.int8) * 2 - 1).to(x.dtype)
    if mask is not None:
        eps = eps * mask

    inner = (v * eps).sum()
    grad_inner = torch.autograd.grad(inner, x, create_graph=True)[0]
    if mask is not None:
        grad_inner = grad_inner * mask

    div = (grad_inner * eps).sum(dim=(1, 2, 3))
    return div


import torch
import torch.nn.functional as F

def logfp_residual_loss_cond_plugin(
    u_model,
    score_x, score_y,
    x_t, y_t, y0, t,
    diffusion_coeff,
    marginal_prob_std,          # <-- NEW
    beta=0.3,
    mask_y=None,
    clamp_r=50.0,
    eps_denom=1e-12,
):
    """
    Conditional (plug-in) log-FP residual for VE, zero drift, joint (x,y).

    We enforce the log-FP PDE using the *plug-in corrected* y-score:
        s_y_tilde = s_y + c_y,
    where
        c_y(t; y0, y_t) = ∇_{y_t} log p(y0 | y_t)
                        = (y0 - y_t) ⊙ m / std_y(t)^2
    (for VE Gaussian corruption on the *masked* region; m is mask_y).

    Residual:
      u_t - 0.5 g_x^2 (div_x s_x + ||s_x||^2)
          - 0.5 g_y^2 (div_y s_y_tilde + ||s_y_tilde||^2) = 0

    Notes:
    - div_y(s_y_tilde) = div_y(s_y) + div_y(c_y)
    - div_y(c_y) is analytic:
        per-dimension: div_y(c_y)/ny = -1 / std_y(t)^2
      (works for masked or unmasked; ny is #active dims)
    """

    # ----- u and u_t -----
    u = u_model(x_t, y_t, t)
    if u.dim() > 1:
        u = u.squeeze(-1)
    u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]  # [B]

    # ----- divergence terms -----
    div_x = divergence_hutchinson(score_x, x_t)                 # [B]
    div_y_score = divergence_hutchinson(score_y, y_t, mask=mask_y)  # [B]

    # ----- dimension counts / normalization -----
    nx = float(x_t[0].numel())  # includes channels

    # x: per-dim
    div_x = div_x / nx
    sq_x  = (score_x ** 2).mean(dim=(1, 2, 3))  # per-dim mean

    # y: masked or full
    if mask_y is None:
        ny = float(y_t[0].numel())
        div_y_score = div_y_score / ny
        # per-dim mean later
        m = None
    else:
        m = mask_y.to(dtype=y_t.dtype)
        ny = m.sum(dim=(1, 2, 3)).clamp(min=1.0)  # [B] active dims per sample
        div_y_score = div_y_score / ny

    # normalize u_t by total dims (same style as your original)
    if mask_y is None:
        u_t = u_t / (nx + ny)
    else:
        u_t = u_t / (nx + ny)  # ny is per-sample tensor; broadcast works

    # ----- plug-in conditional gradient c_y and analytic div(c_y) -----
    std_x = marginal_prob_std(t)[:, None, None, None]             # [B,1,1,1]
    std_y2 = (beta * std_x) ** 2 + eps_denom                       # [B,1,1,1]

    if mask_y is None:
        cond_grad = (y0 - y_t) / std_y2                            # [B,C,H,W]
        # per-dim divergence contribution: div(c_y)/ny = -1/std_y2
        div_cond_perdim = (-1.0 / std_y2.squeeze(-1).squeeze(-1).squeeze(-1))  # [B]
        sq_y_tilde = ((score_y + cond_grad) ** 2).mean(dim=(1, 2, 3))          # [B]
    else:
        cond_grad = (y0 - y_t) * m / std_y2
        div_cond_perdim = (-1.0 / std_y2.squeeze(-1).squeeze(-1).squeeze(-1))  # [B]
        # masked per-dim mean of ||s_y + c_y||^2
        sq_y_tilde = (((score_y + cond_grad) ** 2) * m).sum(dim=(1, 2, 3)) / ny

    div_y_tilde = div_y_score + div_cond_perdim  # both are per-dim now

    # ----- diffusion coefficients -----
    g_x = diffusion_coeff(t)  # [B]
    g_x2 = g_x ** 2
    g_y2 = (beta ** 2) * g_x2

    # ----- residual -----
    r = u_t \
        - 0.5 * g_x2 * (div_x + sq_x) \
        - 0.5 * g_y2 * (div_y_tilde + sq_y_tilde)

    if clamp_r is not None:
        r = torch.clamp(r, -float(clamp_r), float(clamp_r))
    return charbonnier(r, eps=1e-3, reduction="mean")


def loss_fn_total(score_model, u_model, x, y, marginal_prob_std, diffusion_coeff,
                  eps=1e-5, beta=0.3, lam_x=1.0, lam_y=0.2,
                  alpha_res=0.1):
    B = x.shape[0]
    device = x.device

    t = torch.rand(B, device=device) * (1. - eps) + eps
    t = t.detach().requires_grad_(True)

    std_x = marginal_prob_std(t)[:, None, None, None]
    std_y = beta * std_x

    mask = torch.ones_like(x)
    mask[:, :, :, 16:] = 0.0
    y0 = y * mask

    z_x = torch.randn_like(x)
    z_y = torch.randn_like(y0) * mask

    x_t = x  + z_x * std_x
    y_t = y0 + z_y * std_y

    x_t = x_t.detach().requires_grad_(True)
    y_t = y_t.detach().requires_grad_(True)

    score_xy = score_model(x_t, y_t, t)

    C = x_t.shape[1]
    assert score_xy.shape[1] == 2 * C, f"Expect 2C channels, got {score_xy.shape[1]} vs 2*{C}"
    score_x = score_xy[:, :C]
    score_y = score_xy[:, C:2*C]

    r_x = score_x * std_x + z_x
    r_y = score_y * std_y + z_y
    loss_x = r_x.pow(2).sum(dim=(1, 2, 3))
    loss_y = (r_y.pow(2) * mask).sum(dim=(1, 2, 3))
    dsm_loss = (lam_x * loss_x + lam_y * loss_y).mean()

    res_loss = logfp_residual_loss_cond_plugin(
        u_model=u_model,
        score_x=score_x,
        score_y=score_y,
        x_t=x_t,
        y_t=y_t,
        y0=y0,                      # <-- NEW
        t=t,
        diffusion_coeff=diffusion_coeff,
        marginal_prob_std=marginal_prob_std,   # <-- NEW
        beta=beta,
        mask_y=mask,
    )


    total = dsm_loss + float(alpha_res) * res_loss
    return total, dsm_loss.detach(), res_loss.detach()
