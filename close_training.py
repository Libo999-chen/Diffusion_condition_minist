# close_training.py
# A clean + correct training script that:
#  (1) reuses your existing ScoreNet (model.py)
#  (2) reuses your existing close_loss.loss_fn_total (DSM + normalized log-FP residual)
#  (3) computes residual ONLY every K steps (fast + stable)
#  (4) uses auto alpha properly (alpha_res is actually applied, not overwritten by 1.0)
#  (5) evaluates ODE vs SDE with FAIR fixed compute by default (fixed-step RK4 ODE),
#      but also supports your solve_ivp RK45 ode_sampler if you want.

import os
import argparse
import functools
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import MNIST
import tqdm
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from model import ScoreNet
from close_loss import loss_fn_total as close_loss_fn_total  # your DSM + alpha*residual with NORMALIZATION

# ---- import your samplers (adjust module name if different) ----
# You said you already have these in one file.
# If your sampler file is not named generate_samples.py, change the import here.
from generate_samples import Euler_Maruyama_sampler, ode_sampler  # ode_sampler is your solve_ivp RK45 version


# ============================================================
# VE utilities
# ============================================================
def marginal_prob_std(t, sigma):
    log_sigma = torch.log(torch.tensor(sigma, device=t.device, dtype=t.dtype))
    return torch.sqrt((sigma ** (2.0 * t) - 1.0) / (2.0 * log_sigma))

def diffusion_coeff(t, sigma):
    return sigma ** t


# ============================================================
# TensorBoard helpers
# ============================================================
def figure_to_numpy(fig):
    canvas = FigureCanvas(fig)
    canvas.draw()
    buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
    width, height = fig.get_size_inches() * fig.get_dpi()
    arr = buf.reshape(int(height), int(width), 3)
    return arr


@torch.no_grad()
def sliced_wasserstein_distance(x, y, num_projections=256, p=2, seed=None):
    """SWD between two empirical distributions."""
    if x.dim() > 2:
        x = x.reshape(x.shape[0], -1)
    if y.dim() > 2:
        y = y.reshape(y.shape[0], -1)

    n = min(x.shape[0], y.shape[0])
    x = x[:n].to(dtype=torch.float32)
    y = y[:n].to(dtype=torch.float32)

    d = x.shape[1]
    if seed is not None:
        g = torch.Generator(device=x.device)
        g.manual_seed(int(seed))
        proj = torch.randn(num_projections, d, device=x.device, generator=g)
    else:
        proj = torch.randn(num_projections, d, device=x.device)

    proj = proj / (proj.norm(dim=1, keepdim=True) + 1e-12)
    x_proj = x @ proj.t()
    y_proj = y @ proj.t()

    x_sort, _ = torch.sort(x_proj, dim=0)
    y_sort, _ = torch.sort(y_proj, dim=0)
    diff = x_sort - y_sort

    if p == 1:
        return diff.abs().mean()
    elif p == 2:
        return torch.sqrt((diff ** 2).mean() + 1e-12)
    raise ValueError("p must be 1 or 2")


def plot_inpainting_comparison(y, x_gt, x_ode, x_sde, n_show=8, ode_title="ODE (fixed RK4)"):
    y = y[:n_show].detach().cpu()
    x_gt = x_gt[:n_show].detach().cpu()
    x_ode = x_ode[:n_show].detach().cpu()
    x_sde = x_sde[:n_show].detach().cpu()

    fig, axes = plt.subplots(4, n_show, figsize=(1.6 * n_show, 6))
    titles = ["Condition y0", "GT x0", ode_title, "SDE (EM)"]
    rows = [y, x_gt, x_ode, x_sde]

    for r in range(4):
        for c in range(n_show):
            ax = axes[r, c]
            ax.imshow(rows[r][c, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if c == 0:
                ax.set_title(titles[r], fontsize=10, loc="left")
    plt.tight_layout()
    return fig


# ============================================================
# U-model (for log-FP residual)
# ============================================================
class GaussianFourierProjection(nn.Module):
    def __init__(self, embed_dim=128, scale=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, t):
        t_proj = t[:, None] * self.W[None, :] * 2.0 * np.pi
        return torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1)

class UModel(nn.Module):
    """Scalar u(t,x,y) used by close_loss.logfp_residual_loss."""
    def __init__(self, embed_dim=128, ch=64):
        super().__init__()
        self.embed = nn.Sequential(
            GaussianFourierProjection(embed_dim=embed_dim, scale=30.0),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(2, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(ch, 2 * ch, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(2 * ch, 2 * ch, 3, padding=1), nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * ch + embed_dim, 256), nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x_t, y_t, t):
        h = torch.cat([x_t, y_t], dim=1)
        feat = self.conv(h).mean(dim=(2, 3))
        temb = self.embed(t)
        out = self.head(torch.cat([feat, temb], dim=1))
        return out.squeeze(1)


# ============================================================
# DSM-only loss (fast). This matches your DSM inside close_loss.py.
# ============================================================
def dsm_only_loss(score_model, x, y, marginal_prob_std_fn,
                  eps=1e-5, beta=0.3, lam_x=1.0, lam_y=0.2):
    B = x.shape[0]
    device = x.device

    t = torch.rand(B, device=device) * (1.0 - eps) + eps
    std_x = marginal_prob_std_fn(t)[:, None, None, None]
    std_y = beta * std_x

    mask = torch.ones_like(x)
    mask[:, :, :, 16:] = 0.0
    y0 = y * mask

    z_x = torch.randn_like(x)
    z_y = torch.randn_like(y0) * mask

    x_t = x + z_x * std_x
    y_t = y0 + z_y * std_y

    score_xy = score_model(x_t, y_t, t)
    score_x = score_xy[:, 0:1]
    score_y = score_xy[:, 1:2]

    r_x = score_x * std_x + z_x
    r_y = score_y * std_y + z_y

    loss_x = r_x.pow(2).sum(dim=(1, 2, 3))
    loss_y = (r_y.pow(2) * mask).sum(dim=(1, 2, 3))
    dsm = (lam_x * loss_x + lam_y * loss_y).mean()
    return dsm


# ============================================================
# Auto alpha controller
#   - target_global_ratio = desired global fraction of residual contribution (e.g. 0.01)
#   - On residual steps only, target_on = target_global_ratio * residual_every
# ============================================================
class AlphaController:
    def __init__(self, residual_every: int,
                 target_global=0.01, ema=0.98,
                 alpha_min=1e-12, alpha_max=10.,
                 warmup_steps=200):
        self.K = max(1, int(residual_every))
        self.target_on = float(target_global) * self.K
        self.ema = float(ema)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.warmup_steps = int(warmup_steps)
        self.alpha = 0.0
        self._ema_alpha = None

    def update(self, step, dsm_loss, res_loss):
        if step < self.warmup_steps:
            return self.alpha
        d = float(dsm_loss)
        r = float(res_loss)
        if (not np.isfinite(d)) or (not np.isfinite(r)) or d <= 0.0 or r <= 0.0:
            return self.alpha

        alpha_est = self.target_on * d / (r + 1e-12)
        alpha_est = float(np.clip(alpha_est, self.alpha_min, self.alpha_max))

        if self._ema_alpha is None:
            self._ema_alpha = alpha_est
        else:
            self._ema_alpha = self.ema * self._ema_alpha + (1.0 - self.ema) * alpha_est

        self.alpha = float(np.clip(self._ema_alpha, self.alpha_min, self.alpha_max))
        return self.alpha


# ============================================================
# FAIR fixed-step RK4 ODE sampler (recommended for close-gap evaluation)
# ============================================================
@torch.no_grad()
def ode_sampler_fixed_rk4(score_model,
                          marginal_prob_std_fn,
                          diffusion_coeff_fn,
                          y,
                          batch_size,
                          ode_steps,
                          device="cuda",
                          eps=1e-3,
                          beta=0.3,
                          z_init=None,
                          y_init_noise=None,
                          seed=None):
    """
    Fixed-step RK4 probability-flow ODE in joint (x, y_t).
    NFE is fixed = 4 * ode_steps.
    """
    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    t1 = torch.ones(batch_size, device=device)
    y = y.to(device)

    if z_init is None:
        x = torch.randn(batch_size, 1, 28, 28, device=device) * marginal_prob_std_fn(t1)[:, None, None, None]
    else:
        x = z_init

    mask = torch.ones_like(x)
    mask[:, :, :, 16:] = 0.0
    y = y * mask

    if y_init_noise is None:
        y_t = (y + torch.randn_like(y) * (beta * marginal_prob_std_fn(t1)[:, None, None, None]) * mask) * mask
    else:
        y_t = (y + y_init_noise * (beta * marginal_prob_std_fn(t1)[:, None, None, None]) * mask) * mask

    ts = torch.linspace(1.0, eps, ode_steps + 1, device=device)

    def f(x_in, y_in, t_scalar):
        tvec = torch.ones(batch_size, device=device) * t_scalar
        g_x = diffusion_coeff_fn(tvec)
        g_x2 = (g_x ** 2)[:, None, None, None]
        g_y2 = (beta ** 2) * g_x2

        score_xy = score_model(x_in, y_in * mask, tvec)
        score_x = score_xy[:, 0:1]
        score_y = score_xy[:, 1:2]

        std_x = marginal_prob_std_fn(tvec)[:, None, None, None]
        std_y2 = (beta * std_x) ** 2 + 1e-12
        cond_grad = (y - y_in) * mask / std_y2

        dx = -0.5 * g_x2 * score_x
        dy = -0.5 * g_y2 * (score_y + cond_grad)
        return dx, dy

    for i in range(ode_steps):
        t0 = ts[i]
        t1_ = ts[i + 1]
        dt = (t1_ - t0)  # negative

        k1x, k1y = f(x, y_t, t0)
        k2x, k2y = f(x + 0.5 * dt * k1x, y_t + 0.5 * dt * k1y, t0 + 0.5 * dt)
        k3x, k3y = f(x + 0.5 * dt * k2x, y_t + 0.5 * dt * k2y, t0 + 0.5 * dt)
        k4x, k4y = f(x + dt * k3x, y_t + dt * k3y, t0 + dt)

        x = x + (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
        y_t = y_t + (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
        y_t = y_t * mask

    nfe_fixed = 4 * ode_steps
    return x, nfe_fixed


# ============================================================
# Evaluation
# ============================================================
@torch.no_grad()
def evaluate_and_log(score_model, data_loader, writer, epoch,
                     marginal_prob_std_fn, diffusion_coeff_fn,
                     device,
                     eval_batch_size=32,
                     sde_steps=500,
                     swd_projections=256,
                     plot_n_show=8,
                     beta=0.3,
                     eps=1e-3,
                     use_fixed_rk4=True):
    score_model.eval()

    # collect eval_batch_size samples (may span multiple batches)
    xs = []
    for xb, _ in data_loader:
        xs.append(xb)
        if sum(x.shape[0] for x in xs) >= eval_batch_size:
            break

    x_gt = torch.cat(xs, dim=0)[:eval_batch_size].to(device)
    B = x_gt.shape[0]


    mask = torch.ones_like(x_gt)
    mask[:, :, :, 16:] = 0.0
    y0 = x_gt * mask

    # ---- fixed evaluation randomness per epoch ----
    seed = 20240 + epoch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    z_init = torch.randn(B, 1, 28, 28, device=device) * marginal_prob_std_fn(torch.ones(B, device=device))[:, None, None, None]
    y_init_noise = torch.randn_like(y0)

    # ---- SDE (EM): fixed steps ----
    x_sde = Euler_Maruyama_sampler(
        score_model=score_model,
        marginal_prob_std=marginal_prob_std_fn,
        diffusion_coeff=diffusion_coeff_fn,
        y=y0,
        batch_size=B,
        num_steps=sde_steps,
        device=device,
        eps=eps
    )

    # ---- ODE ----
    if use_fixed_rk4:
        ode_steps = max(1, sde_steps // 4)  # RK4: 4 evals per step => NFE ~ sde_steps
        x_ode, nfev = ode_sampler_fixed_rk4(
            score_model=score_model,
            marginal_prob_std_fn=marginal_prob_std_fn,
            diffusion_coeff_fn=diffusion_coeff_fn,
            y=y0,
            batch_size=B,
            ode_steps=ode_steps,
            device=device,
            eps=eps,
            beta=beta,
            z_init=z_init,
            y_init_noise=y_init_noise,
            seed=seed
        )
        writer.add_scalar("Compute/SDE_steps", int(sde_steps), epoch)
        writer.add_scalar("Compute/ODE_steps", int(ode_steps), epoch)
        writer.add_scalar("Compute/ODE_NFE_fixed", int(nfev), epoch)
        ode_title = f"ODE (fixed RK4, NFE={nfev})"
    else:
        # your solve_ivp RK45 sampler (adaptive; NFE not fixed)
        x_ode = ode_sampler(
            score_model=score_model,
            marginal_prob_std=marginal_prob_std_fn,
            diffusion_coeff=diffusion_coeff_fn,
            y=y0,
            batch_size=B,
            device=device,
            eps=eps
        )
        ode_title = "ODE (solve_ivp RK45)"

    # Clamp for SWD
    x_gt_c  = x_gt.clamp(0, 1)
    y0_c    = y0.clamp(0, 1)
    x_sde_c = x_sde.clamp(0, 1)
    x_ode_c = x_ode.clamp(0, 1)

    # SWD
    swd_seed = 1234 + epoch
    swd_ode_sde = sliced_wasserstein_distance(x_ode_c, x_sde_c, num_projections=swd_projections, p=2, seed=swd_seed)
    swd_ode_gt  = sliced_wasserstein_distance(x_ode_c, x_gt_c,  num_projections=swd_projections, p=2, seed=swd_seed)
    swd_sde_gt  = sliced_wasserstein_distance(x_sde_c, x_gt_c,  num_projections=swd_projections, p=2, seed=swd_seed)

    writer.add_scalar("SWD/W2_ODE_vs_SDE", float(swd_ode_sde), epoch)
    writer.add_scalar("SWD/W2_ODE_vs_GT",  float(swd_ode_gt),  epoch)
    writer.add_scalar("SWD/W2_SDE_vs_GT",  float(swd_sde_gt),  epoch)

    fig = plot_inpainting_comparison(y0_c, x_gt_c, x_ode_c, x_sde_c, n_show=plot_n_show, ode_title=ode_title)
    img = figure_to_numpy(fig)
    writer.add_image("Compare/y_GT_ODE_SDE", img, epoch, dataformats="HWC")
    plt.close(fig)

    return {
        "swd_ode_sde": float(swd_ode_sde),
        "swd_ode_gt": float(swd_ode_gt),
        "swd_sde_gt": float(swd_sde_gt),
    }


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--base_log_dir", type=str, default="/home/lc2762/Diffusion_condition/runs/conditional_inpainting")
    parser.add_argument("--save_dir", type=str, default="/home/lc2762/Diffusion_condition/run_model_history")

    parser.add_argument("--n_epochs", type=int, default=110)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--sigma", type=float, default=25.0)

    parser.add_argument("--use_close", type=int, default=1)        # 1 close, 0 baseline
    parser.add_argument("--residual_every", type=int, default=16)  # residual every K steps

    # alpha auto (IMPORTANT defaults are conservative)
    parser.add_argument("--target_global_ratio", type=float, default=0.01)
    parser.add_argument("--alpha_ema", type=float, default=0.98)
    parser.add_argument("--alpha_max", type=float, default=10)
    parser.add_argument("--alpha_warmup", type=int, default=200)

    # eval
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--sde_steps", type=int, default=500)
    parser.add_argument("--swd_projections", type=int, default=256)
    parser.add_argument("--plot_n_show", type=int, default=8)

    # evaluation ODE type
    parser.add_argument("--eval_use_fixed_rk4", type=int, default=1)  # 1: fixed RK4 (fair), 0: solve_ivp RK45 (adaptive)

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    marginal_prob_std_fn = functools.partial(marginal_prob_std, sigma=args.sigma)
    diffusion_coeff_fn = functools.partial(diffusion_coeff, sigma=args.sigma)

    run_tag = "close" if args.use_close == 1 else "baseline"
    run_name = (
        f"{run_tag}_lr{args.lr:.0e}_ep{args.n_epochs}_bs{args.batch_size}"
        f"_re{args.residual_every}_tg{args.target_global_ratio}"
        f"_amax{args.alpha_max:.0e}"
        f"_rk4{args.eval_use_fixed_rk4}"
    )
    log_dir = os.path.join(args.base_log_dir, run_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    # models
    score_model = torch.nn.DataParallel(ScoreNet(marginal_prob_std=marginal_prob_std_fn)).to(device)
    u_model = UModel(embed_dim=128, ch=64).to(device)

    # optimizer params
    params = list(score_model.parameters()) + (list(u_model.parameters()) if args.use_close == 1 else [])
    optimizer = Adam(params, lr=args.lr)

    # data
    dataset = MNIST(".", train=True, transform=transforms.ToTensor(), download=True)
    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)

    # alpha controller
    alpha_ctrl = AlphaController(
        residual_every=args.residual_every,
        target_global=args.target_global_ratio,
        ema=args.alpha_ema,
        alpha_min=1e-12,
        alpha_max=args.alpha_max,
        warmup_steps=args.alpha_warmup,
    )
    alpha_res = 1e-3
    global_step = 0

    pbar = tqdm.trange(args.n_epochs)
    for epoch in pbar:
        score_model.train()
        u_model.train()

        total_sum = 0.0
        dsm_sum = 0.0
        res_sum_on = 0.0
        res_count_on = 0
        n_items = 0
        ratio_on_steps = []

        for x, _ in data_loader:
            x = x.to(device)

            # inpainting condition
            mask = torch.ones_like(x)
            mask[:, :, :, 16:] = 0.0
            y = x * mask

            did_res = (args.use_close == 1) and (global_step % args.residual_every == 0)

            if (args.use_close == 1) and did_res:
                # ✅ residual step: compute DSM + alpha_res * residual (with your normalized residual)
                total, dsm, res = close_loss_fn_total(
                    score_model=score_model,
                    u_model=u_model,
                    x=x, y=y,
                    marginal_prob_std=marginal_prob_std_fn,
                    diffusion_coeff=diffusion_coeff_fn,
                    beta=0.3,
                    lam_x=1.0, lam_y=0.2,
                    alpha_res=float(alpha_res),  # ✅ IMPORTANT: use alpha_res (NOT 1.0)
                )
            else:
                # ✅ non-residual step: DSM-only (fast + stable)
                dsm = dsm_only_loss(score_model, x, y, marginal_prob_std_fn, beta=0.3, lam_x=1.0, lam_y=0.2)
                total = dsm
                res = torch.zeros((), device=device)

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()

            # update alpha only on residual steps
            if (args.use_close == 1) and did_res:
                alpha_res = alpha_ctrl.update(global_step, float(dsm.detach()), float(res.detach()))
              
                ratio = (alpha_res * float(res.detach())) / (float(dsm.detach()) + alpha_res * float(res.detach()) + 1e-12)

                ratio_on_steps.append(ratio)
                res_sum_on += float(res.detach())
                res_count_on += 1

            bs = x.shape[0]
            total_sum += float(total.detach()) * bs
            dsm_sum += float(dsm.detach()) * bs
            n_items += bs
            global_step += 1

        # epoch logs
        writer.add_scalar("Loss/total", total_sum / n_items, epoch)
        writer.add_scalar("Loss/dsm", dsm_sum / n_items, epoch)
        if res_count_on > 0:
            writer.add_scalar("Loss/residual_onsteps", res_sum_on / res_count_on, epoch)

        if args.use_close == 1:
            writer.add_scalar("Close/alpha_res", float(alpha_res), epoch)
            if len(ratio_on_steps) > 0:
                writer.add_scalar("Close/onstep_ratio_mean", float(np.mean(ratio_on_steps)), epoch)
                writer.add_scalar("Close/onstep_ratio_median", float(np.median(ratio_on_steps)), epoch)
                # also log the target_on for sanity
                writer.add_scalar("Close/target_on", float(alpha_ctrl.target_on), epoch)

        # evaluation
        if (epoch % args.eval_every) == 0:
            stats = evaluate_and_log(
                score_model=score_model,
                data_loader=data_loader,
                writer=writer,
                epoch=epoch,
                marginal_prob_std_fn=marginal_prob_std_fn,
                diffusion_coeff_fn=diffusion_coeff_fn,
                device=device,
                eval_batch_size=args.eval_batch_size,
                sde_steps=args.sde_steps,
                swd_projections=args.swd_projections,
                plot_n_show=args.plot_n_show,
                beta=0.3,
                eps=1e-3,
                use_fixed_rk4=(args.eval_use_fixed_rk4 == 1)
            )
            pbar.set_description(
                f"ep {epoch} | loss {total_sum/n_items:.3f} | "
                f"SWD(ODE,SDE) {stats['swd_ode_sde']:.4f}"
            )
        else:
            pbar.set_description(f"ep {epoch} | loss {total_sum/n_items:.3f}")

    # save
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, f"{run_name}.pth")
    payload = {
        "score_model": score_model.state_dict(),
        "sigma": args.sigma,
        "use_close": int(args.use_close),
        "residual_every": int(args.residual_every),
        "target_global_ratio": float(args.target_global_ratio),
        "final_alpha_res": float(alpha_res),
        "sde_steps": int(args.sde_steps),
        "eval_use_fixed_rk4": int(args.eval_use_fixed_rk4),
        "alpha_max": float(args.alpha_max),
    }
    if args.use_close == 1:
        payload["u_model"] = u_model.state_dict()

    torch.save(payload, save_path)
    writer.close()
    print("Saved:", save_path)
    print("TensorBoard logdir:", log_dir)


if __name__ == "__main__":
    main()
