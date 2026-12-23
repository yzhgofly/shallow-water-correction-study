"""Extreme-event conformal risk control and non-stationary adaptive controllers.

Implements:
  - ``SplitConformalInterval``: standard marginal split conformal prediction
  - ``ResidualNormalizedCP``: local spread/residual-normalized conformal prediction
  - ``StaticCRC``: finite-sample Conformal Risk Control (Angelopoulos et al., 2024)
  - ``MarginalACI``: online Adaptive Conformal Inference (Gibbs & Candes, 2021)
  - ``CVMARC``: Conservation-Violation-Modulated Adaptive Risk Controller (ours)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def extreme_tail_fnr_loss(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
    extreme_mask: np.ndarray,
) -> float:
    """Fraction of extreme events (``extreme_mask == True``) missed by ``[lower, upper]``."""
    mask = np.asarray(extreme_mask, dtype=bool)
    n_ext = int(np.sum(mask))
    if n_ext == 0:
        return 0.0
    missed = (y_true[mask] < lower[mask]) | (y_true[mask] > upper[mask])
    return float(np.mean(missed))


def extreme_exceedance_loss(
    upper: np.ndarray,
    y_true: np.ndarray,
    threshold: float | np.ndarray,
) -> float:
    """One-sided upper-tail miss rate for extreme exceedance warnings (e.g., heatwaves/floods)."""
    mask = y_true >= threshold
    n_ext = int(np.sum(mask))
    if n_ext == 0:
        return 0.0
    return float(np.mean(y_true[mask] > upper[mask]))


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = len(s)
    if n == 0:
        raise ValueError("Calibration scores must be non-empty.")
    q_level = min(1.0, max(0.0, np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(s, q_level, method="higher" if hasattr(np, "quantile") else "linear"))


@dataclass
class SplitConformalInterval:
    """Standard marginal split conformal interval: ``[y_hat - q, y_hat + q]``."""

    alpha: float = 0.10
    q_hat: float = 0.0

    def fit(self, y_cal: np.ndarray, y_hat_cal: np.ndarray) -> "SplitConformalInterval":
        scores = np.abs(np.asarray(y_cal, dtype=np.float64) - np.asarray(y_hat_cal, dtype=np.float64))
        self.q_hat = _finite_sample_quantile(scores, self.alpha)
        return self

    def predict(self, y_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        yh = np.asarray(y_hat, dtype=np.float64)
        return yh - self.q_hat, yh + self.q_hat


@dataclass
class ResidualNormalizedCP:
    """Locally normalized conformal interval using predicted spread ``sigma_hat``."""

    alpha: float = 0.10
    sigma_floor: float = 1e-3
    q_hat: float = 0.0

    def fit(
        self,
        y_cal: np.ndarray,
        y_hat_cal: np.ndarray,
        sigma_cal: np.ndarray,
    ) -> "ResidualNormalizedCP":
        denom = np.maximum(np.asarray(sigma_cal, dtype=np.float64), self.sigma_floor)
        scores = np.abs(np.asarray(y_cal, dtype=np.float64) - np.asarray(y_hat_cal, dtype=np.float64)) / denom
        self.q_hat = _finite_sample_quantile(scores, self.alpha)
        return self

    def predict(self, y_hat: np.ndarray, sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        yh = np.asarray(y_hat, dtype=np.float64)
        rad = self.q_hat * np.maximum(np.asarray(sigma, dtype=np.float64), self.sigma_floor)
        return yh - rad, yh + rad


@dataclass
class StaticCRC:
    """Finite-sample Conformal Risk Control (Angelopoulos et al., 2024).

    Calibrates ``lambda_hat`` on exchangeably sampled calibration items so that:
        (n / (n + 1)) * R_hat(lambda) + B / (n + 1) <= alpha
    guaranteeing E[L(C_{lambda_hat}(X), Y)] <= alpha for any monotone bounded loss in [0, B].
    """

    alpha: float = 0.10
    loss_bound: float = 1.0
    lambda_hat: float = 1.0

    def fit(
        self,
        y_cal: np.ndarray,
        y_hat_cal: np.ndarray,
        scale_cal: Optional[np.ndarray] = None,
        extreme_mask_cal: Optional[np.ndarray] = None,
        n_grid: int = 400,
    ) -> "StaticCRC":
        y = np.asarray(y_cal, dtype=np.float64)
        yh = np.asarray(y_hat_cal, dtype=np.float64)
        sc = np.ones_like(y) if scale_cal is None else np.asarray(scale_cal, dtype=np.float64)
        sc = np.maximum(sc, 1e-8)

        # Evaluate per-sample loss along axis 0 (samples)
        n = y.shape[0]
        if extreme_mask_cal is None:
            mask = np.ones_like(y, dtype=bool)
        else:
            mask = np.asarray(extreme_mask_cal, dtype=bool)

        scores = np.abs(y - yh) / sc
        max_s = float(np.max(scores)) if scores.size > 0 else 1.0
        lam_grid = np.linspace(0.0, max_s * 1.05 + 1e-6, n_grid)

        chosen = lam_grid[-1]
        for lam in lam_grid:
            rad = lam * sc
            losses = []
            for i in range(n):
                mi = mask[i]
                if not np.any(mi):
                    losses.append(0.0)
                else:
                    losses.append(float(np.mean(scores[i][mi] > lam)))
            r_hat = float(np.mean(losses))
            crc_bound = (n / (n + 1.0)) * r_hat + self.loss_bound / (n + 1.0)
            if crc_bound <= self.alpha:
                chosen = float(lam)
                break
        self.lambda_hat = chosen
        return self

    def predict(
        self,
        y_hat: np.ndarray,
        scale: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        yh = np.asarray(y_hat, dtype=np.float64)
        sc = np.ones_like(yh) if scale is None else np.maximum(np.asarray(scale, dtype=np.float64), 1e-8)
        rad = self.lambda_hat * sc
        return yh - rad, yh + rad


@dataclass
class MarginalACI:
    """Online Adaptive Conformal Inference (Gibbs & Candes, 2021)."""

    alpha: float = 0.10
    gamma: float = 0.02

    def run_online(
        self,
        y_seq: np.ndarray,
        y_hat_seq: np.ndarray,
        cal_scores: np.ndarray,
        extreme_mask_seq: Optional[np.ndarray] = None,
        feedback_steps: int = 1,
    ) -> dict[str, np.ndarray]:
        """Run sequential ACI with rolling quantile calibration pool."""
        t_len = y_seq.shape[0]
        pool = list(np.asarray(cal_scores, dtype=np.float64).ravel())
        max_pool = max(len(pool), 200)
        alpha_t = float(self.alpha)

        lowers = np.zeros_like(y_seq, dtype=np.float64)
        uppers = np.zeros_like(y_seq, dtype=np.float64)
        widths = np.zeros(t_len, dtype=np.float64)
        losses = np.zeros(t_len, dtype=np.float64)
        alphas = np.zeros(t_len, dtype=np.float64)

        if not isinstance(feedback_steps, int) or feedback_steps < 1:
            raise ValueError("feedback_steps must be a positive integer")
        for t in range(t_len):
            # Record scores offline, but release them to the controller only
            # when verification is available at the forecast issue time.
            u = t - feedback_steps
            if u >= 0:
                alpha_t = float(np.clip(alpha_t + self.gamma * (self.alpha - losses[u]), 0.0, 1.0))

                new_scores = np.abs(y_seq[u] - y_hat_seq[u]).ravel()
                step = max(1, len(new_scores) // 32)
                pool.extend(new_scores[::step].tolist())

            q = _finite_sample_quantile(np.asarray(pool[-max_pool:]), float(np.clip(alpha_t, 0.0, 1.0)))
            lo = y_hat_seq[t] - q
            hi = y_hat_seq[t] + q
            lowers[t] = lo
            uppers[t] = hi
            widths[t] = 2.0 * q
            alphas[t] = alpha_t

            if extreme_mask_seq is not None:
                m = np.asarray(extreme_mask_seq[t], dtype=bool)
                err = extreme_tail_fnr_loss(lo, hi, y_seq[t], m) if np.any(m) else 0.0
            else:
                err = float(np.mean((y_seq[t] < lo) | (y_seq[t] > hi)))
            losses[t] = err
        return {
            "lower": lowers,
            "upper": uppers,
            "width": widths,
            "loss": losses,
            "alpha_t": alphas,
        }


@dataclass
class CVMARC:
    """Conservation-Violation-Modulated Adaptive Risk Controller (ConsExtreme-NO).

    Uses the zero-overhead pre-projection physical conservation violation norm
    ``v_theta(x) = ||N_theta(x) - Pi_C(N_theta(x))||_{H_w}`` (and optional local spread)
    to modulate conformal interval radii:
        scale(x) = sigma_0 + beta_v * (v_theta(x) / v_ref) + beta_s * (sigma_hat(x) / s_ref)

    Under non-stationary climate/Reynolds-number shift, the bounded dual controller updates:
        lambda_{t+1} = clip(lambda_t + gamma * (L_{ext,t} - alpha), lambda_min, lambda_max)
    satisfying the long-run extreme risk bound |T^{-1} sum L_{ext,t} - alpha| <= C/T (Theorem 2).
    """

    alpha: float = 0.10
    gamma: float = 0.05
    beta_v: float = 0.50
    beta_s: float = 0.50
    sigma_0: float = 1.0
    lambda_min: float = 0.0
    lambda_max: float = 12.0

    v_ref_: float = 1.0
    s_ref_: float = 1.0
    lambda_init_: float = 1.0

    def compute_scale(
        self,
        violation: np.ndarray,
        local_spread: Optional[np.ndarray] = None,
        target_shape: Optional[Tuple[int, ...]] = None,
    ) -> np.ndarray:
        v = np.asarray(violation, dtype=np.float64)
        sc = self.sigma_0 + self.beta_v * (v / max(self.v_ref_, 1e-12))
        if local_spread is not None and self.beta_s > 0:
            sp = np.asarray(local_spread, dtype=np.float64)
            while sc.ndim < sp.ndim:
                sc = np.expand_dims(sc, axis=-1)
            sc = sc + self.beta_s * (sp / max(self.s_ref_, 1e-12))
        if target_shape is not None and sc.shape != target_shape:
            while sc.ndim < len(target_shape):
                sc = np.expand_dims(sc, axis=-1)
            sc = np.broadcast_to(sc, target_shape)
        return np.maximum(sc, 1e-8)

    def fit(
        self,
        y_cal: np.ndarray,
        y_hat_cal: np.ndarray,
        violation_cal: np.ndarray,
        local_spread_cal: Optional[np.ndarray] = None,
        extreme_mask_cal: Optional[np.ndarray] = None,
        n_grid: int = 400,
    ) -> "CVMARC":
        v = np.asarray(violation_cal, dtype=np.float64)
        self.v_ref_ = float(np.median(v)) if (v.size > 0 and np.median(v) > 0) else max(float(np.mean(v)), 1e-8)
        if local_spread_cal is not None:
            sp = np.asarray(local_spread_cal, dtype=np.float64)
            self.s_ref_ = float(np.median(sp)) if (sp.size > 0 and np.median(sp) > 0) else max(float(np.mean(sp)), 1e-8)
        else:
            self.s_ref_ = 1.0

        sc_cal = self.compute_scale(v, local_spread_cal, target_shape=y_cal.shape)
        crc = StaticCRC(alpha=self.alpha, loss_bound=1.0).fit(
            y_cal=y_cal,
            y_hat_cal=y_hat_cal,
            scale_cal=sc_cal,
            extreme_mask_cal=extreme_mask_cal,
            n_grid=n_grid,
        )
        self.lambda_init_ = float(np.clip(crc.lambda_hat, self.lambda_min, self.lambda_max))
        self.lambda_max = max(self.lambda_max, self.lambda_init_ * 2.5)
        return self

    def run_online(
        self,
        y_seq: np.ndarray,
        y_hat_seq: np.ndarray,
        violation_seq: np.ndarray,
        local_spread_seq: Optional[np.ndarray] = None,
        extreme_mask_seq: Optional[np.ndarray] = None,
        update_on_empty_extreme: bool = False,
        feedback_steps: int = 1,
    ) -> dict[str, np.ndarray]:
        t_len = y_seq.shape[0]
        lam = float(self.lambda_init_)
        lowers = np.zeros_like(y_seq, dtype=np.float64)
        uppers = np.zeros_like(y_seq, dtype=np.float64)
        widths = np.zeros(t_len, dtype=np.float64)
        losses = np.zeros(t_len, dtype=np.float64)
        lambdas = np.zeros(t_len, dtype=np.float64)

        if not isinstance(feedback_steps, int) or feedback_steps < 1:
            raise ValueError("feedback_steps must be a positive integer")
        for t in range(t_len):
            # Record scores offline, but release them to the controller only
            # when verification is available at the forecast issue time.
            u = t - feedback_steps
            if u >= 0:
                if extreme_mask_seq is None or np.any(extreme_mask_seq[u]) or update_on_empty_extreme:
                    lam = float(np.clip(lam + self.gamma * (losses[u] - self.alpha), self.lambda_min, self.lambda_max))

            sp_t = None if local_spread_seq is None else local_spread_seq[t]
            sc_t = self.compute_scale(violation_seq[t], sp_t, target_shape=y_hat_seq[t].shape)
            rad = lam * sc_t
            lo = y_hat_seq[t] - rad
            hi = y_hat_seq[t] + rad
            lowers[t] = lo
            uppers[t] = hi
            widths[t] = float(np.mean(2.0 * rad))
            lambdas[t] = lam

            if extreme_mask_seq is not None:
                m = np.asarray(extreme_mask_seq[t], dtype=bool)
                has_ext = bool(np.any(m))
                err = extreme_tail_fnr_loss(lo, hi, y_seq[t], m) if has_ext else 0.0
            else:
                has_ext = True
                err = float(np.mean((y_seq[t] < lo) | (y_seq[t] > hi)))
            losses[t] = err

        return {
            "lower": lowers,
            "upper": uppers,
            "width": widths,
            "loss": losses,
            "lambda_t": lambdas,
        }

from pathlib import Path
from scipy.stats import spearmanr
import json,csv
root=Path('/kaggle/input')
assert Path('/kaggle/working').is_dir()
p=next(root.rglob('fno0_forecasts.npz')).parent
d=np.load(next(root.rglob('sw_independent.npy')),mmap_mode='r')[336:]
# This analysis is exploratory, separate from the frozen comparison.
x=d[:,0].astype(float);y=d[:,10].astype(float)
nc=48
def proj(z):
 u=np.sort(z.reshape(len(z),-1),axis=1)[:,::-1]
 r=(u.cumsum(1)-x.sum((1,2))[:,None])/np.arange(1,u.shape[1]+1)
 t=r[np.arange(len(z)),(u>r).sum(1)-1]
 return np.maximum(z-t[:,None,None],0)
def rms(z):return np.sqrt(np.mean(z*z,axis=(1,2)))
rows=[]
for arch in ['fno','conv']:
 files=[np.load(p/f'{arch}{s}_forecasts.npz') for s in range(4)]
 for label in ['hard_proj','raw_proj','raw_adaptive']:
  fields=np.array([f[label] for f in files],dtype=float)
  q=proj(fields.mean(0));spread=fields.std(0)
  v=np.mean([f[label+'_v'] for f in files],axis=0)
  amp=np.ptp(x,axis=(1,2))
  # alternative preimages use a positive scale known at issue time
  unit=max(float(np.median(v[:nc])),1e-8)
  alt={'up':unit*amp,'down':unit/amp,'constant':np.full(len(x),unit)}
  scores={'off':np.zeros(len(x)),'original':v,'ensemble':rms(spread)}
  checks={}
  for k,c in alt.items():
   raw=q+c[:,None,None]
   same=proj(raw)
   checks[k]=float(np.max(np.abs(same-q)))
   assert checks[k]<1e-10
   scores[k]=rms(raw-same)
  mask=y>=np.percentile(y[:nc],95)
  e=(abs(q-y)*mask).sum((1,2))/np.maximum(1,mask.sum((1,2)))
  for key,vv in scores.items():
   ctl=CVMARC(alpha=.05,gamma=.12,beta_v=(0 if key=='off' else .75),beta_s=.35,sigma_0=.4)
   ctl.fit(y[:nc],q[:nc],vv[:nc],spread[:nc],mask[:nc])
   for name,sl in [('regular',slice(48,144)),('height',slice(144,240)),('ellipse',slice(240,336))]:
    m=mask[sl];active=m.any((1,2))
    res=ctl.run_online(y[sl],q[sl],vv[sl],spread[sl],m)
    rho=float(spearmanr(vv[sl][active],e[sl][active]).statistic) if key not in ('off','constant') else ''
    rows.append(dict(arch=arch,network=label,group=name,score=key,max_change=checks.get(key,''),rho=rho,miss=res['loss'][active].mean(),width=res['width'].mean(),active=int(active.sum())))
with open('invariance.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
