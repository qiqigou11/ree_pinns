"""Executable contracts for conventions that agent-facing docs used to restate."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v15"))
sys.path.insert(0, str(ROOT / "v1"))

import enhanced_model as v1
import ree_pinn_v15 as v15


class _ZeroPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # Value is 0, but z stays in the graph so the A-D residual can differentiate.
        z = x[:, :1]
        zero = (z - z) + self.w * 0.0
        return torch.cat([zero, zero], dim=1)


class _OnesPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        z = x[:, :1]
        ones = self.b + (z - z)
        return torch.cat([ones, ones], dim=1)


class _DepthCopy(nn.Module):
    """C = z_norm * Z_MAX, so dC/dz_phys is 1 only if autodiff divides by Z_MAX."""

    def forward(self, x):
        c = x[:, :1] * v15.Z_MAX
        return torch.cat([c, c], dim=1)


def _profile(n, cl, ch, atm_l=0.0, atm_h=0.0, par_l=0.0, par_h=0.0):
    return {
        "z": torch.linspace(0.2, 0.8, n).reshape(-1, 1),
        "clim_full": torch.zeros(n, 7),
        "CL": torch.full((n, 1), float(cl)),
        "CH": torch.full((n, 1), float(ch)),
        "CL_atm": torch.tensor([[float(atm_l)]]),
        "CH_atm": torch.tensor([[float(atm_h)]]),
        "CL_parent": float(par_l),
        "CH_parent": float(par_h),
    }


def test_fractionation_penalty_penalizes_lambda_L_above_lambda_H():
    good = v15.fractionation_penalty(
        torch.tensor([0.2, 1.0]), torch.tensor([0.8, 1.0])
    )
    equal = v15.fractionation_penalty(
        torch.tensor([0.4]), torch.tensor([0.4])
    )
    bad = v15.fractionation_penalty(
        torch.tensor([2.0, 3.0]), torch.tensor([0.1, 0.2])
    )
    assert torch.allclose(good, torch.zeros_like(good)), (
        "RULE fractionation: penalize λ_L > λ_H; compliant λ_H >= λ_L must score 0"
    )
    assert torch.allclose(equal, torch.zeros_like(equal)), (
        "RULE fractionation: penalize λ_L > λ_H; λ_L == λ_H must score 0"
    )
    assert float(bad) > 0.0, (
        "RULE fractionation: penalize λ_L > λ_H (HREE adsorption stronger than LREE); "
        "a case with λ_L > λ_H must score > 0"
    )


def test_profile_equal_data_loss_not_sample_weighted():
    profiles = {
        1: _profile(8, 0.0, 0.0),
        2: _profile(1, 10.0, 0.0),
    }
    trainer = v15.PINFTrainer(_ZeroPINN(), v15.PhysicalParams(), profiles)
    trainer.step(0, n_phys=2)
    data = trainer.hist["data"][-1]
    assert abs(data - 50.0) < 1e-4, (
        "RULE profile-equal-loss: data loss must be the unweighted mean of "
        f"per-profile MSEs (expected 50, got {data})"
    )


def test_v15_loss_weights_and_warmup_at_epoch_zero():
    profiles = {1: _profile(2, 0.0, 0.0), 2: _profile(2, 0.0, 0.0)}
    trainer = v15.PINFTrainer(_OnesPINN(), v15.PhysicalParams(), profiles)
    trainer.step(0, n_phys=2)
    expected = v15.W_DATA * 2.0 + v15.W_BOUND * 1.0
    total = trainer.hist["total"][-1]
    assert (v15.W_DATA, v15.W_PHYS, v15.W_FRAC, v15.W_BOUND, v15.WARMUP_EPOCHS) == (
        50.0, 1.0, 0.5, 10.0, 2000.0
    ), "RULE v15-loss-weights: data=50, phys=1, frac=0.5, bound=10, warmup=2000"
    assert abs(total - expected) < 1e-3, (
        "RULE v15-loss-weights: at epoch 0, total = 50*L_data + 10*L_bound "
        f"(phys and frac still in warmup); expected {expected}, got {total}"
    )


def test_v15_input_is_eight_and_heads_are_softplus():
    model = v15.REE_PINF(h=4, n=1)
    in_features = model.net[0].l.in_features
    assert in_features == 8, (
        "RULE v15-input: REE_PINF takes 8 features "
        "[z, T, P, R, CL_parent, CH_parent, CL_atm, CH_atm], "
        f"not a 5-D clay/lambda net (got {in_features})"
    )
    for name, head in (("head_L", model.head_L), ("head_H", model.head_H)):
        assert any(isinstance(mod, nn.Softplus) for mod in head), (
            f"RULE nonnegative-concentration: REE_PINF.{name} must use Softplus so C >= 0"
        )
    y = model(torch.zeros(3, 8))
    assert y.shape == (3, 2)
    assert torch.all(y >= 0), (
        "RULE nonnegative-concentration: REE_PINF concentrations must be >= 0"
    )


def test_autodiff_residual_divides_by_z_max():
    pinn = _DepthCopy()
    params = v15.PhysicalParams()
    z = torch.tensor([[0.25], [0.5]])
    clim = torch.zeros(2, 3)
    cp_l = torch.tensor([[10.0]])
    cp_h = torch.tensor([[4.0]])
    got = v15.advect_diffuse_residual(pinn, params, z, clim, cp_l, cp_h)

    lam_l, lam_h = params.get_lambda(clim[:, 0:1], clim[:, 1:2], clim[:, 2:3])
    conc = z * v15.Z_MAX
    dcdz = torch.ones_like(z)
    resid_l = dcdz + lam_l * (conc - (cp_l + 1e-8))
    resid_h = dcdz + lam_h * (conc - (cp_h + 1e-8))
    expect = torch.mean((resid_l / (conc + 1.0)) ** 2) + torch.mean(
        (resid_h / (conc + 1.0)) ** 2
    )
    unscaled = torch.ones_like(z) * v15.Z_MAX
    resid_l_bad = unscaled + lam_l * (conc - (cp_l + 1e-8))
    resid_h_bad = unscaled + lam_h * (conc - (cp_h + 1e-8))
    bad = torch.mean((resid_l_bad / (conc + 1.0)) ** 2) + torch.mean(
        (resid_h_bad / (conc + 1.0)) ** 2
    )
    assert torch.allclose(got, expect, rtol=1e-5, atol=1e-6), (
        "RULE z-scale: dC/dz_norm must be divided by Z_MAX before the steady A-D residual"
    )
    assert not torch.allclose(got, bad, rtol=1e-3, atol=1e-4), (
        "RULE z-scale: residual matched the unscaled derivative (missing / Z_MAX)"
    )


def test_parent_boundary_is_last_row_not_horizon_parent():
    grouped = pd.DataFrame(
        {
            "Depth_m": [0.2, 5.0, 10.0],
            "CL": [1.0, 100.0, 3.0],
            "CH": [2.0, 200.0, 4.0],
            "Horizon": ["A", "Parent rock", "C"],
        }
    )
    cl_atm, ch_atm, cl_par, ch_par = v15.profile_boundary_concentrations(grouped)
    assert (cl_atm, ch_atm) == (1.0, 2.0), (
        "RULE surface-boundary: C_atm is the mean of samples with Depth_m < 1"
    )
    assert (cl_par, ch_par) == (3.0, 4.0), (
        "RULE parent-boundary: C_parent is the last sample in the profile group, "
        "not the mean of Horizon rows containing 'Parent'"
    )

    deep_only = pd.DataFrame(
        {"Depth_m": [2.0, 4.0], "CL": [10.0, 30.0], "CH": [1.0, 5.0]}
    )
    cl_atm, ch_atm, cl_par, ch_par = v15.profile_boundary_concentrations(deep_only)
    assert (cl_atm, ch_atm, cl_par, ch_par) == (20.0, 3.0, 30.0, 5.0), (
        "RULE surface-boundary: with no Depth_m < 1, C_atm is the mean of the first two rows; "
        "RULE parent-boundary: C_parent stays the last row"
    )


def test_v15_optimizer_is_adamw_cosine():
    profiles = {1: _profile(2, 0.0, 0.0)}
    trainer = v15.PINFTrainer(_ZeroPINN(), v15.PhysicalParams(), profiles)
    group = trainer.opt.param_groups[0]
    assert isinstance(trainer.opt, torch.optim.AdamW), (
        "RULE v15-optim: PINFTrainer must use AdamW"
    )
    assert group["lr"] == 1e-3 and group["weight_decay"] == 1e-4, (
        "RULE v15-optim: AdamW lr=1e-3 and weight_decay=1e-4"
    )
    assert isinstance(trainer.sched, torch.optim.lr_scheduler.CosineAnnealingLR), (
        "RULE v15-schedule: PINFTrainer must use CosineAnnealingLR, not ReduceLROnPlateau"
    )
    assert trainer.sched.T_max == 8000 and trainer.sched.eta_min == 1e-6, (
        "RULE v15-schedule: CosineAnnealingLR T_max=8000 and eta_min=1e-6"
    )


def test_climate_normalization_constants():
    assert v15.Z_MAX == 33.0, "RULE climate-norm: Z_MAX must be 33.0"
    assert (v15.T_MEAN, v15.T_STD) == (290.62, 3.78), (
        "RULE climate-norm: T_MEAN=290.62 and T_STD=3.78"
    )
    assert (v15.P_MEAN, v15.P_STD) == (1604.84, 710.27), (
        "RULE climate-norm: P_MEAN=1604.84 and P_STD=710.27"
    )
    assert (v15.R_MEAN, v15.R_STD) == (0.5210, 0.2310), (
        "RULE climate-norm: R_MEAN=0.5210 and R_STD=0.2310"
    )


def test_repo_data_paths_are_the_shipped_csvs():
    assert v15.DATA.endswith(
        os.path.join("ree_pinns", "data", "REE_samples_20260424_with_climate.csv")
    ), "RULE repo-data: DATA must be ree_pinns/data/REE_samples_20260424_with_climate.csv"
    assert v15.LIT.endswith(
        os.path.join("ree_pinns", "data", "REE_literature_20260424.csv")
    ), "RULE repo-data: LIT must be ree_pinns/data/REE_literature_20260424.csv"
    assert "/Users/" not in v15.DATA and "/Users/" not in v15.LIT, (
        "RULE repo-data: sample paths must be repo-relative, not a machine home directory"
    )
    assert os.path.isfile(v15.DATA) and os.path.isfile(v15.LIT), (
        "RULE repo-data: the trainer's CSV paths must exist in the repo"
    )
    samples = pd.read_csv(v15.DATA, nrows=5)
    literature = pd.read_csv(v15.LIT, nrows=5)
    required = (
        ["Depth_m", "literature_id", "T_annual_mean_K", "P_annual_mean_mm_yr", "runoff_m_yr"]
        + v15.LREE_COLS
        + v15.HREE_COLS
    )
    missing = [col for col in required if col not in samples.columns]
    assert not missing, (
        "RULE repo-data: REE_samples_20260424_with_climate.csv is missing columns "
        f"the trainer reads: {missing}"
    )
    assert {"id", "parent_rock"} <= set(literature.columns), (
        "RULE repo-data: REE_literature_20260424.csv must include id and parent_rock"
    )


def test_v1_default_hree_adsorption_exceeds_lree():
    physics = v1.EnhancedREEPhysics({})
    assert physics.k_ads_HREE > physics.k_ads_LREE, (
        "RULE hree-adsorption: default k_ads_HREE must exceed k_ads_LREE "
        f"(got H={physics.k_ads_HREE}, L={physics.k_ads_LREE})"
    )


def test_v1_loss_weights():
    bare = v1.EnhancedREESimulator()
    assert bare.lambda_dict == {"physics": 1.0, "obs": 0.0, "bc": 1.0}, (
        "RULE v1-loss-weights: without observations, weights are physics=1, obs=0, bc=1 "
        f"(got {bare.lambda_dict})"
    )
    observed = v1.EnhancedREESimulator(
        obs_data={
            "t": np.array([0.0, 1.0]),
            "z": np.array([0.1, 0.4]),
            "C_LREE": np.array([0.1, 0.2]),
            "C_HREE": np.array([0.05, 0.08]),
        }
    )
    assert observed.lambda_dict == {"physics": 1.0, "obs": 10.0, "bc": 1.0}, (
        "RULE v1-loss-weights: with observations, weights are physics=1, obs=10, bc=1 "
        f"(got {observed.lambda_dict})"
    )


def test_v1_concentrations_are_nonnegative():
    model = v1.EnhancedREE_PINN(input_dim=2, use_modulator=False, n_env_features=0)
    last = model.output_layer[-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.fill_(-50.0)
    c_l, c_h = model(torch.zeros(4, 1), torch.zeros(4, 1), None)
    assert torch.all(c_l >= 0) and torch.all(c_h >= 0), (
        "RULE nonnegative-concentration: EnhancedREE_PINN concentrations must be >= 0 (softplus)"
    )


def test_v1_pde_residual_sign():
    class _Quadratic(nn.Module):
        def forward(self, t, z, env_features=None):
            # C = z^2. Time derivative is identically 0 and still depends on t.
            field = z ** 2 + (t - t)
            return field, field

    diffusion = 0.01
    velocity = 1e-4
    k_lree = 0.1
    k_hree = 0.5
    physics = v1.EnhancedREEPhysics(
        {
            "D": diffusion,
            "u": velocity,
            "k_ads_LREE": k_lree,
            "k_ads_HREE": k_hree,
            "S_LREE": 0.0,
            "S_HREE": 0.0,
        }
    )
    depth = torch.tensor([[0.2], [0.5], [0.8]])
    time = torch.tensor([[1.0], [2.0], [3.0]])
    residual_l, residual_h = physics.compute_physics_residuals(
        _Quadratic(), time, depth, None
    )
    # C = z^2 => dC/dt = 0, dC/dz = 2z, d2C/dz2 = 2, S = 0
    # residual = dC/dt - D*d2C/dz2 + u*dC/dz + k*C - S
    advection = -diffusion * 2.0 + velocity * (2.0 * depth)
    expect_l = advection + k_lree * (depth ** 2)
    expect_h = advection + k_hree * (depth ** 2)
    if not (
        torch.allclose(residual_l, expect_l, rtol=1e-5, atol=1e-6)
        and torch.allclose(residual_h, expect_h, rtol=1e-5, atol=1e-6)
    ):
        raise AssertionError(
            "RULE v1-pde: residual must be dC/dt - D*d2C/dz2 + u*dC/dz + k*C - S "
            "(equation dC/dt = D*d2C/dz2 - u*dC/dz - k*C + S)"
        )


def test_env_features_align_to_requested_depths():
    interpolator = v1.EnvDataInterpolator(
        {
            "pH": {"z": np.array([0.0, 1.0]), "values": np.array([5.0, 7.0])},
            "clay": {"z": np.array([0.0, 1.0]), "values": np.array([0.1, 0.9])},
        }
    )
    out = interpolator.interpolate(np.array([0.0, 0.5, 1.0]))
    assert out.shape == (3, 2), (
        "RULE env-align: interpolated environment features must have one row per requested depth"
    )
    assert np.allclose(out[:, 0], [5.0, 6.0, 7.0]), (
        "RULE env-align: pH must be linearly interpolated onto the requested depths"
    )
    assert np.allclose(out[:, 1], [0.1, 0.5, 0.9]), (
        "RULE env-align: clay must be linearly interpolated onto the requested depths"
    )
