"""Matched PINN experiments for periodic 2D incompressible Navier–Stokes flow."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import platform
import time

# Use a single BLAS thread in each independent CPU run.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.stats import qmc


TAU = 2 * np.pi
CASES = ("taylor_green", "forced_multimode")
METHODS = ("standard", "cartesian", "polar")
SEEDS = (11, 23, 37, 53, 71)
VALUE, DX, DY, DT, LAPLACIAN = range(5)


@dataclass(frozen=True)
class Config:
    width: int = 24
    interior: int = 512
    initial: int = 256
    gauge: int = 32
    adam: int = 900
    lbfgs: int = 400
    initial_weight: float = 10.0
    derivative_weight: float = 1.0
    polar_scale: float = 0.5
    grid: int = 48
    time_slices: int = 11


def reference(case, points):
    """Return analytic field jets and forcing on the supplied space-time points."""
    x, y, t = points.T
    if case == "taylor_green":
        nu = 0.01
        stream_modes = ((1, 1, 0.5, 2 * nu, 0.0, 0.0), (1, -1, 0.5, 2 * nu, 0.0, 0.0))
        pressure_modes = ((2, 0, -0.25, 4 * nu, 0.0, 0.0), (0, 2, -0.25, 4 * nu, 0.0, 0.0))
    elif case == "forced_multimode":
        nu = 0.05
        stream_modes = (
            (1, 1, 0.40, 0.35, 0.0, 0.0),
            (1, -1, 0.40, 0.35, 0.0, 0.0),
            (2, -1, 0.22, 0.15, 0.0, 0.55),
            (1, 2, 0.12, 0.20, -np.pi / 2, -0.30),
        )
        pressure_modes = (
            (1, -1, 0.28, 0.25, 0.0, 0.20),
            (2, 1, 0.16, 0.10, 0.10 - np.pi / 2, 0.40),
        )
    else:
        raise ValueError(f"Unknown case {case!r}")

    fields = np.zeros((5, len(points), 3), dtype=np.float64)
    for k, ell, amplitude, decay, phase, omega in stream_modes:
        phase = k * x + ell * y + phase + omega * t
        a = amplitude * np.exp(-decay * t)
        sine, cosine = a * np.sin(phase), a * np.cos(phase)
        direction = np.array([-ell, k])
        fields[VALUE, :, :2] += sine[:, None] * direction
        fields[DX, :, :2] += k * cosine[:, None] * direction
        fields[DY, :, :2] += ell * cosine[:, None] * direction
        fields[DT, :, :2] += (-decay * sine + omega * cosine)[:, None] * direction
        fields[LAPLACIAN, :, :2] -= (k*k + ell*ell) * sine[:, None] * direction

    for k, ell, amplitude, decay, phase, omega in pressure_modes:
        anchor = phase + omega * t
        angle = k * x + ell * y + anchor
        a = amplitude * np.exp(-decay * t)
        cosine = a * np.cos(angle)
        sine = a * np.sin(angle)
        fields[VALUE, :, 2] += cosine - a * np.cos(anchor)
        fields[DX, :, 2] -= k * sine
        fields[DY, :, 2] -= ell * sine
        fields[DT, :, 2] -= decay * (cosine - a * np.cos(anchor))
        fields[DT, :, 2] -= omega * (sine - a * np.sin(anchor))
        fields[LAPLACIAN, :, 2] -= (k*k + ell*ell) * cosine

    force = np.zeros((len(points), 2))
    if case == "forced_multimode":
        force = momentum(fields, nu, force)
    return fields, force, nu


def momentum(fields, nu, force):
    velocity = fields[VALUE, :, :2]
    return (
        fields[DT, :, :2]
        + velocity[:, 0, None] * fields[DX, :, :2]
        + velocity[:, 1, None] * fields[DY, :, :2]
        + fields[[DX, DY], :, 2].T
        - nu * fields[LAPLACIAN, :, :2]
        - force
    )


def velocity_jacobian(fields):
    return fields[DX:DY+1, :, :2].transpose(1, 2, 0)


def transpose(matrices):
    return matrices.swapaxes(-1, -2)


def polar_factors(jacobian, scale):
    """Factor the bounded, orientation-preserving proxy F into R @ S."""
    norm_factor = np.sqrt(1 + scale**2 * np.sum(jacobian**2, axis=(1, 2), keepdims=True))
    proxy = np.eye(2) + scale * jacobian / norm_factor
    pair = np.stack((proxy[:, 0, 0] + proxy[:, 1, 1], proxy[:, 1, 0] - proxy[:, 0, 1]), axis=1)
    pair_norm = np.linalg.norm(pair, axis=1, keepdims=True)
    unit_pair = pair / pair_norm
    cosine, sine = unit_pair.T
    rotation = np.stack((cosine, -sine, sine, cosine), axis=1).reshape(-1, 2, 2)
    stretch = transpose(rotation) @ proxy
    return rotation, stretch, (proxy, norm_factor, unit_pair, pair_norm)


def polar_loss(jacobian, targets, scale):
    rotation, stretch, (proxy, norm_factor, unit_pair, pair_norm) = polar_factors(jacobian, scale)
    delta_r, delta_s = rotation - targets[0], stretch - targets[1]
    weight = 1 / (len(jacobian) * scale**2)
    loss = weight * (np.sum(delta_r**2) + np.sum(delta_s**2))

    stretch_bar = 2 * weight * delta_s
    rotation_bar = 2 * weight * delta_r + proxy @ transpose(stretch_bar)
    proxy_bar = rotation @ stretch_bar
    unit_bar = np.stack(
        (rotation_bar[:, 0, 0] + rotation_bar[:, 1, 1],
         rotation_bar[:, 1, 0] - rotation_bar[:, 0, 1]),
        axis=1,
    )
    pair_bar = (unit_bar - unit_pair * np.sum(unit_bar * unit_pair, axis=1, keepdims=True)) / pair_norm
    proxy_bar[:, 0, 0] += pair_bar[:, 0]
    proxy_bar[:, 1, 1] += pair_bar[:, 0]
    proxy_bar[:, 1, 0] += pair_bar[:, 1]
    proxy_bar[:, 0, 1] -= pair_bar[:, 1]
    inner = np.sum(proxy_bar * jacobian, axis=(1, 2), keepdims=True)
    jacobian_bar = (scale / norm_factor) * (
        proxy_bar - (scale / norm_factor)**2 * jacobian * inner
    )
    return loss, jacobian_bar


def periodic_input(points):
    x, y, t = points.T
    sx, cx, sy, cy = np.sin(x), np.cos(x), np.sin(y), np.cos(y)
    values = np.zeros((5, len(points), 5), dtype=np.float64)
    values[VALUE] = np.stack((sx, cx, sy, cy, 2*t - 1), axis=1)
    values[DX, :, 0], values[DX, :, 1] = cx, -sx
    values[DY, :, 2], values[DY, :, 3] = cy, -sy
    values[DT, :, -1] = 2
    values[LAPLACIAN, :, :4] = -values[VALUE, :, :4]
    return values


class Network:
    """Tanh MLP with exact spatial and temporal differentiation in NumPy."""

    def __init__(self, width):
        dimensions = (5, width, width, width, 3)
        self.layers = []
        offset = 0
        for inputs, outputs in zip(dimensions[:-1], dimensions[1:]):
            end_weights = offset + inputs * outputs
            end_biases = end_weights + outputs
            self.layers.append((inputs, outputs, slice(offset, end_weights), slice(end_weights, end_biases)))
            offset = end_biases
        self.size = offset

    def initialize(self, seed):
        rng = np.random.default_rng(seed)
        weights = np.zeros(self.size)
        for inputs, outputs, ws, _ in self.layers:
            limit = np.sqrt(6.0 / (inputs + outputs))
            weights[ws] = rng.uniform(-limit, limit, size=inputs * outputs)
        return weights

    def forward(self, weights, jets):
        cache = []
        for index, (inputs, outputs, ws, bs) in enumerate(self.layers):
            matrix = weights[ws].reshape(inputs, outputs)
            linear = jets @ matrix
            linear[VALUE] += weights[bs]
            if index == len(self.layers) - 1:
                cache.append((jets, matrix, None))
                return linear, cache
            value = np.tanh(linear[VALUE])
            first = 1 - value**2
            second = -2 * value * first
            squared = linear[DX]**2 + linear[DY]**2
            cache.append((jets, matrix, (linear, value, first, second, squared)))
            jets = linear * first
            jets[VALUE] = value
            jets[LAPLACIAN] += second * squared
        raise RuntimeError("The network needs an output layer")

    def backward(self, output_bar, cache):
        weights_bar = np.empty(self.size)
        for (_, outputs, ws, bs), (inputs, matrix, tanh_cache) in zip(
            reversed(self.layers), reversed(cache)
        ):
            if tanh_cache is not None:
                linear, value, first, second, squared = tanh_cache
                third = -2 * first * (1 - 3 * value**2)
                linear_bar = output_bar * first
                linear_bar[VALUE] += second * np.sum(output_bar[1:] * linear[1:], axis=0)
                linear_bar[VALUE] += third * output_bar[LAPLACIAN] * squared
                laplace_bar = 2 * second * output_bar[LAPLACIAN]
                linear_bar[DX:DY+1] += laplace_bar * linear[DX:DY+1]
            else:
                linear_bar = output_bar
            weights_bar[ws] = (inputs.reshape(-1, inputs.shape[-1]).T @ linear_bar.reshape(-1, outputs)).ravel()
            weights_bar[bs] = np.sum(linear_bar[VALUE], axis=0)
            output_bar = linear_bar @ matrix.T
        return weights_bar


def training_data(case, seed, cfg):
    # Independent scrambled Sobol sets, shared by the methods within each seed.
    interior = qmc.Sobol(3, scramble=True, seed=seed + 1000).random_base2(int(math.log2(cfg.interior)))
    interior[:, :2] *= TAU
    initial_xy = TAU * qmc.Sobol(2, scramble=True, seed=seed + 2000).random_base2(int(math.log2(cfg.initial)))
    initial = np.column_stack((initial_xy, np.zeros(cfg.initial)))
    gauge = np.column_stack((np.zeros((cfg.gauge, 2)), (np.arange(cfg.gauge) + 0.5) / cfg.gauge))
    _, force, nu = reference(case, interior)
    initial_fields, _, _ = reference(case, initial)
    return periodic_input(np.vstack((interior, initial, gauge))), force, nu, initial_fields


def objective(network, case, method, seed, cfg):
    inputs, force, nu, initial = training_data(case, seed, cfg)
    target_j = velocity_jacobian(initial)
    target_polar = polar_factors(target_j, cfg.polar_scale)[:2] if method == "polar" else None
    i0, i1 = cfg.interior, cfg.interior + cfg.initial

    def evaluate(weights):
        fields, cache = network.forward(weights, inputs)
        field_bar = np.zeros_like(fields)
        bulk = fields[:, :i0]
        initial_prediction = fields[:, i0:i1]
        residual = momentum(bulk, nu, force)
        divergence = bulk[DX, :, 0] + bulk[DY, :, 1]
        initial_error = initial_prediction[VALUE, :, :2] - initial[VALUE, :, :2]
        gauge_error = fields[VALUE, i1:, 2]

        # Mean over points of the squared Euclidean norm for each field term.
        components = {
            "momentum": np.sum(residual**2) / i0,
            "divergence": np.mean(divergence**2),
            "initial": np.sum(initial_error**2) / cfg.initial,
            "gauge": np.mean(gauge_error**2),
            "derivative": 0.0,
        }
        mom_bar = 2 * residual / i0
        div_bar = 2 * divergence / i0
        u, v = bulk[VALUE, :, :2].T
        field_bar[VALUE, :i0, 0] = np.sum(mom_bar * bulk[DX, :, :2], axis=1)
        field_bar[VALUE, :i0, 1] = np.sum(mom_bar * bulk[DY, :, :2], axis=1)
        field_bar[DX, :i0, :2] = u[:, None] * mom_bar
        field_bar[DY, :i0, :2] = v[:, None] * mom_bar
        field_bar[DX, :i0, 0] += div_bar
        field_bar[DY, :i0, 1] += div_bar
        field_bar[DX, :i0, 2] = mom_bar[:, 0]
        field_bar[DY, :i0, 2] = mom_bar[:, 1]
        field_bar[DT, :i0, :2] = mom_bar
        field_bar[LAPLACIAN, :i0, :2] = -nu * mom_bar
        field_bar[VALUE, i0:i1, :2] = 2 * cfg.initial_weight * initial_error / cfg.initial
        field_bar[VALUE, i1:, 2] = 2 * gauge_error / cfg.gauge

        if method != "standard":
            jacobian = velocity_jacobian(initial_prediction)
            if method == "cartesian":
                delta = jacobian - target_j
                components["derivative"] = np.sum(delta**2) / cfg.initial
                jacobian_bar = 2 * delta / cfg.initial
            else:
                components["derivative"], jacobian_bar = polar_loss(jacobian, target_polar, cfg.polar_scale)
            field_bar[DX:DY+1, i0:i1, :2] = cfg.derivative_weight * jacobian_bar.transpose(2, 0, 1)

        base = components["momentum"] + components["divergence"] + cfg.initial_weight * components["initial"] + components["gauge"]
        loss = base + cfg.derivative_weight * components["derivative"]
        return loss, network.backward(field_bar, cache), {"base": base, **components}

    return evaluate


def evaluation_grid(grid, time_slices):
    spatial = TAU * (np.arange(grid) + 0.5) / grid
    times = (np.arange(time_slices) + 0.5) / time_slices
    t, y, x = np.meshgrid(times, spatial, spatial, indexing="ij")
    return np.column_stack((x.ravel(), y.ravel(), t.ravel()))


def predict(network, weights, points):
    return np.concatenate(
        [network.forward(weights, periodic_input(chunk))[0] for chunk in np.array_split(points, max(1, math.ceil(len(points)/1024)))],
        axis=1,
    )


def relative_l2(error, reference_values):
    return np.linalg.norm(error.ravel()) / np.linalg.norm(reference_values.ravel())


def evaluate_test(network, weights, case, cfg):
    points = evaluation_grid(cfg.grid, cfg.time_slices)
    exact, force, nu = reference(case, points)
    fields = predict(network, weights, points)
    errors = fields[VALUE] - exact[VALUE]
    sim_p = fields[VALUE, :, 2].reshape(cfg.time_slices, -1)
    ref_p = exact[VALUE, :, 2].reshape(cfg.time_slices, -1)
    p0 = sim_p - sim_p.mean(axis=1, keepdims=True)
    p_star0 = ref_p - ref_p.mean(axis=1, keepdims=True)
    div = fields[DX, :, 0] + fields[DY, :, 1]
    residual = momentum(fields, nu, force)
    return {
        "velocity_rel_l2": float(relative_l2(errors[:, :2], exact[VALUE, :, :2])),
        "pressure_rel_l2": float(relative_l2(p0 - p_star0, p_star0)),
        "divergence_rms": float(np.sqrt(np.mean(div**2))),
        "momentum_rms": float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_one(case, method, seed, cfg, out):
    network = Network(cfg.width)
    weights = network.initialize(seed)
    evaluate = objective(network, case, method, seed, cfg)
    history = []
    calls = 0

    def closure(params, stage):
        nonlocal calls
        loss, grad, components = evaluate(params)
        calls += 1
        if not np.isfinite(loss) or not np.all(np.isfinite(grad)):
            raise FloatingPointError(f"Non-finite objective {case} {method} seed={seed} evaluation={calls}")
        history.append({"evaluation": calls, "stage": stage, "total": loss, **components})
        return loss, grad

    m, v = np.zeros_like(weights), np.zeros_like(weights)
    start = time.process_time()
    for step in range(1, cfg.adam + 1):
        _, grad = closure(weights, "adam")
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        learning_rate = 0.003 * (0.1 + 0.9 * (1 + np.cos(np.pi * (step - 1) / max(1, cfg.adam - 1))) / 2)
        weights -= learning_rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    result = minimize(
        lambda params: closure(params, "lbfgs"),
        weights,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": cfg.lbfgs, "maxfun": 2*cfg.lbfgs + 20, "maxcor": 20, "ftol": 1e-14, "gtol": 1e-9},
    )
    elapsed = time.process_time() - start
    final_loss, _, final_components = evaluate(result.x)
    metrics = {
        "case": case,
        "method": method,
        "seed": seed,
        **evaluate_test(network, result.x, case, cfg),
        "train_base": final_components["base"],
        "train_total": final_loss,
        "cpu_seconds": elapsed,
        "optimizer_evaluations": calls,
        "lbfgs_iterations": int(result.nit),
        "lbfgs_status": str(result.message),
    }
    stem = f"{case}_{method}_{seed}"
    np.savez_compressed(out / f"{stem}.npz", weights=result.x, width=cfg.width)
    write_csv(out / f"{stem}_history.csv", history)
    print(f"{stem:30} velocity={metrics['velocity_rel_l2']:.4e} pressure={metrics['pressure_rel_l2']:.4e} cpu={elapsed:.2f}s", flush=True)
    return metrics


def self_check():
    """Independently check NumPy differentiation, algebra, and PDE signs."""
    rng = np.random.default_rng(603)
    points = rng.uniform([0, 0, 0], [TAU, TAU, 1], size=(24, 3))
    scale = 0.5
    matrices = np.concatenate((rng.standard_normal((200, 2, 2)), 1000*rng.standard_normal((200, 2, 2)),
                               np.zeros((1, 2, 2)), np.array([[[1, 0], [0, -1]], [[0, -1], [1, 0]]])))
    rotation, stretch, (proxy, *_) = polar_factors(matrices, scale)
    left, values, right_t = np.linalg.svd(proxy)
    expected_stretch = (transpose(right_t) * values[:, None, :]) @ right_t
    checks = {
        "polar_rotation_vs_svd_max_abs": float(np.max(np.abs(rotation - left @ right_t))),
        "polar_stretch_vs_svd_max_abs": float(np.max(np.abs(stretch - expected_stretch))),
        "polar_orthogonality_max_abs": float(np.max(np.abs(transpose(rotation) @ rotation - np.eye(2)))),
        "polar_reconstruction_max_abs": float(np.max(np.abs(rotation @ stretch - proxy))),
        "polar_min_stretch_eigenvalue": float(np.linalg.eigvalsh(stretch).min()),
    }
    assert min(np.linalg.det(rotation)) > 0 and checks["polar_min_stretch_eigenvalue"] > 0
    assert max(value for key, value in checks.items() if key.endswith("max_abs")) < 1e-12

    cfg = Config(width=8, interior=32, initial=16, gauge=8)
    model = Network(cfg.width)
    weights = model.initialize(11)
    direction = rng.standard_normal(model.size)
    direction /= np.linalg.norm(direction)
    step = 1e-5
    for case in CASES:
        exact, force, nu = reference(case, points)
        derivatives = finite_difference(lambda xy: reference(case, xy)[0][VALUE], points)
        fd_residual = momentum(derivatives, nu, force)
        checks[f"{case}_reference_fd_momentum_max_abs"] = float(np.max(np.abs(fd_residual)))
        div = derivatives[DX, :, 0] + derivatives[DY, :, 1]
        checks[f"{case}_reference_fd_divergence_max_abs"] = float(np.max(np.abs(div)))
        assert np.max(np.abs(momentum(exact, nu, force))) < 1e-12
        assert np.max(np.abs(fd_residual)) < 2e-7 and np.max(np.abs(div)) < 2e-7
        for method in METHODS:
            evaluate = objective(model, case, method, 11, cfg)
            grad = evaluate(weights)[1]
            approx = (evaluate(weights + step*direction)[0] - evaluate(weights - step*direction)[0]) / (2*step)
            error = abs(approx - grad @ direction)
            checks[f"{case}_{method}_backprop_absolute_error"] = float(error)
            assert error < 2e-7

    direct = predict(model, weights, points)
    numeric = finite_difference(lambda z: predict(model, weights, z)[VALUE], points)
    checks["network_coordinate_derivative_max_abs"] = float(np.max(np.abs(direct - numeric)))
    assert checks["network_coordinate_derivative_max_abs"] < 2e-6
    periodic = predict(model, weights, points + [TAU, -TAU, 0])
    checks["network_periodicity_max_abs"] = float(np.max(np.abs(direct - periodic)))
    assert checks["network_periodicity_max_abs"] < 1e-12
    return checks


def finite_difference(values, points, step=2e-4):
    center = values(points)
    estimate = np.zeros((5, *center.shape))
    estimate[VALUE] = center
    for index in range(3):
        shift = np.eye(3)[index] * step
        plus = values(points + shift)
        minus = values(points - shift)
        estimate[DX + index] = (plus - minus) / (2 * step)
        if index < 2:
            estimate[LAPLACIAN] += (plus - 2*center + minus) / step**2
    return estimate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=1, help="parallel independent single-thread CPU runs")
    parser.add_argument("--quick", action="store_true", help="one seed with shortened optimization")
    parser.add_argument("--check", action="store_true", help="run mathematical checks without training")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--initial-points", type=int, help="override the power-of-two Sobol sample count at t=0")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    checks = self_check()
    (args.output / "verification.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    if args.check:
        print(json.dumps(checks, indent=2))
        return
    cases, methods = args.case or CASES, args.method or METHODS
    seeds = args.seed or ([SEEDS[0]] if args.quick else SEEDS)
    cfg = Config(interior=64, initial=32, gauge=8, adam=40, lbfgs=15, grid=20, time_slices=3) if args.quick else Config()
    if args.initial_points is not None:
        count = args.initial_points
        if count < 2 or count & (count - 1):
            raise SystemExit("--initial-points must be a power of two of at least 2")
        from dataclasses import replace
        cfg = replace(cfg, initial=count)
    environment = {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "system": platform.platform(), "machine": platform.machine(),
        "blas_threads_per_run": 1, "parallel_jobs": args.jobs,
        "cases": list(cases), "methods": list(methods), "seeds": list(seeds),
        "settings": asdict(cfg),
    }
    (args.output / "experiment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    tasks = [(case, method, seed, cfg, args.output) for case in cases for seed in seeds for method in methods]
    if args.jobs == 1:
        rows = [train_one(*job) for job in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(train_one, *job) for job in tasks]
            rows = [future.result() for future in futures]
    write_csv(args.output / "metrics.csv", rows)


if __name__ == "__main__":
    main()
