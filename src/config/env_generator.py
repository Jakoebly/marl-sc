"""
Generates environment configs of any size from the rules behind the five thesis environments, so
that a larger environment differs from the 3-warehouse, 5-SKU one only in its size.

At 3 warehouses and 5 SKUs the generator reproduces ``config_files/environments/env_<variant>_3WH5SKU.yaml``
up to the rounding in those files: they round two SKU weights to 1 and 10 (the rule gives 0.9487
and 9.487), and in the SKU-heterogeneous file SKU 0 has an action range of 60 where its own rule
gives 67. Rules, per variant (``VARIANTS``):

- SKU weights: log-spaced from 0.3 to 30 when the SKUs are heterogeneous (``sku_hetero``,
  ``combined_hetero``), otherwise 1.
- Order rates per region: 4 everywhere, or, when demand is heterogeneous (``demand_hetero``,
  ``combined_hetero``), spread linearly from 7 in the first region to 1 in the last (mean 4).
- Quantity rates ``c / weight``, the same in every region, with ``c`` chosen so that the expected
  weighted demand is 66.7 weight units per warehouse and step (200.1 at 3 warehouses, the thesis
  value). Every SKU then carries the same share of the weight that flows through the network.
- Lost-sales penalty per unit: the weight times a multiple that falls from 20 (lightest SKU) over
  10, 5 and 4 to 3 (heaviest SKU), placed at even steps of the log-weight range and interpolated in
  log space in between (the multiples of step 3 of the paper plan); 5 per unit for unit weights.
- Geography: one continent (home region 50 km away, every other region 500 km; outbound rates 0.05
  and 0.5 per unit of weight), or, when costs are heterogeneous (``cost_hetero``,
  ``combined_hetero``), two continents: the first ``round(2 * W / 3)`` warehouses on one, the rest
  on the other (home 50 km, same continent 200 km, other continent 5000 km; rates 0.05, 0.15 and
  1.5). Region ``i`` is the home region of warehouse ``i``.
- Action range per SKU ``max(2, round(1.5 * max_i mu_ik))`` and initial inventory
  ``round(mu_ik * L + 3.09 * sqrt(mu_ik * L))``, with ``mu_ik`` the expected home demand per step
  and lead time ``L = 3``; episode length 100; holding cost 1 and inbound rate 1 per unit of
  weight; no fixed costs; no capacity limit.
- Components as in every current environment: Poisson demand with ``min_quantity_per_sku: 0``,
  greedy allocation, fixed lead times, the ``closest`` lost-sales handler, and the cost reward with
  scope ``agent``.

Only 3 warehouses are compared with the thesis files. For other warehouse counts, the linear
order-rate spread and the two-thirds split of the continents are this module's defaults.

Write a config from the repository root:

    python -m src.config.env_generator --warehouses 3 --skus 50 --variant sku_hetero

``--out`` sets the file (default ``config_files/environments/scaled/env_<variant>_<W>WH<K>SKU.yaml``)
and ``--feature-config`` the observation features (default: the locked MAPPO-PS features that every
main environment file uses).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from src.config.loader import load_environment_config


@dataclass(frozen=True)
class Variant:
    """Which of the three heterogeneities of the thesis an environment has."""

    demand: bool # Order rates spread across regions
    cost: bool # Two continents with expensive shipments between them
    sku: bool # SKU weights spread over two decades


VARIANTS = {
    "symmetric": Variant(demand=False, cost=False, sku=False),
    "demand_hetero": Variant(demand=True, cost=False, sku=False),
    "cost_hetero": Variant(demand=False, cost=True, sku=False),
    "sku_hetero": Variant(demand=False, cost=False, sku=True),
    "combined_hetero": Variant(demand=True, cost=True, sku=True),
}

# Observation features of every main environment file (the locked thesis MAPPO-PS features)
DEFAULT_FEATURE_CONFIG = "config_files/features/features_E0/feature_config_mappo_ps_E0.yaml"
DEFAULT_OUT_DIR = Path("config_files/environments/scaled")

# Demand
THROUGHPUT_PER_WAREHOUSE = 200.1 / 3 # Expected weighted demand per warehouse and step
MEAN_ORDERS = 4.0 # Order rate of every region under homogeneous demand
ORDER_SPREAD = (7.0, 1.0) # Order rates of the first and the last region under heterogeneous demand
PROBABILITY_SKUS = 0.667 # Probability that an order asks for a given SKU

# SKUs
WEIGHT_RANGE = (0.3, 30.0) # Lightest and heaviest SKU weight
PENALTY_MULTIPLES = (20.0, 10.0, 5.0, 4.0, 3.0) # Penalty per unit over weight, lightest to heaviest SKU
UNIT_WEIGHT_PENALTY = 5.0 # Penalty per unit when every weight is 1

# Geography: (distance in km, outbound rate per unit of weight)
HOME = (50, 0.05)
ONE_CONTINENT = (500, 0.5)
SAME_CONTINENT = (200, 0.15)
OTHER_CONTINENT = (5000, 1.5)

# Stock and costs
LEAD_TIME = 3
EPISODE_LENGTH = 100
SAFETY_FACTOR = 3.09 # z of the initial base stock (the 99.9% normal quantile)
RANGE_FACTOR = 1.5 # Action range over the expected home demand, room to recover from stock-outs
MIN_RANGE = 2
CAPACITY = 10000000 # No capacity limit
HOLDING_COST = 1.0
INBOUND_RATE = 1.0

# Significant digits of the written weights and penalties, and of the written rates
WEIGHT_DIGITS = 4
RATE_DIGITS = 6


class _ConfigDumper(yaml.SafeDumper):
    """YAML writer for the generated configs: mappings as blocks, lists of numbers inline."""

    def ignore_aliases(self, data: Any) -> bool:
        """Writes repeated rows out in full instead of as YAML anchors and aliases."""

        return True

def _represent_mapping(dumper: _ConfigDumper, data: Dict[str, Any]) -> yaml.MappingNode:
    """Writes a mapping as a block, keys in insertion order."""

    return dumper.represent_mapping("tag:yaml.org,2002:map", data, flow_style=False)

def _represent_sequence(dumper: _ConfigDumper, data: List[Any]) -> yaml.SequenceNode:
    """Writes a list of numbers inline and a list of lists as a block."""

    flow = not any(isinstance(item, (list, dict)) for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)

_ConfigDumper.add_representer(dict, _represent_mapping)
_ConfigDumper.add_representer(list, _represent_sequence)


def _round_significant(values: np.ndarray, digits: int) -> np.ndarray:
    """Rounds every value to the given number of significant digits."""

    values = np.asarray(values, dtype=float)
    rounded = [float(f"{value:.{digits}g}") for value in values.ravel()]
    return np.array(rounded).reshape(values.shape)

def _round_half_up(values: np.ndarray) -> np.ndarray:
    """Rounds every value to the nearest whole number, halves up."""

    return np.floor(np.asarray(values, dtype=float) + 0.5).astype(int)

def _geography(n_warehouses: int, two_continents: bool) -> Tuple[np.ndarray, np.ndarray]:
    """
    Distances and outbound rates from every warehouse to every region, where region ``i`` is the
    home region of warehouse ``i``.

    Args:
        n_warehouses (int): Number of warehouses, equal to the number of regions.
        two_continents (bool): Whether the first ``round(2 * W / 3)`` warehouses and regions lie
            on one continent and the rest on another.

    Returns:
        distances (np.ndarray): Distances in km. Shape: ``(n_warehouses, n_regions)``.
        outbound_rates (np.ndarray): Outbound cost per unit of weight. Shape:
            ``(n_warehouses, n_regions)``.
    """

    # Place every warehouse and its home region on a continent
    if two_continents:
        n_first = int(_round_half_up(2 * n_warehouses / 3))
        continent = np.arange(n_warehouses) >= n_first # Shape: (n_warehouses,)
        same = continent[:, None] == continent[None, :] # Shape: (n_warehouses, n_regions)
        distances = np.where(same, SAME_CONTINENT[0], OTHER_CONTINENT[0])
        outbound_rates = np.where(same, SAME_CONTINENT[1], OTHER_CONTINENT[1])
    else:
        distances = np.full((n_warehouses, n_warehouses), ONE_CONTINENT[0])
        outbound_rates = np.full((n_warehouses, n_warehouses), ONE_CONTINENT[1])

    # Every warehouse is closest to its home region
    np.fill_diagonal(distances, HOME[0])
    np.fill_diagonal(outbound_rates, HOME[1])

    return distances, outbound_rates

def generate_environment_config(
    n_warehouses: int,
    n_skus: int,
    variant: str,
    feature_config_path: str = DEFAULT_FEATURE_CONFIG,
) -> Dict[str, Any]:
    """
    Builds the environment config of one size and variant with the rules in the module docstring.

    Args:
        n_warehouses (int): Number of warehouses, equal to the number of regions (at least 2).
        n_skus (int): Number of SKUs (at least 2 when the SKUs are heterogeneous).
        variant (str): Name of the variant, a key of ``VARIANTS``.
        feature_config_path (str): Observation feature config, relative to the repository root.

    Returns:
        config (Dict[str, Any]): The config in the layout of the YAML files, under the top-level
            key ``environment``.

    Raises:
        ValueError: If the variant is unknown or a size is too small.
    """

    # Check the arguments
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}', expected one of {sorted(VARIANTS)}")
    spec = VARIANTS[variant]
    if n_warehouses < 2:
        raise ValueError(f"n_warehouses must be at least 2, got {n_warehouses}")
    if n_skus < (2 if spec.sku else 1):
        raise ValueError(f"n_skus must be at least {2 if spec.sku else 1} for variant '{variant}', got {n_skus}")

    # Order rates per region
    if spec.demand:
        lambda_orders = np.linspace(*ORDER_SPREAD, n_warehouses)
    else:
        lambda_orders = np.full(n_warehouses, MEAN_ORDERS)
    lambda_orders = _round_significant(lambda_orders, RATE_DIGITS) # Shape: (n_regions,)

    # SKU weights and penalties per unit, from the place of each SKU on the log-weight range
    if spec.sku:
        place = np.linspace(0.0, 1.0, n_skus) # 0 for the lightest SKU, 1 for the heaviest
        lightest, heaviest = WEIGHT_RANGE
        weights = _round_significant(lightest * (heaviest / lightest) ** place, WEIGHT_DIGITS)
        anchors = np.linspace(0.0, 1.0, len(PENALTY_MULTIPLES))
        multiples = np.exp(np.interp(place, anchors, np.log(PENALTY_MULTIPLES)))
        penalty = _round_significant(multiples * weights, WEIGHT_DIGITS)
    else:
        weights = np.ones(n_skus)
        penalty = np.full(n_skus, UNIT_WEIGHT_PENALTY)

    # Quantity rates c / weight that keep the thesis throughput per warehouse
    order_lines = lambda_orders * PROBABILITY_SKUS # Orders per step that ask for a given SKU. Shape: (n_regions,)
    c = THROUGHPUT_PER_WAREHOUSE * n_warehouses / (order_lines.sum() * n_skus)
    lambda_quantity = _round_significant(c / weights, RATE_DIGITS) # Shape: (n_skus,)

    # Expected home demand per step, as the environment computes it
    mu = order_lines[:, None] * lambda_quantity[None, :] # Shape: (n_warehouses, n_skus)

    # Action range per SKU and initial base stock per warehouse and SKU
    max_quantity_adjustment = np.maximum(MIN_RANGE, _round_half_up(RANGE_FACTOR * mu.max(axis=0)))
    lead_time_demand = mu * LEAD_TIME
    initial_inventory = _round_half_up(lead_time_demand + SAFETY_FACTOR * np.sqrt(lead_time_demand))

    # Distances and outbound rates
    distances, outbound_rates = _geography(n_warehouses, spec.cost)

    # Assemble the config in the layout of the YAML files, every row as its own list
    rows = range(n_warehouses)
    environment = {
        "feature_config_path": feature_config_path,
        "action_space": {
            "type": "demand_centered",
            "params": {"max_quantity_adjustment": max_quantity_adjustment.tolist()},
        },
        "n_warehouses": n_warehouses,
        "n_skus": n_skus,
        "n_regions": n_warehouses,
        "episode_length": EPISODE_LENGTH,
        "max_wh_capacities": [CAPACITY] * n_warehouses,
        "initial_inventory": {"type": "custom", "params": {"values": initial_inventory.tolist()}},
        "cost_structure": {
            "holding_cost": HOLDING_COST,
            "penalty_cost": penalty.tolist(),
            "shipment_cost": {
                "outbound_fixed": [[0] * n_warehouses for _ in rows],
                "outbound_variable": outbound_rates.tolist(),
                "inbound_fixed": [[0] * n_skus for _ in rows],
                "inbound_variable": [[INBOUND_RATE] * n_skus for _ in rows],
            },
            "sku_weights": weights.tolist(),
            "distances": distances.tolist(),
        },
        "components": {
            "demand_sampler": {
                "type": "poisson",
                "params": {
                    "lambda_orders": lambda_orders.tolist(),
                    "probability_skus": [PROBABILITY_SKUS] * n_warehouses,
                    "lambda_quantity": [lambda_quantity.tolist() for _ in rows],
                    "min_quantity_per_sku": 0,
                },
            },
            "demand_allocator": {"type": "greedy", "params": {"max_splits": "default"}},
            "lead_time_sampler": {
                "type": "fixed",
                "params": {"expected_lead_times": [[LEAD_TIME] * n_skus for _ in rows]},
            },
            "lost_sales_handler": {"type": "closest", "params": None},
            "reward_calculator": {
                "type": "cost",
                "params": {"scope": "agent", "scale_factor": 0.01, "cost_weights": [0.25] * 4},
            },
        },
        "data_source": {"type": "custom"},
    }

    return {"environment": environment}

def default_out_path(n_warehouses: int, n_skus: int, variant: str) -> Path:
    """File of a generated config when ``--out`` is not given."""

    return DEFAULT_OUT_DIR / f"env_{variant}_{n_warehouses}WH{n_skus}SKU.yaml"

def write_environment_config(config: Dict[str, Any], path: Path, header: str = "") -> None:
    """
    Writes a config as YAML, with every line of ``header`` as a comment above it. Mappings are
    written as blocks with keys in the order of the config, lists of numbers inline (wrapped at
    100 characters).

    Args:
        config (Dict[str, Any]): Config from :func:`generate_environment_config`.
        path (Path): File to write; missing folders are created.
        header (str): Comment for the top of the file.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in header.splitlines():
            f.write(f"# {line}\n")
        yaml.dump(config, f, Dumper=_ConfigDumper, sort_keys=False, width=100)

def main(argv: Optional[List[str]] = None) -> Path:
    """
    Command line: generates one config, writes it, and checks that it loads like every run loads
    it. Run from the repository root, since the feature config path is relative to it.

    Args:
        argv (Optional[List[str]]): Arguments; ``None`` reads the command line.

    Returns:
        out (Path): The written file.
    """

    # Parse the arguments
    parser = argparse.ArgumentParser(
        description="Writes a generated environment config. Run from the repository root."
    )
    parser.add_argument("--warehouses", type=int, required=True, help="Number of warehouses (and regions).")
    parser.add_argument("--skus", type=int, required=True, help="Number of SKUs.")
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True, help="Which heterogeneities the environment has.")
    parser.add_argument("--out", type=Path, default=None, help=f"Output file (default: {DEFAULT_OUT_DIR.as_posix()}/env_<variant>_<W>WH<K>SKU.yaml).")
    parser.add_argument("--feature-config", default=DEFAULT_FEATURE_CONFIG, help=f"Feature config path (default: {DEFAULT_FEATURE_CONFIG}).")
    args = parser.parse_args(argv)

    # Generate the config and record in its header how to regenerate it
    out = args.out if args.out is not None else default_out_path(args.warehouses, args.skus, args.variant)
    config = generate_environment_config(args.warehouses, args.skus, args.variant, args.feature_config)
    command = f"python -m src.config.env_generator --warehouses {args.warehouses} --skus {args.skus} --variant {args.variant}"
    if args.feature_config != DEFAULT_FEATURE_CONFIG:
        command += f" --feature-config {args.feature_config}"
    command += f" --out {out.as_posix()}"
    header = (
        "Generated by src/config/env_generator.py (rules in its docstring); do not edit by hand.\n"
        f"Regenerate from the repository root: {command}"
    )

    # Write it and check that it loads
    write_environment_config(config, out, header)
    load_environment_config(str(out))
    print(f"Wrote {out.as_posix()} ({args.variant}, {args.warehouses} warehouses, {args.skus} SKUs)")

    return out


if __name__ == "__main__":
    main()
