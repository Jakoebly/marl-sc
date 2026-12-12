"""
Checks the environment generator of step 10 (``src/config/env_generator.py``):

- At 3 warehouses and 5 SKUs it reproduces each of the five thesis environments within 6% on every
  numeric field. The thesis files round two SKU weights to 1 and 10 (the rule gives 0.9487 and
  9.487), which moves the fields derived from them by about 5%. Whole numbers may also differ by
  one unit, because a value that moves by a few percent can round to the next unit.
- At 3 warehouses the expected weighted demand is the thesis value of 200.1 per step for every
  number of SKUs (66.7 per warehouse for other warehouse counts).
- The scaled configs under ``config_files/environments/scaled`` load and are exactly what the
  generator writes today, so none was edited by hand or left behind by a change of the rules.
"""

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest
import yaml

from src.config.env_generator import VARIANTS, generate_environment_config, main, write_environment_config
from src.config.loader import load_environment_config
from src.environment.components.demand_sampler import expected_region_demand

ENV_DIR = Path(__file__).resolve().parents[1] / "config_files" / "environments"
SCALED = [(variant, n_skus) for variant in ("sku_hetero", "combined_hetero") for n_skus in (20, 50, 100)]
PAPER_FEATURES = "config_files/features/paper/feature_config_sku_shared.yaml"
TOLERANCE = 0.06
THROUGHPUT = 200.1 # Expected weighted demand per step of the thesis environments

# Fields in which a thesis file departs from its own rule
KNOWN_DEVIATIONS = {
    # The action range of SKU 0 is 60 in the thesis file; its rule 1.5 * E[D] = 1.5 * 44.5 gives 67
    "sku_hetero": {"environment.action_space.params.max_quantity_adjustment[0]"},
}


def is_number(value: Any) -> bool:
    """Whether a YAML value is a number (a bool is not)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)

def deviations(generated: Any, reference: Any, path: str = "") -> List[Tuple[str, Any, Any]]:
    """
    Leaves in which a generated config departs from a reference config: another structure or text,
    or a number more than 6% away (whole numbers: more than 6% and more than one unit away).
    Returns ``(path, generated value, reference value)`` per leaf.
    """

    # Mappings and lists must have the same keys and lengths; their items are compared one by one
    if isinstance(reference, dict):
        if not isinstance(generated, dict) or generated.keys() != reference.keys():
            return [(path, generated, reference)]
        return [found for key in reference
                for found in deviations(generated[key], reference[key], f"{path}.{key}" if path else key)]
    if isinstance(reference, list):
        if not isinstance(generated, list) or len(generated) != len(reference):
            return [(path, generated, reference)]
        return [found for i, (gen, ref) in enumerate(zip(generated, reference))
                for found in deviations(gen, ref, f"{path}[{i}]")]

    # Numbers may differ by the tolerance, whole numbers also by one unit
    if is_number(reference) and is_number(generated):
        tolerance = TOLERANCE * abs(reference)
        if isinstance(reference, int) and isinstance(generated, int):
            tolerance = max(tolerance, 1)
        return [] if abs(generated - reference) <= tolerance else [(path, generated, reference)]

    # Everything else (text, null) must be equal
    return [] if generated == reference else [(path, generated, reference)]

def expected_weighted_throughput(path: Path) -> float:
    """Expected demand per step in units of weight, summed over regions and SKUs, as the environment computes it."""

    env_config = load_environment_config(str(path))
    weights = np.asarray(env_config.cost_structure.sku_weights, dtype=float) # Shape: (n_skus,)
    return float((expected_region_demand(env_config) * weights[None, :]).sum())


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_generated_3x5_config_matches_the_thesis_file(variant):
    """
    The generated 3x5 config has the fields of ``env_<variant>_3WH5SKU.yaml``, with every value
    within the tolerance, except where the thesis file departs from its own rule.
    """

    reference = yaml.safe_load((ENV_DIR / f"env_{variant}_3WH5SKU.yaml").read_text(encoding="utf-8"))
    found = deviations(generate_environment_config(3, 5, variant), reference)

    assert {path for path, _, _ in found} == KNOWN_DEVIATIONS.get(variant, set()), (
        "Generated vs thesis value: " + "; ".join(f"{path}: {gen} vs {ref}" for path, gen, ref in found)
    )

@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("n_warehouses, n_skus", [(3, 2), (3, 5), (3, 7), (3, 20), (3, 50), (3, 100), (6, 20), (12, 20)])
def test_expected_weighted_throughput_is_the_thesis_value(variant, n_warehouses, n_skus, tmp_path):
    """200.1 weight units per step at 3 warehouses for every number of SKUs, 66.7 per warehouse in general."""

    path = tmp_path / "env.yaml"
    write_environment_config(generate_environment_config(n_warehouses, n_skus, variant), path)

    assert expected_weighted_throughput(path) == pytest.approx(THROUGHPUT / 3 * n_warehouses, abs=0.01)

@pytest.mark.parametrize("n_skus", [20, 50, 100])
def test_sku_rules_hold_at_every_size(n_skus):
    """
    The weights are log-spaced from 0.3 to 30, every SKU carries the same weighted demand, and the
    penalty per unit of weight falls from 20 for the lightest SKU to 3 for the heaviest.
    """

    environment = generate_environment_config(3, n_skus, "sku_hetero")["environment"]
    weights = np.array(environment["cost_structure"]["sku_weights"]) # Shape: (n_skus,)
    multiples = np.array(environment["cost_structure"]["penalty_cost"]) / weights # Shape: (n_skus,)
    lambda_quantity = np.array(environment["components"]["demand_sampler"]["params"]["lambda_quantity"]) # Shape: (n_regions, n_skus)

    np.testing.assert_allclose(np.log(weights), np.linspace(np.log(0.3), np.log(30.0), n_skus), atol=1e-3)
    np.testing.assert_allclose(lambda_quantity * weights, lambda_quantity[0, 0] * weights[0], rtol=1e-5)
    assert multiples[0] == pytest.approx(20.0, rel=1e-3)
    assert multiples[-1] == pytest.approx(3.0, rel=1e-3)
    assert np.all(np.diff(multiples) < 0)

@pytest.mark.parametrize("variant, n_skus", SCALED)
def test_scaled_config_loads_and_is_what_the_generator_writes(variant, n_skus):
    """Each scaled config loads, equals the generator's output and keeps the thesis throughput."""

    path = ENV_DIR / "scaled" / f"env_{variant}_3WH{n_skus}SKU.yaml"

    env_config = load_environment_config(str(path))
    assert (env_config.n_warehouses, env_config.n_skus) == (3, n_skus)
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == generate_environment_config(3, n_skus, variant)
    assert expected_weighted_throughput(path) == pytest.approx(THROUGHPUT, abs=0.01)

def test_cli_writes_the_generated_config(tmp_path):
    """The command line writes the generator's output with a header, also with another feature config."""

    out = tmp_path / "env.yaml"
    main(["--warehouses", "3", "--skus", "20", "--variant", "combined_hetero", "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Generated by src/config/env_generator.py")
    assert yaml.safe_load(text) == generate_environment_config(3, 20, "combined_hetero")

    main(["--warehouses", "3", "--skus", "20", "--variant", "sku_hetero", "--out", str(out),
          "--feature-config", PAPER_FEATURES])
    assert f"--feature-config {PAPER_FEATURES}" in out.read_text(encoding="utf-8")
    assert load_environment_config(str(out)).features.sku_penalty_ratio

@pytest.mark.parametrize("n_warehouses, n_skus, variant", [(3, 5, "unknown"), (1, 5, "symmetric"), (3, 1, "sku_hetero")])
def test_invalid_arguments_are_rejected(n_warehouses, n_skus, variant):
    """An unknown variant, a single warehouse, or a single SKU with a weight spread is an error."""

    with pytest.raises(ValueError):
        generate_environment_config(n_warehouses, n_skus, variant)
