# validation.py
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, NonNegativeInt, NonNegativeFloat, PositiveFloat, ValidationError, field_validator, model_validator


# ============================================================================
# Initial Inventory Config Schemas
# ============================================================================

# Uniform method
class InitialInventoryUniform(BaseModel):
    """Configuration for uniform initial inventory setup."""

    type: Literal["uniform"]
    params: Dict[Literal["min", "max"], NonNegativeInt]
    model_config = ConfigDict(extra="forbid")

    # Existence and shape of uniform parameters
    @model_validator(mode="after")
    def _check_uniform_keys(self):
        mn = self.params.get("min")
        mx = self.params.get("max")
        if mn is None or mx is None:
            raise ValueError("uniform params must contain min and max")
        if mn > mx:
            raise ValueError("uniform params must satisfy min <= max")
        return self

# Custom method
class InitialInventoryCustom(BaseModel):
    """Configuration for custom initial inventory setup."""    

    type: Literal["custom"]
    params: Dict[Literal["values"], Union[NonNegativeInt, List[List[NonNegativeInt]]]]
    model_config = ConfigDict(extra="forbid")

    # Type and shape of values parameter
    @field_validator("params", mode="after")
    @classmethod
    def _check_custom_value_shape(cls, v: Dict[str, Any]):
        value = v["values"]
        # If value is a bool, raise an error (bool is a subclass of int)
        if isinstance(value, bool):
            raise ValueError("custom params.values must be an int, not a bool")
        # If value is an integer, return the value
        if isinstance(value, int):
            return v
        # If value is a list, check that it is a non-empty 2D list
        if not value or any(not row for row in value):
            raise ValueError("custom params.values must be a non-empty 2D list")
        # Check that all rows have the same length
        if len({len(row) for row in value}) != 1:
            raise ValueError("custom params.values must be a rectangular 2D list")

        return v

# Zero method
class InitialInventoryZero(BaseModel):
    """Configuration for zero initial inventory setup."""

    type: Literal["zero"]
    params: Optional[None] = None
    model_config = ConfigDict(extra="forbid")

# Union of initial inventory configurations
InitialInventoryConfig = Union[InitialInventoryUniform, InitialInventoryCustom, InitialInventoryZero]


# ============================================================================
# Cost Structure Config Schemas
# ============================================================================

# Shipment cost configuration
class ShipmentCostConfig(BaseModel):
    """Configuration for shipment costs."""
    
    outbound_fixed: Optional[List[List[NonNegativeFloat]]] = None
    outbound_variable: Optional[List[List[NonNegativeFloat]]] = None
    inbound_fixed: Optional[List[List[NonNegativeFloat]]] = None
    inbound_variable: Optional[List[List[NonNegativeFloat]]] = None
    
    model_config = ConfigDict(extra="forbid")
    
    @field_validator("outbound_fixed")
    @classmethod
    def _check_outbound_fixed_is_rectangular(cls, v: Optional[List[List[NonNegativeFloat]]]):
        if v is not None:
            if not v or any(not row for row in v):
                raise ValueError("shipment_cost.outbound_fixed must be a non-empty 2D list")
            if len({len(row) for row in v}) != 1:
                raise ValueError("shipment_cost.outbound_fixed must be rectangular (all rows same length)")
        return v
    
    @field_validator("outbound_variable")
    @classmethod
    def _check_outbound_variable_is_rectangular(cls, v: Optional[List[List[NonNegativeFloat]]]):
        if v is not None:
            if not v or any(not row for row in v):
                raise ValueError("shipment_cost.outbound_variable must be a non-empty 2D list")
            if len({len(row) for row in v}) != 1:
                raise ValueError("shipment_cost.outbound_variable must be rectangular (all rows same length)")
        return v
    
    @field_validator("inbound_fixed")
    @classmethod
    def _check_inbound_fixed_is_rectangular(cls, v: Optional[List[List[NonNegativeFloat]]]):
        if v is not None:
            if not v or any(not row for row in v):
                raise ValueError("shipment_cost.inbound_fixed must be a non-empty 2D list")
            if len({len(row) for row in v}) != 1:
                raise ValueError("shipment_cost.inbound_fixed must be rectangular (all rows same length)")
        return v
    
    @field_validator("inbound_variable")
    @classmethod
    def _check_inbound_variable_is_rectangular(cls, v: Optional[List[List[NonNegativeFloat]]]):
        if v is not None:
            if not v or any(not row for row in v):
                raise ValueError("shipment_cost.inbound_variable must be a non-empty 2D list")
            if len({len(row) for row in v}) != 1:
                raise ValueError("shipment_cost.inbound_variable must be rectangular (all rows same length)")
        return v
    
    @model_validator(mode="after")
    def _check_variable_matches_fixed_shape(self):
        # Check outbound costs
        if self.outbound_variable is not None:
            if self.outbound_fixed is None:
                raise ValueError(
                    "shipment_cost.outbound_variable cannot be specified without "
                    "shipment_cost.outbound_fixed"
                )
            if len(self.outbound_variable) != len(self.outbound_fixed):
                raise ValueError(
                    f"shipment_cost.outbound_variable must have same number of rows as outbound_fixed "
                    f"({len(self.outbound_fixed)}), got {len(self.outbound_variable)}"
                )
            if len(self.outbound_variable[0]) != len(self.outbound_fixed[0]):
                raise ValueError(
                    f"shipment_cost.outbound_variable must have same number of columns as outbound_fixed "
                    f"({len(self.outbound_fixed[0])}), got {len(self.outbound_variable[0])}"
                )
        
        # Check inbound costs
        if self.inbound_variable is not None:
            if self.inbound_fixed is None:
                raise ValueError(
                    "shipment_cost.inbound_variable cannot be specified without "
                    "shipment_cost.inbound_fixed"
                )
            if len(self.inbound_variable) != len(self.inbound_fixed):
                raise ValueError(
                    f"shipment_cost.inbound_variable must have same number of rows as inbound_fixed "
                    f"({len(self.inbound_fixed)}), got {len(self.inbound_variable)}"
                )
            if len(self.inbound_variable[0]) != len(self.inbound_fixed[0]):
                raise ValueError(
                    f"shipment_cost.inbound_variable must have same number of columns as inbound_fixed "
                    f"({len(self.inbound_fixed[0])}), got {len(self.inbound_variable[0])}"
                )
        return self

# Cost structures
class CostStructureConfig(BaseModel):
    """Configuration for cost structure."""

    holding_cost:  Union[PositiveFloat, List[PositiveFloat]]
    penalty_cost:  Union[NonNegativeFloat, List[NonNegativeFloat]]
    shipment_cost: ShipmentCostConfig
    sku_weights: Optional[List[PositiveFloat]] = None
    distances: Optional[List[List[NonNegativeFloat]]] = None
    model_config = ConfigDict(extra="forbid")

# ============================================================================
# Component Config Schemas
# ============================================================================

#  ---------- Demand sampler ----------
# Poisson sampler
class DemandSamplerPoisson(BaseModel):
    """Configuration for Poisson demand sampler."""

    type: Literal["poisson"]
    params: Dict[
        Literal["lambda_orders", "probability_skus", "lambda_quantity", "min_quantity_per_sku"],
        Union[PositiveFloat, NonNegativeInt, List[PositiveFloat], List[List[PositiveFloat]]],
    ]
    model_config = ConfigDict(extra="forbid")

    # Type and shape of poisson parameters
    @field_validator("params", mode="after")
    @classmethod
    def _check_poisson_param_shapes(cls, v: Dict[str, Any]):
        for key in ("lambda_orders", "probability_skus", "lambda_quantity"):
            if key not in v:
                raise ValueError(f"poisson params must contain '{key}'")
        if "min_quantity_per_sku" in v:
            mqs = v["min_quantity_per_sku"]
            if isinstance(mqs, bool) or not isinstance(mqs, int):
                raise ValueError(
                    f"poisson params.min_quantity_per_sku must be a non-negative integer, got {mqs!r}"
                )
            if mqs < 0:
                raise ValueError(
                    f"poisson params.min_quantity_per_sku must be >= 0, got {mqs}"
                )

        lo, ps, lq = v["lambda_orders"], v["probability_skus"], v["lambda_quantity"]

        # Validate probability_skus bounds (must be in (0, 1])
        def _check_prob_bounds(val, label="probability_skus"):
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if val > 1:
                    raise ValueError(f"{label} must be <= 1.0, got {val}")
            elif isinstance(val, list):
                for i, elem in enumerate(val):
                    if isinstance(elem, (int, float)) and elem > 1:
                        raise ValueError(f"{label}[{i}] must be <= 1.0, got {elem}")

        _check_prob_bounds(ps)

        lo_scalar = isinstance(lo, (int, float)) and not isinstance(lo, bool)
        ps_scalar = isinstance(ps, (int, float)) and not isinstance(ps, bool)
        lq_scalar = isinstance(lq, (int, float)) and not isinstance(lq, bool)

        # All scalars — nothing more to check
        if lo_scalar and ps_scalar and lq_scalar:
            return v

        # Mixed scalar/array — reject
        if lo_scalar or ps_scalar or lq_scalar:
            raise ValueError(
                "poisson params must be either all scalars or all arrays; "
                "cannot mix scalar and array parameters"
            )

        # lambda_orders must be 1D
        if isinstance(lo[0], list):
            raise ValueError("poisson params.lambda_orders must be a 1D list when using array mode")
        # lambda_skus must be 1D
        if isinstance(ps[0], list):
            raise ValueError("poisson params.probability_skus must be a 1D list when using array mode")
        # lambda_quantity must be 2D
        if not isinstance(lq[0], list):
            raise ValueError("poisson params.lambda_quantity must be a 2D list when using array mode")

        # lambda_orders and lambda_skus must have the same length
        if len(lo) != len(ps):
            raise ValueError(
                f"poisson params.lambda_orders and probability_skus must have the same length, "
                f"got {len(lo)} and {len(ps)}"
            )
        # lambda_quantity must be a non-empty rectangular 2D list
        if any(not row for row in lq):
            raise ValueError("poisson params.lambda_quantity must be a non-empty 2D list")
        if len({len(row) for row in lq}) != 1:
            raise ValueError("poisson params.lambda_quantity must be rectangular (all rows same length)")
        # lambda_quantity rows must match lambda_orders/lambda_skus length
        if len(lq) != len(lo):
            raise ValueError(
                f"poisson params.lambda_quantity must have {len(lo)} rows "
                f"(matching lambda_orders/probability_skus length), got {len(lq)}"
            )

        return v

# Empirical sampler
class DemandSamplerEmpirical(BaseModel):
    """Configuration for empirical demand sampler."""

    type: Literal["empirical"]
    params: Optional[None] = None 
    model_config = ConfigDict(extra="forbid")

# Union of demand sampler configurations
DemandSamplerConfig = Union[DemandSamplerPoisson, DemandSamplerEmpirical]


#  ---------- Demand allocator ----------
# Greedy allocator
class DemandAllocatorGreedy(BaseModel):
    """Configuration for greedy demand allocator."""

    type: Literal["greedy"]
    params: Dict[Literal["max_splits"], Union[Literal["default"], NonNegativeInt]]
    model_config = ConfigDict(extra="forbid")

# TODO: Adjust when implementing LP allocator
# LP allocator (placeholder for future implementation)
class DemandAllocatorLP(BaseModel):
    """Configuration for LP-based demand allocator."""

    type: Literal["lp"]
    params: Optional[Dict[str, Any]] = None
    model_config = ConfigDict(extra="forbid")

# Union of demand allocator configurations
DemandAllocatorConfig = Union[DemandAllocatorGreedy, DemandAllocatorLP]


#  ---------- Lead time sampler ----------

class DeviationConfig(BaseModel):
    """Configuration for lead time deviation distribution (stochastic sampler)."""

    type: Literal["uniform"]
    max_deviation: Union[NonNegativeInt, List[NonNegativeInt]]
    model_config = ConfigDict(extra="forbid")


class FixedLeadTimeParams(BaseModel):
    """Parameters for fixed (deterministic) lead time sampler."""

    expected_lead_times: List[List[PositiveInt]]
    model_config = ConfigDict(extra="forbid")

    @field_validator("expected_lead_times", mode="after")
    @classmethod
    def _check_rectangular(cls, v: List[List[PositiveInt]]):
        if not v or any(not row for row in v):
            raise ValueError("expected_lead_times must be a non-empty 2D list")
        if len({len(row) for row in v}) != 1:
            raise ValueError("expected_lead_times must be rectangular (all rows same length)")
        return v


class StochasticLeadTimeParams(BaseModel):
    """Parameters for stochastic lead time sampler (expected + deviation)."""

    expected_lead_times: List[List[PositiveInt]]
    deviation: DeviationConfig
    model_config = ConfigDict(extra="forbid")

    @field_validator("expected_lead_times", mode="after")
    @classmethod
    def _check_rectangular(cls, v: List[List[PositiveInt]]):
        if not v or any(not row for row in v):
            raise ValueError("expected_lead_times must be a non-empty 2D list")
        if len({len(row) for row in v}) != 1:
            raise ValueError("expected_lead_times must be rectangular (all rows same length)")
        return v


class LeadTimeSamplerFixed(BaseModel):
    """Configuration for fixed (deterministic) lead time sampler."""

    type: Literal["fixed"]
    params: FixedLeadTimeParams
    model_config = ConfigDict(extra="forbid")


class LeadTimeSamplerStochastic(BaseModel):
    """Configuration for stochastic lead time sampler (expected + deviation)."""

    type: Literal["stochastic"]
    params: StochasticLeadTimeParams
    model_config = ConfigDict(extra="forbid")


# Union of lead time sampler configurations
LeadTimeSamplerConfig = Union[LeadTimeSamplerFixed, LeadTimeSamplerStochastic]


#  ---------- Lost sales handler ---------
# Cheapest assignment
class LostSalesClosest(BaseModel):
    """Configuration for closest lost sales assignment."""

    type: Literal["closest"]
    params: Optional[None] = None
    model_config = ConfigDict(extra="forbid")

# Shipment-based assignment
class LostSalesShipment(BaseModel):
    """Configuration for shipment-based lost sales assignment."""

    type: Literal["shipment"]
    params: Optional[None] = None
    model_config = ConfigDict(extra="forbid")

# Cost-based assignment
class LostSalesCost(BaseModel):
    """Configuration for cost-based lost sales assignment."""

    type: Literal["cost"]
    params: Dict[Literal["alpha"], NonNegativeFloat]
    model_config = ConfigDict(extra="forbid")

# Union of lost sales handler configurations
LostSalesHandlerConfig = Union[LostSalesClosest, LostSalesShipment, LostSalesCost]


#  ---------- Reward calculator----------
# Cost-based reward calculator
Scope = Literal["team", "agent", "mixed"]
COST_TYPES = ["holding_cost", "penalty_cost", "outbound_shipment_cost", "inbound_shipment_cost"]

class RewardCostParams(BaseModel):
    scope: Scope
    scale_factor: PositiveFloat
    cost_weights: List[NonNegativeFloat] = Field(min_length=1)
    # Weight of the team reward under scope "mixed": team_weight * team + (1 - team_weight) * agent
    team_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _check_team_weight(self):
        # The team weight is required for the mixed scope and has no meaning for the others
        if self.scope == "mixed" and self.team_weight is None:
            raise ValueError("scope 'mixed' requires team_weight in [0, 1]")
        if self.scope != "mixed" and self.team_weight is not None:
            raise ValueError(f"team_weight is only used with scope 'mixed' (got scope '{self.scope}')")
        return self

    @field_validator("cost_weights")
    @classmethod
    def _validate_cost_weights(cls, v: List[float]):
        # Cost weights must be in [0.0, 1.0]
        if any(x < 0.0 or x > 1.0 for x in v):
            raise ValueError("cost_weights must be in [0.0, 1.0]")
        # Cost weights must sum to 1.0
        total = float(sum(v))
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"cost_weights must sum to 1.0 (got {total})")

        return v

class RewardCalculatorCost(BaseModel):
    """Configuration for cost-based reward calculator."""
    type: Literal["cost"]
    params: RewardCostParams
    model_config = ConfigDict(extra="forbid")

    # Length of cost_weights must match number of cost types
    @model_validator(mode="after")
    def _check_cost_weights_length(self):
        expected = len(COST_TYPES)
        actual = len(self.params.cost_weights)
        if actual != expected:
            raise ValueError(
                f"reward_calculator.params.cost_weights must have length {expected} "
                f"(one weight per cost type: {COST_TYPES})"
            )
        return self

# Union of reward calculator configurations
RewardCalculatorConfig = Union[RewardCalculatorCost]

#  ---------- Top-level components ----------
# Conponent orchestrator
class ComponentsConfig(BaseModel):
    """Top-level configuration for components."""

    demand_sampler: DemandSamplerConfig = Field(..., discriminator="type")
    demand_allocator: DemandAllocatorConfig = Field(..., discriminator="type")
    lead_time_sampler: LeadTimeSamplerConfig = Field(..., discriminator="type")
    lost_sales_handler: LostSalesHandlerConfig = Field(..., discriminator="type")
    reward_calculator: RewardCalculatorConfig = Field(..., discriminator="type")
    model_config = ConfigDict(extra="forbid")


# ============================================================================
# Data Split Configuration Schemas
# ============================================================================

# Ratio-based data split
class DataSplitRatio(BaseModel):
    """Configuration for ratio-based data split."""

    type: Literal["ratio"]
    train_ratio: NonNegativeFloat
    model_config = ConfigDict(extra="forbid")

    @field_validator("train_ratio")
    @classmethod
    def _validate_train_ratio(cls, v: float):
        if v > 1.0:
            raise ValueError("train_ratio must be in [0.0, 1.0]")
        return v

# Explicit timestep-based data split
class DataSplitExplicit(BaseModel):
    """Configuration for explicit timestep-based data split."""

    type: Literal["explicit"]
    train_timesteps: List[int]
    val_timesteps: List[int]
    model_config = ConfigDict(extra="forbid")
    
    @model_validator(mode="after")
    def _check_no_overlap(self):
        train_set = set(self.train_timesteps)
        val_set = set(self.val_timesteps)
        if train_set & val_set:
            raise ValueError("train_timesteps and val_timesteps must not overlap")
        return self

# Union of data split configurations
DataSplitConfig = Annotated[
    Union[DataSplitRatio, DataSplitExplicit],
    Field(discriminator="type")
]

# ============================================================================
# Data Source Config Schemas
# ============================================================================

# Synthetic data source
class DataSourceSynthetic(BaseModel):
    """Configuration for synthetic data source."""

    type: Literal["synthetic"]
    path: Path
    models_path: Path
    model_config = ConfigDict(extra="forbid")

    @field_validator("path")
    @classmethod
    def _check_path_exists(cls, p: Path):
        if not p.exists():
            raise ValueError(f"synthetic data path does not exist: {p}")
        return p

    @field_validator("models_path")
    @classmethod
    def _check_models_path_exists(cls, p: Path):
        if not p.exists():
            raise ValueError(f"synthetic models_path does not exist: {p}")
        return p

# Real-world data source
class DataSourceRealWorld(BaseModel):
    """Configuration for real-world data source."""

    type: Literal["real_world"]
    path: Path
    data_split: Optional[DataSplitConfig] = None
    model_config = ConfigDict(extra="forbid")

    # Path must exist (can be file or directory)
    @field_validator("path")
    @classmethod
    def _check_path_exists(cls, p: Path):
        if not p.exists():
            raise ValueError(f"real_world path does not exist: {p}")
        return p

# Custom data source
class DataSourceCustom(BaseModel):
    """Configuration for custom data source."""

    type: Literal["custom"]
    model_config = ConfigDict(extra="forbid")

# Union of data source configurations
DataSourceConfig = Union[DataSourceSynthetic, DataSourceRealWorld, DataSourceCustom]

# ============================================================================
# Action Space Config Schemas
# ============================================================================

# Direct: [-1, 1] → [0, max_order_quantities]
class ActionSpaceDirectParams(BaseModel):
    max_order_quantities: List[PositiveInt]
    model_config = ConfigDict(extra="forbid")

class ActionSpaceDirect(BaseModel):
    """Configuration for direct action space (linear scaling to order quantities)."""
    type: Literal["direct"]
    params: ActionSpaceDirectParams
    model_config = ConfigDict(extra="forbid")

# Demand-centered: [-1, 1] → adjustment around incoming demand
class ActionSpaceDemandCenteredParams(BaseModel):
    max_quantity_adjustment: List[PositiveInt]
    model_config = ConfigDict(extra="forbid")

class ActionSpaceDemandCentered(BaseModel):
    """Configuration for demand-centered action space."""
    type: Literal["demand_centered"]
    params: ActionSpaceDemandCenteredParams
    model_config = ConfigDict(extra="forbid")

# Base-stock: [-1, 1] → target stock level, then order to fill gap
class ActionSpaceBaseStockParams(BaseModel):
    max_stock_level: List[PositiveInt]
    model_config = ConfigDict(extra="forbid")

class ActionSpaceBaseStock(BaseModel):
    """Configuration for base-stock action space."""
    type: Literal["base_stock"]
    params: ActionSpaceBaseStockParams
    model_config = ConfigDict(extra="forbid")

ActionSpaceConfig = Union[ActionSpaceDirect, ActionSpaceDemandCentered, ActionSpaceBaseStock]


# ============================================================================
# Feature Config Schemas
# ============================================================================

# Mapping from parent feature to its aggregate toggle
_AGGREGATE_PARENT_PAIRS = [
    ("inventory", "inventory_aggregate"),
    ("pipeline", "pipeline_aggregate"),
    ("incoming_demand_home", "incoming_demand_home_aggregate"),
    ("units_shipped_away", "units_shipped_away_aggregate"),
    ("rolling_demand_mean", "rolling_demand_mean_aggregate"),
    ("demand_forecast", "demand_forecast_aggregate"),
]


class FeatureConfig(BaseModel):
    """Toggles for which observation features and aggregates are included."""

    # Core features (must always be enabled)
    inventory: bool = True
    pipeline: bool = True

    # Optional features
    incoming_demand_home: bool = True
    units_shipped_home: bool = True
    units_shipped_away: bool = True
    stockout: bool = True
    rolling_demand_mean: bool = True
    demand_forecast: bool = True
    days_of_supply: bool = False
    net_inventory_position: bool = False
    demand_variability: bool = False
    demand_history: bool = False
    sku_weight: bool = False
    sku_penalty_ratio: bool = False
    sku_demand_level: bool = False

    # Aggregate toggles (only valid when parent feature is enabled)
    inventory_aggregate: bool = True
    pipeline_aggregate: bool = True
    incoming_demand_home_aggregate: bool = True
    units_shipped_away_aggregate: bool = True
    rolling_demand_mean_aggregate: bool = True
    demand_forecast_aggregate: bool = True

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_mandatory_features(self):
        mandatory_features = (
            "inventory",
            "inventory_aggregate",
            "pipeline",
            "rolling_demand_mean",
        )
        for feature in mandatory_features:
            if not getattr(self, feature):
                raise ValueError(f"{feature} must always be enabled")
        return self

    @model_validator(mode="after")
    def _validate_aggregate_requires_parent(self):
        for parent, agg in _AGGREGATE_PARENT_PAIRS:
            if not getattr(self, parent) and getattr(self, agg):
                raise ValueError(
                    f"'{agg}' cannot be enabled when '{parent}' is disabled"
                )
        return self


# ============================================================================
# Top-level Environment Config Schemas
# ============================================================================

class EnvironmentConfig(BaseModel):
    """Top-level configuration for environment."""

    n_warehouses: PositiveInt
    n_skus: PositiveInt
    n_regions: PositiveInt
    episode_length: PositiveInt
    max_wh_capacities: List[PositiveFloat]

    action_space: ActionSpaceConfig = Field(..., discriminator="type")

    initial_inventory: InitialInventoryConfig = Field(..., discriminator="type")
    cost_structure: CostStructureConfig
    components: ComponentsConfig
    data_source: DataSourceConfig = Field(..., discriminator="type")
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    
    model_config = ConfigDict(extra="forbid")

    # Shape checks of interacting environment parameters
    @model_validator(mode="after")
    def _shape_checks(self):
        nw, ns, nr = self.n_warehouses, self.n_skus, self.n_regions

        # Home region assumption: n_regions must equal n_warehouses
        if nr != nw:
            raise ValueError(
                f"n_regions ({nr}) must equal n_warehouses ({nw}) "
                f"(home region assumption: each warehouse is assigned to exactly one region)"
            )

        # Action space parameter validation (per-SKU lists must match n_skus)
        if isinstance(self.action_space, ActionSpaceDirect):
            if len(self.action_space.params.max_order_quantities) != ns:
                raise ValueError(
                    f"action_space.params.max_order_quantities must have length n_skus={ns}, "
                    f"got {len(self.action_space.params.max_order_quantities)}"
                )
        elif isinstance(self.action_space, ActionSpaceDemandCentered):
            if len(self.action_space.params.max_quantity_adjustment) != ns:
                raise ValueError(
                    f"action_space.params.max_quantity_adjustment must have length n_skus={ns}, "
                    f"got {len(self.action_space.params.max_quantity_adjustment)}"
                )
        elif isinstance(self.action_space, ActionSpaceBaseStock):
            if len(self.action_space.params.max_stock_level) != ns:
                raise ValueError(
                    f"action_space.params.max_stock_level must have length n_skus={ns}, "
                    f"got {len(self.action_space.params.max_stock_level)}"
                )

        # max_wh_capacities: (n_warehouses,)
        if len(self.max_wh_capacities) != nw:
            raise ValueError(
                f"max_wh_capacities must have length n_warehouses={nw}, "
                f"got {len(self.max_wh_capacities)}"
            )

        # Initial_inventory: custom list shape (n_warehouses, n_skus)
        if isinstance(self.initial_inventory, InitialInventoryCustom):
            value = self.initial_inventory.params["values"]
            if isinstance(value, list):
                if len(value) != nw:
                    raise ValueError(
                        f"initial_inventory.custom params.values must have {nw} rows (n_warehouses), "
                        f"got {len(value)}"
                    )
                for i, row in enumerate(value):
                    if not isinstance(row, list):
                        raise ValueError(f"initial_inventory.custom params.values[{i}] must be a list")
                    if len(row) != ns:
                        raise ValueError(
                            f"initial_inventory.custom params.values[{i}] must have length n_skus={ns}, "
                            f"got {len(row)}"
                        )

        # Holding_cost: scalar or (n_skus,)
        hc = self.cost_structure.holding_cost
        if isinstance(hc, list) and len(hc) != ns:
            raise ValueError(f"holding_cost list must have length n_skus={ns}, got {len(hc)}")

        # Penalty_cost: scalar or (n_skus,)
        pc = self.cost_structure.penalty_cost
        if isinstance(pc, list) and len(pc) != ns:
            raise ValueError(f"penalty_cost list must have length n_skus={ns}")

        # Outbound shipment costs: (n_warehouses, n_regions)
        sc_outbound_fixed = self.cost_structure.shipment_cost.outbound_fixed
        if sc_outbound_fixed is not None:
            if len(sc_outbound_fixed) != nw:
                raise ValueError(f"shipment_cost.outbound_fixed must have {nw} rows (n_warehouses), got {len(sc_outbound_fixed)}")
            if any(len(row) != nr for row in sc_outbound_fixed):
                raise ValueError(f"shipment_cost.outbound_fixed must have {nr} columns (n_regions) in every row")
        
        sc_outbound_variable = self.cost_structure.shipment_cost.outbound_variable
        if sc_outbound_variable is not None:
            if len(sc_outbound_variable) != nw:
                raise ValueError(f"shipment_cost.outbound_variable must have {nw} rows (n_warehouses), got {len(sc_outbound_variable)}")
            if any(len(row) != nr for row in sc_outbound_variable):
                raise ValueError(f"shipment_cost.outbound_variable must have {nr} columns (n_regions) in every row")
        
        # Inbound shipment costs: (n_warehouses, n_skus)
        sc_inbound_fixed = self.cost_structure.shipment_cost.inbound_fixed
        if sc_inbound_fixed is not None:
            if len(sc_inbound_fixed) != nw:
                raise ValueError(f"shipment_cost.inbound_fixed must have {nw} rows (n_warehouses), got {len(sc_inbound_fixed)}")
            if any(len(row) != ns for row in sc_inbound_fixed):
                raise ValueError(f"shipment_cost.inbound_fixed must have {ns} columns (n_skus) in every row")
        
        sc_inbound_variable = self.cost_structure.shipment_cost.inbound_variable
        if sc_inbound_variable is not None:
            if len(sc_inbound_variable) != nw:
                raise ValueError(f"shipment_cost.inbound_variable must have {nw} rows (n_warehouses), got {len(sc_inbound_variable)}")
            if any(len(row) != ns for row in sc_inbound_variable):
                raise ValueError(f"shipment_cost.inbound_variable must have {ns} columns (n_skus) in every row")

        # Demand_sampler: poisson array params shape (n_regions,) / (n_regions, n_skus)
        if isinstance(self.components.demand_sampler, DemandSamplerPoisson):
            ds_params = self.components.demand_sampler.params
            lo = ds_params["lambda_orders"]
            if isinstance(lo, list):
                if len(lo) != nr:
                    raise ValueError(
                        f"demand_sampler.poisson params.lambda_orders must have length "
                        f"n_regions={nr}, got {len(lo)}"
                    )
                ps = ds_params["probability_skus"]
                if len(ps) != nr:
                    raise ValueError(
                        f"demand_sampler.poisson params.probability_skus must have length "
                        f"n_regions={nr}, got {len(ps)}"
                    )
                lq = ds_params["lambda_quantity"]
                if len(lq) != nr:
                    raise ValueError(
                        f"demand_sampler.poisson params.lambda_quantity must have "
                        f"{nr} rows (n_regions), got {len(lq)}"
                    )
                for i, row in enumerate(lq):
                    if len(row) != ns:
                        raise ValueError(
                            f"demand_sampler.poisson params.lambda_quantity[{i}] must have "
                            f"length n_skus={ns}, got {len(row)}"
                        )

        # Lead_time_sampler: expected_lead_times shape (n_warehouses, n_skus)
        lt = self.components.lead_time_sampler
        elt = lt.params.expected_lead_times
        if len(elt) != nw:
            raise ValueError(
                f"lead_time_sampler params.expected_lead_times must have {nw} rows "
                f"(n_warehouses), got {len(elt)}"
            )
        for i, row in enumerate(elt):
            if len(row) != ns:
                raise ValueError(
                    f"lead_time_sampler params.expected_lead_times[{i}] must have "
                    f"length n_skus={ns}, got {len(row)}"
                )

        # Lead_time_sampler: stochastic deviation.max_deviation per-SKU length
        if isinstance(lt, LeadTimeSamplerStochastic):
            md = lt.params.deviation.max_deviation
            if isinstance(md, list) and len(md) != ns:
                raise ValueError(
                    f"lead_time_sampler deviation.max_deviation list must have "
                    f"length n_skus={ns}, got {len(md)}"
                )

        # SKU_weights: optional (n_skus,) for synthetic mode
        sw = self.cost_structure.sku_weights
        if sw is not None and len(sw) != ns:
            raise ValueError(f"sku_weights list must have length n_skus={ns}, got {len(sw)}")

        # Distances: (n_warehouses, n_regions)
        dist = self.cost_structure.distances
        if dist is not None:
            if not dist or any(not row for row in dist):
                raise ValueError("distances must be a non-empty 2D list")
            if len({len(row) for row in dist}) != 1:
                raise ValueError("distances must be rectangular (all rows same length)")
            if len(dist) != nw:
                raise ValueError(f"distances must have {nw} rows (n_warehouses), got {len(dist)}")
            if any(len(row) != nr for row in dist):
                raise ValueError(f"distances must have {nr} columns (n_regions) in every row")


        return self

    # Post-checks of interacting environment parameters
    @model_validator(mode="after")
    def _post_checks(self):
        nw = self.n_warehouses

        # Demand_allocator: greedy max_splits handling
        alloc = self.components.demand_allocator
        if isinstance(alloc, DemandAllocatorGreedy):
            ms = alloc.params["max_splits"]
            if ms == "default":
                alloc.params["max_splits"] = nw - 1
            else:
                if ms >= nw:
                    raise ValueError(f"demand_allocator.greedy max_splits must be < n_warehouses={nw}")

        # Data source validation
        if isinstance(self.components.demand_sampler, DemandSamplerEmpirical):
            if self.data_source.type != "real_world":
                raise ValueError(
                    "demand_sampler.type='empirical' requires data_source.type='real_world', "
                    f"got data_source.type='{self.data_source.type}'"
                )
        
        # Shipment costs validation
        if self.data_source.type == "custom":
            if self.cost_structure.shipment_cost.outbound_fixed is None:
                raise ValueError(
                    "shipment_cost.fixed_per_order must be specified when using custom data source. "
                )
            if self.cost_structure.shipment_cost.outbound_variable is None:
                raise ValueError(
                    "shipment_cost.variable_per_weight must be specified when using custom data source. "
                )
            if self.cost_structure.shipment_cost.inbound_fixed is None:
                raise ValueError(
                    "shipment_cost.inbound_fixed must be specified when using custom data source. "
                )
            if self.cost_structure.shipment_cost.inbound_variable is None:
                raise ValueError(
                    "shipment_cost.inbound_variable must be specified when using custom data source. "
                )
        
        # SKU weights validation
        if self.data_source.type == "custom":
            if self.cost_structure.sku_weights is None:
                raise ValueError(
                    "sku_weights must be specified when using custom data source. "
                )

        # Static SKU-weight feature requires sku_weights to be defined
        if self.features.sku_weight and self.cost_structure.sku_weights is None:
            raise ValueError(
                "features.sku_weight=True (intervention A2) requires "
                "cost_structure.sku_weights to be specified."
            )
        # Distances validation
        if self.data_source.type == "custom":
            if self.cost_structure.distances is None:
                raise ValueError(
                    "distances must be specified when using custom data source. "
                )
        
        return self


# ============================================================================
# Network Configuration Schemas
# ============================================================================

# Allowed activation functions
ActivationName = Literal[
    "relu", "tanh", "sigmoid", "elu", "selu", "gelu",
    "swish", "mish", "hard_swish", "hard_sigmoid"
]

# MLP networks
class MLPConfig(BaseModel):
    """Configuration for MLP config."""

    hidden_sizes: List[PositiveInt] = Field(min_length=0)
    activation: ActivationName
    output_activation: Optional[ActivationName] = None
    output_activation_mu: Optional[ActivationName] = None
    output_activation_sigma: Optional[ActivationName] = None
    output_dim: Optional[PositiveInt] = None
    model_config = ConfigDict(extra="forbid")

class NetworkMLP(BaseModel):
    """Configuration for MLP network."""

    type: Literal["mlp"]
    config: MLPConfig
    model_config = ConfigDict(extra="forbid")

# GRU networks
class GRUConfig(BaseModel):
    """Configuration for GRU config."""

    num_layers: PositiveInt
    hidden_size: PositiveInt
    bidirectional: bool = False
    dropout: NonNegativeFloat = 0.0
    max_seq_len: PositiveInt
    activation: Optional[ActivationName] = None
    output_activation: Optional[ActivationName] = None
    output_activation_mu: Optional[ActivationName] = None
    output_activation_sigma: Optional[ActivationName] = None
    output_dim: Optional[PositiveInt] = None
    model_config = ConfigDict(extra="forbid")

    @field_validator("dropout")
    @classmethod
    def _validate_dropout(cls, v: float):
        if v > 1.0:
            raise ValueError("dropout must be in [0.0, 1.0]")
        return v

    @model_validator(mode="after")
    def _validate_dropout_vs_layers(self):
        # In PyTorch GRU, dropout is only applied when num_layers > 1.
        if self.dropout > 0.0 and self.num_layers == 1:
            raise ValueError("dropout > 0 requires num_layers > 1 for GRU")
        return self

class NetworkGRU(BaseModel):
    """Configuration for GRU network."""

    type: Literal["gru"]
    config: GRUConfig
    model_config = ConfigDict(extra="forbid")

# Attention networks
class AttentionConfig(BaseModel):
    """Configuration for per-SKU self-attention config."""

    d_model: PositiveInt
    n_heads: PositiveInt
    n_layers: PositiveInt = 1
    ff_hidden: PositiveInt
    head_hidden_sizes: List[PositiveInt] = Field(min_length=0)
    activation: ActivationName
    dropout: NonNegativeFloat = 0.0
    output_activation: Optional[ActivationName] = None
    output_activation_mu: Optional[ActivationName] = None
    output_activation_sigma: Optional[ActivationName] = None
    output_dim: Optional[PositiveInt] = None
    model_config = ConfigDict(extra="forbid")

    @field_validator("dropout")
    @classmethod
    def _validate_dropout(cls, v: float):
        if v > 1.0:
            raise ValueError("dropout must be in [0.0, 1.0]")
        return v

    @model_validator(mode="after")
    def _validate_heads(self):
        # Multi-head attention requires d_model to be divisible by n_heads.
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        return self

class NetworkAttention(BaseModel):
    """Configuration for per-SKU self-attention network."""

    type: Literal["attention"]
    config: AttentionConfig
    model_config = ConfigDict(extra="forbid")

# Per-SKU shared networks
class SkuSharedConfig(BaseModel):
    """Configuration for the MLP that a per-SKU shared network applies to every SKU token."""

    hidden_sizes: List[PositiveInt] = Field(min_length=0)
    activation: ActivationName
    output_activation: Optional[ActivationName] = None
    # Multiplies the initial weights and bias of the MLP's last layer. 1.0 keeps PyTorch's
    # initialisation; a small value such as 0.01 makes the untrained network give about 0 for
    # every SKU, so an untrained actor orders each SKU's last demand.
    last_layer_init_scale: PositiveFloat = 1.0
    model_config = ConfigDict(extra="forbid")

class NetworkSkuShared(BaseModel):
    """Configuration for per-SKU shared network."""

    type: Literal["sku_shared"]
    config: SkuSharedConfig
    model_config = ConfigDict(extra="forbid")

# Union of network configurations
NetworkConfig = Annotated[Union[NetworkMLP, NetworkGRU, NetworkAttention, NetworkSkuShared], Field(discriminator="type")]

# Architectures that read the flat observation SKU by SKU through the per-SKU layout
PER_SKU_ARCHITECTURES = ("attention", "sku_shared")

# Shared layer network
class OptionalSharedLayers(BaseModel):
    """Configuration for optional shared layers."""

    shared_layers: Optional[NetworkConfig] = None
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _require_output_dim_if_shared_present(self):
        if self.shared_layers is None:
            return self

        out_dim = getattr(self.shared_layers.config, "output_dim", None)
        if out_dim is None:
            raise ValueError("shared_layers.config.output_dim is required when shared_layers is provided")

        return self


# ============================================================================
# Algorithm Configuration Schemas
# ============================================================================

# Shared algorithm parameters
class SharedAlgorithmConfig(BaseModel):
    """Configuration for shared algorithm parameters."""

    num_iterations: PositiveInt
    checkpoint_freq: PositiveInt
    batch_size: PositiveInt
    num_epochs: PositiveInt
    num_minibatches: PositiveInt    
    learning_rate: Union[PositiveFloat, List[List[Union[int, float]]]]
    num_env_runners: NonNegativeInt = 0
    num_envs_per_env_runner: NonNegativeInt = 1
    num_cpus_per_env_runner: PositiveInt = 1
    eval_interval: PositiveInt = 1
    num_eval_episodes: PositiveInt = 1
    evaluation_parallel_to_training: bool = False
    model_config = ConfigDict(extra="forbid")

    @field_validator("learning_rate", mode="after")
    @classmethod
    def _validate_learning_rate(cls, v: Union[PositiveFloat, List[List[Union[int, float]]]]):
        if isinstance(v, (int, float)):
            return v
        if len(v) < 2:
            raise ValueError(
                "learning_rate schedule must have at least 2 entries, e.g. "
                "[[0, 0.001], [4000000, 0.0]]"
            )
        if any(len(pair) != 2 for pair in v):
            raise ValueError(
                "Each entry in the learning_rate schedule must be a [timestep, lr] pair"
            )
        if v[0][0] != 0:
            raise ValueError(
                f"learning_rate schedule must start at timestep 0, "
                f"got timestep {v[0][0]}"
            )
        for i in range(1, len(v)):
            if v[i][0] <= v[i - 1][0]:
                raise ValueError(
                    "learning_rate schedule timesteps must be strictly increasing"
                )
        if any(pair[1] < 0 for pair in v):
            raise ValueError("learning_rate schedule values must be non-negative")
        return v

    @model_validator(mode="after")
    def _validate_shared_params(self):
        """Validate relationships between shared algorithm parameters."""
        # batch_size must be >= num_minibatches (each minibatch needs at least 1 sample)
        if self.batch_size < self.num_minibatches:
            raise ValueError(
                f"batch_size ({self.batch_size}) must be >= num_minibatches ({self.num_minibatches}) "
                f"so each minibatch has at least 1 sample"
            )
        
        # batch_size should be divisible by num_minibatches for clean minibatch division
        if self.batch_size % self.num_minibatches != 0:
            raise ValueError(
                f"batch_size ({self.batch_size}) must be divisible by num_minibatches ({self.num_minibatches}) "
                f"for clean minibatch division. Current minibatch_size would be {self.batch_size // self.num_minibatches} "
                f"with {self.batch_size % self.num_minibatches} samples lost."
            )
        
        # checkpoint_freq should not exceed num_iterations
        if self.checkpoint_freq > self.num_iterations:
            raise ValueError(
                f"checkpoint_freq ({self.checkpoint_freq}) must be <= num_iterations ({self.num_iterations})"
            )
        
        return self

# Actor-critic network structure
class ActorCriticConfig(OptionalSharedLayers):
    """Configuration for actor-critic network structure."""
    
    actor: NetworkConfig
    critic: NetworkConfig
    use_mu_sigma_head: bool = False
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_output_activations(self):
        actor_cfg = self.actor.config
        critic_cfg = self.critic.config

        # output_activation_mu / output_activation_sigma are actor-only (and not every
        # network config has them)
        if getattr(critic_cfg, "output_activation_mu", None) is not None:
            raise ValueError("output_activation_mu is only valid for the actor, not the critic")
        if getattr(critic_cfg, "output_activation_sigma", None) is not None:
            raise ValueError("output_activation_sigma is only valid for the actor, not the critic")

        if self.use_mu_sigma_head:
            if actor_cfg.output_activation is not None:
                raise ValueError(
                    "output_activation must not be set on the actor when use_mu_sigma_head is true. "
                    "Use output_activation_mu and/or output_activation_sigma instead."
                )
        else:
            if getattr(actor_cfg, "output_activation_mu", None) is not None:
                raise ValueError(
                    "output_activation_mu is only valid when use_mu_sigma_head is true"
                )
            if getattr(actor_cfg, "output_activation_sigma", None) is not None:
                raise ValueError(
                    "output_activation_sigma is only valid when use_mu_sigma_head is true"
                )

        return self

    @model_validator(mode="after")
    def _validate_per_sku_constraints(self):
        # Collect the architecture types in use across actor, critic, and shared layers.
        types = {self.actor.type, self.critic.type}
        if self.shared_layers is not None:
            types.add(self.shared_layers.type)

        # Check every per-SKU architecture in use (attention, sku_shared)
        for name in PER_SKU_ARCHITECTURES:
            if name not in types:
                continue

            # A per-SKU network operates on the raw per-SKU observation layout, so it
            # cannot sit on top of (or be used as) shared layers.
            if self.shared_layers is not None:
                raise ValueError(
                    f"{name} architecture cannot be combined with shared_layers; "
                    f"set shared_layers to null when actor/critic use {name}"
                )

            # The mu/sigma head path only supports mlp/gru backbones.
            if self.use_mu_sigma_head:
                raise ValueError(
                    f"{name} architecture does not support use_mu_sigma_head; set it to false"
                )

            # A per-SKU network is non-recurrent; mixing it with a GRU backbone in the
            # same actor-critic config would force sequence-mode inputs onto it and is
            # unsupported.
            if "gru" in types:
                raise ValueError(
                    f"{name} and gru architectures cannot be mixed in the same actor-critic config"
                )

        return self

# PPO-specific parameters
class PPOConfig(BaseModel):
    """Configuration for PPO-specific parameters."""

    use_gae: Optional[bool] = True
    lam: Optional[NonNegativeFloat] = 0.95
    gamma: Optional[NonNegativeFloat] = 0.99
    use_kl_loss: Optional[bool] = False
    grad_clip: Optional[NonNegativeFloat] = None
    entropy_coeff: Optional[NonNegativeFloat] = 0.01
    vf_loss_coeff: Optional[NonNegativeFloat] = 1
    clip_param: Optional[PositiveFloat] = 0.2
    vf_clip_param: Optional[NonNegativeFloat] = 10
    logstd_init: Optional[float] = 0
    logstd_floor: Optional[float] = -2.0
    model_config = ConfigDict(extra="forbid")
    
    @model_validator(mode="after")
    def _validate_ppo_params(self):
        """Validate PPO parameter relationships."""
        if self.clip_param > 1.0:
            raise ValueError("clip_param should typically be <= 1.0")
        if self.lam < 0.0 or self.lam > 1.0:
            raise ValueError("lam must be in [0.0, 1.0]")
        if self.gamma < 0.0 or self.gamma > 1.0:
            raise ValueError("gamma must be in [0.0, 1.0]")
        return self

# IPPO-specific parameters
class IPPOSpecificConfig(PPOConfig):
    """Configuration for algorithm-specific parameters."""

    obs_normalization: Literal["off", "meanstd", "meanstd_custom", "meanstd_sku_grouped", "meanstd_wh_grouped", "ratio", "demand_scaled"] = "off"
    parameter_sharing: bool = False
    hysteretic_beta: Optional[float] = None
    reward_decomposition: bool = False
    warmstart_weights_path: Optional[str] = None
    actor_obs_type: Literal["local", "global"] = "local"
    critic_obs_type: Literal["local", "global"] = "local"
    networks: ActorCriticConfig
    model_config = ConfigDict(extra="forbid")

    @field_validator("hysteretic_beta", mode="after")
    @classmethod
    def _validate_hysteretic_beta(cls, v: Optional[float]):
        if v is not None and (v <= 0.0 or v > 1.0):
            raise ValueError("hysteretic_beta must be in (0.0, 1.0]")
        return v

    @model_validator(mode="after")
    def _validate_reward_decomposition(self):
        if self.reward_decomposition:
            if self.hysteretic_beta is not None:
                raise ValueError(
                    "reward_decomposition (A3) and hysteretic_beta cannot be combined; "
                    "both replace the PPO learner."
                )
            if extract_gru_configs_from_model(self):
                raise ValueError(
                    "reward_decomposition (A3) is incompatible with GRU backbones."
                )
        return self

    @model_validator(mode="after")
    def _validate_shared_layers_obs_types(self):
        if self.networks.shared_layers is not None and self.actor_obs_type != self.critic_obs_type:
            raise ValueError(
                f"Shared layers require actor_obs_type and critic_obs_type to match, "
                f"got actor_obs_type='{self.actor_obs_type}' and critic_obs_type='{self.critic_obs_type}'. "
                f"Set shared_layers to null when using different obs types for actor and critic."
            )
        return self

# IPPO algorithm configuration
class IPPOConfig(BaseModel):
    """Configuration for IPPO algorithm."""
    
    name: Literal["ippo"]
    shared: SharedAlgorithmConfig
    algorithm_specific: IPPOSpecificConfig
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_gru_constraints(self):
        """Validate GRU-specific constraints."""
        # Extract all GRU configs from the entire algorithm_specific structure
        gru_configs = extract_gru_configs_from_model(self.algorithm_specific)
        validate_gru_constraints(self.shared.batch_size, self.shared.num_minibatches, gru_configs)
        return self

# MAPPO-specific parameters
class MAPPOSpecificConfig(PPOConfig):
    """Configuration for algorithm-specific parameters."""

    obs_normalization: Literal["off", "meanstd", "meanstd_custom", "meanstd_sku_grouped", "meanstd_wh_grouped", "ratio", "demand_scaled"] = "off"
    parameter_sharing: bool = False
    hysteretic_beta: Optional[float] = None
    reward_decomposition: bool = False
    warmstart_weights_path: Optional[str] = None
    actor_obs_type: Literal["local", "global"] = "local"
    critic_obs_type: Literal["local", "global"] = "global"
    networks: ActorCriticConfig
    model_config = ConfigDict(extra="forbid")

    @field_validator("hysteretic_beta", mode="after")
    @classmethod
    def _validate_hysteretic_beta(cls, v: Optional[float]):
        if v is not None and (v <= 0.0 or v > 1.0):
            raise ValueError("hysteretic_beta must be in (0.0, 1.0]")
        return v

    @model_validator(mode="after")
    def _validate_reward_decomposition(self):
        if self.reward_decomposition:
            if self.hysteretic_beta is not None:
                raise ValueError(
                    "reward_decomposition (A3) and hysteretic_beta cannot be combined; "
                    "both replace the PPO learner."
                )
            if extract_gru_configs_from_model(self):
                raise ValueError(
                    "reward_decomposition (A3) is incompatible with GRU backbones."
                )
        return self

    @model_validator(mode="after")
    def _validate_shared_layers_obs_types(self):
        if self.networks.shared_layers is not None and self.actor_obs_type != self.critic_obs_type:
            raise ValueError(
                f"Shared layers require actor_obs_type and critic_obs_type to match, "
                f"got actor_obs_type='{self.actor_obs_type}' and critic_obs_type='{self.critic_obs_type}'. "
                f"Set shared_layers to null when using different obs types for actor and critic."
            )
        return self

# MAPPO algorithm configuration
class MAPPOConfig(BaseModel):
    """Configuration for IPPO algorithm."""
    
    name: Literal["mappo"]
    shared: SharedAlgorithmConfig
    algorithm_specific: MAPPOSpecificConfig
    model_config = ConfigDict(extra="forbid")

# CPPO-specific parameters
class CPPOSpecificConfig(PPOConfig):
    """Configuration for algorithm-specific parameters."""

    obs_normalization: Literal["off", "meanstd", "meanstd_custom", "meanstd_sku_grouped", "meanstd_wh_grouped", "ratio", "demand_scaled"] = "off"
    warmstart_weights_path: Optional[str] = None
    networks: ActorCriticConfig
    model_config = ConfigDict(extra="forbid")

# CPPO algorithm configuration
class CPPOConfig(BaseModel):
    """Configuration for CPPO algorithm."""

    name: Literal["cppo"]
    shared: SharedAlgorithmConfig
    algorithm_specific: CPPOSpecificConfig
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_gru_constraints(self):
        """Validate GRU-specific constraints."""
        # Extract all GRU configs from the entire algorithm_specific structure
        gru_configs = extract_gru_configs_from_model(self.algorithm_specific)
        validate_gru_constraints(self.shared.batch_size, self.shared.num_minibatches, gru_configs)
        return self

# Union of algorithm configurations
AlgorithmConfig = Annotated[Union[IPPOConfig, MAPPOConfig, CPPOConfig], Field(discriminator="name")]


# ============================================================================
# Algorithm Configuration Helper Functions
# ============================================================================

# Extract GRU configs from a single NetworkConfig
def extract_gru_configs(network: NetworkConfig) -> List[GRUConfig]:
    """Extract GRU config from a single NetworkConfig if it's a GRU."""
    if isinstance(network, NetworkGRU):
        return [network.config]
    return []

# Extract GRU configs from a Pydantic model containing NetworkConfig fields
def extract_gru_configs_from_model(model: BaseModel) -> List[GRUConfig]:
    """ Recursively extract all GRU configs from any Pydantic model containing NetworkConfig fields."""
    gru_configs = []
    
    # Iterate over all fields in the model
    for field_name, field_info in type(model).model_fields.items():
        field_value = getattr(model, field_name, None)
        
        if field_value is None:
            continue
        
        # Check if the field is a NetworkConfig (directly)
        if isinstance(field_value, (NetworkMLP, NetworkGRU)):
            gru_configs.extend(extract_gru_configs(field_value))
        
        # If it's another BaseModel, recurse into it
        elif isinstance(field_value, BaseModel):
            gru_configs.extend(extract_gru_configs_from_model(field_value))
        
        # Handle lists/tuples of models
        elif isinstance(field_value, (list, tuple)):
            for item in field_value:
                if isinstance(item, (NetworkMLP, NetworkGRU)):
                    gru_configs.extend(extract_gru_configs(item))
                elif isinstance(item, BaseModel):
                    gru_configs.extend(extract_gru_configs_from_model(item))
    
    return gru_configs

# Validate GRU-specific constraints
def validate_gru_constraints(batch_size: int, num_minibatches: int, gru_configs: List[GRUConfig]) -> None:
    """Validate GRU-specific constraints."""
    if not gru_configs:
        return  # No GRU networks, nothing to validate
    
    # Get the maximum max_seq_len value from all GRU configs
    max_seq_lens = [gru.max_seq_len for gru in gru_configs]
    max_seq_len = max(max_seq_lens)
    
    # Ensure batch size is sufficient for all minibatches
    if batch_size < max_seq_len * num_minibatches:
        raise ValueError(
            f"batch_size ({batch_size}) must be >= max_seq_len * num_minibatches "
            f"({max_seq_len * num_minibatches}) when using GRU networks. "
            f"Found GRU networks with max_seq_len values: {max_seq_lens}"
        )
    
    # Ensure minibatch size is sufficient for the maximum max_seq_len
    minibatch_size = batch_size // num_minibatches
    if minibatch_size < max_seq_len:
        raise ValueError(
            f"minibatch_size ({minibatch_size} = batch_size // num_minibatches) must be >= max_seq_len ({max_seq_len}) "
            f"when using GRU networks. Found GRU networks with max_seq_len values: {max_seq_lens}"
        )
    
    # Validate all max_seq_len values are equal if multiple GRUs exist
    if len(gru_configs) > 1:
        unique_max_seq_lens = set(max_seq_lens)
        if len(unique_max_seq_lens) > 1:
            raise ValueError(
                f"All GRU networks must have the same max_seq_len when multiple GRUs are present. "
                f"Found max_seq_len values: {sorted(unique_max_seq_lens)}"
            )


# ============================================================================
# Tune Configuration Schemas
# ============================================================================

# Uniform search space
class UniformSearch(BaseModel):
    """Configuration for uniform search space."""

    type: Literal["uniform"]
    low: float
    high: float
    model_config = ConfigDict(extra="forbid")
    
    @model_validator(mode="after")
    def _validate_range(self):
        if self.low >= self.high:
            raise ValueError(f"uniform search: low ({self.low}) must be < high ({self.high})")
        return self

# Log-uniform search space
class LogUniformSearch(BaseModel):
    """Configuration for log-uniform search space."""

    type: Literal["loguniform"]
    low: PositiveFloat
    high: PositiveFloat
    model_config = ConfigDict(extra="forbid")
    
    @model_validator(mode="after")
    def _validate_range(self):
        if self.low >= self.high:
            raise ValueError(f"loguniform search: low ({self.low}) must be < high ({self.high})")
        return self

# Choice search space
class ChoiceSearch(BaseModel):
    """Configuration for choice search space."""

    type: Literal["choice"]
    values: List[Union[int, float, str]] = Field(min_length=1)
    model_config = ConfigDict(extra="forbid")

# Random integer search space
class RandIntSearch(BaseModel):
    """Configuration for random integer search space."""

    type: Literal["randint"]
    low: int
    high: int
    model_config = ConfigDict(extra="forbid")
    
    @model_validator(mode="after")
    def _validate_range(self):
        if self.low >= self.high:
            raise ValueError(f"randint search: low ({self.low}) must be < high ({self.high})")
        return self

# Grid search space
class GridSearch(BaseModel):
    """Configuration for grid search space."""

    type: Literal["grid_search"]
    values: List[Union[int, float, str]] = Field(min_length=1)
    model_config = ConfigDict(extra="forbid")

# Union of search space types
SearchSpaceSpec = Annotated[
    Union[UniformSearch, LogUniformSearch, ChoiceSearch, RandIntSearch, GridSearch],
    Field(discriminator="type")
]

# ============================================================================
# Scheduler Configuration Schemas
# ============================================================================

class ASHASchedulerConfig(BaseModel):
    """Configuration for ASHA scheduler."""
    type: Literal["asha"]
    max_t: Optional[PositiveInt] = None
    grace_period: Optional[PositiveInt] = None
    reduction_factor: Optional[PositiveInt] = None
    brackets: Optional[PositiveInt] = None
    model_config = ConfigDict(extra="forbid")

class MedianStoppingConfig(BaseModel):
    """Configuration for Median Stopping Rule scheduler."""
    type: Literal["median_stopping"]
    time_attr: Optional[str] = None
    grace_period: Optional[PositiveInt] = None
    min_samples_required: Optional[PositiveInt] = None
    hard_stop: Optional[bool] = None
    model_config = ConfigDict(extra="forbid")

class HyperBandSchedulerConfig(BaseModel):
    """Configuration for HyperBand scheduler."""
    type: Literal["hyperband"]
    max_t: Optional[PositiveInt] = None
    reduction_factor: Optional[PositiveInt] = None
    stop_last_trials: Optional[bool] = None
    model_config = ConfigDict(extra="forbid")

class FIFOSchedulerConfig(BaseModel):
    """Configuration for FIFO scheduler (no early stopping)."""
    type: Literal["fifo"]
    model_config = ConfigDict(extra="forbid")

SchedulerConfig = Annotated[
    Union[ASHASchedulerConfig, MedianStoppingConfig, HyperBandSchedulerConfig, FIFOSchedulerConfig],
    Field(discriminator="type")
]


# ============================================================================
# Search Algorithm Configuration Schemas
# ============================================================================

class RandomSearchConfig(BaseModel):
    """Configuration for random search (default)."""
    type: Literal["random"]
    model_config = ConfigDict(extra="forbid")

class OptunaSearchConfig(BaseModel):
    """Configuration for Optuna search algorithm."""
    type: Literal["optuna"]
    model_config = ConfigDict(extra="forbid")

class BayesOptSearchConfig(BaseModel):
    """Configuration for BayesOpt search algorithm."""
    type: Literal["bayesopt"]
    random_search_steps: Optional[PositiveInt] = None
    model_config = ConfigDict(extra="forbid")

class HyperOptSearchConfig(BaseModel):
    """Configuration for HyperOpt search algorithm."""
    type: Literal["hyperopt"]
    n_initial_points: Optional[PositiveInt] = None
    gamma: Optional[PositiveFloat] = None
    model_config = ConfigDict(extra="forbid")

SearchAlgorithmConfig = Annotated[
    Union[RandomSearchConfig, OptunaSearchConfig, BayesOptSearchConfig, HyperOptSearchConfig],
    Field(discriminator="type")
]


# ============================================================================
# Tune Configuration Schemas
# ============================================================================

TUNE_SEARCH_SPACE_SECTIONS = ("shared", "algorithm_specific", "environment", "features")

class TuneConfig(BaseModel):
    """Configuration for Ray Tune hyperparameter search."""
    
    shared: Optional[Dict[str, SearchSpaceSpec]] = None
    algorithm_specific: Optional[Dict[str, SearchSpaceSpec]] = None
    environment: Optional[Dict[str, SearchSpaceSpec]] = None
    features: Optional[Dict[str, SearchSpaceSpec]] = None
    scheduler: Optional[SchedulerConfig] = None
    search_algorithm: Optional[SearchAlgorithmConfig] = None
    model_config = ConfigDict(extra="forbid")
    
    @model_validator(mode="after")
    def _validate_structure(self):
        """Validate that at least one search space section is provided."""
        if all(getattr(self, s) is None for s in TUNE_SEARCH_SPACE_SECTIONS):
            raise ValueError(
                f"At least one of {TUNE_SEARCH_SPACE_SECTIONS!r} must be provided"
            )
        return self

    @model_validator(mode="after")
    def _validate_search_compatibility(self):
        """Validate that search algorithm is compatible with search space types."""
        if self.search_algorithm is None or self.search_algorithm.type != "bayesopt":
            return self

        non_continuous_types = {"choice", "randint", "grid_search"}
        for section_name in TUNE_SEARCH_SPACE_SECTIONS:
            section = getattr(self, section_name)
            if section is None:
                continue
            for param_name, spec in section.items():
                if spec.type in non_continuous_types:
                    raise ValueError(
                        f"search_algorithm 'bayesopt' requires all search space parameters to be "
                        f"continuous (uniform, loguniform), but '{section_name}.{param_name}' "
                        f"has type '{spec.type}'"
                    )
        return self

