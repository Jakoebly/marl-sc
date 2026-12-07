from collections import defaultdict, deque
from typing import Dict, List, NamedTuple, Optional, Tuple, Any

import numpy as np
from gymnasium.spaces import Box
from pettingzoo import ParallelEnv

from src.config.schema import DemandSamplerPoisson, EnvironmentConfig, FeatureConfig, InitialInventoryUniform, InitialInventoryCustom, InitialInventoryZero
from src.environment.registry import (
    get_demand_sampler,
    get_demand_allocator,
    get_lead_time_sampler,
    get_lost_sales_handler,
    get_reward_calculator,
)
from src.environment.components.base import StochasticComponent
from src.environment.components.demand_sampler import Order, expected_region_demand
from src.environment.components.demand_allocator import AllocationResult
from src.environment.components.reward_calculator import REWARD_PER_SKU_INFO_KEY
from src.utils.seed_manager import SeedManager, ENVIRONMENT_SEEDS, STOCHASTIC_SEEDS


class PendingOrder(NamedTuple):
    """
    Defines a single in-transit order for one (warehouse, SKU) pair.
    
    Attributes:
        quantity (float): Quantity of the order.
        actual_arrival (int): Actual arrival timestep.
        expected_arrival (int): Expected arrival timestep.
    """

    # Order parameters
    quantity: float
    actual_arrival: int
    expected_arrival: int


class InventoryEnvironment(ParallelEnv):
    """
    Implements a multi-agent inventory management environment compatible with PettingZoo. The environment 
    orchestrates demand sampling, order allocation, lead times, lost sales handling, and reward calculation 
    through pluggable components. Each warehouse is an agent that makes replenishment decisions.
    
    Attributes:
        n_warehouses (int): Number of warehouses.
        n_skus (int): Number of stock-keeping units.
        n_regions (int): Number of demand regions.
        episode_length (int): Maximum number of timesteps per episode.
        inventory (np.ndarray): Current inventory levels. Shape: (n_warehouses, n_skus).
        pending_orders (Dict[tuple, List[PendingOrder]]): In-transit orders keyed by
            (warehouse_idx, sku_idx). Each entry stores quantity, actual arrival, and
            expected arrival timesteps.
        timestep (int): Current timestep in the episode.
    """
    
    metadata = {"render_modes": ["human"], "name": "multi_env"}
    
    def __init__(
        self, 
        env_config: EnvironmentConfig, 
        seed: Optional[int] = None,
        env_meta: Optional[Dict[str, Any]] = None
    ):
        """
        Initializes the environment from configuration.
        
        Args:
            env_config (EnvironmentConfig): Environment configuration.
            seed (Optional[int]): Seed for reproducibility. If provided, used as root seed for SeedManager
                which spawns component seeds (preprocessing, inventory, demand_sampler, lead_time_sampler,
                demand_allocator).
                When used with RLlib, this comes from RLlib's `env_meta["seed"]` (train_seed or eval_seed).
                Defaults to None.
            env_meta (Optional[Dict[str, Any]]): RLlib's environment metadata dict. May contain 'data_mode'
                parameter that determines which dataset to use ("train" or "val"), and 'seed' parameter
                containing the seed. Defaults to None.
        """

        # Store environment config for factory to use
        self.env_config = env_config
        
        # Store general environment parameters
        self.n_warehouses = env_config.n_warehouses
        self.n_skus = env_config.n_skus
        self.n_regions = env_config.n_regions
        self.episode_length = env_config.episode_length
        self.max_wh_capacities = env_config.max_wh_capacities

        # Store feature config
        self.feature_config = env_config.features

        # Store action space formulation parameters
        self.action_space_type = env_config.action_space.type
        if self.action_space_type == "direct":
            self.max_order_quantities = np.asarray(
                env_config.action_space.params.max_order_quantities, dtype=float
            )
        elif self.action_space_type == "demand_centered":
            self.max_quantity_adjustment = np.asarray(
                env_config.action_space.params.max_quantity_adjustment, dtype=float
            )
        elif self.action_space_type == "base_stock":
            self.max_stock_level = np.asarray(
                env_config.action_space.params.max_stock_level, dtype=float
            )
        
        # Initialize seed manager
        self.seed_manager = SeedManager(root_seed=seed, seed_registry=ENVIRONMENT_SEEDS)

        # Remember whether a seed was supplied at construction time. If yes, the
        # caller (e.g. our env factory) owns the root seed and we must refuse any
        # later reset(seed=...) injection from RLlib that would overwrite it.
        self._seeded_at_construction = seed is not None
        
        # Extract data_mode from RLlib's config dict (defaults to "train")
        data_mode = "train"
        if env_meta is not None:
            data_mode = env_meta.get("data_mode", "train")
        
        # Create environment context with data_mode
        from src.environment.context import create_environment_context
        context = create_environment_context(
            env_config, 
            seed_manager=self.seed_manager,
            data_mode=data_mode
        )
        
        # Initialize components via registry
        self.demand_sampler = get_demand_sampler(env_config, context=context)
        self.demand_allocator = get_demand_allocator(env_config, context=context)
        self.lead_time_sampler = get_lead_time_sampler(env_config, context=context)
        self.lost_sales_handler = get_lost_sales_handler(env_config, context=context)
        self.reward_calculator = get_reward_calculator(env_config, context=context)
        
        # Store expected lead times and max pipeline horizon from lead time sampler
        self.expected_lead_times = self.lead_time_sampler.get_expected()  # Shape: (n_warehouses, n_skus)
        self.max_expected_lead_time = self.lead_time_sampler.get_max_expected()

        # Store cost structure and initial inventory config
        self.cost_structure = env_config.cost_structure
        self.initial_inventory_config = env_config.initial_inventory
        
        # Compute home region mapping as each warehouse's closest region (by distance)
        self.distances = context.distances  # Shape: (n_warehouses, n_regions)
        self.home_regions = np.argmin(self.distances, axis=1)  # Shape: (n_warehouses,)

        # Compute the expected demand per step that each warehouse's home region places on each SKU.
        # Only the Poisson sampler has known demand rates; without them the demand-scaled observations
        # and the demand-level descriptor raise an error (see _expected_home_demand).
        self._mu_home = None  # Shape: (n_warehouses, n_skus)
        if isinstance(env_config.components.demand_sampler, DemandSamplerPoisson):
            self._mu_home = expected_region_demand(env_config)[self.home_regions]

        # Compute each SKU's lost-sales cost per unit relative to its holding cost per unit, both
        # charged as in the reward calculator: a scalar cost applies per unit of weight, a per-SKU
        # list per unit
        weights = context.sku_weights
        unit_holding = context.holding_cost if np.ndim(context.holding_cost) else context.holding_cost * weights
        unit_penalty = context.penalty_cost if np.ndim(context.penalty_cost) else context.penalty_cost * weights
        self._sku_penalty_ratio = np.asarray(unit_penalty / unit_holding, dtype=np.float32)  # Shape: (n_skus,)

        # Set number of timesteps for rolling demand mean
        self.rolling_window = 5
        
        # Set exponential smoothing parameter for demand forecast
        self.ema_alpha = 0.3

        # Set observation normalization mode and optional precomputed statistics
        self.obs_normalization = "off"
        self.obs_stats = None
        if env_meta is not None:
            self.obs_normalization = env_meta.get("obs_normalization", "off")
            self.obs_stats = env_meta.get("obs_stats", None)

        # Set include warehouse ID flag for parameter sharing
        self.include_warehouse_id = False
        if env_meta is not None:
            self.include_warehouse_id = env_meta.get("include_warehouse_id", False)

        # Set per-SKU reward decomposition flag for per-SKU value heads
        self.reward_decomposition = False
        if env_meta is not None:
            self.reward_decomposition = env_meta.get("reward_decomposition", False)
        self.reward_calculator.decompose = self.reward_decomposition

        # Eval episode cycling: when set, the episode counter resets to 0
        # every N episodes so that each eval round replays the same episodes.
        self._num_eval_episodes = None
        if env_meta is not None:
            self._num_eval_episodes = env_meta.get("num_eval_episodes", None)

        # Set agent IDs
        self.agents = [f"warehouse_{i}" for i in range(self.n_warehouses)]
        self.possible_agents = self.agents.copy()

        # Initialize state
        self.inventory = None  # Shape: (n_warehouses, n_skus)
        self.pending_orders: Dict[tuple, List[PendingOrder]] = defaultdict(list)
        self.timestep = 0

        # Observation feature buffers (initialized in reset)
        self._incoming_demand_home = None   # Shape: (n_warehouses, n_skus)
        self._units_shipped_home = None     # Shape: (n_warehouses, n_skus)
        self._units_shipped_away = None     # Shape: (n_warehouses, n_skus)
        self._stockout = None               # Shape: (n_warehouses, n_skus)
        self._rolling_demand_mean_home = None  # Shape: (n_warehouses, n_skus)
        self._demand_forecast_home = None   # Shape: (n_warehouses, n_skus)
        self._demand_history_home = None    # deque of (n_warehouses, n_skus) arrays

        # Visualization flag: when True, step() populates infos with detailed per-step data.
        # Default False to avoid overhead during training. Set to True for manual rollout.
        self.collect_step_info = False

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict, Dict]:
        """
        Resets the environment to its initial state by resetting all stochastic 
        components with independent seeds, initializing inventory, clearing pending 
        orders, and returning initial observations.

        If the env was seeded at construction (factory path), the factory owns
        the root seed. We ignore any reset(seed=...) injection from RLlib does
        not overwrite our derived per-env root. If the env was not seeded at 
        construction, the caller may seed it once via reset(seed=X).
        
        Args:
            seed (Optional[int]): Random seed. If None, stochastic components are reset 
                without explicit seeds.
            options (Optional[Dict]): Optional dictionary of reset options (unused).
            
        Returns:
            Tuple containing:
                - observations (Dict[str, Dict[str, np.ndarray]]): Dictionary mapping 
                    agent_id to dictionary containing local and global observations.
                        Shape: {warehouse_id: {"local": (2 * n_skus,), "global": 
                        (n_warehouses * 2 * n_skus,)}}.
                - infos (Dict[str, Dict]): Dictionary containing any additional 
                    information (unused for now).
        """

        # If already seeded at init, cycle episodes (resetting counter when eval limit hit);
        # otherwise accept caller seed or just advance.
        if self._seeded_at_construction:
            if self._num_eval_episodes is not None:
                if seed is not None or self.seed_manager._episode_counter >= self._num_eval_episodes:
                    self.seed_manager._episode_counter = 0
            self.seed_manager.advance_episode()
        elif seed is not None:
            self.seed_manager.update_root_seed(seed)
        else:
            self.seed_manager.advance_episode()

        # Reset stochastic components with RNGs from SeedManager
        self._reset_stochastic_components()

        # Reset state and observation feature buffers
        self.inventory = self._initialize_inventory(rng=self.seed_manager.get_rng('inventory'))
        self.pending_orders = defaultdict(list)
        self._incoming_demand_home = np.zeros((self.n_warehouses, self.n_skus), dtype=np.float32)
        self._units_shipped_home = np.zeros((self.n_warehouses, self.n_skus), dtype=np.float32)
        self._units_shipped_away = np.zeros((self.n_warehouses, self.n_skus), dtype=np.float32)
        self._stockout = np.zeros((self.n_warehouses, self.n_skus), dtype=np.float32)
        self._rolling_demand_mean_home = np.zeros((self.n_warehouses, self.n_skus), dtype=np.float32)
        self._demand_forecast_home = np.zeros((self.n_warehouses, self.n_skus), dtype=np.float32)
        self._demand_history_home = deque(maxlen=self.rolling_window)
        self.timestep = 0
        
        # Get initial observations
        observations = self._get_observations()
        
        # Add any additional information to infos
        infos = {agent: {} for agent in self.agents}
        
        return observations, infos
    
    def step(self, actions: Dict[str, np.ndarray]) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        """
        Executes one environment step by applying the following sequence of events:

            1. Place replenishment orders and update pending orders
            2. Receive replenishment orders that are scheduled to arrive in this timestep
            3. Sample new customer demand
            4. Allocate and ship demand across warehouses
            5. Update inventory levels
            6. Compute observation features (demand, shipment, stockout, forecast)
            7. Assign lost sales from regions to warehouses
            8. Calculate rewards
            9. Update observations
            10. Increment timestep and check terminations/truncations
        
        Args:
            actions (Dict[str, np.ndarray]): Dictionary mapping warehouse_id to action array.
                Shape: {agent_id: (n_skus,)}.
                
        Returns:
            Tuple containing:
                - observations (Dict[str, Dict[str, np.ndarray]]): Dictionary mapping warehouse_id to dictionary containing local and global observations.
                    Shape: {warehouse_id: (2 * n_skus,)}.
                - rewards (Dict[str, float]): Dictionary mapping warehouse_id to reward value.
                - terminations (Dict[str, bool]): Dictionary mapping warehouse_id to termination flag.
                - truncations (Dict[str, bool]): Dictionary mapping warehouse_id to truncation flag.
                - infos (Dict[str, Dict]): Dictionary containing any additional information (unused for now).
        """

        # Capture pre-step state for visualization (before any modifications)
        if self.collect_step_info:
            inventory_before = self.inventory.copy()
            pending_total = self._compute_pending_matrix()

        # 1. Rescale normalized actions to order quantities and place replenishment orders
        order_quantities = self._rescale_actions_to_quantities(actions)
        ordered_skus = self._apply_orders(actions=order_quantities) # Shape: (n_warehouses, n_skus)

        # 2. Receive replenishment orders arriving in this timestep
        self._apply_arrivals()
        
        # 3. Sample demand 
        orders = self.demand_sampler.sample(self.timestep)
    
        # 4. Allocate and ship orders
        allocation_result = self.demand_allocator.allocate(orders, self.inventory)
        fulfillment_matrix = allocation_result.fulfillment_matrix  # Shape: (n_orders, n_warehouses, n_skus)
        shipment_counts = allocation_result.shipment_counts  # Shape: (n_warehouses, n_regions)
        shipment_quantities = allocation_result.shipment_quantities  # Shape: (n_warehouses, n_regions)
        shipment_quantities_by_sku = allocation_result.shipment_quantities_by_sku  # Shape: (n_warehouses, n_regions, n_skus)
        unfulfilled_demands = allocation_result.unfulfilled_demands  # Shape: (n_regions, n_skus)
        lost_order_counts = allocation_result.lost_order_counts  # Shape: (n_regions,)
                
        # 5. Update inventories
        self.inventory = np.maximum(self.inventory - fulfillment_matrix.sum(axis=0), 0.0)
        
        # 6. Compute observation features from allocation result
        self._update_observations(orders, shipment_quantities_by_sku)

        # 7. Assign lost sales
        lost_sales = self.lost_sales_handler.calculate_lost_sales(lost_order_counts, unfulfilled_demands, shipment_quantities) # Shape: (n_warehouses, n_skus)
        
        # 8. Calculate rewards 
        rewards_array = self.reward_calculator.calculate(self.inventory, ordered_skus, lost_sales, shipment_counts, shipment_quantities_by_sku)  # Shape: (n_warehouses,)
        
        # Convert rewards array to dictionary keyed by warehouse IDs
        rewards = {agent_id: float(rewards_array[i]) for i, agent_id in enumerate(self.agents)}
        
        # 9. Update observations
        observations = self._get_observations()
        
        # 10. Increment timestep and check terminations and truncations
        self.timestep += 1
        terminations = {agent: False for agent in self.agents}  # No early termination
        truncations = {agent: (self.timestep >= self.episode_length) for agent in self.agents}

        # Populate detailed step info for visualization (if enabled)
        if self.collect_step_info:
            # Aggregate demand from orders into a (n_regions, n_skus) matrix
            demand_per_region = np.zeros((self.n_regions, self.n_skus))
            unique_skus_per_order = []
            for order in orders:
                demand_per_region[order.region_id] += order.sku_demands
                unique_skus_per_order.append(np.sum(order.sku_demands > 0))

            n_orders = len(orders)
            mean_unique_skus_per_order = (
                np.mean(unique_skus_per_order) if unique_skus_per_order else 0.0
            )

            # Read cost breakdown stored by reward calculator
            cost_breakdown = getattr(self.reward_calculator, '_cost_breakdown', {})

            step_info = {
                "inventory": inventory_before,
                "pending_total": pending_total,
                "order_quantities": ordered_skus.copy(),
                "demand_per_region": demand_per_region,
                "fulfilled_per_warehouse": fulfillment_matrix.sum(axis=0).copy(),
                "unfulfilled_demands": unfulfilled_demands.copy(),
                "shipment_counts": shipment_counts.copy(),
                "shipment_quantities": shipment_quantities.copy(),
                "shipment_quantities_by_sku": shipment_quantities_by_sku.copy(),
                "lost_order_counts": lost_order_counts.copy(),
                "lost_sales": lost_sales.copy(),
                "n_orders": n_orders,
                "mean_unique_skus_per_order": mean_unique_skus_per_order,
                **cost_breakdown,
            }
            infos = {agent: step_info for agent in self.agents}
        else:
            infos = {agent: {} for agent in self.agents}

        # Store per-SKU reward vectors in each agent's info dict to let the learner 
        # connector compute per-SKU advantages (training only)
        if self.reward_decomposition:
            reward_per_sku = self.reward_calculator._reward_per_sku  # Shape: (n_warehouses, n_skus)
            for i, agent_id in enumerate(self.agents):
                infos[agent_id][REWARD_PER_SKU_INFO_KEY] = reward_per_sku[i].astype(np.float32)

        return observations, rewards, terminations, truncations, infos
    
    def observation_space(self, agent: str) -> Box:
        """
        Returns the observation space for a warehouse. The observation is a flat vector
        that concatenates the local observation (this warehouse's features) followed by
        the global observation (all warehouses' features concatenated). Which feature
        groups and aggregates are included is controlled by ``self.feature_config``.
        The RLModule splits this flat vector using local_obs_dim passed via model_config.
        
        Args:
            agent (str): Warehouse ID (unused, all warehouses have same observation space).
            
        Returns:
            observation_space (Box): Flat observation space for a warehouse.
                Shape: (local_obs_dim + global_obs_dim,).
        """

        # Compute the local and global observation dimensions
        local_obs_dim = self._compute_local_obs_dim()
        global_obs_dim = self.n_warehouses * local_obs_dim

        # Create the flat observation space (local + global concatenated)
        observation_space = Box(
            low=-np.inf, high=np.inf, shape=(local_obs_dim + global_obs_dim,), dtype=np.float32
        )

        return observation_space
    
    def global_observation_space(self) -> Box:
        """
        Returns the global observation space (concatenation of all local observations).
        
        Returns:
            global_observation_space (Box): Box space for global observation space.
        """

        # Compute global observation dimension
        local_obs_dim = self._compute_local_obs_dim()
        global_obs_dim = self.n_warehouses * local_obs_dim

        # Create the global observation space
        global_observation_space = Box(low=-np.inf, high=np.inf, shape=(global_obs_dim,), dtype=np.float32)

        return global_observation_space

    def action_space(self, agent: str) -> Box:
        """
        Returns the action space for a warehouse. Actions are in the range [-1, 1] and
        will be rescaled internally according to the configured action_space_type
        ("direct", "demand_centered", or "base_stock").

        Args:
            agent (str): Warehouse ID (unused, all warehouses have the same action space).
            
        Returns:
            action_space (Box): Box space that contains the action space for a warehouse. Shape: (n_skus,).
        """

        # Calculate the action space size
        act_size = self.n_skus

        # Create the normalized action space [-1, 1]
        action_space = Box(low=-1.0, high=1.0, shape=(act_size,), dtype=np.float32)

        return action_space

    def render(self):
        """
        Renders the environment by [...]. Not implemented yet.
        """
        pass


    # ============================================================================
    # Environment Helper Functions
    # ============================================================================

    def _compute_local_obs_dim(self) -> int:
        """
        Computes the local observation dimension dynamically based on which
        features and aggregates are enabled in ``self.feature_config``.

        Returns:
            dim (int): Local observation vector length for one warehouse.
        """

        # Get number of SKUs, maximum expected lead time, and feature config
        n_skus = self.n_skus
        max_lead_time = self.max_expected_lead_time
        features = self.feature_config

        # Initialize local observation dimension
        local_obs_dim = 0

        # Add the dimensions of the enabled features
        if features.inventory:
            local_obs_dim += n_skus
            if features.inventory_aggregate:
                local_obs_dim += 1
        if features.pipeline:
            local_obs_dim += max_lead_time * n_skus
            if features.pipeline_aggregate:
                local_obs_dim += 1
        if features.incoming_demand_home:
            local_obs_dim += n_skus
            if features.incoming_demand_home_aggregate:
                local_obs_dim += 1
        if features.units_shipped_home:
            local_obs_dim += n_skus
        if features.units_shipped_away:
            local_obs_dim += n_skus
            if features.units_shipped_away_aggregate:
                local_obs_dim += 1
        if features.stockout:
            local_obs_dim += n_skus
        if features.rolling_demand_mean:
            local_obs_dim += n_skus
            if features.rolling_demand_mean_aggregate:
                local_obs_dim += 1
        if features.demand_forecast:
            local_obs_dim += n_skus
            if features.demand_forecast_aggregate:
                local_obs_dim += 1
        if features.days_of_supply:
            local_obs_dim += n_skus
        if features.net_inventory_position:
            local_obs_dim += n_skus
        if features.demand_variability:
            local_obs_dim += n_skus
        if features.demand_history:
            local_obs_dim += self.rolling_window * n_skus
        if features.sku_weight:
            local_obs_dim += n_skus
        if features.sku_penalty_ratio:
            local_obs_dim += n_skus
        if features.sku_demand_level:
            local_obs_dim += n_skus

        if self.include_warehouse_id:
            local_obs_dim += self.n_warehouses

        return local_obs_dim

    def _compute_obs_layout(self) -> Dict[str, Any]:
        """
        Computes the per-SKU token layout of one warehouse's local observation
        block, mirroring the exact column order produced by ``_build_local_obs``.

        Per-SKU feature blocks contribute one column per SKU; ``pipeline`` and
        ``demand_history`` are ``(slots, n_skus)`` raveled row-major, so a SKU's
        columns within those blocks are strided by ``n_skus``. Aggregates and the
        (optional) warehouse-id one-hot prefix are non-per-SKU "context" columns.

        Returns:
            layout (Dict[str, Any]): Dictionary with:
                - ``block_size`` (int): Length of one warehouse block
                  (equals ``_compute_local_obs_dim()``).
                - ``n_skus`` (int): Number of SKUs (per-SKU token count).
                - ``per_sku_indices`` (List[List[int]]): For each SKU, the column
                  offsets (within one block) that belong to that SKU. Every SKU
                  has the same number of columns.
                - ``context_indices`` (List[int]): Column offsets (within one
                  block) that are not per-SKU (warehouse-id one-hot, aggregates).
        """

        # Extract parameters
        n_skus = self.n_skus
        max_lead_time = self.max_expected_lead_time
        rolling_window = self.rolling_window
        features = self.feature_config

        # Initialize per-SKU and context indices
        per_sku: List[List[int]] = [[] for _ in range(n_skus)]
        context: List[int] = []
        offset = 0

        # Helper functions to add contiguous and strided per-SKU blocks
        # A per-SKU block laid out as [sku_0, sku_1, ..., sku_{n-1}].
        def add_contiguous_per_sku():
            nonlocal offset
            for s in range(n_skus):
                per_sku[s].append(offset + s)
            offset += n_skus

        # A block laid out as (n_slots, n_skus) raveled row-major, so a SKU's
        # columns are strided by n_skus (e.g. pipeline, demand_history).
        def add_strided_per_sku(n_slots: int):
            nonlocal offset
            for slot in range(n_slots):
                for s in range(n_skus):
                    per_sku[s].append(offset + slot * n_skus + s)
            offset += n_slots * n_skus

        # Add a single context column
        def add_context(count: int = 1):
            nonlocal offset
            for _ in range(count):
                context.append(offset)
                offset += 1

        # Mirror _build_local_obs block order exactly.
        # 1. Inventory
        if features.inventory:
            add_contiguous_per_sku()
            if features.inventory_aggregate:
                add_context()
        # 2. Pipeline
        if features.pipeline:
            add_strided_per_sku(max_lead_time)
            if features.pipeline_aggregate:
                add_context()
        # 3. Incoming demand home
        if features.incoming_demand_home:
            add_contiguous_per_sku()
            if features.incoming_demand_home_aggregate:
                add_context()
        # 4. Units shipped home
        if features.units_shipped_home:
            add_contiguous_per_sku()
        # 5. Units shipped away
        if features.units_shipped_away:
            add_contiguous_per_sku()
            if features.units_shipped_away_aggregate:
                add_context()
        # 6. Stockout
        if features.stockout:
            add_contiguous_per_sku()
        # 7. Rolling demand mean
        if features.rolling_demand_mean:
            add_contiguous_per_sku()
            if features.rolling_demand_mean_aggregate:
                add_context()
        # 8. Demand forecast
        if features.demand_forecast:
            add_contiguous_per_sku()
            if features.demand_forecast_aggregate:
                add_context()
        # 9. Days of supply
        if features.days_of_supply:
            add_contiguous_per_sku()
        # 10. Net inventory position
        if features.net_inventory_position:
            add_contiguous_per_sku()
        # 11. Demand variability
        if features.demand_variability:
            add_contiguous_per_sku()
        # 12. Demand history
        if features.demand_history:
            add_strided_per_sku(rolling_window)
        # 13. Static SKU weight feature
        if features.sku_weight:
            add_contiguous_per_sku()
        # 14. Static SKU penalty-ratio feature
        if features.sku_penalty_ratio:
            add_contiguous_per_sku()
        # 15. Static SKU demand-level feature
        if features.sku_demand_level:
            add_contiguous_per_sku()

        # _build_local_obs prepends the warehouse-id one-hot AFTER assembling the
        # feature blocks, so it occupies the first n_warehouses columns and shifts
        # every feature column to the right by n_warehouses.
        if self.include_warehouse_id:
            shift = self.n_warehouses
            per_sku = [[c + shift for c in row] for row in per_sku]
            context = [c + shift for c in context]
            context = list(range(shift)) + context
            offset += shift

        return {
            "block_size": int(offset),
            "n_skus": int(n_skus),
            "per_sku_indices": [[int(c) for c in row] for row in per_sku],
            "context_indices": [int(c) for c in context],
        }

    def _initialize_inventory(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """
        Initializes inventory levels for each warehouse and SKU. 
        
        Args:
            rng (Optional[np.random.Generator]): Generator from SeedManager (used for uniform method).
            
        Returns:
            inventory (np.ndarray): Initial inventory array. Shape: (n_warehouses, n_skus).
        """
       
        # Get the initial inventory method from config
        inv_config = self.initial_inventory_config
        if rng is None:
            rng = np.random.default_rng()
        
        # Initialize inventory based on the initial inventory method
        # Uniform random initialization
        if isinstance(inv_config, InitialInventoryUniform):
            min_val = inv_config.params["min"]
            max_val = inv_config.params["max"]
            inventory = rng.integers(min_val, max_val + 1, size=(self.n_warehouses, self.n_skus))

        # Custom initialization
        elif isinstance(inv_config, InitialInventoryCustom):
            value = inv_config.params["values"]
            if isinstance(value, int): # Scalar
                inventory = np.full((self.n_warehouses, self.n_skus), value, dtype=int)
            else: # 2D list
                inventory = np.array(value, dtype=int)

        # Zero initialization
        elif isinstance(inv_config, InitialInventoryZero):
            inventory = np.zeros((self.n_warehouses, self.n_skus), dtype=int)
        
        return inventory.astype(float)
    
    def _reset_stochastic_components(self):
        """Resets all stochastic components with RNGs from the SeedManager."""
        for name in STOCHASTIC_SEEDS:
            comp = getattr(self, name, None)
            if isinstance(comp, StochasticComponent):
                comp.reset(rng=self.seed_manager.get_rng(name))

    def _get_observations(self) -> Dict[str, np.ndarray]:
        """
        Builds per-warehouse local and global observations.  Which feature
        groups and aggregates are included is controlled by ``self.feature_config``.
        Normalization mode is determined by ``self.obs_normalization``.
        
        Returns:
            observations (Dict[str, np.ndarray]): Dictionary mapping warehouse_id to flat 
                observation vector (local obs concatenated with global obs).
                Shape: {warehouse_id: (local_obs_dim + global_obs_dim,)}.
        """

        # Build local observation for each warehouse
        local_obs = {
            warehouse_id: self._build_local_obs(warehouse_idx)
            for warehouse_idx, warehouse_id in enumerate(self.agents)
        }

        # Build global observation (concatenation of all local observations)
        global_obs = np.concatenate([local_obs[agent_id] for agent_id in self.agents])

        # Build flat observations dictionary (local + global concatenated per agent)
        obs = {
            agent_id: np.concatenate([local_obs[agent_id], global_obs])
            for agent_id in self.agents
        }

        return obs

    def _build_local_obs(self, warehouse_idx: int) -> np.ndarray:
        """
        Builds the local observation vector for a single warehouse.  Only feature
        groups and aggregates enabled in ``self.feature_config`` are included.

        In ``demand_scaled`` mode every feature measured in units is expressed in
        steps of expected home demand: per-SKU values are divided by the SKU's
        expected demand, totals by the expected demand summed over SKUs. Days of
        supply, the shipped-away share and the static SKU descriptors carry no
        units and stay as they are. No statistics from rollouts are used.

        Args:
            warehouse_idx (int): Index of the warehouse in the agents list.

        Returns:
            local (np.ndarray): Flat local observation vector. Shape: (local_obs_dim,).
        """

        # Get feature config, observation normalization mode, and epsilon
        features = self.feature_config
        use_ratio_norm = self.obs_normalization == "ratio"
        eps = 1e-8

        # Set one step of expected home demand as the unit of every feature measured in units, per
        # SKU (sku_unit) and summed over SKUs for totals (total_unit). Without demand scaling both
        # units are 1, so the features keep their raw values.
        if self.obs_normalization == "demand_scaled":
            sku_unit = np.maximum(self._expected_home_demand()[warehouse_idx], 1e-6)  # Shape: (n_skus,)
            total_unit = sku_unit.sum()
        else:
            sku_unit, total_unit = 1.0, 1.0

        # Extract raw per-SKU features
        sku_inventory = self.inventory[warehouse_idx, :].copy()
        demand_home = self._incoming_demand_home[warehouse_idx, :]
        shipped_home = self._units_shipped_home[warehouse_idx, :]
        shipped_away = self._units_shipped_away[warehouse_idx, :]
        stockout = self._stockout[warehouse_idx, :]
        rolling_mean = self._rolling_demand_mean_home[warehouse_idx, :]
        demand_forecast = self._demand_forecast_home[warehouse_idx, :]

        # Extract pipeline feature and apply ratio normalization if enabled
        pipeline = self._compute_pipeline(warehouse_idx)  # Shape: (max_expected_lead_time, n_skus)
        pipeline_flat = pipeline.ravel()                   # Shape: (max_expected_lead_time * n_skus,)
        pending_total = float(pipeline_flat.sum())
        if use_ratio_norm:
            pipeline_normed = pipeline_flat / (pending_total + eps)
        else:
            pipeline_normed = (pipeline / sku_unit).ravel()

        # Compute aggregate totals (needed as ratio denominators even when aggregates are off)
        inventory_total = sku_inventory.sum()
        demand_home_total = demand_home.sum()
        shipped_total = (shipped_home + shipped_away).sum()
        rolling_mean_total = rolling_mean.sum()
        demand_forecast_total = demand_forecast.sum()

        # Conditionally concatenate enabled feature blocks
        blocks = []

        # 1. Inventory
        if features.inventory:
            agg = inventory_total / total_unit if features.inventory_aggregate else None
            blocks.append(self._feature_block(
                sku_inventory / sku_unit, inventory_total, agg, use_ratio_norm, eps))

        # 2. Pipeline
        if features.pipeline:
            if features.pipeline_aggregate:
                blocks.append(np.append(pipeline_normed, pending_total / total_unit))
            else:
                blocks.append(pipeline_normed)

        # 3. Incoming demand home
        if features.incoming_demand_home:
            agg = demand_home_total / total_unit if features.incoming_demand_home_aggregate else None
            blocks.append(self._feature_block(
                demand_home / sku_unit, demand_home_total, agg, use_ratio_norm, eps))

        # 4. Units shipped home
        if features.units_shipped_home:
            blocks.append(self._feature_block(
                shipped_home / sku_unit, demand_home_total, None, use_ratio_norm, eps))

        # 5. Units shipped away (the aggregate is a share of all units shipped, without units)
        if features.units_shipped_away:
            agg = shipped_away.sum() / (shipped_total + eps) if features.units_shipped_away_aggregate else None
            blocks.append(self._feature_block(
                shipped_away / sku_unit, shipped_total, agg, use_ratio_norm, eps))

        # 6. Stockout
        if features.stockout:
            blocks.append(self._feature_block(
                stockout / sku_unit, demand_home_total, None, use_ratio_norm, eps))

        # 7. Rolling demand mean
        if features.rolling_demand_mean:
            agg = rolling_mean_total / total_unit if features.rolling_demand_mean_aggregate else None
            blocks.append(self._feature_block(
                rolling_mean / sku_unit, rolling_mean_total, agg, use_ratio_norm, eps))

        # 8. Demand forecast
        if features.demand_forecast:
            agg = demand_forecast_total / total_unit if features.demand_forecast_aggregate else None
            blocks.append(self._feature_block(
                demand_forecast / sku_unit, demand_forecast_total, agg, use_ratio_norm, eps))

        # 9. Days of supply: inventory / max(rolling_demand_mean, 1.0), without units
        if features.days_of_supply:
            dos = sku_inventory / np.maximum(rolling_mean, 1.0)
            blocks.append(dos.astype(np.float32))

        # 10. Net inventory position: inventory + pipeline_total - forecast * lead_time
        if features.net_inventory_position:
            pipeline_total_per_sku = pipeline.sum(axis=0)
            expected_lt = self.expected_lead_times[warehouse_idx, :]
            net_pos = sku_inventory + pipeline_total_per_sku - demand_forecast * expected_lt
            blocks.append((net_pos / sku_unit).astype(np.float32))

        # 11. Demand variability: rolling std of home-region demand
        if features.demand_variability:
            if len(self._demand_history_home) > 1:
                history_stack = np.array(list(self._demand_history_home))
                demand_std = history_stack[:, warehouse_idx, :].std(axis=0)
            else:
                demand_std = np.zeros(self.n_skus, dtype=np.float32)
            blocks.append((demand_std / sku_unit).astype(np.float32))

        # 12. Demand history: last N individual demands (most recent first, zero-padded)
        if features.demand_history:
            history = np.zeros((self.rolling_window, self.n_skus), dtype=np.float32)
            for i, demand in enumerate(reversed(list(self._demand_history_home))):
                history[i] = demand[warehouse_idx]
            blocks.append((history / sku_unit).ravel())

        # 13. Static SKU weight feature: weight scalar for each SKU
        if features.sku_weight:
            sku_weights = np.asarray(self.cost_structure.sku_weights, dtype=np.float32)
            blocks.append(sku_weights)

        # 14. Static SKU penalty-ratio feature: lost-sales cost per unit / holding cost per unit
        if features.sku_penalty_ratio:
            blocks.append(self._sku_penalty_ratio)

        # 15. Static SKU demand-level feature: log of the expected home demand per step
        if features.sku_demand_level:
            mu_home = np.maximum(self._expected_home_demand()[warehouse_idx], 1e-6)
            blocks.append(np.log(mu_home).astype(np.float32))

        local = np.concatenate(blocks).astype(np.float32)

        # Apply meanstd_custom, meanstd_sku_grouped, or meanstd_wh_grouped
        # normalization if enabled
        if (
            self.obs_normalization in (
                "meanstd_custom", "meanstd_sku_grouped", "meanstd_wh_grouped"
                )
                and self.obs_stats is not None
            ):
            obs_mean, obs_std = self.obs_stats
            if obs_mean.ndim == 2:
                obs_mean = obs_mean[warehouse_idx]
                obs_std = obs_std[warehouse_idx]
            local = (local - obs_mean) / obs_std

        # Prepend one-hot warehouse identifier when parameter sharing is enabled
        if self.include_warehouse_id:
            warehouse_id_onehot = np.zeros(self.n_warehouses, dtype=np.float32)
            warehouse_id_onehot[warehouse_idx] = 1.0
            local = np.concatenate([warehouse_id_onehot, local])

        return local

    def _feature_block(
        self,
        sku_features: np.ndarray,
        ratio_denom: float,
        agg_value: Optional[float],
        use_ratio_norm: bool,
        eps: float,
    ) -> np.ndarray:
        """
        Builds one observation feature block consisting of per-SKU features (optionally
        ratio-normalized) followed by an optional scalar aggregate.

        Args:
            sku_features (np.ndarray): Raw per-SKU feature values. Shape: (n_skus,).
            ratio_denom (float): Denominator for ratio normalization (total across SKUs).
            agg_value (Optional[float]): Scalar aggregate to append, or None to omit.
            use_ratio_norm (bool): If True, divide sku_features by (ratio_denom + eps).
            eps (float): Small constant to avoid division by zero.

        Returns:
            block (np.ndarray): Per-SKU features with optional appended aggregate.
        """

        # Apply ratio normalization if enabled
        if use_ratio_norm:
            normed = sku_features / (ratio_denom + eps)
        else:
            normed = sku_features

        # Append aggregate scalar if provided
        if agg_value is not None:
            normed = np.concatenate([normed, [np.float32(agg_value)]])

        return normed

    def _expected_home_demand(self) -> np.ndarray:
        """
        Returns the expected demand per step that each warehouse's home region places
        on each SKU, which the demand-scaled observations and the ``sku_demand_level``
        descriptor need.

        Returns:
            mu_home (np.ndarray): Expected home demand per step. Shape: (n_warehouses, n_skus).

        Raises:
            ValueError: If the demand sampler has no known demand rates (only the
                Poisson sampler has).
        """

        if self._mu_home is None:
            raise ValueError(
                "obs_normalization='demand_scaled' and features.sku_demand_level need the "
                "expected demand rates of the Poisson demand sampler, but this environment uses "
                f"demand_sampler.type='{self.env_config.components.demand_sampler.type}'."
            )

        return self._mu_home

    def _update_observations(
        self, 
        orders: List[Order], 
        shipment_quantities_by_sku: np.ndarray,
    ) -> None:
        """
        Computes and stores observation features derived from the current timestep's 
        demand and allocation results.
        
        Args:
            orders (List[Order]): Customer orders sampled this timestep.
            shipment_quantities_by_sku (np.ndarray): Units shipped per warehouse-region-SKU.
                Shape: (n_warehouses, n_regions, n_skus).
        """

        # Aggregate demand from orders into per-region totals
        demand_per_region = np.zeros((self.n_regions, self.n_skus), dtype=np.float32)
        for order in orders:
            demand_per_region[order.region_id] += order.sku_demands

        # Compute incoming demand from each warehouse's home region
        self._incoming_demand_home = demand_per_region[self.home_regions, :]  # Shape: (n_warehouses, n_skus)

        # Compute units shipped to each warehouse's home region
        self._units_shipped_home = shipment_quantities_by_sku[
            np.arange(self.n_warehouses), self.home_regions, :
        ]  # Shape: (n_warehouses, n_skus)

        # Compute units shipped to non-home regions
        total_shipped = shipment_quantities_by_sku.sum(axis=1)  # Shape: (n_warehouses, n_skus)
        self._units_shipped_away = total_shipped - self._units_shipped_home  # Shape: (n_warehouses, n_skus)

        # Compute stockout for each warehouse
        self._stockout = np.maximum(
            self._incoming_demand_home - self._units_shipped_home, 0.0
        ).astype(np.float32)  # Shape: (n_warehouses, n_skus)

        # Update rolling demand history and compute rolling mean
        self._demand_history_home.append(self._incoming_demand_home.copy())
        history_stack = np.array(self._demand_history_home)  # Shape: (min(t+1, window), n_warehouses, n_skus)
        self._rolling_demand_mean_home = history_stack.mean(axis=0).astype(np.float32)

        # Update demand forecast via exponential smoothing:
        alpha = self.ema_alpha
        self._demand_forecast_home = (
            alpha * self._incoming_demand_home + (1 - alpha) * self._demand_forecast_home
        ).astype(np.float32)

    def _rescale_actions_to_quantities(self, actions: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Rescales normalized actions from a [-1, 1] range to integer order quantities
        according to the configured action_space_type:

            - "direct": maps [-1, 1] → [0, max_order_quantities] via linear scaling.
            - "demand_centered": centers the order on the last incoming home demand D. Actions in [0, 1]
              order D + round(max_quantity_adjustment * action), actions in [-1, 0) order
              round(D * (1 + action)). Thus, 0 orders D, +1 orders D + max_quantity_adjustment,
              and -1 orders nothing.
            - "base_stock": maps [-1, 1] → [0, max_stock_level] as target stock level,
              then subtracts incoming home demand and pending orders and clips to non-negative.
        
        Args:
            actions (Dict[str, np.ndarray]): Dictionary mapping warehouse_id to normalized action array. 
                Shape: {agent_id: (n_skus,)}
                
        Returns:
            quantities (Dict[str, np.ndarray]): Dictionary mapping warehouse_id to rescaled action array.
                Shape: {agent_id: (n_skus,)}
        """
        
        # Initialize dictionary to store quantities
        quantities = {}
        
        # Rescale actions to quantities for each warehouse (element-wise per SKU)
        for agent_id, action in actions.items():
            # Get the warehouse index
            warehouse_idx = self.agents.index(agent_id)

            # Rescale actions to quantities for direct action space
            if self.action_space_type == "direct":
                scaled = (action + 1.0) / 2.0 * self.max_order_quantities
                integer_action = np.round(scaled).astype(int)
                integer_action = np.clip(integer_action, 0, self.max_order_quantities)
                quantities[agent_id] = integer_action.astype(float)

            # Rescale actions to quantities for demand-centered action space. The upper half adds up to
            # max_quantity_adjustment to the last demand, the lower half scales the last demand down to zero.
            elif self.action_space_type == "demand_centered":
                demand = self._incoming_demand_home[warehouse_idx].astype(int)
                order_up = demand + np.round(self.max_quantity_adjustment * action)
                order_down = np.round(demand * (1.0 + action))
                order_qty = np.maximum(0, np.where(action >= 0, order_up, order_down)).astype(int)
                quantities[agent_id] = order_qty.astype(float)

            # Rescale actions to quantities for base-stock action space
            elif self.action_space_type == "base_stock":
                target = (action + 1.0) / 2.0 * self.max_stock_level
                demand = self._incoming_demand_home[warehouse_idx]
                sku_pending = np.zeros(self.n_skus, dtype=np.float32)
                for sku in range(self.n_skus):
                    for entry in self.pending_orders[(warehouse_idx, sku)]:
                        sku_pending[sku] += entry.quantity
                order_qty = np.maximum(0, np.round(target - demand - sku_pending)).astype(int)
                quantities[agent_id] = order_qty.astype(float)

        return quantities

    def _apply_orders(self, actions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Applies replenishment orders by sampling lead times and adding PendingOrder
        entries to the per-(warehouse, SKU) queues. Filters out orders that would
        arrive after the episode ends.

        Args:
            actions: Dict mapping agent_id to order quantity array.
                Shape: {agent_id: (n_skus,)}.

        Returns:
            ordered_skus (np.ndarray): Quantities actually ordered (valid orders only).
                Shape: (n_warehouses, n_skus).
        """

        # Sample actual lead times
        actual_lead_times = self.lead_time_sampler.sample()  # Shape: (n_warehouses, n_skus)

        # Get expected lead times
        expected_lead_times = self.expected_lead_times # Shape: (n_warehouses, n_skus)

        # Convert actions into a matrix
        actions_matrix = np.array([actions[agent_id] for agent_id in self.agents])  # Shape: (n_warehouses, n_skus)

        # Compute actual and expected arrival timesteps
        actual_arrivals = self.timestep + actual_lead_times.astype(int)    # Shape: (n_warehouses, n_skus)
        expected_arrivals = self.timestep + expected_lead_times.astype(int) # Shape: (n_warehouses, n_skus)

        # Create a mask for orders that contain quantities
        valid_mask = actions_matrix > 0

        # If no valid orders, return empty array
        if not np.any(valid_mask):
            ordered_skus = np.zeros((self.n_warehouses, self.n_skus), dtype=float)
            return ordered_skus

        # Add valid orders to pending orders
        for wh in range(self.n_warehouses):
            for sku in range(self.n_skus):
                if valid_mask[wh, sku]:
                    self.pending_orders[(wh, sku)].append(
                        PendingOrder(
                            quantity=actions_matrix[wh, sku],
                            actual_arrival=int(actual_arrivals[wh, sku]),
                            expected_arrival=int(expected_arrivals[wh, sku]),
                        )
                    )

        # Get the actual ordered quantities (valid orders only)
        ordered_skus = np.where(valid_mask, actions_matrix, 0.0)
        
        return ordered_skus

    def _apply_arrivals(self):
        """
        Processes arriving order by adding arriving quantities to inventory and removing
        the corresponding PendingOrder entries from the per-(warehouse, SKU) queues.
        """

        # Add arriving orders to inventory and remove corresponding PendingOrder entries
        for wh in range(self.n_warehouses):
            for sku in range(self.n_skus):
                queue = self.pending_orders[(wh, sku)]
                surviving = []
                for entry in queue:
                    if entry.actual_arrival == self.timestep:
                        self.inventory[wh, sku] += entry.quantity
                    else:
                        surviving.append(entry)
                self.pending_orders[(wh, sku)] = surviving

    def _compute_pending_matrix(self) -> np.ndarray:
        """
        Computes total pending quantities per (warehouse, SKU) by summing
        over all in-transit orders.

        Returns:
            pending (np.ndarray): Total pending per (warehouse, SKU).
                Shape: (n_warehouses, n_skus).
        """

        # Initialize pending matrix
        pending = np.zeros((self.n_warehouses, self.n_skus), dtype=np.float32)

        # Sum over all in-transit orders
        for (wh, sku), queue in self.pending_orders.items():
            for entry in queue:
                pending[wh, sku] += entry.quantity

        return pending

    def _compute_pipeline(self, warehouse_idx: int) -> np.ndarray:
        """
        Computes the expected pipeline breakdown for one warehouse: for each
        of the next max_expected_lead_time arrival slots, how much quantity
        is expected to arrive per SKU. Late deliveries (expected arrival already passed but order hasn't
        actually arrived) are attributed to slot 0 (imminent).

        Args:
            warehouse_idx (int): Index of the warehouse.

        Returns:
            pipeline (np.ndarray): Expected arrivals per slot and SKU.
                Shape: (max_expected_lead_time, n_skus).
        """

        # Initialize pipeline array
        pipeline = np.zeros((self.max_expected_lead_time, self.n_skus), dtype=np.float32)

        # Compute expected pipeline breakdown for each SKU
        for sku in range(self.n_skus):
            for entry in self.pending_orders[(warehouse_idx, sku)]:
                slot = entry.expected_arrival - self.timestep
                if 1 <= slot <= self.max_expected_lead_time:
                    pipeline[slot - 1, sku] += entry.quantity
                elif slot <= 0:
                    pipeline[0, sku] += entry.quantity

        return pipeline
