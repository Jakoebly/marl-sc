from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .base import StochasticComponent
from src.environment.context import EnvironmentContext
from src.config.schema import DemandSamplerConfig, DemandSamplerPoisson, EnvironmentConfig


@dataclass
class Order:
    """
    Implements a single customer order with demand for multiple SKUs.
    
    Attributes:
        region_id (int): Demand region identifier (0-indexed).
        sku_demands (np.ndarray): Demand quantities for each SKU. Shape: (n_skus,)
    """

    # Order parameters
    region_id: int
    sku_demands: np.ndarray  # Shape: (n_skus,)


class BaseDemandSampler(StochasticComponent):
    """
    Implements a base class for demand sampler components. Demand samplers generate a list of 
    Order objects for each timestep Each order contains a region_id and its sku_demands. All
	demand samplers must inherit from this class and implement the sample() as well as the reset()
    method from the stochastic component base class (if stochastic).
    """
    
    def __init__(self, context: EnvironmentContext, component_config: DemandSamplerConfig):
        """
        Initializes common attributes for all demand samplers.
        
        Args:
            context (EnvironmentContext): Shared environment context.
            component_config (DemandSamplerConfig): Demand sampler configuration.
        """

        # Store general environment parameters
        self.n_regions = context.n_regions
        self.n_skus = context.n_skus

        # Initialize the component's own RNG for reproducibility
        self._rng = np.random.default_rng()
    
    @abstractmethod
    def sample(self, timestep: int) -> List[Order]:
        """
        Abstract method to sample demand orders for a timestep.
        
        Args:
            timestep (int): Current timestep in the episode.
            
        Returns:
            orders (List[Order]): List of Order objects which contain the region_id and the sku_demands for each order.
        """
        pass
    
    def reset(self, rng: Optional[np.random.Generator] = None):
        """
        Resets the demand sampler's random state.

        Args:
            rng (Optional[np.random.Generator]): Generator from SeedManager. Defaults to None.
        """
        self._rng = rng if rng is not None else np.random.default_rng()


class PoissonDemandSampler(BaseDemandSampler):
    """
    Implements a Poisson-based demand sampler that generates orders using Poisson processes for
    the number of orders per region, the number of SKUs per order, and the quantity per SKU.
    """
    
    def __init__(self, context: EnvironmentContext, component_config: DemandSamplerConfig):
        """
        Initializes the Poisson demand sampler.
        
        Args:
            context (EnvironmentContext): Shared environment context.
            component_config (DemandSamplerConfig): Demand sampler configuration.
        """

        # Initialize base class
        super().__init__(context, component_config) 
        

        # Determine mode and convert to numpy arrays for array mode
        self.per_region = isinstance(component_config.params["lambda_orders"], list)

        if self.per_region:
            self.lambda_orders = np.array(component_config.params["lambda_orders"], dtype=float)          # Shape: (n_regions,)
            self.probability_skus = np.array(component_config.params["probability_skus"], dtype=float)    # Shape: (n_regions,)
            self.lambda_quantity = np.array(component_config.params["lambda_quantity"], dtype=float)       # Shape: (n_regions, n_skus)
        else:
            self.lambda_orders = float(component_config.params["lambda_orders"])
            self.probability_skus = float(component_config.params["probability_skus"])
            self.lambda_quantity = float(component_config.params["lambda_quantity"])

        # Get the per-SKU minimum quantity floor
        self.min_quantity_per_sku = int(
            component_config.params.get("min_quantity_per_sku", 1)
        )
    
    def sample(self, timestep: int) -> List[Order]:
        """
        Samples orders using a Poisson process for the number of orders and Bernoulli trials
        for SKU inclusion:

        For each region r:
            1. Sample the number of orders for the region (~Poisson(lambda_orders[r]))
            2. For each order:
                2.1 Include each SKU independently via a Bernoulli trial with probability_skus[r]
                2.2 Sample quantities for each selected SKU s (~Poisson(lambda_quantity[r, s])),
                    clamped to at least ``min_quantity_per_sku``.
        If parameters are scalar instead of arrays, the same value is used for all regions/SKUs.

        Args:
            timestep (int): Current timestep in the episode (unused for the Poisson sampler).

        Returns:
            orders (List[Order]): List of Order objects for this timestep.
        """

        orders = []
        
        # Generate orders for each region independently
        for region_id in range(self.n_regions):
            # Get region-specific or global lambda values
            if self.per_region:
                lambda_orders_r = self.lambda_orders[region_id]
                prob_skus_r = self.probability_skus[region_id]
            else:
                lambda_orders_r = self.lambda_orders
                prob_skus_r = self.probability_skus

            # Sample number of orders
            n_orders = self._rng.poisson(lambda_orders_r)
            
            # Fill each order with SKUs and quantities
            for _ in range(n_orders):
                # Sample unique SKUS for the order
                sku_mask = self._rng.random(self.n_skus) < prob_skus_r
                sku_indices = np.where(sku_mask)[0]

                 # Initialize SKU demands array
                sku_demands = np.zeros(self.n_skus, dtype=float)

                # Sample SKU quantities using per-region/SKU or global lambda
                if len(sku_indices) > 0:
                    if self.per_region:
                        lambda_quantity_rs = self.lambda_quantity[region_id, sku_indices]
                        quantities = np.maximum(
                            self.min_quantity_per_sku, 
                            self._rng.poisson(lambda_quantity_rs)
                        )
                    else:
                        # Assign quantities to selected SKUs
                        quantities = np.maximum(
                            self.min_quantity_per_sku, 
                            self._rng.poisson(self.lambda_quantity, size=len(sku_indices))
                        )

                    sku_demands[sku_indices] = quantities
                
                # Create Order object and add to list
                orders.append(Order(region_id=region_id, sku_demands=sku_demands))

        return orders


def expected_region_demand(env_config: EnvironmentConfig) -> np.ndarray:
    """
    Computes the expected demand per step that each region places on each SKU under the Poisson
    demand sampler, from its parameters given per region or shared by all regions:
    ``E[D] = lambda_orders * probability_skus * lambda_quantity``. The formula ignores the
    sampler's ``min_quantity_per_sku`` floor, so it is exact when the floor is 0, as in every
    environment config.

    Args:
        env_config (EnvironmentConfig): Environment configuration.

    Returns:
        mean_demand (np.ndarray): Expected demand per step. Shape: ``(n_regions, n_skus)``.

    Raises:
        ValueError: If the environment does not use the Poisson demand sampler.
    """

    # Only the Poisson sampler has known demand rates
    sampler_config = env_config.components.demand_sampler
    if not isinstance(sampler_config, DemandSamplerPoisson):
        raise ValueError(
            "Expected demand is only known for the Poisson demand sampler, "
            f"got demand_sampler.type='{sampler_config.type}'."
        )

    # Broadcast the demand parameters to one value per region (and SKU)
    params = sampler_config.params
    n_regions, n_skus = env_config.n_regions, env_config.n_skus
    lambda_orders = np.broadcast_to(np.asarray(params["lambda_orders"], dtype=float), (n_regions,))
    probability_skus = np.broadcast_to(np.asarray(params["probability_skus"], dtype=float), (n_regions,))
    lambda_quantity = np.broadcast_to(np.asarray(params["lambda_quantity"], dtype=float), (n_regions, n_skus))

    # Compute the expected demand per region and SKU
    mean_demand = lambda_orders[:, None] * probability_skus[:, None] * lambda_quantity # Shape: (n_regions, n_skus)

    return mean_demand


class EmpiricalDemandSampler(BaseDemandSampler):
    """
    Implements a demand sampler that generates orders based on real-world demand data from a
    CSV file. Samples a random time window of orders from the data based on the actual timestep.
    """
    
    def __init__(self, context: EnvironmentContext, component_config: DemandSamplerConfig):
        """
        Initializes the empirical demand sampler.
        
        Args:
            context (EnvironmentContext): Shared environment context.
            component_config (DemandSamplerConfig): Demand sampler configuration.
        """

        # Initialize base class
        super().__init__(context, component_config) 

        # Extract episode length from context (shared with environment)
        self.episode_length = context.episode_length
        
        # Select appropriate dataset based on data_mode
        if context.preprocessed_data is not None:
            if context.data_mode == "val" and context.preprocessed_data.val_demand_data is not None:
                self.data = context.preprocessed_data.val_demand_data
            else: # Use training data (default)
                self.data = context.preprocessed_data.demand_data
        else:
            raise ValueError(
                "EmpiricalDemandSampler requires preprocessed_data. "
                "Ensure real_world data source is configured and preprocessing is enabled."
            )
        
        # Get unique timesteps in data
        self.available_timesteps = sorted(self.data['timestep'].unique())
        self.max_timestep = max(self.available_timesteps) if len(self.available_timesteps) > 0 else 0
        
        # Validate that there is enough data for the episode length
        if len(self.available_timesteps) < self.episode_length:
            raise ValueError(
                f"EmpiricalDemandSampler: episode_length ({self.episode_length}) > "
                f"available timesteps ({len(self.available_timesteps)}). "
                "Episode length must be <= number of available timesteps."
            )

        # Initialize start timestep for the random time window
        self._start_timestep = None
    
    def sample(self, timestep: int) -> List[Order]:
        """
        Samples orders from historical data by performing the following steps:
            1. Selects a random time window from the data of length episode_length
            2. Select the orders from the time window based on the given episode timestep

        Args:
            timestep (int): Current timestep in the episode.
            
        Returns:
            orders (List[Order]): List of Order objects for this timestep. Shape: (n_regions, n_orders).
        """

        # Sample random window start timestep if not set yet
        if self._start_timestep is None:
            max_start_idx = len(self.available_timesteps) - self.episode_length
            start_idx = self._rng.integers(0, max_start_idx + 1)
            self._start_timestep = self.available_timesteps[start_idx]
            
        # Compute relative timestep within the window
        relative_timestep = timestep % self.episode_length
        
        # Compute actual timestep in the data
        start_idx = self.available_timesteps.index(self._start_timestep)
        actual_timestep = self.available_timesteps[start_idx + relative_timestep]
        
        # Extract all data rows corresponding to the actual timestep
        timestep_data = self.data[self.data['timestep'] == actual_timestep]
        
        # Initialize list of orders
        orders = []
        
        # Group by region and order_id to create Order objects
        for (region_id, order_id), group in timestep_data.groupby(['region_id', 'order_id']):
            # Initialize SKU demands array
            sku_demands = np.zeros(self.n_skus, dtype=float) # Shape: (n_skus,)
            
            # Compute total quantities for each SKU in the current order
            for _, row in group.iterrows():
                sku_id = row['sku_id']
                quantity = row['quantity']
                if 0 <= sku_id < self.n_skus: # Validate SKU ID
                    sku_demands[sku_id] += quantity
            
            # Create Order object and add to list
            orders.append(Order(region_id=int(region_id), sku_demands=sku_demands))
        
        return orders
    
    def reset(self, rng: Optional[np.random.Generator] = None):
        """
        Resets the demand sampler's random state and start timestep.

        Args:
            rng (Optional[np.random.Generator]): Generator from SeedManager. Defaults to None.
        """
        super().reset(rng)
        self._start_timestep = None

