import random
import uuid
from typing import Dict, Any, Optional

import numpy as np
import torch
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.tune.registry import register_env
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.connectors.env_to_module import MeanStdFilter

from src.algorithms.base import BaseAlgorithmWrapper
from src.algorithms.learners.base_learner import BasePPOTorchLearner
from src.algorithms.models.rlmodules.base import ActorCriticRLModule
from src.environment.envs.multi_env import InventoryEnvironment


class MAPPOWrapper(BaseAlgorithmWrapper):
    """
    Wrapper for MAPPO (Multi-Agent PPO) algorithm.
    
    MAPPO follows centralized training with decentralized execution (CDTE) where 
    agents select actions from local observations while training uses a centralized
    critic with access to global or joint information. Supports a parameter sharing option.
    """
    
    def __init__(self, env, mappo_config, train_seed: Optional[int] = None, eval_seed: Optional[int] = None):
        """
        Initializes the MAPPO wrapper.
        
        Args:
            env (InventoryEnvironment): InventoryEnvironment instance (PettingZoo ParallelEnv)
            mappo_config (AlgorithmConfig): AlgorithmConfig instance
            train_seed (Optional[int]): Seed for training environments and RLlib framework seeding
                (`.debugging(seed=...)` and training `env_config["seed"]`). Defaults to None.
            eval_seed (Optional[int]): Seed for evaluation environments 
                (`evaluation_config["env_config"]["seed"]`). Defaults to None.
        """

        # Store environment and config
        self.env = env
        self.env_config = self.env.env_config
        self.env_name = f"{self.env.metadata['name']}_{uuid.uuid4().hex[:8]}"
        self.mappo_config = mappo_config
        self.train_seed = train_seed
        self.eval_seed = eval_seed

        # Create factory function that creates new environment instances
        env_factory = self.create_env_factory(self.env_config)
        
        # Register the factory
        register_env(self.env_name, env_factory)
        
        # Extract config values
        shared_params = self.mappo_config.shared
        mappo_params = self.mappo_config.algorithm_specific
        networks_params = mappo_params.networks.model_dump()
        self.parameter_sharing = mappo_params.parameter_sharing
        self.reward_decomposition = mappo_params.reward_decomposition
        self.max_seq_len = self.extract_max_seq_len(networks_params)
        self.num_env_runners = shared_params.num_env_runners
        self.num_envs_per_env_runner = shared_params.num_envs_per_env_runner

        # Store obs normalization mode and parameter sharing flag on the env
        # BEFORE querying obs space so dimensions account for warehouse ID
        self.obs_normalization = mappo_params.obs_normalization
        self.include_warehouse_id = self.parameter_sharing
        self.env.obs_normalization = self.obs_normalization
        self.env.include_warehouse_id = self.include_warehouse_id
        
        # Get observation and action spaces
        self.action_space = env.action_space(env.agents[0])
        self.obs_space = env.observation_space(env.agents[0])
        
        # Compute local observation dimension for splitting flat obs in the RLModule
        self.local_obs_dim = self.obs_space.shape[0] // (1 + env.n_warehouses)
        self.global_obs_dim = self.obs_space.shape[0] - self.local_obs_dim

        # Create model config with CTDE support
        model_config = {
            "networks": networks_params,
            "observation_space": self.obs_space,
            "action_space": self.action_space,
            "actor_obs_type": mappo_params.actor_obs_type,
            "critic_obs_type": mappo_params.critic_obs_type,
            "local_obs_dim": self.local_obs_dim,
            "global_obs_dim": self.global_obs_dim,
            "obs_layout": self.env._compute_obs_layout(),
            "logstd_init": mappo_params.logstd_init,
            "logstd_floor": mappo_params.logstd_floor,
            "value_head_dim": env.n_skus if self.reward_decomposition else 1,
        }
        if self.max_seq_len is not None:
            model_config["max_seq_len"] = self.max_seq_len

        # Create RLModule spec using RLModuleSpec
        rl_module_spec = RLModuleSpec(
            module_class=ActorCriticRLModule,
            observation_space=self.obs_space,
            action_space=self.action_space,
            model_config=model_config
        )
        
        # Determine multi-agent setup based on parameter sharing
        if self.parameter_sharing:
            # Single policy shared across all agents
            policies = {"shared_policy"}
            policy_mapping_fn = lambda agent_id, *args, **kwargs: "shared_policy"
            module_specs = {f"shared_policy": rl_module_spec}
        else:
            # Separate policy per agent (each gets same spec but separate instance)
            policies = {f"policy_{agent_id}" for agent_id in env.agents}
            policy_mapping_fn = lambda agent_id, *args, **kwargs: f"policy_{agent_id}"
            module_specs = {f"policy_{agent_id}": rl_module_spec for agent_id in env.agents}
        
        # Store policy mapping function for future use (e.g., rollout)
        self.policy_mapping_fn = policy_mapping_fn

        # Read precomputed observation statistics from the template environment
        self.obs_stats = self.env.obs_stats

        # Build train env_config for RLlib
        train_env_config = {
            "seed": self.train_seed,
            "data_mode": "train",
            "obs_normalization": self.obs_normalization,
            "obs_stats": self.obs_stats,
        }
        if self.include_warehouse_id:
            train_env_config["include_warehouse_id"] = True
        if self.reward_decomposition:
            train_env_config["reward_decomposition"] = True

        # Build eval env_config for RLlib
        eval_env_config = {
            "seed": self.eval_seed,
            "data_mode": "val",
            "obs_normalization": self.obs_normalization,
            "obs_stats": self.obs_stats,
            "num_eval_episodes": shared_params.num_eval_episodes,
        }
        if self.include_warehouse_id:
            eval_env_config["include_warehouse_id"] = True

        # Build training config for RLlib
        training_kwargs = dict(
            use_kl_loss=mappo_params.use_kl_loss,
            grad_clip=mappo_params.grad_clip,
            lr=shared_params.learning_rate,
            train_batch_size_per_learner=shared_params.batch_size,
            num_epochs=shared_params.num_epochs,
            minibatch_size=shared_params.batch_size // shared_params.num_minibatches,
            shuffle_batch_per_epoch=True,
            vf_loss_coeff=mappo_params.vf_loss_coeff,
            vf_clip_param=mappo_params.vf_clip_param,
            entropy_coeff=mappo_params.entropy_coeff,
            clip_param=mappo_params.clip_param,
            use_gae=mappo_params.use_gae,
            lambda_=mappo_params.lam,
            gamma=mappo_params.gamma,
            learner_class=BasePPOTorchLearner,
        )
        if mappo_params.hysteretic_beta is not None:
            from src.algorithms.learners.hysteretic_learner import HystereticPPOTorchLearner
            training_kwargs["learner_class"] = HystereticPPOTorchLearner
            training_kwargs["learner_config_dict"] = {
                "hysteretic_beta": mappo_params.hysteretic_beta,
            }
        if mappo_params.reward_decomposition:
            from src.algorithms.learners.reward_decomposition_learner import RewardDecompositionPPOTorchLearner
            training_kwargs["learner_class"] = RewardDecompositionPPOTorchLearner

        # Build environment runners config for RLlib
        env_runners_kwargs = {
            "num_env_runners": self.num_env_runners,
            "num_envs_per_env_runner": self.num_envs_per_env_runner,
        }
        if self.obs_normalization == "meanstd":
            env_runners_kwargs["env_to_module_connector"] = lambda env, spaces, device: MeanStdFilter(multi_agent=True)
            
        # Create PPO config with multi-agent setup included in chain
        ppo_config = (
            PPOConfig()
            .debugging(seed=self.train_seed)
            .reporting(metrics_num_episodes_for_smoothing=shared_params.num_eval_episodes)
            .environment(
                env=self.env_name, 
                clip_actions=True,
                normalize_actions=False,
                env_config=train_env_config,
            )
            .multi_agent(
                policies=policies,
                policy_mapping_fn=policy_mapping_fn,
            )
            .rl_module(
                rl_module_spec=MultiRLModuleSpec(
                    rl_module_specs=module_specs
                )
            )
            .training(**training_kwargs)
            .env_runners(**env_runners_kwargs)
            .evaluation(
                evaluation_interval=shared_params.eval_interval,
                evaluation_duration=shared_params.num_eval_episodes,
                evaluation_parallel_to_training=shared_params.evaluation_parallel_to_training,
                evaluation_config={
                    "env": self.env_name, 
                    "clip_actions": True,
                    "normalize_actions": False,
                    "use_worker_filter_stats": False,
                    "env_config": eval_env_config,
                    "explore": False,
                    "num_envs_per_env_runner": 1,
                }
            )
        )
        
        # Seed global RNGs right before build so that weight initialisation
        # (and any other framework randomness) is fully deterministic.
        if self.train_seed is not None:
            random.seed(self.train_seed)
            np.random.seed(self.train_seed)
            torch.manual_seed(self.train_seed)
            torch.use_deterministic_algorithms(True)

        # Build trainer and set training parameters
        self.trainer = ppo_config.build_algo(
            logger_creator=self.noop_logger_creator,
        )
        self.num_iterations = shared_params.num_iterations
        self.checkpoint_freq = shared_params.checkpoint_freq

        # Load warm-start weights from a previous training run if curriculum learning is enabled
        if mappo_params.warmstart_weights_path is not None:
            from src.utils.weight_transfer import load_module_weights

            # Get policy ID for the warm-start weights
            policy_id = "shared_policy" if self.parameter_sharing else list(module_specs.keys())[0]

            # Load warm-start weights
            load_module_weights(self.trainer, policy_id, mappo_params.warmstart_weights_path)

            # Sync learner weights to the env runner
            weights = self.trainer.learner_group.get_weights()
            self.trainer.env_runner.set_weights(weights)
    

    