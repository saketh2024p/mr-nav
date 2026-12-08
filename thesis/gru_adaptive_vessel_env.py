
from thesis.adaptive_vessel_env import (
    AdaptiveVesselEnv
)

from thesis.online_gru_estimator import (
    OnlineGRUEstimator,
    DEFAULT_CHECKPOINT
)


class GRUAdaptiveVesselEnv(AdaptiveVesselEnv):

    def __init__(
        self,
        base_env,
        checkpoint_path=DEFAULT_CHECKPOINT
    ):

        super().__init__(base_env)

        # Replace classical estimator with
        # the frozen recurrent estimator

        self.estimator = OnlineGRUEstimator(

            base_env.num_envs,

            device=base_env.device,

            checkpoint_path=checkpoint_path

        )
