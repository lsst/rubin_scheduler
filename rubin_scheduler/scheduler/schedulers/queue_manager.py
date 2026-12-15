__all__ = ("BaseQueueManager",)

import warnings

import healpy as hp
import numpy as np

from rubin_scheduler.scheduler.detailers import RotspUpdateDetailer
from rubin_scheduler.scheduler.utils import IntRounded, ObservationArray
from rubin_scheduler.utils import _ra_dec2_hpid, match_hp_resolution


class BaseQueueManager:
    """Class for managing a queue of desired observations.

    NOTE: If using masking basis functions, one should
    ensure Survey objects are using the same masks as the
    QueueManager, else one could end up in a loop where
    surveys propose visits that the QueueManager always rejects.
    E.g., if the surveys don't mask clouds, all their observations
    can be rejected by the QueueManager.
    This is less likely if there is a long queue from the Survey.

    Parameters
    ----------
    detailers : `list`
        List of detailers to apply to observations as they are
        selected from the queue. Mostly for setting camera
        rotation angles dynamically, or skipping observations
        that have become clouded out or gotten close to zenith.
    basis_functions : `list`
        List of basis functions. Assumed to be only used for
        masking, thus no weights for the basis functions.

    """

    def __init__(self, detailers=None, basis_functions=None, check_clouds=True):
        if detailers is None:
            self.detailers = []
            msg = (
                "No detailers provided, adding RotspUpdateDetailer "
                "that will update rotSkyPos values that result in an "
                "invalid rotTelPos value. Set kwarg detailers=[] "
                "if you truly want no detailers applied."
            )
            warnings.warn(msg)
            self.detailers.append(RotspUpdateDetailer())
        else:
            self.detailers = detailers
        if basis_functions is None:
            self.basis_functions = []
        else:
            self.basis_functions = basis_functions
        # Add a check on the cloud conditions, using limits
        # set by each survey in hte observations array:
        self.check_clouds = check_clouds

        self.desired_observations_array = ObservationArray(n=0)
        # Array to track which desired_observations_array
        # have been observed
        self.need_observing = np.zeros(0, dtype=bool)

    def flush_queue(self):
        self.desired_observations_array = ObservationArray(n=0)
        self.need_observing = np.zeros(0, dtype=bool)

    def append_to_queue(self, observation_array):
        need_observing = np.ones(observation_array.size, dtype=bool)
        self.need_observing = np.concatenate([self.need_observing, need_observing])
        self.desired_observations_array = np.concatenate([self.desired_observations_array, observation_array])

    def set_queue(self, observation_array):
        self.desired_observations_array = observation_array
        self.need_observing = np.ones(observation_array.size, dtype=bool)

    def add_observation(self, observation, **kwargs):
        if self.desired_observations_array.size > 0:
            self.mark_observation_completed(observation)

        for bf in self.basis_functions:
            bf.add_observation(observation, **kwargs)
        for detailer in self.detailers:
            detailer.add_observation(observation, **kwargs)

    def add_observations_array(self, observation_array, observations_hpid_in):
        if self.desired_observations_array.size > 0:
            indx = np.isin(self.desired_observations_array["target_id"], observation_array["target_id"])
            if np.size(indx) > 0:
                self.need_observing[indx] = False

            good = np.isin(observations_hpid_in["ID"], observation_array["ID"])
            observations_hpid = observations_hpid_in[good]
            for bf in self.basis_functions:
                bf.add_observations_array(observation_array, observations_hpid)
            for detailer in self.detailers:
                detailer.add_observations_array(observation_array, observations_hpid)

    def compute_reward(self, conditions):
        """Generate a mask (or reward) for the current conditions."""
        reward = 0
        for bf in self.basis_functions:
            reward += bf(conditions)
        return reward

    def check_cloud_map(self, conditions, extinction_limit=1.5):
        """Generate a mask based on cloud extinction."""
        if conditions.cloud_maps is None:
            mask = 0
        else:
            extinction_map = conditions.cloud_maps.extinction_closest(conditions.mjd)
            mask = np.where(extinction_map >= extinction_limit, np.nan, 0)
        return mask

    def _check_queue_mjd_only(self, mjd, conditions):
        """
        Check if there are things in the queue that can be executed
        using only MJD and not full conditions.
        This is primarily used by sim_runner to reduce calls calculating
        updated conditions when they are not needed.
        """

        # With queue manager doing cloud dodging, need full conditions
        # now. Go ahead and use stale conditions, but update the
        # mjd so things get flushed if needed.
        valid_obs = self.find_valid_observations_indx(conditions, mjd=mjd)

        return np.size(valid_obs) > 0

    def find_valid_observations_indx(self, conditions, mjd=None):
        """Return the indices of desired_observations_array
        that can be observed
        """

        if mjd is None:
            mjd = conditions.mjd

        # Still valid date
        mjd_ok = np.where(
            (IntRounded(mjd) <= IntRounded(self.desired_observations_array["flush_by_mjd"]))
            | (self.desired_observations_array["flush_by_mjd"] == 0)
        )[0]

        valid = np.where(self.need_observing)[0]

        valid = np.intersect1d(mjd_ok, valid)

        # No need to proceed if there are no valid observations
        if len(valid) == 0:
            return valid

        # Compute reward from basis functions
        reward = self.compute_reward(conditions)

        if self.check_clouds:
            # Add cloud mask onto other basis function rewards.
            # Use extinction_limit in the observation array to define the
            # maximum extinction (to allow per-survey values).
            extinction_limit = np.nanmin(self.desired_observations_array[valid]["extinction_limit"])
            cloud_mask = self.check_cloud_map(conditions, extinction_limit=extinction_limit)
            #  Add cloud mask to previous mask/reward.
            if np.size(cloud_mask) > 1:
                # If reward is a healpix map
                if np.size(reward) > 1:
                    nside = hp.npix2nside(np.size(reward))
                # Otherwise just use conditions
                else:
                    nside = conditions.nside
                cloud_mask = match_hp_resolution(cloud_mask, nside)
            reward = reward + cloud_mask

        # If reward is an array, then it's a HEALpy map and we
        # need to interpolate to the actual positions we want.
        # now to interpolate to the reward positions
        if np.size(reward) > 1:
            # hp.get_interp_val uses 4 nearest neighbors, so that can
            # go nan if a farther helpix is masked. This uses the
            # HEALpix the RA,dec falls in. Technically should probably be
            # the nearest neighbor HEALpix center.
            nside = hp.npix2nside(reward.size)
            hpids = _ra_dec2_hpid(
                nside,
                self.desired_observations_array["RA"][valid],
                self.desired_observations_array["dec"][valid],
            )
            reward_interp = reward[hpids]
            sub_valid_reward = np.isfinite(reward_interp)
            valid = np.ravel(valid[sub_valid_reward])

        return valid

    def request_observation(self, conditions, whole_queue=False, n_return=1):
        """
        Parameters
        ----------
        conditions : ``
            Conditions object
        whole_queue : `bool`
            If True, return all desired observations that
            pass basis function checks. Default False.
        n_return : `int`
            Number of observations to return. Ignored
            if whole_queue is True.
        """

        indx = self.find_valid_observations_indx(conditions)
        if not whole_queue:
            if indx.size > n_return:
                indx = indx[0:n_return]

        result = self.desired_observations_array[indx].copy()
        if np.size(result) > 0:
            for det in self.detailers:
                result = det(result, conditions)

        return result

    def return_active_queue(self):
        """Return array of observations that are waiting to be executed"""
        return self.desired_observations_array[self.need_observing]

    def mark_observation_completed(self, observation):
        """Mark something in the queue as completed.
        Matches on target_id only.
        """
        match = np.where(self.desired_observations_array["target_id"] == observation["target_id"])[0]
        self.need_observing[match] = False
