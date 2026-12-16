import unittest

import healpy as hp
import numpy as np

from rubin_scheduler.site_models import CloudMap


class TestCloudMap(unittest.TestCase):

    def test_cloudmap(self):
        nside = 32
        zeros = np.zeros(hp.nside2npix(nside))
        n_pix = hp.nside2npix(nside)
        cm = CloudMap()

        # Check that before we add data, we get zeros
        map1 = cm.extinction_closest(0)
        assert np.all(map1 == zeros)

        n_frames = 10
        rng = np.random.default_rng(seed=42)

        for mjd in np.arange(n_frames):
            cm.add_frame(rng.random(n_pix), mjd)

        map1 = cm.extinction_closest(5)
        assert np.size(map1) == n_pix

        # check that 19 minutes ahead of last frame,
        # still returns closest
        map1 = cm.extinction_closest(mjd + 19 / 60 / 24)
        assert np.size(map1) == n_pix

        # check that going too far from used times
        # returns an array
        map2 = cm.extinction_closest(5000)
        assert np.all(map2 == zeros)

        map3 = cm.extinction_closest(-5000)
        assert np.all(map3 == zeros)

        # Now with uncertainty frames
        cm = CloudMap()
        for mjd in np.arange(n_frames):
            cm.add_frame(rng.random(n_pix), mjd, uncert=rng.random(n_pix))

        # check that 19 minutes ahead of last frame,
        # still returns closest
        map1, uncert1 = cm.extinction_closest(mjd + 19 / 60 / 24, uncert=True)
        assert np.size(map1) == n_pix
        assert np.size(uncert1) == n_pix

        # check that going too far from used times
        # returns zero
        map2, uncert2 = cm.extinction_closest(5000, uncert=True)
        assert np.all(map2 == zeros)
        assert np.all(uncert2 == zeros)


if __name__ == "__main__":
    unittest.main()
