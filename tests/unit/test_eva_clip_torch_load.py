import os
import tempfile
import unittest
from unittest import mock

import torch

from nunchaku.models.pulid.eva_clip import factory


class TestLoadStateDict(unittest.TestCase):
    def test_load_state_dict_passes_weights_only(self):
        state = {"model": {"a": torch.arange(3)}}
        with mock.patch.object(factory, "torch") as fake_torch:
            fake_torch.load.return_value = state
            out = factory.load_state_dict("dummy.pt", skip_list=[])
        self.assertIs(fake_torch.load.call_args.kwargs.get("weights_only"), True)
        self.assertTrue(torch.equal(out["a"], state["model"]["a"]))

    def test_load_state_dict_reads_saved_checkpoint(self):
        state = {"model": {"a": torch.arange(3)}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"RoPE": "0"}):
            path = os.path.join(tmp, "checkpoint.pt")
            torch.save(state, path)
            out = factory.load_state_dict(path, skip_list=[])
        self.assertTrue(torch.equal(out["a"], state["model"]["a"]))


if __name__ == "__main__":
    unittest.main()
