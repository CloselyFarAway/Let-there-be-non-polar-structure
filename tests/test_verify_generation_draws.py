import unittest

import torch

from models.stage1.flow import center, noise_draw
from models.stage1.generation_selection import draw_seed
from models.stage1 import verify_generation_draws as vgd


class StandardNormalTest(unittest.TestCase):
    def test_block_is_the_one_noise_draw_scales(self):
        z = torch.tensor([8, 8, 22, 56], dtype=torch.long)
        lattice = torch.tensor([[4., .1, 0.], [0., 4.2, 0.], [.3, 0., 4.1]])
        rms = torch.tensor([.05, .07, .2, .01])
        for alpha, floor in ((.25, .01), (.125, .01), (.5, 0.)):
            seed = draw_seed(42, 'wfid_x', 3)
            xi = noise_draw(z, lattice, rms, alpha, floor, torch.Generator().manual_seed(seed))
            eps = vgd.standard_normal(len(z), seed, lattice.dtype)
            cart = eps * (alpha * (rms + floor))[:, None]
            expect = center(torch.linalg.solve(lattice.T, cart.T).T)
            self.assertTrue(torch.allclose(xi, expect, atol=1e-7))

    def test_same_block_for_every_condition_and_model(self):
        seed = draw_seed(42, 'wfid_y', 0)
        a, b = vgd.standard_normal(5, seed, torch.float32), vgd.standard_normal(5, seed, torch.float32)
        self.assertEqual(vgd.block_sha(a), vgd.block_sha(b))
        self.assertNotEqual(vgd.block_sha(a), vgd.block_sha(vgd.standard_normal(5, draw_seed(42, 'wfid_y', 1),
                                                                                   torch.float32)))

    def test_alpha_zero_gives_zero_noise(self):
        z = torch.tensor([8, 22], dtype=torch.long)
        xi = noise_draw(z, torch.eye(3) * 4, torch.tensor([.1, .2]), 0., .01, torch.Generator().manual_seed(1))
        self.assertEqual(float(xi.abs().max()), 0.)


if __name__ == '__main__':
    unittest.main()
