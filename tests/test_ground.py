import unittest

import numpy as np

from swstudio.physics.rigid_body import MassProperties, RigidBody6DoF, rot_z


def body_at(height, centers=((0., 0., 0.),)):
    cells = np.array(centers)
    inertia = np.eye(3) / 96
    props = MassProperties(1., np.zeros(3), inertia, np.linalg.inv(inertia),
                           cells.min(0) - .125, cells.max(0) + .125, cells)
    return RigidBody6DoF(props, pos=np.array([0., height, 0.]))


class GroundTests(unittest.TestCase):
    def test_spin(self):
        body = body_at(1.)
        body.omega_body[2] = 30.
        for _ in range(60):
            body.step(1/60, gravity=0)
        np.testing.assert_allclose(body.rot_mat(), rot_z(30.), atol=1e-12)

    def test_empty_corner(self):
        body = body_at(.5, ((-.5, .5, 0.), (.5, -.5, 0.)))
        body.quat = np.array([np.cos(np.pi/8), 0., 0., np.sin(np.pi/8)])
        body.step(1/60, gravity=0)
        self.assertFalse(body.grounded)
        self.assertEqual(body.pos[1], .5)

    def test_rest(self):
        body = body_at(.125)
        for _ in range(120):
            body.step(1/60)
        self.assertTrue(body.grounded)
        self.assertAlmostEqual(body.pos[1], .125, places=6)
        np.testing.assert_allclose(body.omega_body, 0, atol=1e-6)

    def test_offset_impact(self):
        body = body_at(.125)
        body.quat = np.array([np.cos(.1), 0., 0., np.sin(.1)])
        body.vel[1] = -1.
        body.step(1/60, gravity=0)
        self.assertLess(body.omega_body[2], 0)
        self.assertGreater(body.vel[1], -1.)
