"""Only the removed public collision helper is bridged for modern MJX."""

import importlib
import sys
import types

import jax.numpy as jp


def geoms_colliding(data, geom_a, geom_b):
    pairs = data.contact.geom
    match = ((pairs[:,0] == geom_a) & (pairs[:,1] == geom_b)
             | (pairs[:,0] == geom_b) & (pairs[:,1] == geom_a))
    return jp.any(match & (data.contact.dist <= 0.))


def install():
    try:
        collision = importlib.import_module('mujoco_playground._src.collision')
    except ModuleNotFoundError as error:
        if error.name != 'mujoco_playground._src.collision':
            raise
        collision = types.ModuleType('mujoco_playground._src.collision')
        sys.modules[collision.__name__] = collision
    if not hasattr(collision, 'geoms_colliding'):
        collision.geoms_colliding = geoms_colliding
