"""Bounded lift/contact guidance without joint-pose attempt penalties."""

import jax.numpy as jp
import numpy as np


def swing_profiles(contact_table):
    contacts = np.asarray(contact_table, dtype=bool)
    if contacts.ndim != 3 or contacts.shape[1:] != (40, 2):
        raise ValueError("Complete40-tick two-foot periodic contact tables required")
    result = np.zeros(contacts.shape, dtype=np.float32)
    for cell in range(len(contacts)):
        for foot in range(2):
            swing = ~contacts[cell, :, foot]
            if swing.all():
                raise ValueError("A walking reference foot must have a stance phase")
            for start in np.flatnonzero(swing & ~np.roll(swing, 1)):
                indices = []
                tick = int(start)
                while swing[tick]:
                    indices.append(tick)
                    tick = (tick+1)%40
                values = np.sin(np.pi*(np.arange(len(indices))+.5)/len(indices))
                result[cell, indices, foot] = values/values.max()
    return result


def clearance_qualification(command, heights, contacts, reference_contacts, profile, floor=0.):
    active = jp.linalg.norm(command[:3]) > .01
    lateral = (jp.abs(command[1]) > .01) & (jp.abs(command[0]) < .01) & (jp.abs(command[2]) < .01)
    amplitude = jp.where(lateral, .020, .030)
    desired = jp.maximum(amplitude*profile, .006)
    expected_stance = reference_contacts > .5
    swing = ~expected_stance
    other_support = contacts[::-1]
    lift = jp.clip(jp.maximum(heights, 0.)/desired, 0., 1.)
    qualified = swing*(~contacts)*other_support*lift
    swing_score = jp.sum(qualified)/jp.maximum(jp.sum(swing), 1)
    quality = jp.where(jp.any(swing), swing_score, jp.mean(contacts))
    contact_match = jp.mean(contacts == expected_stance)
    imitation = jp.where(active, .5*contact_match+.5*quality, 0.)
    multiplier = jp.where(active, floor+(1.-floor)*quality, 1.)
    return imitation, multiplier, quality
