"""Rank passages for the two expensive GLM likelihood passes."""

import numpy as np


def queue_priority(probs, glm_columns, costs, curly, method):
    glm_probs = probs[:, glm_columns]
    mass = glm_probs.sum(1)
    if method == 'mass':
        return mass
    priority = np.where(curly, 0.0, mass)
    if method == 'curly-free':
        return priority
    if method == 'token-cost':
        return priority / np.sqrt(costs)

    other = np.delete(probs, glm_columns, axis=1).max(1)
    strongest = glm_probs.max(1)
    boundary = 2 * np.minimum(strongest, other) / (strongest + other + 1e-12)
    sibling = 2 * glm_probs.min(1) / (mass + 1e-12)
    ambiguity = np.maximum(boundary, sibling)
    rank = priority * (0.60 + 0.40 * ambiguity)
    return rank / np.sqrt(costs) if method == 'ambiguity-cost' else rank
