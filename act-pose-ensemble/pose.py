"""Estimate the standard PushT block pose from an RGB frame."""

from functools import lru_cache

import cv2
import numpy as np


FEATURE_NAMES = ("goal_dx", "goal_dy", "angle_sin", "angle_cos", "pose_visible")
BLOCK_FILL = np.array([143, 163, 184], dtype=np.int32)
BLOCK_EDGE = np.array([119, 136, 153], dtype=np.int32)
# The benchmark fixes the target at world (256, 256, pi/4), on a 512×512 canvas.
# The centroid of the two rectangles making up the T is 40.714 world units down its stem.
CENTROID_OFFSET = (120 * 30 * 15 + 30 * 90 * 75) / (120 * 30 + 30 * 90)
GOAL_AXIS = np.array([-1.0, 1.0]) / np.sqrt(2)
GOAL_CENTER = 0.5 + GOAL_AXIS * (CENTROID_OFFSET / 512)
TEMPLATE_RADIUS = 16
SEARCH_RADIUS = 6


def make_templates():
    angles = np.deg2rad(np.arange(0, 360, 5))
    rectangles = (
        np.array([[-60, 0], [60, 0], [60, 30], [-60, 30]]),
        np.array([[-15, 30], [15, 30], [15, 120], [-15, 120]]),
    )
    size = 2 * TEMPLATE_RADIUS + 1
    templates = []
    for theta in angles:
        cosine, sine = np.cos(theta), np.sin(theta)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        mask = np.zeros((size, size), dtype=np.uint8)
        for rectangle in rectangles:
            centered = rectangle - [0, CENTROID_OFFSET]
            pixels = centered @ rotation.T * (96 / 512) + TEMPLATE_RADIUS
            cv2.fillConvexPoly(mask, np.round(pixels * 16).astype(np.int32), 1, shift=4)
        templates.append((mask, int(mask.sum()), np.array([-sine, cosine])))
    return templates


TEMPLATES = make_templates()


def estimate_pose(image):
    """Return the normalized mask centroid and unit vector pointing down the stem."""
    if image.shape != (96, 96, 3):
        raise ValueError(f"Expected a 96×96 RGB image, got {image.shape}")
    pixels = image.astype(np.int32)
    fill_delta = pixels - BLOCK_FILL
    edge_delta = pixels - BLOCK_EDGE
    fill = np.einsum("ijk,ijk->ij", fill_delta, fill_delta) <= 40**2
    edge = np.einsum("ijk,ijk->ij", edge_delta, edge_delta) <= 23**2
    return pose_from_mask(np.packbits(fill | edge).tobytes())


@lru_cache(maxsize=32768)
def pose_from_mask(binary_mask):
    # Match the original model's estimator exactly while reusing identical silhouettes.
    mask = np.unpackbits(np.frombuffer(binary_mask, dtype=np.uint8)).reshape(96, 96)
    ys, xs = np.nonzero(mask)
    area = len(xs)
    if area < 55:
        return None
    center_x, center_y = round(float(xs.mean())), round(float(ys.mean()))
    radius = TEMPLATE_RADIUS + SEARCH_RADIUS
    padded = np.pad(mask, radius)
    region = padded[center_y:center_y + 2 * radius + 1, center_x:center_x + 2 * radius + 1]
    best = (0.0, None, None)
    for template, template_area, axis in TEMPLATES:
        overlaps = cv2.matchTemplate(region, template, cv2.TM_CCORR)
        _, intersection, _, (x, y) = cv2.minMaxLoc(overlaps)
        score = intersection / (area + template_area - intersection)
        if score > best[0]:
            center = np.array([center_x + x - SEARCH_RADIUS, center_y + y - SEARCH_RADIUS])
            best = (score, center, axis)
    score, center, axis = best
    if score < 0.42:
        return None
    return (center + 0.5) / 96, axis


def pose_features(image):
    pose = estimate_pose(image)
    if pose is None:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    center, axis = pose
    delta_x, delta_y = 4.0 * (center - GOAL_CENTER)
    angle_sin = GOAL_AXIS[0] * axis[1] - GOAL_AXIS[1] * axis[0]
    angle_cos = GOAL_AXIS @ axis
    return np.array([delta_x, delta_y, angle_sin, angle_cos, 1.0], dtype=np.float32)
