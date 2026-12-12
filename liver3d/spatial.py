"""Coordinate handling shared by reconstruction and LUS export."""
import numpy as np

SLICE_STACK = "2d_image_stack_8bit"


def source_ras_affine(image, input_type: str) -> np.ndarray:
    affine = image.affine.copy()
    if input_type == SLICE_STACK:
        # Legacy JPEG volumes used a positive diagonal despite storing +L, +P, −S.
        linear = affine[:3, :3]
        if np.array_equal(linear, np.diag(np.diag(linear))) and np.all(np.diag(linear) > 0):
            affine[:3, :3] *= -1
    else:
        unit = image.header.get_xyzt_units()[0]
        affine[:3] *= {"meter": 1000.0, "micron": 0.001}.get(unit, 1.0)
    return affine
