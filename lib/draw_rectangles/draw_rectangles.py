######
# Draws rectangles
# Modernized: Pure NumPy implementation replacing Cython extension
######

import numpy as np


def draw_union_boxes(bbox_pairs, pooling_size, padding=0):
    """
    Draws union boxes for the image.
    :param bbox_pairs: [num_pairs, 8]
    :param pooling_size: resize everything to this size
    :return: [num_pairs, 2, pooling_size, pooling_size] array
    """
    assert padding == 0, "Padding>0 not supported yet"
    return _draw_union_boxes_numpy(
        np.asarray(bbox_pairs, dtype=np.float32), pooling_size
    )


def _minmax(x):
    return min(max(x, 0.0), 1.0)


def _draw_union_boxes_numpy(box_pairs, pooling_size):
    """
    Parameters
    ----------
    box_pairs: (N, 8) ndarray of float32
    pooling_size: unsigned int

    Returns
    -------
    uboxes: (N, 2, pooling_size, pooling_size) ndarray of float32
    """
    N = box_pairs.shape[0]
    uboxes = np.zeros((N, 2, pooling_size, pooling_size), dtype=np.float32)

    for n in range(N):
        x1_union = min(box_pairs[n, 0], box_pairs[n, 4])
        y1_union = min(box_pairs[n, 1], box_pairs[n, 5])
        x2_union = max(box_pairs[n, 2], box_pairs[n, 6])
        y2_union = max(box_pairs[n, 3], box_pairs[n, 7])

        w = x2_union - x1_union
        h = y2_union - y1_union

        for i in range(2):
            # Now everything is in the range [0, pooling_size].
            x1_box = (box_pairs[n, 0 + 4 * i] - x1_union) * pooling_size / w
            y1_box = (box_pairs[n, 1 + 4 * i] - y1_union) * pooling_size / h
            x2_box = (box_pairs[n, 2 + 4 * i] - x1_union) * pooling_size / w
            y2_box = (box_pairs[n, 3 + 4 * i] - y1_union) * pooling_size / h

            for j in range(pooling_size):
                y_contrib = _minmax(j + 1 - y1_box) * _minmax(y2_box - j)
                for k in range(pooling_size):
                    x_contrib = _minmax(k + 1 - x1_box) * _minmax(x2_box - k)
                    uboxes[n, i, j, k] = x_contrib * y_contrib

    return uboxes
