"""The prompt positional encoding the EdgeSAM decoders take as an input.

SAM's prompt encoder turns each prompt point into a 256-wide vector:
normalise the coordinate to [-1, 1], project it through a fixed random
Gaussian matrix G [2, 128], scale by 2*pi and take [sin, cos]. On the BPU this
path quantises badly (the normalisation's quantised cosine is 0.18 in the box
decoder, at int8 and int16 alike), and the box decoder's masks fall apart with
it. So export.py cuts the decoders after it: the decoders take `point_pe`
[1, N, 256], computed here in float on the CPU, and G ships next to them as
edge_sam_prompt_pe.npy. The label embeddings stay in the graph.

This file is the one definition. calib.py uses it for the calibration data and
BCDL's SamSession computes the same thing at run time.
"""
import numpy as np

IMG_SIZE = 1024


def prompt_pe(coords, gaussian, input_size=IMG_SIZE):
    """coords [..., N, 2] (x, y) in the input_size frame, gaussian [2, 128]
    -> [..., N, 256] float32: [sin, cos] of 2*pi * (2*(coords + 0.5)/input_size - 1) @ gaussian.
    """
    c = (np.asarray(coords, np.float32) + 0.5) / float(input_size)
    c = 2.0 * c - 1.0
    p = (2.0 * np.pi) * (c @ np.asarray(gaussian, np.float32))
    return np.concatenate([np.sin(p), np.cos(p)], axis=-1).astype(np.float32)
