"""
quality_metrics.py

This module provides functions for calculating various image quality metrics,
including bits per pixel (bpp) for compressed images and the Bjontegaard metric
for comparing rate-distortion curves.

Dependencies: os, numpy, scipy
"""

import os
import numpy as np

import numpy as np
from scipy.integrate import quad
from numpy.polynomial import Polynomial

def bjontegaard(R1, PSNR1, R2, PSNR2, mode):
    """
    Calculate the Bjontegaard metric between two RD curves.

    Parameters:
    - R1, PSNR1: RD points (bitrate and PSNR) for curve 1.
    - R2, PSNR2: RD points (bitrate and PSNR) for curve 2.
    - mode: Calculation mode, either 'dsnr' for PSNR difference or 'rate' for bitrate saving.

    Returns:
    - avg_diff: The calculated Bjontegaard metric ('dsnr' or 'rate').
    """
    lR1 = np.log(R1)
    lR2 = np.log(R2)

    if mode.lower() == 'dsnr':
        p1 = Polynomial.fit(lR1, PSNR1, 3)
        p2 = Polynomial.fit(lR2, PSNR2, 3)

        min_int, max_int = min(min(lR1), min(lR2)), max(max(lR1), max(lR2))

        int1, _ = quad(p1, min_int, max_int)
        int2, _ = quad(p2, min_int, max_int)

        avg_diff = (int2 - int1) / (max_int - min_int)

    elif mode.lower() == 'rate':
        p1 = Polynomial.fit(PSNR1, lR1, 3)
        p2 = Polynomial.fit(PSNR2, lR2, 3)

        min_int, max_int = min(min(PSNR1), min(PSNR2)), max(max(PSNR1), max(PSNR2))

        int1, _ = quad(p1, min_int, max_int)
        int2, _ = quad(p2, min_int, max_int)

        avg_exp_diff = (int2 - int1) / (max_int - min_int)
        avg_diff = (np.exp(avg_exp_diff) - 1) * 100

    else:
        raise ValueError("Invalid mode. Choose either 'dsnr' or 'rate'.")

    return avg_diff


def calculate_bpp_of_file(file_name, number_of_pixels):
    """
    Calculate the bits per pixel (bpp) for a given file.

    Parameters:
    - file_name: The path to the file.
    - number_of_pixels: The total number of pixels in the image.

    Returns:
    - bpp: The bits per pixel value.
    """
    file_size_bytes = os.path.getsize(file_name)
    bits = 8 * file_size_bytes
    bpp = bits / number_of_pixels
    return bpp
