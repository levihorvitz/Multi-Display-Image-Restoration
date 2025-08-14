"""
image_compression.py

This module handles image compression and decompression processes. It includes
functions for working with specific image formats such as HEVC/BPG, leveraging
external tools for compression and decompression tasks.

Dependencies: subprocess, PIL or imageio (for image reading and writing)
"""


import os
import subprocess
from PIL import Image
import numpy as np
from scipy.ndimage import convolve, gaussian_filter
from scipy.signal import convolve2d
from skimage.util import pad



def hevc_bpg_image_compression_decompression(image_y, compression_QP, compressed_file):
    # Ensure the 'bpg' directory exists
    encoder_directory = 'bpg'
    os.makedirs(encoder_directory, exist_ok=True)

    # Temporary input/output file names
    temp_input_filename = os.path.join(encoder_directory, 'input.png')
    temp_reconstructed_filename = os.path.join(encoder_directory, 'output.png')

    # Write the input image
    Image.fromarray(image_y.astype('uint8')).save(temp_input_filename)

    # Compress the image using bpgenc.exe
    subprocess.run([f'{encoder_directory}/bpgenc.exe', '-q', str(compression_QP), '-o', compressed_file, temp_input_filename], check=True)

    # Decompress the image using bpgdec.exe
    subprocess.run([f'{encoder_directory}/bpgdec.exe', '-o', temp_reconstructed_filename, compressed_file], check=True)

    # Read the reconstructed image
    reconstructed_image = np.array(Image.open(temp_reconstructed_filename))
    reconstructed_image = reconstructed_image[:, :, 0].astype(float)

    # Clean up temporary files
    os.remove(temp_input_filename)
    os.remove(temp_reconstructed_filename)

    return reconstructed_image

"""import numpy as np
from scipy.signal import convolve2d, convolve
from scipy.sparse.linalg import cg
from skimage.util import view_as_windows, pad

def hevc_bpg_image_compression_decompression(image_y, compression_QP, compressed_file):
    # Assuming necessary imports and helper functions are defined

    # Example of convolution with one kernel
    def convolve_image(image, kernel):
        kernel_rotated = np.rot90(kernel, 2)  # Rotate kernel
        return convolve2d(image, kernel_rotated, mode='same', boundary='wrap')

    # Initial convolution with the first kernel in K_set
    K = K_set[0]  # Assuming K_set is a list of numpy arrays
    I_tapered = pad(I, ((floor(K.shape[0]/2), floor(K.shape[0]/2)), (floor(K.shape[1]/2), floor(K.shape[1]/2))), mode='edge')
    tt1_display1 = convolve_image(I_tapered, K)

    # Repeat for other kernels and weights as in MATLAB code...

    # Rest of the algorithm including iterative refinement...

    return cleanI, psnr, cost"""

def noiseless_blur_deterioration(image, K):
    """
    Apply convolution with a kernel to an image, simulate quantization,
    and perform edgetaper to handle circular boundary conditions.

    Parameters:
    - image: Input image as a 2D NumPy array.
    - K: Convolution kernel as a 2D NumPy array.

    Returns:
    - deteriorated_image: Resulting image after processing.
    """
    # Calculate kernel size for padding
    ks = (K.shape[0] - 1) // 2

    # Convolve image with kernel using 'valid' mode to exclude border effects
    y = convolve2d(image, K, mode='valid')

    # Simulate quantization by converting to uint8 and back
    y = (np.round(y * 255) / 255).astype(np.float64)

    # Pad the image to compensate for the 'valid' convolution output size
    y_padded = pad(y, ((ks, ks), (ks, ks)), mode='edge')

    # Edge tapering (approximated; Python equivalent may vary)
    # Note: The MATLAB 'edgetaper' function does not have a direct equivalent in SciPy or NumPy.
    # This part is tricky because 'edgetaper' specifically deals with preconditioning an image for
    # deconvolution. You might need to implement a custom function or adjust the methodology for
    # similar effects in Python, possibly using filtering techniques like a Gaussian filter as an approximation.
    for _ in range(4):
        # This is a placeholder operation. In practice, you might apply a filter or other operation
        # to simulate the effect of 'edgetaper'.
        y_padded = gaussian_filter(y_padded, sigma=1)

    deteriorated_image = y_padded

    return deteriorated_image