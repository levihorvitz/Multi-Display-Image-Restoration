"""
image_restoration.py

This module orchestrates the image restoration process, particularly focusing
on scenarios involving multiple displays with different characteristics. It
utilizes Gaussian Mixture Models and ADMM for optimizing the reconstruction quality.

Dependencies: numpy, scipy
"""



from scipy.ndimage import convolve
from scipy.signal import convolve2d
from scipy.sparse.linalg import bicg
import os
import numpy as np
from PIL import Image
import subprocess

def hevc_bpg_image_compression_decompression(image_y, compression_QP, compressed_file):
    """
    Compresses and decompresses an image using HEVC via the BPG codec.
    The function saves the input image to a temporary file, compresses it using BPG,
    and then decompresses the compressed file to reconstruct the image.
    The reconstructed image is returned as a numpy array.

    :param image_y:
    :param compression_QP:
    :param compressed_file:
    :return:
    """
    # Define file paths
    temp_input_filename = 'berkely_sea.jpg'
    temp_reconstructed_filename = 'output.jpg'
    encoder_directory = 'bpg'

    # Ensure the encoder directory exists
    os.makedirs(encoder_directory, exist_ok=True)

    # Save the input image
    Image.fromarray(np.uint8(image_y)).save(temp_input_filename)

    # Define the full path for encoder and decoder executable
    bpgenc_path = os.path.join(encoder_directory, 'bpgenc.exe')
    bpgdec_path = os.path.join(encoder_directory, 'bpgdec.exe')

    # Compress the image
    subprocess.run([bpgenc_path, '-q', str(compression_QP), '-o', compressed_file, temp_input_filename], check=True)

    # Decompress the image
    subprocess.run([bpgdec_path, '-o', temp_reconstructed_filename, compressed_file], check=True)

    # Load the decompressed image
    with Image.open(temp_reconstructed_filename) as img:
        reconstructed_image = np.array(img)
        reconstructed_image = reconstructed_image[:, :, 0]  # Assuming the image is grayscale

    # Clean up temporary files
    os.remove(temp_input_filename)
    os.remove(temp_reconstructed_filename)

    return reconstructed_image

# Example usage:
if __name__ == "__main__":
    # Example image array (replace with actual image data)
    image_y = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
    compression_QP = 25  # Quality parameter for BPG compression
    compressed_file = 'C:\\Users\\97250\\OneDrive - Technion\\Documents\\236860-Digital-Image-Processing\\Project\\project_levi\\bpg\\compressed.bpg'

    reconstructed_image = hevc_bpg_image_compression_decompression(image_y, compression_QP, compressed_file)
    print("Compression and Decompression completed. Check output files.")




def H_calculation(x, K_set, K_weights, counts, beta, lambda_val, ss, transp_flag):
    """
    Linear operator for ADMM optimization. It applies convolution with each kernel in K_set,
    weighted by K_weights, and combines the results.
    """
    xx = x.reshape(ss)
    y = np.zeros_like(xx)
    for K, weight in zip(K_set, K_weights):
        K_rot = np.rot90(K, 2)
        tt = convolve(xx, K, mode='nearest')
        y += weight * convolve(tt, K_rot, mode='nearest')
    y += beta * counts * xx
    return y.flatten()


def calculate_bpp_of_file(compressed_file, num_pixels):
    """
    Placeholder function to calculate bits per pixel (bpp) from the compressed file size.
    """
    file_size_bytes = os.path.getsize(compressed_file)
    bpp = (file_size_bytes * 8) / num_pixels
    return bpp


"""Compression For Degraded Reconstruction HEVC_ADMM"""
def algorithm_1_from_the_paper(x, K_set, K_weights, beta, number_of_iterations,
                               compression_factor):
    """
    Main function for image restoration using HEVC compression and ADMM optimization.
    It iteratively applies the compression-decompression process and ADMM optimization
    to restore the image I using the provided kernels and weights.
    The function returns the compressed image, the PSNR of the compressed image,
    and the total cost of the compressed image.
    The compressed image is saved to the compressed_file.

    :param x: Input image
    :param K_set: Set of kernels for convolution
    :param K_weights: Weights for the kernels
    :param beta: Beta parameter for ADMM optimization
    :param number_of_iterations: Number of iterations for ADMM optimization
    :param compression_factor: Compression factor for HEVC compression
    :return: Compressed image, PSNR of the compressed image, total cost of the compressed image
    """
    lambda_val = 1  # Placeholder for demonstration

    # Assuming all kernels have the same size, use the first one to determine padding
    if K_set:
        pad_height, pad_width = K_set[0].shape[0] // 2, K_set[0].shape[1] // 2
    else:
        raise ValueError("K_set is empty.")
    # x is the input image
    z_hat = x.copy()
    u = np.zeros_like(z_hat)

    # Initial convolution with the K_set kernels
    tt1 = sum(weight * convolve2d(np.pad(x, ((pad_height, pad_width), (pad_height, pad_width)), mode='edge'),
                                  np.rot90(k, 2), mode='same') for k, weight in zip(K_set, K_weights))

    # Correct cropping considering the common padding based on the first kernel size
    tt1 = tt1[pad_height:-pad_height, pad_width:-pad_width] if K_set else tt1


    for iteration_number in range(1, number_of_iterations + 1):
            cleanI_tilde = z_hat - u  # z_tilde = z_hat - u
            cleanI255_tilde = (255 * cleanI_tilde).astype(np.uint8)

            # image compression and decompression
            v_hat = hevc_bpg_image_compression_decompression(cleanI255_tilde, compression_factor,
                                                                              'temp.bpg') / 255

            v_hat = v_hat
            counts = np.ones_like(x)

            # v_tilde = v_hat + u
            I1_tilde = v_hat + u
            v_tilde = I1_tilde

            # z_hat. Solving the linear system using bicg
            cleanI_flat = bicg(lambda x, _: H_calculation(x, K_set, K_weights, counts, beta, lambda_val, x.shape, 'notransp'),
                               (lambda_val * tt1.flatten() + beta * v_tilde.flatten()), tol=1e-6, maxiter=2500)[0]
            z_hat = cleanI_flat.reshape(x.shape)

            u += (v_hat - z_hat)  # v_hat -z_hat

            # Assuming the existence of a calculate_bpp_of_file function
            bpp = calculate_bpp_of_file('temp.bpg', np.prod(x.shape))

            # Additional logic for checking convergence and divergence conditions

    return z_hat, bpp
