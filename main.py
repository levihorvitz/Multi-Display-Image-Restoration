import cv2
import matplotlib.pyplot as plt
#from  skimage.metricsimport *
from image_compression import *
from quality_metrics import *
from image_restoration import *
from gmm_restoration import *


def noiseless_blur_deterioration(image, kernel):
    return cv2.filter2D(image, -1, kernel)


def calculate_bpp_of_file(file_path, num_pixels):
    # This function needs to calculate the bpp based on file size.
    # Placeholder for file size calculation; you must implement it based on your file handling.
    file_size_bytes = os.path.getsize(file_path)
    bpp = (file_size_bytes * 8) / num_pixels
    return bpp




def image_psnr(original, degraded, max_pixel=1.0):
    return psnr(original, degraded, data_range=max_pixel)


def image_mse(original, degraded):
    return mse(original, degraded)


def main():
    # Setup
    compression_factor_grid = [11]  # Use a single example at a specific compression working-point
    image_filenames_list = ['photos/berkely_sea.jpg']

    for image_filename in image_filenames_list:
        I = cv2.imread(image_filename, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        number_of_displays = 3
        K1 = cv2.getGaussianKernel(15, 0.6)
        K2 = cv2.getGaussianKernel(15, 0.8)
        K3 = cv2.getGaussianKernel(15, 1.0)
        K_set = [K1, K2, K3]
        K_weights = np.array([0.6, 0.3, 0.1])
        assert len(K_weights) == number_of_displays
        assert np.isclose(K_weights.sum(), 1)

        number_of_iterations = 40
        number_of_lambda_values = len(compression_factor_grid)

        deteriorated_psnr_values = np.nan * np.ones(number_of_lambda_values)
        bpp_values = np.nan * np.ones(number_of_lambda_values)
        deteriorated_mse_values = np.nan * np.ones(number_of_lambda_values)

        lambda_counter = 0
        for compression_factor in compression_factor_grid:
            if compression_factor > 45:
                beta = 4.5
            elif compression_factor > 40:
                beta = 3.5
            elif compression_factor > 30:
                beta = 1.0
            elif compression_factor > 20:
                beta = 0.5
            else:
                beta = 0.3


            clean_reconstruction, bpp = algorithm_1_from_the_paper(I, K_set, K_weights, beta, number_of_iterations, compression_factor)



            deteriorated_reconstructions = [noiseless_blur_deterioration(clean_reconstruction, K) for K in K_set]
            psnr_contributions = [image_psnr(I, rec) for rec in deteriorated_reconstructions]
            mse_contributions = [image_mse(I, rec) for rec in deteriorated_reconstructions]

            deteriorated_psnr_values[lambda_counter] = np.dot(K_weights, psnr_contributions)
            deteriorated_mse_values[lambda_counter] = np.dot(K_weights, mse_contributions)
            bpp_values[lambda_counter] = bpp

            lambda_counter += 1

        # Plotting
        plt.figure()
        plt.plot(bpp_values, deteriorated_psnr_values, '-xb')
        plt.xlabel('Bit Rate (bpp)')
        plt.ylabel('Average PSNR (dB)')
        plt.title('Rate-Distortion Performance')
        plt.legend(['Proposed'])
        plt.grid(True)
        plt.show()

        # Save workspace variables - You might want to use numpy.savez for a numpy-friendly format
        np.savez(f'{image_filename}_workspace.npz', I=I, bpp_values=bpp_values,
                 deteriorated_psnr_values=deteriorated_psnr_values)


if __name__ == '__main__':
    main()
