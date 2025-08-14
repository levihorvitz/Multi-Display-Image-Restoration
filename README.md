# Multi-Display Image Restoration

Optimized image restoration in Python using multi-kernel degradation modeling and PSNR/MSE evaluation.

## Overview
This project implements an optimized image restoration algorithm designed to achieve high-quality reconstruction across different display types.  
It uses multi-kernel degradation modeling to simulate various screen conditions, combined with optimization techniques inspired by Least Squares.  

Performance is evaluated using:
- **PSNR** (Peak Signal-to-Noise Ratio)
- **MSE** (Mean Squared Error)
- **Rate–Distortion Analysis** (bits-per-pixel vs. quality)

## Features
- Multi-kernel degradation simulation
- Noiseless blur and deterioration functions
- PSNR and MSE quality evaluation
- Rate–distortion curve plotting
- Modular code structure for easy experimentation

## Requirements
- Python 3.x
- OpenCV
- NumPy
- Matplotlib

Install dependencies:
```bash
pip install opencv-python numpy matplotlib
