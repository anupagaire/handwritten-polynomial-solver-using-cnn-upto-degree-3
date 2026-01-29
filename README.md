# Handwritten Polynomial Equation Solver up to Degree 3 Using CNN

## Overview
This project implements a system that recognizes and solves handwritten polynomial equations (up to degree 3) using Convolutional Neural Networks (CNN). The system processes images of handwritten equations, segments individual symbols, classifies them with a CNN, reconstructs the polynomial, and solves it symbolically. A user-friendly PyQt5 graphical interface allows users to interactively upload equations and view solutions.

## Features
- Image preprocessing: grayscale conversion, noise removal  
- Symbol segmentation using OpenCV  
- Custom CNN trained on a large augmented dataset (100,000+ samples) for symbol classification  
- Recognition of basic math symbols: digits, plus, minus, multiply, equals, variables (x, y)  
- Solves polynomial equations up to degree 3 symbolically  
- Interactive GUI built with PyQt5 for ease of use  

## Technologies Used
- Python 3.x  
- OpenCV (image processing)  
- TensorFlow / Keras (CNN model)  
- SymPy (symbolic mathematics)  
- PyQt5 (graphical user interface)
<img width="1363" height="690" alt="1" src="https://github.com/user-attachments/assets/6011b600-6e07-4f25-a289-b9daa472b210" />

## Installation

1. Clone the repository:  
   ```bash
   git clone https://github.com/anupagaire/handwritten-polynomial-solver-using-cnn-upto-degree-3.git
   cd handwritten-polynomial-solver

2. Install Miniconda if you don't have it already.

Create the Conda environment and install dependencies using the provided environment.yaml file:

For macOS users:
Uncomment the macOS-specific lines in environment.yaml if commented, then run:
conda env create -f environment.yaml

For Windows users:
Uncomment the Windows-specific lines in environment.yaml if commented, then run:

conda env create -f environment.yaml

3. Activate the environment:

conda activate tf

4. To run application 
python main.py

