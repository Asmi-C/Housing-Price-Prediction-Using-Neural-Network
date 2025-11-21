# Project 4 — Neural Network using Backpropagation

This project implements a neural network project from scratch using only NumPy.  
It predicts housing prices based on a small dataset (housing.csv) and helps understand how neural networks learn through forward anf back propagation with sigmoid function

##  Objective

To train a neural network for regression (continuous output) and study:
- The effect of learning rate and number of hidden neurons.
- The role of L2 regularization in reducing overfitting.
- The need for a stabilized sigmoid function to prevent training instability.

##  How the Code Works

### 1. Loading Data
The function load_dataset() reads the housing dataset and separates it into:
- Input features X
- Target values y
It ensures data is properly formatted and ready for model training and cross-validation.

### 2. Initializing the Network
Random weights are initialized for each layer using small random numbers:
initialize_layers(sizes)
This helps the neurons start from different points so they don’t learn the same thing.

### 3. Activation Functions
The main activation function used is sigmoid:sigmoid(x, lam) and its derivative:dsigmoid_from_output(y, lam)
However, a stabilized sigmoid is used in some cases to avoid overflow errors when x is large.
It clips values between a safe range before applying the exponential function.
This avoids numerical instability and prevents NaN errors during training. This is becasue in certain cases when lr was large and in a), I was getting NaN. Hence to prevent that from happening, I used this modified function.

### 4. Forward and Backward Propagation
The main learning happens through two steps:
Forward pass: Inputs are multiplied by weights layer by layer to get predictions.
Backward pass: Errors are propagated backward to adjust weights using gradient descent.
These are handled internally by:
forward_pass()
backward_pass()
update_weights()

### 5. Loss and Evaluation
Two metrics are used to evaluate the network:
mse(y_true, y_pred)  
r2_score(y_true, y_pred) 
MSE measures how far predictions are from true values.
R^2 shows how much variance in data is explained by the model.

### 6. Regularization (L2)
L2 regularization is added to prevent overfitting:
Loss = MSE + lambda * sigma(W^2)
A small λ lambda value of 0.001 is used.
This keeps weights small and prevents the model from memorizing the training data/overfitting the data.
It improves generalization and helps achieve smoother convergence.

### 7.Cross Validation
The function run_cv runs k-fold cross-validation, splitting data into training and test folds.
This provides a reliable measure of model performance on unseen data.
Each fold reports its Train/Test MSE and R^2, which are then averaged.

## Running The Code

### 1. Numpy
Ensure numpy is installed
pip install numpy

### 2. Ensure that all the files are in same folder
Project_4.ipynb
housing.csv
Project_4.py (optional)

### 3. Enter custom parameters properly
While entering the number of neurons in the hidden layer, ensure that the number of times to input the data in the same line is equal to the number of hidden layers.

### 4. Using jupyter notebook
I have used jupyter notebook. However I have still included a .py file which I obatained by File->Save and Export Notebook as->Executable Script.
While writing the code, I used jupyter notebook.

### 5. Execution
Only the last cell gives output. A sample input and output for the custom run has been included in the .pdf output file.
The sample input provided was:
Enter no. of input neurons (default 3):  3
Enter no. of output neurons (default 1):  1
Enter no. of hidden layers (1–3, default 1):  2
Enter neurons per hidden layer (e.g., '3' or '4,4' or '3,4,5'):  5,5 (number of inputs is 2 which is same as no. of hidden layers)
Enter learning rate for custom run (e.g., 0.01):  0.05

