import numpy as np

from of_binder.of_pybind11_system import of_pybind11_system
from smithers.io.openfoam import FoamMesh

print("Starting GNN preconditioner training...")

# Import OpenFOAM mesh data
mesh = FoamMesh("./of_case")
print("Mesh loaded. Number of cells:", mesh.num_cell+1)

# Connect to pybind system

thermalBlock = of_pybind11_system([".", "-case", "of_case"])

# Mesh coordinates
X = thermalBlock.getX()[0::3, 0]
Y = thermalBlock.getX()[1::3, 0]


# Get temperature and source arrays from OF
T = thermalBlock.getT()
S = thermalBlock.getS()
# ---------------------------
# TRAINING data setup
# ---------------------------
S_train = np.zeros_like(S)
for i in range(len(X)):
    S_train[i, 0] = np.sin(np.pi * X[i]) * np.sin(np.pi * Y[i])

# System for training case
A_mat_train = thermalBlock.get_system_matrix(T, S_train).toarray()   # (N, N)
b_vec_train = thermalBlock.get_rhs(T, S_train).reshape(-1, 1)        # (N, 1)
print("System matrix and RHS vector for training case obtained. Shapes:", A_mat_train.shape, b_vec_train.shape)
print("System matrix condition number:", np.linalg.cond(A_mat_train))

# Target solution w/ richardson