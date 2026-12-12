# Multi-Class Classification with Linear Support Vector Machines (LinearSVC)

A hands-on machine learning project demonstrating **multi-class classification** using `LinearSVC` from `scikit-learn` on a synthetic 2D dataset generated with `make_blobs`. This repository explores the One-vs-Rest (OvR) strategy, model parameters (`coef_` and `intercept_`), and decision boundary visualization using `Matplotlib` and `mglearn`.

---

## 📌 Project Overview

Linear models for binary classification separate data using a single hyperplane. To extend linear classifiers like **Linear Support Vector Machines (`LinearSVC`)** to multi-class problems, `scikit-learn` uses the **One-vs-Rest (OvR)** approach:

* A separate binary classifier is trained for each class against all other classes combined.
* Each classifier learns its own weight vector (`coef_`) and bias term (`intercept_`).
* During prediction, all classifiers evaluate a data point, and the class with the highest decision score is assigned.

---

## 🛠️ Tech Stack & Libraries

* **Python 3**
* **NumPy** — Numerical operations and grid generation (`np.linspace`)
* **Scikit-Learn** — Synthetic dataset generation (`make_blobs`) and model training (`LinearSVC`)
* **Matplotlib** — Plotting data points, decision lines, and legends
* **mglearn** — Discrete scatter plots and 2D classification region shading

---

## 📂 Repository Structure

```text
├── Multi_Class_Classification_nORMMO.ipynb   # Main Jupyter Notebook with code, outputs, and plots
└── README.md                                 # Project documentation
```

---

## 🔍 What the Notebook Covers

1. **Synthetic Dataset Generation & Visualization**
   * Generates a 2-feature, 3-class isotropic Gaussian blob dataset using `make_blobs(random_state=42)`.
   * Visualizes the class clusters (`Class 0`, `Class 1`, `Class 2`) on a 2D scatter plot.
2. **Model Training (`LinearSVC`)**
   * Fits a default `LinearSVC()` classifier (`C=1.0`, `penalty='l2'`, `loss='squared_hinge'`, `multi_class='ovr'`) on the 2D dataset.
3. **Inspecting Learned Parameters**
   * **`linear_svm.coef_` (`shape: (3, 2)`)**: Each row corresponds to one class's weight vector, and each column corresponds to one input feature:
     ```text
     [[-0.17492412,  0.23140766],   # Class 0 weights
      [ 0.47622012, -0.06936786],   # Class 1 weights
      [-0.18914207, -0.20400079]]   # Class 2 weights
     ```
   * **`linear_svm.intercept_` (`shape: (3,)`)**: Each value represents the offset/bias term for the respective class boundary:
     ```text
     [-1.07745775,  0.13139239, -0.08604962]
     ```
4. **Visualizing Decision Boundaries & Regions**
   * Plots the three individual One-vs-Rest decision lines using the formula:
     $$x_2 = -\frac{w_0 x_1 + b}{w_1}$$
   * Overlays shaded 2D decision regions (`mglearn.plots.plot_2d_classification`) to show how the combined classifiers partition the entire feature space—including the central triangle region where points are assigned to the closest boundary.

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com
cd your-repo-name
```

### 2. Install Dependencies
```bash
pip install numpy matplotlib scikit-learn mglearn jupyter
```

### 3. Run the Notebook
```bash
jupyter notebook Multi_Class_Classification_nORMMO.ipynb
```

---

## 📈 Key Takeaways

* **One-vs-Rest Geometry**: For $K=3$ classes in 2D space, `LinearSVC` learns 3 lines. Where the lines intersect, the space is divided into distinct class territories based on maximum decision function score.
* **Parameter Shapes**: For $N$ classes and $M$ features, `coef_` always has shape `(N, M)` and `intercept_` has shape `(N,)` in multi-class `LinearSVC`.

---

## 📄 License

This project is open-source and available under the [MIT License](https://mit-license.org).
