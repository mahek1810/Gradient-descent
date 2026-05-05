import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- VECTOR CALCULUS CONCEPTS & EXPLANATIONS ---

"""
VECTOR CALCULUS IN GRADIENT DESCENT:
1. WHAT IS A GRADIENT?
   The gradient (denoted as ∇f) is a vector of partial derivatives of a function with respect 
   to each of its input variables. For a cost function J(m, b), the gradient is:
   ∇J = [ ∂J/∂m, ∂J/∂b ]
   This vector points in the direction of the steepest ascent of the function.

2. HOW IS VECTOR CALCULUS USED?
   We use calculus to find the stationary point of the Cost Function (Mean Squared Error). 
   Since the Gradient points "uphill," moving in the OPPOSITE direction (negative gradient) 
   allows us to iteratively find the local minimum.

3. WHY DOES THE PARAMETER UPDATE WORK?
   The update rule: θ = θ - α * ∇J
   - If ∇J is positive, the function is increasing; subtracting it moves us left (towards lower values).
   - If ∇J is negative, the function is decreasing; subtracting a negative moves us right (uphill from a valley, but since it's negative it moves us towards the minimum).
   - α (Learning Rate) controls the step size.
"""

class LinearRegressionSingle:
    """
    Implementation of Single-variable Linear Regression (y = mx + b)
    using Gradient Descent from scratch.
    """
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations
        self.m = 0.0  # weight
        self.b = 0.0  # bias
        self.cost_history = []

    def compute_cost(self, X, y):
        """
        Mean Squared Error (MSE) Loss:
        J(m, b) = (1/2n) * Σ ( (mx + b) - y )^2
        """
        n = len(y)
        predictions = self.m * X + self.b
        cost = (1 / (2 * n)) * np.sum((predictions - y) ** 2)
        return cost

    def fit(self, X, y):
        n = len(y)
        self.cost_history = []

        for i in range(self.iterations):
            predictions = self.m * X + self.b
            
            # Partial Derivatives (Derived using Chain Rule)
            # dJ/dm = (1/n) * Σ (prediction - y) * x
            # dJ/db = (1/n) * Σ (prediction - y)
            dm = (1 / n) * np.sum((predictions - y) * X)
            db = (1 / n) * np.sum(predictions - y)

            # Parameter Update (Vector Subtraction)
            self.m -= self.lr * dm
            self.b -= self.lr * db

            cost = self.compute_cost(X, y)
            self.cost_history.append(cost)

    def predict(self, X):
        return self.m * X + self.b

class LinearRegressionMulti:
    """
    Implementation of Multi-variable Linear Regression (y = m1*x1 + m2*x2 + b)
    """
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations
        self.weights = None # m1, m2...
        self.bias = 0.0
        self.cost_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.cost_history = []

        for _ in range(self.iterations):
            # Vectorized prediction: y_hat = XW + b
            predictions = np.dot(X, self.weights) + self.bias
            
            # Gradient calculation using Vectorized Partial Derivatives
            dw = (1 / n_samples) * np.dot(X.T, (predictions - y))
            db = (1 / n_samples) * np.sum(predictions - y)

            # Weight update
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            # MSE Cost
            cost = (1 / (2 * n_samples)) * np.sum((predictions - y) ** 2)
            self.cost_history.append(cost)

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

def generate_data():
    # 1. Single Variable Data
    np.random.seed(42)
    X_single = 2 * np.random.rand(100)
    y_single = 4 + 3 * X_single + np.random.randn(100) * 0.5

    # 2. Multi Variable Data
    X_multi = 2 * np.random.rand(100, 2)
    # y = 3*x1 + 5*x2 + 10
    y_multi = 10 + 3 * X_multi[:, 0] + 5 * X_multi[:, 1] + np.random.randn(100) * 0.5
    
    return X_single, y_single, X_multi, y_multi

def plot_results(X, y, model, title):
    plt.figure(figsize=(8, 6))
    plt.scatter(X, y, color='blue', alpha=0.5, label='Actual Data')
    plt.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line')
    plt.xlabel('X (Independent Variable)')
    plt.ylabel('y (Dependent Variable)')
    plt.title(f'Linear Regression Fit: {title}')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(f'{title.lower().replace(" ", "_")}_fit.png')
    print(f"Saved: {title.lower().replace(' ', '_')}_fit.png")

def plot_learning_rates(X, y):
    rates = [0.1, 0.01, 0.001]
    plt.figure(figsize=(10, 6))
    
    for lr in rates:
        model = LinearRegressionSingle(learning_rate=lr, iterations=100)
        model.fit(X, y)
        plt.plot(range(len(model.cost_history)), model.cost_history, label=f'LR = {lr}')
    
    plt.xlabel('Iterations')
    plt.ylabel('Mean Squared Error (Cost)')
    plt.title('Effect of Learning Rate on Convergence')
    plt.legend()
    plt.grid(True)
    plt.savefig('learning_rate_comparison.png')
    print("Saved: learning_rate_comparison.png")

def plot_3d_cost_surface(X, y):
    """
    Generates a 3D surface plot of the Cost Function relative to m and b
    """
    m_range = np.linspace(1, 5, 50)
    b_range = np.linspace(2, 6, 50)
    M, B = np.meshgrid(m_range, b_range)
    Z = np.zeros(M.shape)

    n = len(y)
    for i in range(len(m_range)):
        for j in range(len(b_range)):
            predictions = m_range[i] * X + b_range[j]
            Z[j, i] = (1 / (2 * n)) * np.sum((predictions - y) ** 2)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(M, B, Z, cmap='viridis', edgecolor='none', alpha=0.8)
    
    ax.set_xlabel('Weight (m)')
    ax.set_ylabel('Bias (b)')
    ax.set_zlabel('MSE Cost')
    ax.set_title('3D Cost Function Surface (Convex Geometry)')
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    
    plt.savefig('cost_function_3d.png')
    print("Saved: cost_function_3d.png")

def main():
    print("--- Vector Calculus Practical: Gradient Descent Optimization ---")
    
    # Data Generation
    X_s, y_s, X_m, y_m = generate_data()

    # --- 1. SINGLE VARIABLE MODEL ---
    print("\n[INFO] Running Single-Variable Linear Regression...")
    model_s = LinearRegressionSingle(learning_rate=0.1, iterations=500)
    model_s.fit(X_s, y_s)
    print(f"Final Parameters: m = {model_s.m:.4f}, b = {model_s.b:.4f}")
    print(f"Final Cost: {model_s.cost_history[-1]:.6f}")

    # --- 2. MULTI-VARIABLE MODEL ---
    print("\n[INFO] Running Multi-Variable Linear Regression...")
    model_m = LinearRegressionMulti(learning_rate=0.1, iterations=500)
    model_m.fit(X_m, y_m)
    print(f"Final Parameters: weights = {model_m.weights}, bias = {model_m.bias:.4f}")
    print(f"Final Cost: {model_m.cost_history[-1]:.6f}")

    # --- VISUALIZATIONS ---
    print("\n[INFO] Generating Visualizations...")
    
    # 1. Fit plot
    plot_results(X_s, y_s, model_s, "Single Variable GD")
    
    # 2. Learning Rate comparison
    plot_learning_rates(X_s, y_s)
    
    # 3. 3D Surface Plot
    plot_3d_cost_surface(X_s, y_s)
    
    # 4. Error vs Iterations (Simple)
    plt.figure(figsize=(8, 5))
    plt.plot(model_s.cost_history)
    plt.title("Error Convergence (MSE vs Iterations)")
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.grid(True)
    plt.savefig('error_iterations.png')
    print("Saved: error_iterations.png")

    print("\n[SUCCESS] Project Complete. All graphs saved to project directory.")

if __name__ == "__main__":
    main()
