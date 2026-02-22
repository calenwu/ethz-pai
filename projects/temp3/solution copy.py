"""Solution."""
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import fmin_l_bfgs_b
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, DotProduct, ConstantKernel

# import additional ...


# global variables
DOMAIN = np.array([[0, 10]])  # restrict \theta in [0, 10]
SAFETY_THRESHOLD = 4  # threshold, upper bound of SA

# TODO: implement a self-contained solution in the BO_algo class.
# NOTE: main() is not called by the checker.


class BO_algo():
    def __init__(self):
        """Initializes the algorithm with a parameter configuration."""
        # TODO: Define all relevant class members for your BO algorithm here.
        self.NOISE_STD_F = 0.15  # Standard deviation of noise for f
        self.NOISE_STD_V = 0.0001  # Standard deviation of noise for v

        self.kernel_f = 1.0 * Matern(length_scale=5, nu=2.5)
        # self.kernel_f = 0.5 * RBF(length_scale=10, length_scale_bounds=(1e-10, 1e2))
        self.gp_f = GaussianProcessRegressor(kernel=self.kernel_f, alpha=1, n_restarts_optimizer=15)
        # self.kernel_v = 0.5 * RBF(length_scale=10)
        self.kernel_v = 1 * DotProduct() * Matern(length_scale=5, nu=2.5) + ConstantKernel(0) 
        # self.kernel_v = DotProduct() * np.sqrt(2) * RBF(length_scale=10, length_scale_bounds=(1e-10, 1e2))
        self.gp_v = GaussianProcessRegressor(kernel=self.kernel_v, alpha=1, n_restarts_optimizer=15)

        self.x = []  # List to store feature values
        self.y_f = []  # List to store logP values
        self.y_v = []  # List to store SA values

    def next_recommendation(self):
        """
        Recommend the next input to sample.

        Returns
        -------
        recommendation: float
            the next point to evaluate
        """
        # TODO: Implement the function which recommends the next point to query
        # using functions f and v.
        # In implementing this function, you may use
        # optimize_acquisition_function() defined below.

        # if self.x:
        #     sa_value, sa_std = self.gp_v.predict(np.atleast_2d(np.array([self.x[0]])), return_std=True)
        #     print(self.x[0])
        #     print(sa_value)
        #     return self.x[0] + 0.01
        # else:
        #     print(x_opt)
        # x_opt = self.optimize_acquisition_function()
        # x_opt_init = x_opt
        # safe_zone = 2
        # sa_value, sa_std = self.gp_v.predict(np.atleast_2d(np.array([x_opt])), return_std=True)
        # sa_value += 4
        # step_size = 0.01
        # counter = 0
        # while sa_value + safe_zone * sa_std >= SAFETY_THRESHOLD:
        #     # Adjust x to the right
        #     if x_opt + step_size <= DOMAIN[0, 1]:
        #         x_opt += step_size
        #     # If right adjustment hits the boundary, try left adjustment
        #     elif x_opt - step_size >= DOMAIN[0, 0]:
        #         x_opt -= step_size
        #     # If both adjustments hit the boundaries, break the loop
        #     elif counter == 200:
        #         x_opt = x_opt_init
        #         safe_zone = safe_zone - 0.1
        #     sa_value, sa_std = self.gp_v.predict(np.atleast_2d(np.array([x_opt])), return_std=True)
        # # print(sa_value)
        # return x_opt
        x_opt = self.optimize_acquisition_function()
        x_opt_init = x_opt
        safe_zone = 2
        step_size = 0.01
        counter = 0
        sa_value_l, sa_std_l = self.gp_v.predict(np.atleast_2d(np.array([x_opt])), return_std=True)
        sa_value_r, sa_std_r = self.gp_v.predict(np.atleast_2d(np.array([x_opt])), return_std=True)
        while True:
            # Adjust x to the right
            if x_opt + step_size * counter <= DOMAIN[0, 1]:
                sa_value_r, sa_std_r = self.gp_v.predict(np.atleast_2d(np.array([x_opt + step_size * counter])), return_std=True)
                if sa_value_r + 4 + safe_zone * sa_std_r >= SAFETY_THRESHOLD:
                    print(counter)
                    return x_opt + step_size * counter
            # If right adjustment hits the boundary, try left adjustment

            if x_opt - step_size * counter >= DOMAIN[0, 0]:
                sa_value_l, sa_std_l = self.gp_v.predict(np.atleast_2d(np.array([x_opt - step_size * counter])), return_std=True)
                if sa_value_l + 4 + safe_zone * sa_std_l >= SAFETY_THRESHOLD:
                    print(counter)
                    return x_opt - step_size * counter
            # If both adjustments hit the boundaries, break the loop
            if counter % 200 == 0:
                sa_value_r, sa_std_r = self.gp_v.predict(np.atleast_2d(np.array([x_opt_init])), return_std=True)
                sa_value_l, sa_std_l = self.gp_v.predict(np.atleast_2d(np.array([x_opt_init])), return_std=True)
                safe_zone = safe_zone - 0.1
            if (safe_zone < 0):
                break
            counter += 1
        # print(sa_value)
        print(counter)
        return x_opt

    def optimize_acquisition_function(self):
        """Optimizes the acquisition function defined below (DO NOT MODIFY).

        Returns
        -------
        x_opt: float
            the point that maximizes the acquisition function, where
            x_opt in range of DOMAIN
        """

        def objective(x):
            return -self.acquisition_function(x)

        f_values = []
        x_values = []

        # Restarts the optimization 20 times and pick best solution
        for _ in range(20):
            x0 = DOMAIN[:, 0] + (DOMAIN[:, 1] - DOMAIN[:, 0]) * \
                 np.random.rand(DOMAIN.shape[0])
            result = fmin_l_bfgs_b(objective, x0=x0, bounds=DOMAIN,
                                   approx_grad=True)
            x_values.append(np.clip(result[0], *DOMAIN[0]))
            f_values.append(-result[1])

        ind = np.argmax(f_values)
        x_opt = x_values[ind].item()

        return x_opt

    def acquisition_function(self, x: np.ndarray):
        """Compute the acquisition function for x.

        Parameters
        ----------
        x: np.ndarray
            x in domain of f, has shape (N, 1)

        Returns
        ------
        af_value: np.ndarray
            shape (N, 1)
            Value of the acquisition function at x
        """
        x = np.atleast_2d(x)
        # TODO: Implement the acquisition function you want to optimize.
        if np.isnan(x[0, 0]):
            x = np.array([0])
            x = np.atleast_2d(x)
        mu_f = self.gp_f.predict(x, return_std=False)
        mu_v = self.gp_v.predict(x, return_std=False)

        lagrangian_obj = mu_f - 1000 * np.max(mu_v, 0)
        # if mu_v >= SAFETY_THRESHOLD: 
        #     lagrangian_obj = mu_f - 500 * mu_v
        # else:
        #     lagrangian_obj = mu_f
        return lagrangian_obj

    def add_data_point(self, x: float, f: float, v: float):
        """
        Add data points to the model.

        Parameters
        ----------
        x: float
            structural features
        f: float
            logP obj func
        v: float
            SA constraint func
        """
        # TODO: Add the observed data {x, f, v} to your model.
        # print('x:', x)
        # print('f:', f)
        # print('v:', v)
        noise_f = np.random.normal(0, self.NOISE_STD_F)
        noise_v = np.random.normal(0, self.NOISE_STD_V)
        if isinstance(x, float):
            x = np.array([x])
        self.x.append(x)
        self.y_f.append(f + noise_f)
        self.y_v.append(v - 4 + noise_v)
        self.gp_f.fit(self.x, self.y_f)
        self.gp_v.fit(self.x, self.y_v)

    def get_solution(self):
        """
        Return x_opt that is believed to be the maximizer of f.

        Returns
        -------
        solution: float
            the optimal solution of the problem
        """
        # TODO: Return your predicted safe optimum of f.
        X_array = np.array(self.x)
        Y_logP_array = np.array(self.y_f)
        Y_SA_array = np.array(self.y_v)

        # Filter points that satisfy the SA constraint
        safe_points = X_array[Y_SA_array < SAFETY_THRESHOLD]

        # Find the point with the highest logP among the safe points
        if len(safe_points) > 0:
            safe_logP_values = Y_logP_array[Y_SA_array < SAFETY_THRESHOLD]
            index_best = np.argmax(safe_logP_values)
            solution = safe_points[index_best]
        else:
            # Handle the case where no points satisfy the constraint
            solution = None  # or some default value or behavior
        return solution

    def plot(self, plot_recommendation: bool = True):
        """Plot objective and constraint posterior for debugging (OPTIONAL).

        Parameters
        ----------
        plot_recommendation: bool
            Plots the recommended point if True.
        """
        pass
        # X_plot = np.linspace(DOMAIN[0, 0], DOMAIN[0, 1], 100).reshape(-1, 1)

        # # Predict using the GP models
        # Y_logP_mean, Y_logP_std = self.gp_logP.predict(X_plot, return_std=True)
        # Y_SA_mean, Y_SA_std = self.gp_SA.predict(X_plot, return_std=True)

        # # Plotting
        # plt.figure(figsize=(12, 6))

        # # Plotting logP
        # plt.subplot(1, 2, 1)
        # plt.plot(X_plot, Y_logP_mean, label='logP (mean)')
        # plt.fill_between(X_plot.ravel(), 
        #                  Y_logP_mean - 1.96 * Y_logP_std, 
        #                  Y_logP_mean + 1.96 * Y_logP_std, 
        #                  alpha=0.2)
        # plt.title('Objective Function (logP)')
        # plt.xlabel('x')
        # plt.ylabel('logP')
        # plt.legend()

        # # Plotting SA
        # plt.subplot(1, 2, 2)
        # plt.plot(X_plot, Y_SA_mean, label='SA (mean)', color='orange')
        # plt.fill_between(X_plot.ravel(), 
        #                  Y_SA_mean - 1.96 * Y_SA_std, 
        #                  Y_SA_mean + 1.96 * Y_SA_std, 
        #                  alpha=0.2, color='orange')
        # plt.axhline(y=SAFETY_THRESHOLD, color='r', linestyle='--', label='SA Threshold')
        # plt.title('Constraint Function (SA)')
        # plt.xlabel('x')
        # plt.ylabel('SA')
        # plt.legend()

        # # Highlight recommendations
        # if plot_recommendation:
        #     # Assuming you have a list of recommended points stored somewhere
        #     for x in self.recommendations:
        #         plt.subplot(1, 2, 1)
        #         plt.scatter(x, f(x), marker='*', s=100, color='black')  # For logP
        #         plt.subplot(1, 2, 2)
        #         plt.scatter(x, v(x), marker='*', s=100, color='black')  # For SA

        # plt.tight_layout()
        # plt.show()


# ---
# TOY PROBLEM. To check your code works as expected (ignored by checker).
# ---

def check_in_domain(x: float):
    """Validate input"""
    x = np.atleast_2d(x)
    return np.all(x >= DOMAIN[None, :, 0]) and np.all(x <= DOMAIN[None, :, 1])


def f(x: float):
    """Dummy logP objective"""
    mid_point = DOMAIN[:, 0] + 0.5 * (DOMAIN[:, 1] - DOMAIN[:, 0])
    return - np.linalg.norm(x - mid_point, 2)


def v(x: float):
    """Dummy SA"""
    return 2.0


def get_initial_safe_point():
    """Return initial safe point"""
    x_domain = np.linspace(*DOMAIN[0], 4000)[:, None]
    c_val = np.vectorize(v)(x_domain)
    x_valid = x_domain[c_val < SAFETY_THRESHOLD]
    np.random.seed(0)
    np.random.shuffle(x_valid)
    x_init = x_valid[0]

    return x_init


def main():
    """FOR ILLUSTRATION / TESTING ONLY (NOT CALLED BY CHECKER)."""
    # Init problem
    agent = BO_algo()

    # Add initial safe point
    x_init = get_initial_safe_point()
    obj_val = f(x_init)
    cost_val = v(x_init)
    agent.add_data_point(x_init, obj_val, cost_val)

    # Loop until budget is exhausted
    for j in range(20):
        # Get next recommendation
        x = agent.next_recommendation()

        # Check for valid shape
        assert x.shape == (1, DOMAIN.shape[0]), \
            f"The function next recommendation must return a numpy array of " \
            f"shape (1, {DOMAIN.shape[0]})"

        # Obtain objective and constraint observation
        obj_val = f(x) + np.randn()
        cost_val = v(x) + np.randn()
        agent.add_data_point(x, obj_val, cost_val)

    # Validate solution
    solution = agent.get_solution()
    assert check_in_domain(solution), \
        f'The function get solution must return a point within the' \
        f'DOMAIN, {solution} returned instead'

    # Compute regret
    regret = (0 - f(solution))

    print(f'Optimal value: 0\nProposed solution {solution}\nSolution value '
          f'{f(solution)}\nRegret {regret}\nUnsafe-evals TODO\n')


if __name__ == "__main__":
    main()
