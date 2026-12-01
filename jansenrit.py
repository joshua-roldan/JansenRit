import numpy as np
import networkx as nx
import itertools
import random
import pandas as pd
from plotting import plot_state_space_trajectory, plot_potential_time_series

import hydra
from pathlib import Path
import os

""" ------- Description -------- """
""" This code base is for a neural mass model (Jansen and Rit-based architecture)
    representing the motor cortex. 

    Technical stuff: Use decorator functions to make the 1) ode function and 2) integrator function with hyperparameters selected. 
    Appended is a visualization function to plot the state space trajectory.
"""

class JansenRitModel(nx.DiGraph):
    # Initialize the Jansen-Rit model.
    def __init__(self):
        # Initialize DiGraph.
        super().__init__(self)
        # Create an all-to-all connected network between the three neural populations- pyramidal cells, excitatory cells, and inhibitory cells.
        self.add_edges_from(itertools.permutations(['pyramidal', 'excitatory', 'inhibitory'], r=2))

class JansenRitNeuralPopulation():
    # Each neural population consists of two blocks: 
    # 1- Postsynaptic membrane potential (PSP) block. \\ Transforms the avg. pulse density of incoming action potentials into an avg. postsynaptic membrane potential.
    # 2- Sigmoid block. \\ Transforms avg. membrane potential of a neural population into an avg. pulse density.
    def __init__(self, max_fr, r, v0):
        # Maximum firing rate.
        self.max_fr = max_fr
        # Steepness of the sigmoid function.
        self.r = r
        # Potential at which 50% of the maximum firing rate is achieved.
        self.v0 = v0

    def set_sigmoid(self):
        self.sigm = make_sigmoid_func(self.max_fr, self.r, self.v0)



# recall: 
#def softmax(X):
#    res = []
#    for x in X:
#        exp = np.exp(x - np.max(x)) # apparently, a trick to keep the computation stable. Ie, subtracting a constant from the exponents doesnt change the value.
#        res.append(exp / exp.sum())
#    return res

# Create an instance of a sigmoid function.
def make_sigmoid_func(max_fr, r, v0):
    """:Parameters:
        max_fr : maximum firing rate. 
        r      : steepness of sigmoidal transmission.
        v0     : the PSP yeilding 50% firing rate.
    """
    def sigmoid(v):
        """:Parameters:
            v: avg. membrane potential of neural population. 
        """
        return 2*max_fr/(1+np.exp(r*(v0 - v)))
    return sigmoid


def make_integrator(T, dt):
    """
    Makes forward euler integrator.
    :Parameters:
    T: time window to integrate over.
    dt: timestep size.
    """
    # Define parameters for (fixed step-size) integration.
    num_time_steps = int(np.round(T / dt))
        
    def forward_euler(F:object, t0, x0):
        '''
        Solves the ode dx/dt = f(t,x) using the Explicit (Foward) Euler Method.

        :Parameters:
        F: Function representing the ODE // f(t,x)
        t0: Initial time.
        x0: Initial value of x at t0.

        :Output: 
        X : matrix of state vectors for each timestep.
        '''
        # Define the dimension of state sapce to be 6 = (2) * (3) \\ (DEs per PSP block ) \times ( # of neural populations)
        state_space_dim = 2 * 3 
        # Initialize foward state matrix. \\ There is a state for each time step, ie x0, x1, x2, ...
        X = np.zeros((state_space_dim, num_time_steps)) # \\ The columns are the state vectors at time t.

        # Solve IVP for forward Euler method.
        # Initialize the time step index. \\ Note that it is not necessarily t0=0. 
        n = 0 
        X[:,n] = x0 # \\ This is the initial state x0 at initial time t0 (also referred to as n =0).
        # We iterate forward by each time step.
        for t_step in np.arange(start=t0, stop=t0+ dt*(num_time_steps-1), step=dt):
            # Next state vector equals current state vector x_i+1 plus timestep \times derivative at x_i
            # X[:, t_idx+1] = (np.eye(state_space_dim) + dt*A) @ X[:, t_idx] \\ alternative formulation using matrix multiplication. "A" is the system matrix.
            X[:, n+1] = X[:, n] + dt*F(n, X[:, n])
            # Increment the time step index.
            n += 1
            #print(f"timestep: {n} / {num_time_steps} completed." if n % num_time_steps/10 == 0 else "")
        
        return X

    return forward_euler


def make_ode_func(sigm0, sigm1, sigm2, A, B, a, b, c1, c2, c3, c4, p_t):
    """
    Makes a function with hyperparams selected.

    ::hyperparameters::
    sigm0/1/2: sigmoid function for the three populations PC, EiP, IiP
    A: maximum amplitude of excitatory PSP (EPSP).
    B: maximum amplitude of inhibitory PSP (IPSP).
    a: lumped representation of the sum of the reciprocal of the time constant of passive membrande and all other spatially distributed delays in the dendritic network.
    b: ...
    c1/2/3/4: connectivity constants.
    p_t : (?) external stimuli.
    """

    def F(t_step, Y_t):
        """ 
        Evaluates the odes function given a state vector.

        ::Parameters::
        t_step : actual time t.
        Y_t : state vector at time step t.
        """

        # Decompose the state vector Y_t into its components y0, y1, ... .
        # y0, y1, y2 represent the outputs (membrane potential) of the three PSP blocks - pyramidal, EiP, IiP, respectively.
        # y3, y4, y5 represent the change of these outputs.
        y0, y1, y2, y3, y4, y5 = Y_t

        # Compute the sigmoidal outputs of each neural population.
        # x0, x1, x2 represent the inputs (firing rates) into the three PSP blocks.
        x0 = sigm0(y1 - y2)
        x1 = sigm1(c1*y0)
        x2 = sigm2(c3*y0)

        # Compute the derivatives of the state vector components.
        dy0dt = y3
        dy1dt = y4
        dy2dt = y5
        dy3dt = A*a*x0 - 2*a*y3 - a**2*y0
        dy4dt = A*a*(p_t[t_step] + c2*x1) - 2*a*y4 - a**2*y1
        dy5dt = B*b*c4*x2 - 2*b*y5 - b**2*y2

        return np.array([dy0dt, dy1dt, dy2dt, dy3dt, dy4dt, dy5dt])

    return F

@hydra.main(config_path="./configs", config_name="config.yaml")
def main(cfg):

    ''' ------------------------------- '''
    '''  Initialize Neural Populations  '''
    ''' ------------------------------- '''

    # Initiate our neural populations and assign their respective sigmoid functions.
    # Units: max_fr (s^-1), r (mV^-1), v0 (mV).
    # -Pyramidal cells.
    PC = JansenRitNeuralPopulation(max_fr=cfg.PC.max_fr, r=cfg.PC.r, v0=cfg.PC.v0)
    PC.set_sigmoid()
    # -Excitatory interneurons.
    EiP = JansenRitNeuralPopulation(max_fr=cfg.EiP.max_fr, r=cfg.EiP.r, v0=cfg.EiP.v0)
    EiP.set_sigmoid()
    # -Inhibitory interneurons.
    IiP = JansenRitNeuralPopulation(max_fr=cfg.IiP.max_fr, r=cfg.IiP.r, v0=cfg.IiP.v0)
    IiP.set_sigmoid()


    ''' ------------------------------- '''
    '''  Initialize Jansen-Rit Model    '''
    ''' ------------------------------- '''

    # Intitiate our Jansen-Rit Model.
    snn = JansenRitModel()
    state_space_dim = 6

    # Assign connectivity constants.
    # \\ Taken from Jansen & Rit (1995) paper.
    C = cfg.C
    snn['pyramidal']['excitatory']['connectivity'] = C
    snn['pyramidal']['inhibitory']['connectivity'] = 0.8*C
    snn['excitatory']['pyramidal']['connectivity'] = 0.25*C
    snn['inhibitory']['pyramidal']['connectivity'] = 0.25*C

    # Assign the max ampltitudes and (?) time delays. 
    EPSP_max_amp = cfg.EPSP.max_amplitude # mV  
    IPSP_max_amp = cfg.IPSP.max_amplitude # mV  
    EPSP_lumped_time_constant = cfg.EPSP.lumped_time_constant # s^-1 
    IPSP_lumped_time_constant = cfg.IPSP.lumped_time_constant # s^-1


    ''' ------------------------------- '''
    ''' Simulate the Neural Mass Model  '''
    ''' ------------------------------- '''

    # Assign hyperparams for integrator. \\ originally, T=20, dt = 0.0005
    T = 2  # (sec) \\ Entire time window to integrate over.
    dt = 0.0005 # (sec) size of time steps. \\ Seems like "0.00001" is lower limit for the step size to avoid numerical instability.
    num_time_steps = int(np.round(T / dt))
    # Instantiate the forward euler method.
    forward_euler = make_integrator(T, dt)
    # Formulate the ode.
    F = make_ode_func(sigm0=PC.sigm, sigm1=EiP.sigm, sigm2=IiP.sigm,
                      # max amplitudes of PSPs. 
                      A=EPSP_max_amp, B=IPSP_max_amp,
                      # lumped time constants. 
                      a=EPSP_lumped_time_constant, b=IPSP_lumped_time_constant,
                      # connectivity constants.
                      c1=snn['pyramidal']['excitatory']['connectivity'],
                      c2=snn['excitatory']['pyramidal']['connectivity'], 
                      c3=snn['pyramidal']['inhibitory']['connectivity'], 
                      c4=snn['inhibitory']['pyramidal']['connectivity'],
                      # random white noise input.
                      p_t = np.random.uniform(low=120.0, high=320.0, size=num_time_steps)
                      #p_t = np.random.normal(loc=220.0, scale=100.0, size=num_time_steps)
                      )

    # Run the forward euler method and return state space trajectory.
    t0 = 0 # initial time.
    Y_0 = np.zeros(state_space_dim,) # initial state vector.
    Y = forward_euler(F, t0, x0=Y_0)
    time_series = pd.DataFrame(Y, index=['PC', 'EiP', 'IiP', 'PC_dx', 'EiP_dx', 'IiP_dx'])
    if not Path(cfg.paths.log_dir).exists():
        Path(cfg.paths.log_dir).mkdir(parents=True, exist_ok=True)  
    time_series.to_csv(cfg.paths.log_dir + '/time_series.csv', index=True)


    ''' ------------------------------- '''
    ''' Plotting State Space Trajectory '''
    ''' ------------------------------- '''

    # Plot the state space trajectory.
    # To make stuff easier, define again variables.
    num_time_steps = int(np.round(T / dt))
    t = np.arange(start=t0, stop=t0+ dt*(num_time_steps), step=dt)
    # Plot the state space trajectory.
    #plot_state_space_trajectory(t[1_000:], Y[:,1_000:])
    plot_potential_time_series(t[1_000:], Y[:,1_000:], C=cfg.C)


if __name__ == "__main__":
    # config_path is relative to the location of your Python script
    with hydra.initialize(version_base=None, config_path="./configs"):
        cfg = hydra.compose(config_name="config.yaml")
    
    for C in [68, 128, 135, 270, 675, 1350]:
        #print(f"Running simulation with connectivity constant C = {C}")
        cfg.C = C
        cfg.paths.log_dir = "./runs/C_" + str(C)
        main(cfg)
