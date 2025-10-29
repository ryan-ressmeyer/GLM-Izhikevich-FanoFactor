
import torch
import matplotlib.pyplot as plt
import os

def generate_izhikevich_stim(cell_type, T=10000):
    """
    Generate a stimulus appropriate to the specified type of Izhikevich neuron.
    
    Args:
    cell_type (int): Type of Izhikevich neuron (1-21, excluding 10 and 17)
    T (float): Max time of stimulus, in ms (default: 10000)
    
    Returns:
    tuple: (I, dt) where I is the stimulus (current input) and dt is the time step in ms
    """
    
    # Check for unavailable behaviors
    if cell_type in [10, 17]:
        print("This is a subthreshold behavior, which can't be captured by a GLM. No example stimulus has been designed for this cell type.")
        return None, None

    # Parameters for each cell type
    pars = [
        [14, 0.1],    # 1. tonic spiking
        [0.5, 0.1],   # 2. phasic spiking
        [10, 0.1],    # 3. tonic bursting
        [0.6, 0.1],   # 4. phasic bursting
        [10, 0.1],    # 5. mixed mode
        [20, 0.1],    # 6. spike frequency adaptation
        [25, 0.1],    # 7. Class 1
        [0.5, 0.1],   # 8. Class 2
        [3.49, 0.1],  # 9. spike latency
        [0, 1],       # 10. subthreshold oscillations
        [0.3, 0.5],   # 11. resonator
        [27.4, 0.5],  # 12. integrator
        [-5, 0.1],    # 13. rebound spike
        [-5, 0.1],    # 14. rebound burst
        [2.3, 1],     # 15. threshold variability
        [26.1, 0.05], # 16. bistability
        [0, 0.1],     # 17. depolarizing after-potential
        [20, 0.1],    # 18. accomodation
        [70, 0.1],    # 19. inhibition-induced spiking
        [70, 0.1],    # 20. inhibition-induced bursting
        [26.1, 0.05]  # 21. bistability 2
    ]

    I_val, dt = pars[cell_type - 1]
    t = torch.arange(dt, T + dt, dt)
    I = torch.zeros(len(t))

    step_length = 500  # in units of ms
    n_steps_up = int(T / step_length / 2)

    if cell_type in [1, 2, 3, 4, 5, 6, 10, 19, 20]:
        if cell_type in [19, 20]:
            I = 80 * torch.ones_like(I)
        for i in range(n_steps_up):
            idx = (t > (step_length + step_length * 2 * i)) & (t < (step_length * 2 * (i + 1) + 1))
            I[idx] = I_val

    elif cell_type in [7, 8]:
        step_sizes = torch.arange(15, 31) if cell_type == 7 else torch.arange(0.1, 0.725, 0.025)
        for i, step_size in enumerate(step_sizes):
            idx = (t > (step_length + step_length * 2 * i)) & (t < (step_length * 2 * (i + 1) + 1))
            I[idx] = step_size

    # ... (similar logic for other cell types)

    return I, dt

def simulate_izhikevich(cell_type, I, dt, jitter=0):
    """
    Simulate an Izhikevich neuron of a specified type.
    
    Args:
    cell_type (int): Type of Izhikevich neuron (1-21, excluding 10 and 17)
    I (torch.Tensor): Stimulus (current input)
    dt (float): Time step, in ms
    jitter (float): Jitter to add to spike times, in ms (default: 0)
    plot_flag (bool): Whether to plot the results (default: True)
    save_flag (bool): Whether to save the results (default: True)
    fid (str): Root directory for saving data (default: current directory)
    
    Returns:
    tuple: (v, u, spikes, cid) where v is voltage, u is recovery variable,
           spikes is a binary tensor of spike times, and cid is the cell type identifier
    """
    
    # Parameters for each cell type
    pars = torch.tensor([
        [0.02, 0.2, -65, 6],      # 1. tonic spiking
        [0.02, 0.25, -65, 6],     # 2. phasic spiking
        [0.02, 0.2, -50, 2],      # 3. tonic bursting
        [0.02, 0.25, -55, 0.05],  # 4. phasic bursting
        [0.02, 0.2, -55, 4],      # 5. mixed mode
        [0.01, 0.2, -65, 5],      # 6. spike frequency adaptation
        [0.02, -0.1, -55, 6],     # 7. Class 1
        [0.2, 0.26, -65, 0],      # 8. Class 2
        [0.02, 0.2, -65, 6],      # 9. spike latency
        [0.05, 0.26, -60, 0],     # 10. subthreshold oscillations
        [0.1, 0.26, -60, -1],     # 11. resonator
        [0.02, -0.1, -55, 6],     # 12. integrator
        [0.03, 0.25, -60, 4],     # 13. rebound spike
        [0.03, 0.25, -52, 0],     # 14. rebound burst
        [0.03, 0.25, -60, 4],     # 15. threshold variability
        [1, 1.5, -60, 0],         # 16. bistability
        [1, 0.2, -60, -21],       # 17. depolarizing after-potential
        [0.02, 1, -55, 4],        # 18. accomodation
        [-0.02, -1, -60, 8],      # 19. inhibition-induced spiking
        [-0.026, -1, -45, 0],     # 20. inhibition-induced bursting
        [1, 1.5, -60, 0]          # 21. bistability 2
    ])

    cids = ['RS', 'PS', 'TB', 'PB', 'MM', 'FA', 'E1', 'E2', 'SL', 'SO', 'R', 'I', 'ES', 'EB', 'TV', 'B', 'DA', 'A', 'IS', 'IB', 'B2']

    a, b, c, d = pars[cell_type - 1]
    cid = cids[cell_type - 1]

    T = len(I) * dt
    t = torch.arange(dt, T + dt, dt)

    threshold = 30
    v = torch.zeros_like(I)
    u = torch.zeros_like(I)
    spikes = torch.zeros_like(I)

    # Initialize v and u
    if cell_type in [16, 21]:
        v[0], u[0] = -54, -77
    elif cell_type == 12:
        v[0], u[0] = -90, 0
    elif cell_type in [19, 20]:
        v[0], u[0] = -100, 80
    else:
        v[0], u[0] = -70, -14

    # Simulate the model
    for tt in range(len(I) - 1):
        dv = 0.04 * v[tt]**2 + 5 * v[tt] + 140 - u[tt] + I[tt]
        v[tt + 1] = v[tt] + dv * dt

        du = a * (b * v[tt + 1] - u[tt])
        u[tt + 1] = u[tt] + du * dt

        if v[tt + 1] > threshold:
            v[tt] = threshold
            v[tt + 1] = c
            u[tt + 1] += d
            spikes[tt + 1] = 1

    # Add jitter to spike times if requested
    if jitter > 0:
        spike_idx = torch.where(spikes == 1)[0]
        jitters = torch.round((torch.rand(len(spike_idx)) - 0.5) * 2 * jitter / dt).long()
        new_spike_idx = spike_idx + jitters
        spikes = torch.zeros_like(spikes)
        spikes[new_spike_idx] = 1

    return v, u, spikes, cid