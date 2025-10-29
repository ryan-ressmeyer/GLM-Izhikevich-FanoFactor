# GLM-FanoFactor: Spike Variability in GLM Models of Izhikevich Neurons

This repository investigates how Generalized Linear Models (GLMs) reproduce the spiking patterns of Izhikevich neurons, with a focus on spike variability and the Fano Factor.

## Motivation

This project was inspired by Weber & Pillow (2017), which demonstrated that GLMs can accurately capture the spiking dynamics of Izhikevich neurons. However, this analysis reveals an important limitation: **the choice of spike generation mechanism critically affects spike variability**.

## Key Finding

To reproduce the low spike variability characteristic of Izhikevich neurons, you must use a **Bernoulli approximation** (single-spike approximation) rather than a full Poisson spiking process:

- **Poisson spiking**: `spike_count ~ Poisson(rate * dt)`
  - Produces higher spike variability 
  - Allows multiple spikes per time bin

- **Bernoulli approximation**: `P(spike) = 1 - exp(-rate * dt)`
  - Produces lower spike variability (Fano Factor < 1)
  - Limits output to 0 or 1 spike per time bin
  - Better matches the deterministic nature of Izhikevich neurons

## What is the Fano Factor?

The **Fano Factor** (FF) is a measure of spike count variability defined as:

```
FF = variance / mean
```

- FF = 1: Poisson-like variability
- FF < 1: Sub-Poisson (more regular than Poisson)
- FF > 1: Super-Poisson (more variable than Poisson)

Izhikevich neurons, being deterministic models, exhibit very low spike variability across trials with identical inputs. This analysis shows that standard Poisson GLMs fail to capture this property.

## Repository Structure

- `experiments.py` - Main experimental script demonstrating the Fano Factor analysis
- `izhikevich.py` - Izhikevich neuron simulation (21 different neuron types)
- `glm.py` - GLM fitting utilities with raised cosine basis functions

## Methodology

1. **Simulate Izhikevich Neuron**: Generate spiking data from one of 21 Izhikevich neuron types
2. **Fit GLM**: Train a Poisson GLM with:
   - Stimulus filter (4 cosine basis functions)
   - Post-spike filter (4 cosine basis functions)
   - L-BFGS optimization
3. **Generate Spikes**: Simulate spiking from the fitted GLM using:
   - Bernoulli approximation
   - Full Poisson process
4. **Compare Variability**: Calculate Fano Factors across multiple trials

## Usage

```python
import torch as pt
from izhikevich import generate_izhikevich_stim, simulate_izhikevich
from experiments import sim_glm

# Simulate an Izhikevich neuron
valid_ids = [i for i in range(1, 22) if i not in [10, 17]]
I, dt = generate_izhikevich_stim(valid_ids[0])
v, u, spikes, cid = simulate_izhikevich(valid_ids[0], I, dt)

# Fit GLM (see experiments.py for complete example)
# ... [basis function generation and GLM fitting] ...

# Compare spike generation methods
Y_sim_bernoulli = sim_glm(I, glm, stim_basis, hist_basis, n_trials=10, poisson=False)
Y_sim_poisson = sim_glm(I, glm, stim_basis, hist_basis, n_trials=10, poisson=True)

# Calculate Fano Factors
bernoulli_counts = pt.sum(Y_sim_bernoulli, dim=0)
poisson_counts = pt.sum(Y_sim_poisson, dim=0)

FF_bernoulli = pt.var(bernoulli_counts) / pt.mean(bernoulli_counts)
FF_poisson = pt.var(poisson_counts) / pt.mean(poisson_counts)
```

## Key Implementation Details

### Bernoulli Approximation (Line 234 in experiments.py)

```python
# P(at least 1 spike) = 1 - P(0 spikes | Poisson)
# P(0 spikes) = exp(-rate)
Y_sim[i] = pt.bernoulli(1 - pt.exp(-r_pred))
```

This ensures only 0 or 1 spike per time bin, matching the temporal resolution of the GLM.

### Poisson Spiking (Line 230 in experiments.py)

```python
Y_sim[i] = pt.poisson(r_pred)
```

This allows multiple spikes per time bin, introducing additional variability.

## Implications

This finding suggests that:

1. **Standard Poisson GLMs may overestimate spike variability** when modeling neurons with precise, deterministic spiking
2. **The Bernoulli approximation is more appropriate** for short time bins where the probability of multiple spikes is negligible
3. **Spike generation mechanism matters** for capturing trial-to-trial variability in neural models

## Additional Notes

The code also demonstrates (lines 294-313) that recurrent Cox processes can theoretically be **underdispersed** (FF < 1) if:
- Spike history induces negative correlations between time bins
- The negative covariance is strong enough to counteract Poisson variability

This requires the post-spike filter to be sufficiently negative (inhibitory).

## Dependencies

- PyTorch
- Matplotlib
- NumPy
- tqdm

## References

- Weber, A. I., & Pillow, J. W. (2017). Capturing the dynamical repertoire of single neurons with generalized linear models. *Neural Computation*.
- Izhikevich, E. M. (2003). Simple model of spiking neurons. *IEEE Transactions on Neural Networks*.

