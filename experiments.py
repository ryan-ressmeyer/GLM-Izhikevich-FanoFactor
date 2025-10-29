# https://github.com/aiweber/GLM_and_Izhikevich/tree/master
# https://github.com/rfeinman/pytorch-minimize
#%%
import torch as pt
import torch.nn.functional as F
from torch import nn
import matplotlib.pyplot as plt
from izhikevich import generate_izhikevich_stim, simulate_izhikevich
from tqdm import tqdm
valid_ids = [i for i in range(1, 22) if i not in [10, 17]]
idx = 0

I, dt = generate_izhikevich_stim(valid_ids[idx])
t = pt.arange(0, len(I) * dt, dt)
v, u, spikes, cid = simulate_izhikevich(valid_ids[idx], I, dt)
t_spikes = t[spikes>.5]

#%%
fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
axs[0].plot(t, I)
axs[0].set_ylabel('Current (I)')
axs[0].set_xlabel('Time (ms)')
axs[1].plot(t, v)
for t_spike in t_spikes:
    axs[1].plot([t_spike, t_spike], [40, 50], color='k', linestyle='-')
axs[1].set_ylim([-80, 60])
axs[1].set_ylabel('Membrane potential (v)')
axs[1].set_xlabel('Time (ms)')
axs[1].set_xlim([0, 1500])

# %%

max_lag = 100 # number of milliseconds to include in stimulus filter
stim_n_cos = 4 # number of cosine basis functions
stim_peaks = [0, 40] # peaks of cosine basis functions
stim_b = 10 # nonlinar spacing (larger = more linear)

hist_n_cos = 4 # number of cosine basis functions
hist_peaks = [0, 40] # peaks of cosine basis functions
hist_b = 10 # nonlinar spacing (larger = more linear)

def gen_cos_basis(t_max, dt, n_cos, peaks, b, skew_left=True, normalize=True, refractory_basis=None):

    t = pt.arange(0, t_max, dt)

    nl = lambda x: pt.log(x + 1e-20)

    nl_range = nl(pt.tensor(peaks) + b)
    cos_ctrs = pt.linspace(nl_range[0], nl_range[1], n_cos)
    db_step = cos_ctrs[1] - cos_ctrs[0]

    def basis_func(x, center, width):
        return (pt.cos(pt.clamp((x - center) * pt.pi / width / 2, -pt.pi, pt.pi)) + 1) / 2

    basis = pt.stack([
                basis_func(nl(t+b), center, db_step) for center in cos_ctrs
            ], dim=1)
    
    if refractory_basis is not None and refractory_basis > 0:
        n_ref_bins = int(refractory_basis // dt + 1)
        basis = pt.roll(basis, n_ref_bins, dims=0)
        basis[:n_ref_bins,:] = 0

        ref_basis = pt.zeros(len(t), 1)
        ref_basis[:n_ref_bins] = 1
        basis = pt.concat([basis, ref_basis], dim=1)

    if normalize:
        basis = basis / pt.sum(basis, dim=0)

    if skew_left:
        basis = pt.flip(basis, dims=[0])

    return basis

stim_basis = gen_cos_basis(max_lag, dt, stim_n_cos, stim_peaks, stim_b, True, True)
hist_basis = gen_cos_basis(max_lag, dt, hist_n_cos, hist_peaks, hist_b, True, False, None)
hist_basis[-1,:] = 0

fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
axs[0].plot(stim_basis)
axs[0].set_title('Stimulus basis functions')
axs[1].plot(hist_basis)
axs[1].set_title('Post-spike basis functions')
plt.show()

# %% Generate design matrix

def gen_design_matrix(I, spikes, stim_basis, hist_basis):
    n_t = len(I)
    
    n_basis_t = max(stim_basis.shape[0], hist_basis.shape[0])

    n_stim_basis = stim_basis.shape[1] 
    n_hist_basis = hist_basis.shape[1]
    n_basis = n_stim_basis + n_hist_basis

    X = pt.zeros(n_t-n_basis_t+1, n_basis)
    Y = spikes[n_basis_t-1:]
    if Y.ndim == 1:
        Y = Y.unsqueeze(1)

    for i in range(n_t-n_basis_t+1):
        X[i, :n_stim_basis] = pt.matmul(stim_basis.T, I[i:i+n_basis_t])
        X[i, n_stim_basis:] = pt.matmul(hist_basis.T, spikes[i:i+n_basis_t])
    
    return X, Y

X, Y = gen_design_matrix(I, spikes, stim_basis, hist_basis)

print(f'Design matrix shape: {X.shape}')
print(f'Spike train shape: {Y.shape}')

# %%

class GLM(nn.Module):
    def __init__(self, n_basis):
        super(GLM, self).__init__()
        self.fc = nn.Linear(n_basis, 1)
        self.fc.weight.data[:] = 0
        self.bias = nn.Parameter(pt.zeros(1), requires_grad=False)
        # self.nl = lambda x: pt.exp(x)
        self.nl = nn.Softplus()

    def forward(self, x):
        return self.nl(self.fc(x) + self.bias)


glm = GLM(X.shape[1])
r_pred = glm(X)

loss = F.poisson_nll_loss(r_pred, Y, log_input=False, reduction='none')
loss = loss.mean()
print(f'Initialization loss: {loss.item()}')

#%% Train GLM with LBFGS

optimizer = pt.optim.LBFGS(glm.parameters(), lr=.5)
n_epochs = 100

def closure():
    optimizer.zero_grad()
    r_pred = glm(X)
    loss = F.poisson_nll_loss(r_pred, Y, log_input=False)
    loss.backward()
    return loss

for epoch in range(n_epochs):
    optimizer.step(closure)

    if epoch % 10 == 0:
        print(f'Epoch {epoch} loss: {closure().item()}')


stim_weights = glm.fc.weight.data[:,:stim_n_cos]
hist_weights = glm.fc.weight.data[:,stim_n_cos:]

stim_filt = pt.matmul(stim_basis, stim_weights.T).squeeze()
hist_filt = pt.matmul(hist_basis, hist_weights.T).squeeze()

#%%
fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
axs[0].plot(stim_filt)
axs[0].set_title(f'Stimulus filter - sum {stim_filt.sum()}')
axs[1].plot(hist_filt)
axs[1].set_title(f'Post-spike filter - sum {hist_filt.sum()}')
plt.show()

#%%

X_stim = X[:,:stim_n_cos]
X_hist = X[:,stim_n_cos:]
with pt.no_grad():
    r_pred = glm(X)
    gen_stim = glm.fc(pt.concat([X_stim, pt.zeros(len(X_stim), hist_n_cos)], dim=1)) + glm.bias
    gen_hist = glm.fc(pt.concat([pt.zeros(len(X_hist), stim_n_cos), X_hist], dim=1))


t_glm = pt.arange(0, len(Y)) * dt

fig, axs = plt.subplots(4, 1, figsize=(8, 12), sharex=True)
axs[0].plot(t_glm, I[-len(Y):])
axs[0].set_xlim([0, 1200])
axs[0].set_ylabel('Current (I)')
axs[0].set_title('Stimulus')
axs[1].plot(t_glm, Y)
axs[1].set_title('Actual spikes')
axs[1].set_ylabel('Spikes')
axs[2].plot(t_glm, r_pred)
axs[2].set_title('Predicted spikes')
axs[2].set_ylabel('Spikes')
axs[3].plot(t_glm, gen_stim, label='Stimulus')
axs[3].plot(t_glm, gen_hist, label='Post-spike')
axs[3].set_ylabel('Signal')
axs[3].set_title('Generator Signal Contributions')
axs[3].legend()
axs[3].set_xlabel('Time (ms)')
plt.show()

# %%

# generate spikes using bernoulli approximation and actual poisson

n_trials = 10
y_gen = pt.zeros(len(Y), n_trials)


def sim_glm(I, glm, stim_basis, hist_basis, n_trials, poisson = True, debug=0):
    n_t = len(I)
    
    n_basis_t = max(stim_basis.shape[0], hist_basis.shape[0])

    n_stim_basis = stim_basis.shape[1] 
    n_hist_basis = hist_basis.shape[1]
    n_basis = n_stim_basis + n_hist_basis
    
    X = pt.zeros(n_t-n_basis_t+1, n_basis, n_trials)

    Y_sim = pt.zeros(n_t, n_trials)

    with pt.no_grad():
        if debug:
            pbar = tqdm(total=n_trials * (n_t-n_basis_t+1))
        for iT in range(n_trials):
            for i in range(n_t-n_basis_t+1):
                X[i, :n_stim_basis,iT] = pt.matmul(stim_basis.T, I[i:i+n_basis_t])
                X[i, n_stim_basis:,iT] = pt.matmul(hist_basis.T, Y_sim[i:i+n_basis_t,iT])
                r_pred = glm(X[[i],:,iT])
                if poisson:
                    Y_sim[i+n_basis_t-1,iT] = pt.poisson(r_pred)
                else:
                    # Bernoulli approximation
                    # P(spike) = 1 - P(no spike) = 1 - P(0 spikes | rate, poisson) = 1 - exp(-rate)
                    Y_sim[i+n_basis_t-1,iT] = pt.bernoulli(1 - pt.exp(-r_pred))
                if debug:
                    pbar.update(1)
        if debug:
            pbar.close()
            
    return Y_sim

Y_sim_bernoulli = sim_glm(I, glm, stim_basis, hist_basis, n_trials, False, 1)
Y_sim_poisson = sim_glm(I, glm, stim_basis, hist_basis, n_trials, True, 1)

#%%
bernoulli_counts = pt.sum(Y_sim_bernoulli, dim=0)
bernoulli_mean = pt.mean(bernoulli_counts)
bernoulli_var = pt.var(bernoulli_counts)
bernoulli_FF = bernoulli_var / bernoulli_mean
poisson_counts = pt.sum(Y_sim_poisson, dim=0)
poisson_mean = pt.mean(poisson_counts)
poisson_var = pt.var(poisson_counts)
poisson_FF = poisson_var / poisson_mean

print(f'Bernoulli: mean {bernoulli_mean}, var {bernoulli_var}, FF {bernoulli_FF}')
print(f'Poisson: mean {poisson_mean}, var {poisson_var}, FF {poisson_FF}')
# %%
# generate spikes using bernoulli approximation and actual poisson
fig, axs = plt.subplots(3, 1, figsize=(8, 12), sharex=True)

for t_spike in t_spikes:
    axs[0].plot([t_spike, t_spike], [40, 50], color='r', linestyle='-')

for iT in range(n_trials):
    t_spikes_sim = t[Y_sim_bernoulli[:,iT]>.5]
    for t_spike in t_spikes_sim:
        axs[0].plot([t_spike, t_spike], [20 - 15*iT, 30 - 15*iT], color='k', linestyle='-')

lines = [
    axs[0].plot([], [], color='r', linestyle='-', label='Actual spikes')[0],
    axs[0].plot([], [], color='k', linestyle='-', label='Simulated spikes')[0]
]
axs[0].legend(handles=lines)
axs[0].set_xlim([0, 1200])
axs[0].set_ylabel('Trials')
axs[0].set_title(f'Bernoulli approximation - FF: {bernoulli_FF.item()}')

for t_spike in t_spikes:
    axs[1].plot([t_spike, t_spike], [40, 50], color='r', linestyle='-')

for iT in range(n_trials):
    t_spikes_sim = t[Y_sim_poisson[:,iT]>.5]
    for t_spike in t_spikes_sim:
        axs[1].plot([t_spike, t_spike], [20 - 15*iT, 30 - 15*iT], color='k', linestyle='-')

axs[1].set_title(f'Poisson raster - FF: {poisson_FF.item():.1f}')
axs[1].grid()

axs[2].plot(t, Y_sim_poisson[:,0])
axs[2].set_ylim([-1, 20])
axs[2].set_title('Poisson spike count')
axs[2].grid()

#%%
# Can recurrent cox processes be underdispersed? Yes!
# For this to be true, the covariance between bins
# would have to be negative and of sufficient amplitude
# to counteract the overdispersion from the stochastic
# poisson rate. Since rates are positive, the relation
# between spikes and subsequent rates must be negative

s1 = pt.poisson(pt.ones(10000))

s2 = pt.poisson((pt.ones(10000)*5 - s1).clip(0))

s12 = s1+s2

cov = pt.cov(pt.stack([s1,s2],dim=0))[1,0]

print(f's1: mean {s1.mean()}, var {s1.var()}, FF {s1.var() / s1.mean()}')
print(f's2: mean {s2.mean()}, var {s2.var()}, FF {s2.var() / s2.mean()}')
print(f'covariance: {cov}, s2 overdispersion: {s2.var() - s2.mean()}')
print(f's1 + s2: mean {s12.mean()}, var {s12.var()}, FF {s12.var() / s12.mean()}')
# %%
