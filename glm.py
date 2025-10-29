import torch
import numpy as np

def makeBasis_PostSpike(ihprs, dt, iht0=None):
    """
    Make nonlinearly stretched basis consisting of raised cosines.

    Args:
    ihprs (dict): Parameter dictionary with fields:
        ncols (int): Number of basis vectors
        hpeaks (list): [1st_peak, last_peak], peak locations of first and last raised cosine basis vectors
        b (float): Offset for nonlinear stretching of x axis
        absref (float, optional): Absolute refractory period
    dt (float): Grid of time points for representing basis
    iht0 (torch.Tensor, optional): Cut off time (or extend) basis so it matches this

    Returns:
    tuple: (iht, ihbas, ihbasis)
        iht (torch.Tensor): Time lattice on which basis is defined
        ihbas (torch.Tensor): Orthogonalized basis
        ihbasis (torch.Tensor): Original (non-orthogonal) basis
    """
    ncols = ihprs['ncols']
    b = ihprs['b']
    hpeaks = ihprs['hpeaks']
    absref = ihprs.get('absref', 0)

    if (hpeaks[0] + b) < 0:
        raise ValueError('b + first peak location: must be greater than 0')

    if absref >= dt:
        ncols -= 1
    elif absref > 0:
        print('Warning: Refractory period too small for time-bin sizes')

    nlin = lambda x: torch.log(x + 1e-20)
    invnl = lambda x: torch.exp(x) - 1e-20

    yrnge = nlin(torch.tensor(hpeaks) + b)
    db = (yrnge[1] - yrnge[0]) / (ncols - 1)
    ctrs = torch.arange(yrnge[0], yrnge[1] + db, db)
    mxt = invnl(yrnge[1] + 2 * db) - b
    iht = torch.arange(0, mxt + dt, dt)
    nt = len(iht)

    def ff(x, c, dc):
        return (torch.cos(torch.clamp((x - c) * np.pi / dc / 2, -np.pi, np.pi)) + 1) / 2

    ihbasis = ff(nlin(iht.unsqueeze(1) + b), ctrs.unsqueeze(0), db)

    ii = torch.where(iht <= hpeaks[0])[0]
    ihbasis[ii, 0] = 1

    if absref >= dt:
        ii = torch.where(iht < absref)[0]
        ih0 = torch.zeros(ihbasis.shape[0], 1)
        ih0[ii] = 1
        ihbasis[ii, :] = 0
        ihbasis = torch.cat([ih0, ihbasis], dim=1)

    ihbas = torch.linalg.qr(ihbasis)[0]

    if iht0 is not None:
        if (iht0[1] - iht0[0]) != dt:
            raise ValueError('iht passed in has different time binsize')

        niht = len(iht0)
        if iht[-1] > iht0[-1]:
            iht = iht0
            ihbasis = ihbasis[:niht, :]
            ihbas = ihbas[:niht, :]
        elif iht[-1] < iht0[-1]:
            nextra = niht - len(iht)
            iht = iht0
            ihbasis = torch.cat([ihbasis, torch.zeros(nextra, ncols)], dim=0)
            ihbas = torch.cat([ihbas, torch.zeros(nextra, ncols)], dim=0)

    return iht, ihbas, ihbasis


def makeBasis_StimKernel(neye=0,ncos=7,kpeaks=[.1] nkt=None):
    """
    Generates a basis consisting of raised cosines and several columns of
    identity matrix vectors for temporal structure of stimulus kernel.

    Args:
    kbasprs (dict): Parameter dictionary with fields:
        neye (int): Number of identity basis vectors at front
        ncos (int): Number of vectors that are raised cosines
        kpeaks (list): [start, end] peak positions of 1st and last vector,
            relative to start of cosine basis vectors
        b (float): Offset for nonlinear scaling
    nkt (int, optional): Number of time samples in basis

    Returns:
    tuple: (kbas, kbasis)
        kbas (torch.Tensor): Orthogonal basis
        kbasis (torch.Tensor): Standard (non-orth) basis
    """
    neye = kbasprs['neye']
    ncos = kbasprs['ncos']
    kpeaks = kbasprs['kpeaks']
    b = kbasprs['b']

    kdt = 1  # spacing of x axis must be in units of 1

    nlin = lambda x: torch.log(x + 1e-20)
    invnl = lambda x: torch.exp(x) - 1e-20

    yrnge = nlin(torch.tensor(kpeaks) + b)
    db = (yrnge[1] - yrnge[0]) / (ncos - 1)
    ctrs = torch.arange(yrnge[0], yrnge[1] + db, db)
    mxt = invnl(yrnge[1] + 2 * db) - b
    kt0 = torch.arange(0, mxt + kdt, kdt)
    nt = len(kt0)

    def ff(x, c, dc):
        return (torch.cos(torch.clamp((x - c) * np.pi / dc / 2, -np.pi, np.pi)) + 1) / 2

    kbasis0 = ff(nlin(kt0.unsqueeze(1) + b), ctrs.unsqueeze(0), db)

    nkt0 = len(kt0)
    kbasis = torch.cat([
        torch.cat([torch.eye(neye), torch.zeros(nkt0, neye)], dim=0),
        torch.cat([torch.zeros(neye, ncos), kbasis0], dim=0)
    ], dim=1)
    kbasis = torch.flip(kbasis, [0])  # flip so fine timescales are at the end
    nkt0 = kbasis.shape[0]

    if nkt is not None:
        if nkt0 < nkt:
            kbasis = torch.cat([torch.zeros(nkt - nkt0, ncos + neye), kbasis], dim=0)
        elif nkt0 > nkt:
            kbasis = kbasis[-(nkt):]

    kbasis = kbasis / torch.norm(kbasis, dim=0)
    kbas = kbasis  # In the original, kbas was orthogonalized, but here we keep it the same as kbasis

    return kbas, kbasis

def fit_glm(x, y, dt, nkt, kbasprs, ihbasprs, plot_flag=False, max_iter=1000, tol_fun=1e-12, l2_pen=0):
    """
    Fit a Poisson GLM to given data, using basis vectors to characterize the stimulus and post-spike filters.

    Args:
    x (torch.Tensor): stimulus
    y (torch.Tensor): spiking data, vector of 0s and 1s
    dt (float): time step of x and y in ms
    nkt (int): number of ms in stimulus filter
    kbasprs (dict): parameters of stimulus filter basis vectors
    ihbasprs (dict): parameters of post-spike filter basis vectors
    plot_flag (bool): whether to plot the results
    max_iter (int): maximum number of iterations for fitting
    tol_fun (float): function tolerance for fitting
    l2_pen (float): size of L2 penalty on coefficients

    Returns:
    tuple: (k, h, dc, prs, kbasis, hbasis)
    """
    refresh_rate = 1000 / dt

    # Create basis functions
    kbasis_temp = makeBasis_StimKernel(kbasprs, nkt)
    nkb = kbasis_temp.shape[1]
    lenkb = kbasis_temp.shape[0]
    kbasis = torch.zeros(int(lenkb/dt), nkb)
    for b_num in range(nkb):
        kbasis[:, b_num] = torch.interp(torch.linspace(0, lenkb-1, int(lenkb/dt)), 
                                        torch.arange(lenkb).float(), 
                                        kbasis_temp[:, b_num])

    ht, hbas, hbasis = makeBasis_PostSpike(ihbasprs, dt)
    hbasis = torch.cat([torch.zeros(1, ihbasprs['ncols']), hbasis])

    nkbasis = kbasis.shape[1]
    nhbasis = hbasis.shape[1]

    prs = torch.zeros(nkbasis + nhbasis + 1, requires_grad=True)

    xconvki = torch.zeros(y.shape[0], nkbasis)
    yconvhi = torch.zeros(y.shape[0], nhbasis)

    for knum in range(nkbasis):
        xconvki[:, knum] = torch.conv1d(x.unsqueeze(0).unsqueeze(0), 
                                        kbasis[:, knum].flip(0).unsqueeze(0).unsqueeze(0), 
                                        padding='same').squeeze()

    for hnum in range(nhbasis):
        yconvhi[:, hnum] = torch.conv1d(y.unsqueeze(0).unsqueeze(0), 
                                        hbasis[:, hnum].flip(0).unsqueeze(0).unsqueeze(0), 
                                        padding='same').squeeze()

    # Define the optimization function
    def closure():
        optimizer.zero_grad()
        loss = negloglike_glm_basis(prs, xconvki, yconvhi, y, dt, refresh_rate, l2_pen)
        loss.backward()
        return loss

    # Optimization
    optimizer = LBFGS([prs], max_iter=max_iter, tolerance_grad=tol_fun, tolerance_change=tol_fun, line_search_fn="strong_wolfe")
    
    optimizer.step(closure)

    # Calculate filters from basis functions/weights
    k = kbasis @ prs[:nkbasis]
    h = hbasis @ prs[nkbasis:-1]
    dc = prs[-1]

    if plot_flag:
        plot_results(kbasis, hbasis, k, h, dt)

    return k, h, dc, prs, kbasis, hbasis

def negloglike_glm_basis(prs, xconvki, yconvhi, y, dt, refresh_rate, l2_pen):
    """
    Calculate negative log-likelihood for GLM with basis functions.

    Args:
    prs (torch.Tensor): parameters
    xconvki (torch.Tensor): stimulus convolved with each filter basis vector
    yconvhi (torch.Tensor): response vector convolved with each filter basis vector
    y (torch.Tensor): response vector (zeros and ones)
    dt (float): time scale of y
    refresh_rate (float): refresh rate of stimulus
    l2_pen (float): L2 penalty

    Returns:
    torch.Tensor: negative log-likelihood
    """
    nkbasis = xconvki.shape[1]
    
    kprs = prs[:nkbasis]
    hprs = prs[nkbasis:-1]
    dc = prs[-1]

    xconvk_dc = xconvki @ kprs + dc
    yconvh = yconvhi @ hprs

    g = xconvk_dc + yconvh
    lamb = torch.exp(g)

    negloglike = -torch.dot(y, g) + dt * torch.sum(lamb) / refresh_rate + l2_pen * torch.dot(prs, prs)

    return negloglike

def plot_results(kbasis, hbasis, k, h, dt):
    """
    Plot the basis functions and resulting filters.

    Args:
    kbasis (torch.Tensor): basis for stimulus filter
    hbasis (torch.Tensor): basis for post-spike filter
    k (torch.Tensor): stimulus filter
    h (torch.Tensor): post-spike filter
    dt (float): time step
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    for i in range(kbasis.shape[1]):
        ax1.plot(kbasis[:, i])
    ax1.set_xlim([0, len(k)])
    ax1.set_xticks(np.arange(0, len(k), len(k)//5))
    ax1.set_xticklabels(np.round(-dt * np.arange(0, len(k), len(k)//5)[::-1]))

    ax3.plot(k)
    ax3.set_xlim([0, len(k)])
    ax3.set_xticks(np.arange(0, len(k), len(k)//5))
    ax3.set_xticklabels(np.round(-dt * np.arange(0, len(k), len(k)//5)[::-1]))
    ax3.set_xlabel('time (ms)')
    ax3.set_title('stimulus filter')

    for i in range(hbasis.shape[1]):
        ax2.plot(hbasis[:, i])
    ax2.set_xlim([0, len(h)])
    ax2.set_xticks(np.arange(0, len(h), len(h)//5))
    ax2.set_xticklabels(np.round(dt * np.arange(0, len(h), len(h)//5)))

    ax4.plot(h)
    ax4.set_xlim([0, len(h)])
    ax4.set_xticks(np.arange(0, len(h), len(h)//5))
    ax4.set_xticklabels(np.round(dt * np.arange(0, len(h), len(h)//5)))
    ax4.set_xlabel('time (ms)')
    ax4.set_title('post-spike filter')

    plt.tight_layout()
    plt.show()