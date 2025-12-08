import numpy as np
from scipy.optimize import curve_fit


##### Linear function
def linear_func(x, a, b):
    # x = x + 1e-6  # numerical robustness
    return a*x+b

def fit_linear(func, x, y):
    popt, pcov = curve_fit(func, x, y, p0=(1, 0), 
                           method='trf', bounds=([0, -np.inf], [np.inf, np.inf]))
    return tuple(popt)#, error


##### main detection function
def cls_act_module(data, ngs_dict, wsizes, start_inds, detect_eps_min, detect_eps): 
    '''
    Parameters
    ----------
    data : list
        Training accuracies.
    ngs_dict : dict
        Numerical gradients with different sliding window sizes.
    wsizes : list
        List of sliding window sizes used to determine whether the training has passed the minimal gradients.
    start_inds : array
        Starting points of transition phase using different sliding window sizes.
    detect_eps_min : array
        Detected ending points of early learning phase using different sliding window sizes.
    detect_eps : array
        Detected ending points of transition phase using different sliding window sizes.

    Return
    -------
    detected correction trigger point

    '''
    check_buff = np.mean(wsizes)
    n_ep = len(data)
    
    # calculate numerical gradients
    for bi, ws in enumerate(wsizes):
        if n_ep>=ws:
            x0 = np.arange(n_ep-ws+1,n_ep+1)
            y0 = np.array(data[n_ep-ws:n_ep])
            a, b = fit_linear(linear_func, x0, y0)
            ngs_dict[ws].append(a)
            
            # 1st round of detection - detect min
            if detect_eps_min[bi]==0:     
                if min(ngs_dict[ws])<a:
                    ind = np.argmin(ngs_dict[ws])+ws
                    if n_ep-ind > check_buff:
                        detect_eps_min[bi] = ind-ws//2
                        ngs_dict[ws] = []
                        start_inds[bi] = n_ep
            # 2nd round of detection - detect max
            elif detect_eps[bi]==0:
                if max(ngs_dict[ws])>a:
                    ind = np.argmax(ngs_dict[ws])+start_inds[bi]+1
                    if n_ep-ind > check_buff:
                        detect_eps[bi] = ind-ws//2
    
    if (detect_eps>0).sum()==len(wsizes):
        # get the end of the transition stage by averaging all the detection results
        dep = int(np.mean(detect_eps))
    else:
        dep = 0
    
    return dep, ngs_dict, start_inds, detect_eps_min, detect_eps