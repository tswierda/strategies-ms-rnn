import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
from scipy import optimize

import psychometric as psy

IDENTIFIER = f'full_dataset'

def chron_analysis(data_path, th, frequencies,average_modalities=False):
    # load test trials and network response
    net_out = np.load(os.path.join(data_path, 'test_output.npy'))
    with open(os.path.join(data_path, 'test_trials.pkl'), 'rb') as f:
        trials = pickle.load(f)
    
    # difference between response of output neurons
    out_diff = net_out[:, trials['phases']['stimulus'], 1] - net_out[:, trials['phases']['stimulus'], 0]

    # time step when network made the decision
    th = 0.2 #decision threshold
    decision_time = np.argmax(np.abs(out_diff) > th, axis=1)

    # discard trials where decision step is 0. A decision step of 0 means network made a choice before any stimulus is
    # presented
    analysed_trials = np.nonzero(decision_time != 0)[0]
    # predicted choice
    choice = (out_diff[analysed_trials, decision_time[analysed_trials]] > 0).astype(np.int_)
    
    correct_trials = np.nonzero(choice == trials['choice'][analysed_trials])[0]
    correct_trials = analysed_trials[correct_trials]

    # condition-wise analysis
    modality = ['v', 'a', 'va']
    chron_results = {}
    for m in modality:
        for f in frequencies:
            # trials associated with this condition
            cond_trials = np.nonzero(np.logical_and(trials['modality'][correct_trials] == m,
                                                    trials['freq'][correct_trials] == f))[0]
            if cond_trials.size != 0:
                cond_trials = correct_trials[cond_trials]
                cond_decision_time = decision_time[cond_trials]

                cond_rt_key = m + '-' + str(f)
                chron_results[cond_rt_key] = {}
                chron_results[cond_rt_key]['modality'] = m
                chron_results[cond_rt_key]['freq'] = f
                chron_results[cond_rt_key]['rt'] = cond_decision_time
                chron_results[cond_rt_key]['avg_rt'] = np.mean(cond_decision_time)

    # compute mean response time across modalities
    mean_rt = {}
    reaction_times = 0
    for m in modality:
        mod_trials = np.nonzero(trials['modality'][correct_trials] == m)[0]
        mean_rt[m] = np.mean(decision_time[correct_trials[mod_trials]])
        reaction_times += np.mean(decision_time[correct_trials[mod_trials]])
    mean_rt['mean'] = reaction_times / len(modality)

    return chron_results, mean_rt


def chron_plot(data_path, chron_results, th, frequencies, show_plots=True):
    freq_per_choice = frequencies.size // 2  # number of frequencies associated with one choice
    center_freq = np.mean(frequencies)
  
    rt_vis = [np.zeros(0)] * freq_per_choice
    rt_aud = [np.zeros(0)] * freq_per_choice
    rt_ms = [np.zeros(0)] * freq_per_choice
    vis_metric = np.zeros((6, freq_per_choice))  # 6 is for the number of metrics estimated
    aud_metric = np.zeros((6, freq_per_choice))  # 6 is for the number of metrics estimated
    ms_metric = np.zeros((6, freq_per_choice))  # 6 is for the number of metrics estimated

    for key in chron_results:
        value = chron_results[key]
        idx = np.floor(abs(center_freq - value['freq'])).astype(np.int_)
        if value['modality'] == 'v':
            rt_vis[idx] = np.concatenate([rt_vis[idx], value['rt']], axis=0)
        elif value['modality'] == 'a':
            rt_aud[idx] = np.concatenate([rt_aud[idx], value['rt']], axis=0)
        elif value['modality'] == 'va':
            rt_ms[idx] = np.concatenate([rt_ms[idx], value['rt']], axis=0)

    # compute some metrics for response times for visual input
    for idx, y in enumerate(rt_vis):
        if y.size != 0:
            vis_metric[0, idx] = np.mean(y)  # average response time
            vis_metric[1, idx] = np.mean(y) - np.min(y)  # variation on the lower side
            vis_metric[2, idx] = np.max(y) - np.mean(y)  # variation on the upper side
            vis_metric[3, idx] = stats.sem(y)  # standard error of the mean
            vis_metric[4, idx] = np.max(y)  # maximum response time
            vis_metric[5, idx] = np.min(y)  # minimum response time

    # compute some metrics for response times for tactile input
    for idx, y in enumerate(rt_aud):
        if y.size != 0:
            aud_metric[0, idx] = np.mean(y)  # average response time
            aud_metric[1, idx] = np.mean(y) - np.min(y)  # variation on the lower side
            aud_metric[2, idx] = np.max(y) - np.mean(y)  # variation on the upper side
            aud_metric[3, idx] = stats.sem(y)  # standard error of the mean
            aud_metric[4, idx] = np.max(y)  # maximum response time
            aud_metric[5, idx] = np.min(y)  # minimum response time

    # compute some metrics for response times for tactile input
    for idx, y in enumerate(rt_ms):
        if y.size != 0:
            ms_metric[0, idx] = np.mean(y)  # average response time
            ms_metric[1, idx] = np.mean(y) - np.min(y)  # variation on the lower side
            ms_metric[2, idx] = np.max(y) - np.mean(y)  # variation on the upper side
            ms_metric[3, idx] = stats.sem(y)  # standard error of the mean
            ms_metric[4, idx] = np.max(y)  # maximum response time
            ms_metric[5, idx] = np.min(y)  # minimum response time

    if show_plots is True:
        # generate chronometric plot
        delta_freq = frequencies[freq_per_choice:] - center_freq
        f, ax = plt.subplots(1, 1)

        # visual data
        ax.errorbar(delta_freq, vis_metric[0, :], yerr=vis_metric[3, :], fmt='o-', label='visual', ecolor='black',
                    capsize=10, markersize=10)

        # auditory data
        ax.errorbar(delta_freq, aud_metric[0, :], yerr=aud_metric[3, :], fmt='o-', label='auditory', ecolor='black',
                    capsize=10, markersize=10)

        # multisensory data
        ax.errorbar(delta_freq, ms_metric[0, :], yerr=ms_metric[3, :], fmt='o-', label='multisensory', ecolor='black',
                    capsize=10, markersize=10)

        ax.set_ylabel('Response Time', fontsize=18)
        ax.set_xlabel(r'|Frequency - Threshold|', fontsize=18)
        ax.tick_params(labelsize=14)
        f.suptitle(f'Threshold = {th}', fontsize=22)
        plt.legend()
        plt.tight_layout()

        fig_suffix = str(th).replace('.', '')
        plt.savefig(os.path.join(data_path, f'chron_plot_{fig_suffix}.jpeg'))
        plt.show()
        plt.close()

    return vis_metric, aud_metric, ms_metric


def chron_plot_all(data_path, frequencies, show_plot=True, pertubation_path='',average_modalities=False):
    networks = os.listdir(data_path)
    networks = list(filter(lambda x: x.isnumeric(), networks))
    networks.sort(key=lambda x: int(x))  # sort the list of folders

    mean_rt = {}
    vis_metric = {}
    aud_metric = {}
    ms_metric = {}

   
    for net in networks:
        path = data_path + str(net) + pertubation_path
        _, th = psy.sel_threshold(path, frequencies)
        net_chron_results, net_mean_rt = chron_analysis(path, th, frequencies,average_modalities)
        net_vis_metric, net_aud_metric, net_ms_metric = chron_plot(path, net_chron_results, th, frequencies, False)

        mean_rt[net] = net_mean_rt
        vis_metric[net] = net_vis_metric
        aud_metric[net] = net_aud_metric
        ms_metric[net] = net_ms_metric

        print(f'chron_plot_all: Metrics obtained for network {net}')

    if show_plot is True:
        # data required for plotting
        freq_per_choice = frequencies.size // 2  # number of frequencies associated with one choice
        center_freq = np.mean(frequencies)
        delta_freq = frequencies[freq_per_choice:] - center_freq

        # visual data
        f, ax = plt.subplots(1, 1)
        alphas = np.linspace(0.1, 1, len(networks))
        for idx, net in enumerate(networks):
            ax.plot(delta_freq, vis_metric[net][0, :], 'o-', color='C0', alpha=alphas[idx])

        # set axes labels
        ax.set_ylabel('Mean Response Time', fontsize=16)
        ax.set_xlabel(r'|Frequency - Central Frequency|', fontsize=16)
        ax.tick_params(labelsize=14)
        # set figure title
        f.suptitle(f'Visual Only', fontsize=16)
        # format lines on all sides of the figure
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_linewidth(2)
        ax.spines['bottom'].set_linewidth(2)
        # save the figure
        plt.tight_layout()
        plt.savefig(os.path.join(f'../stopping_figures/vis_chron_plot_all_{IDENTIFIER}.png'))
        plt.show()
        plt.close()

        # auditory data
        f, ax = plt.subplots(1, 1)
        for idx, net in enumerate(networks):
            ax.plot(delta_freq, aud_metric[net][0, :], 'o-', color='C1', alpha=alphas[idx])

        ax.set_ylabel('Mean Response Time', fontsize=16)
        ax.set_xlabel(r'|Frequency - Central Frequency|', fontsize=16)
        ax.tick_params(labelsize=14)
        f.suptitle(f'Auditory Only', fontsize=16)
        # format lines on all sides of the figure
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_linewidth(2)
        ax.spines['bottom'].set_linewidth(2)
        # save the figure
        plt.tight_layout()
        plt.savefig(os.path.join(f'../stopping_figures/aud_chron_plot_all_{IDENTIFIER}.png'))
        plt.show()
        plt.close()

        # multisensory data
        f, ax = plt.subplots(1, 1)
        for idx, net in enumerate(networks):
            ax.plot(delta_freq, ms_metric[net][0, :], 'o-', color='C2', alpha=alphas[idx])

        ax.set_ylabel('Mean Response Time', fontsize=16)
        ax.set_xlabel(r'|Frequency - Central Frequency|', fontsize=16)
        ax.tick_params(labelsize=14)
        f.suptitle(f'Multisensory', fontsize=16)
        # format lines on all sides of the figure
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_linewidth(2)
        ax.spines['bottom'].set_linewidth(2)
        # save the figure
        plt.tight_layout()
        plt.savefig(os.path.join(f'../stopping_figures/ms_chron_plot_all_{IDENTIFIER}.png'))
        plt.show()
        plt.close()

    return mean_rt


def exp(x, a, b):
    return a * np.exp(b * x)


def fit_chron_data(data_path, fit_function, frequencies, sel_th=True, show_plots=True):
    # parameters for analysis
    th = 0.2
    freq_per_choice = frequencies.size // 2  # number of frequencies associated with one choice
    center_freq = np.mean(frequencies)
    freq_step_plot = 0.1  # used for plotting fitted function

    # determine threshold
    if sel_th is True:
        _, th = psy.sel_threshold(data_path, frequencies)

    # chronometric analysis
    chron_results, mean_rt = chron_analysis(data_path, th, frequencies)
    vis_metric, aud_metric, ms_metric = chron_plot(data_path, chron_results, th, frequencies, show_plots)

    # fit exponential function to the chronometric data
    fit_params = {}
    delta_freq = np.array(frequencies[freq_per_choice:]) - center_freq

    # visual data
    vis_params, vis_covar = optimize.curve_fit(fit_function, delta_freq, vis_metric[0, :], method='trf', maxfev=10000)
    fit_params['vis_params'] = vis_params
    fit_params['vis_covar'] = vis_covar

    # auditory data
    aud_params, aud_covar = optimize.curve_fit(fit_function, delta_freq, aud_metric[0, :], method='trf', maxfev=10000)
    fit_params['aud_params'] = aud_params
    fit_params['aud_covar'] = aud_covar

    # multisensory data
    ms_params, ms_covar = optimize.curve_fit(fit_function, delta_freq, ms_metric[0, :], method='trf', maxfev=10000)
    fit_params['ms_params'] = ms_params
    fit_params['ms_covar'] = ms_covar

    if show_plots is True:
        # expand range of frequency for smoothening the plot
        plot_delta_freq = np.arange(delta_freq[0], delta_freq[-1] + freq_step_plot, freq_step_plot)
        # plot fitted function for checking
        f = plt.figure(figsize=(6, 4))
        plt.scatter(delta_freq, vis_metric[0, :], label='visual data')
        plt.plot(plot_delta_freq, fit_function(plot_delta_freq, vis_params[0], vis_params[1]), label='visual fit')
        plt.scatter(delta_freq, aud_metric[0, :], label='auditory data')
        plt.plot(plot_delta_freq, fit_function(plot_delta_freq, aud_params[0], aud_params[1]),
                 label='auditory fit')
        plt.scatter(delta_freq, ms_metric[0, :], label='multisensory data')
        plt.plot(plot_delta_freq, fit_function(plot_delta_freq, ms_params[0], ms_params[1]),
                 label='multisensory fit')

        ax = f.axes[0]
        ax.set_ylabel('Response Time', fontsize=16)
        ax.set_xlabel(r'|Frequency - Central Frequency|', fontsize=16)
        ax.tick_params(labelsize=14)
        f.suptitle(f'Threshold = {th}', fontsize=16)
        plt.legend(loc='best')
        plt.tight_layout()

        fig_suffix = str(th).replace('.', '')
        plt.savefig(os.path.join(data_path, f'chron_fit_{fig_suffix}.png'))
        plt.show()
        plt.close()

    return fit_params, th


def fit_chron_data_all(data_path, fit_function, frequencies, show_plots=True):
    """
    :param data_path: directory where data for all networks is present
    :param fit_function:
    :param frequencies:
    :return:
    """

    center_freq = np.mean(frequencies)
    freq_step_plot = 0.01  # used for plotting fitted function
    freq_per_choice = frequencies.size // 2  # number of frequencies associated with one choice
    delta_freq = np.array(frequencies[freq_per_choice:]) - center_freq
    networks = os.listdir(data_path)
    networks = list(filter(lambda x: x.isnumeric(), networks))
    networks.sort(key=lambda x: int(x))  # sort the list of folders

    fit_params = {}
    th = {}
    for net in networks:
        net_fit_params, net_th = fit_chron_data(os.path.join(data_path, net), fit_function, frequencies,
                                                show_plots=False)
        fit_params[net] = net_fit_params
        th[net] = net_th

        print(f'fit_chron_data_all: Fiting complete for network {net}')

    if show_plots is True:
        fit_delta_freq = np.arange(delta_freq[0], delta_freq[-1] + freq_step_plot, freq_step_plot)
        # accuracy of the networks estimated using fitted functions for the three types of stimuli
        vis_rt = np.zeros((len(networks), fit_delta_freq.size))
        aud_rt = np.zeros((len(networks), fit_delta_freq.size))
        ms_rt = np.zeros((len(networks), fit_delta_freq.size))
        for idx, net in enumerate(networks):
            # visual stimuli
            vis_rt[idx, :] = fit_function(fit_delta_freq, fit_params[net]['vis_params'][0], fit_params[net]['vis_params'][1])
            # auditory stimuli
            aud_rt[idx, :] = fit_function(fit_delta_freq, fit_params[net]['aud_params'][0], fit_params[net]['aud_params'][1])
            # visual stimuli
            ms_rt[idx, :] = fit_function(fit_delta_freq, fit_params[net]['ms_params'][0], fit_params[net]['ms_params'][1])

        # plots with SEM
        f, ax = plt.subplots(1, 1)

        # visual data
        n = vis_rt.shape[0]
        t_val = stats.t.ppf(0.975, df=n-1)

        # visual stimuli
        vis_mean = np.mean(vis_rt, axis=0)
        sem = stats.sem(vis_rt, axis=0)
        margin = t_val * sem
        ci_lower = vis_mean - margin
        ci_upper = vis_mean + margin
        ax.fill_between(fit_delta_freq + center_freq, ci_upper, ci_lower, alpha=0.5)
        ax.plot(fit_delta_freq + center_freq, vis_mean, label='visual')

        # auditory stimuli
        aud_mean = np.mean(aud_rt, axis=0)
        sem = stats.sem(aud_rt, axis=0)
        margin = t_val * sem
        ci_lower = aud_mean - margin
        ci_upper = aud_mean + margin
        ax.fill_between(fit_delta_freq + center_freq, ci_upper, ci_lower, alpha=0.5)
        ax.plot(fit_delta_freq + center_freq, aud_mean, label='auditory')

        # multisensory stimuli
        ms_mean = np.mean(ms_rt, axis=0)
        sem = stats.sem(ms_rt, axis=0)
        margin = t_val * sem
        ci_lower = ms_mean - margin
        ci_upper = ms_mean + margin
        ax.fill_between(fit_delta_freq + center_freq, ci_upper, ci_lower, alpha=0.5)
        ax.plot(fit_delta_freq + center_freq, ms_mean, label='multisensory')

        ax.set_ylabel('Response Time', fontsize=16)
        ax.set_xlabel(r'|Frequency - Central Frequency|', fontsize=16)
        ax.tick_params(labelsize=14)

        # format lines on all sides of the figure
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_linewidth(2)
        ax.spines['bottom'].set_linewidth(2)

        plt.legend(prop={'size': 12})
        plt.tight_layout()

        plt.savefig(os.path.join(f'../stopping_figures/chron_sem_plot_{IDENTIFIER}.png'))
        plt.show()
        plt.close()

    return fit_params


def begin():
    data_path = 'path_to_output/'

    # task related data
    frequencies = np.arange(9, 17, 1)
    # analyse chronometric data
    # _, th = psy.sel_threshold(data_path, frequencies)
    # chron_results, mean_rt = chron_analysis(data_path, th, frequencies)

    # plot chronometric data for all networks
    #chron_plot_all(data_path, frequencies)

    # fit chronometric data for a single network
    # fit_chron_data(data_path, exp, frequencies)

    # fit chronometric data for all networks
    fit_chron_data_all(data_path, exp, frequencies)


if __name__ == '__main__':
    begin()
