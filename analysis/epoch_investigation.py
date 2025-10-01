import os
import pickle
import sys
import time
from math import sqrt

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

module_path = os.path.abspath(os.path.join('../..'))
if module_path not in sys.path:
    sys.path.append(module_path)

from raposo_task import RaposoTask


class CustomRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, param):
        super(CustomRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.ReLU = nn.ReLU()
        self.n_ex = int(hidden_size * param['ex_in_ratio'])
        self.n_in = hidden_size - self.n_ex
        self.rec_noise_std = param['rec_noise_std']

        # I2H
        self.i2h = nn.Linear(self.input_size, self.hidden_size)
        # turn off updates for input to hidden weights
        self.i2h.weight.requires_grad = False

        # H2H
        self.h2h = nn.Linear(self.hidden_size, self.hidden_size) 
        with torch.no_grad():
            self.h2h.weight[:, :self.n_in] = self.h2h.weight[:, :self.n_in] * 6

        # H2O
        self.h2o = nn.Linear(self.hidden_size - self.n_in, self.output_size)
        # turn off updates for hidden to output weights
        self.h2o.weight.requires_grad = False
        self.h2o.weight.data.uniform_(-0.1, 0.1) 
        self.h2o.bias.data.uniform_(-0.1, 0.1)

        self.noise = torch.distributions.normal.Normal(0, 1)
        self.set_weights()

    def set_weights(self):
        with torch.no_grad():
            # constrain inhibitory weights to have negative values
            torch.clamp(self.h2h.weight[:, :self.n_in], max=0, out=self.h2h.weight[:, :self.n_in])
            # constrain excitatory weights to have positive values
            torch.clamp(self.h2h.weight[:, self.n_in:], min=0, out=self.h2h.weight[:, self.n_in:])

    def forward(self, x, tau, dt, rnn_output=None):
        batch_sz, trial_length, _ = x.shape
        alpha = dt / tau
        rnn_input = torch.zeros(batch_sz, 1, self.hidden_size)

        if rnn_output is None: 
            rnn_output = torch.zeros(batch_sz, 1, self.hidden_size)
        network_output = torch.zeros(batch_sz, 1, self.output_size)

        for t in range(trial_length):
            #eq 7
            rnn_input_t = alpha * (self.i2h(x[:, t, :]) + self.h2h(rnn_output[:, t, :])) + ((1 - alpha) * rnn_input[:, t, :])

            # Noise
            internal_noise = self.noise.sample(rnn_input_t.size())
            rnn_input_t = rnn_input_t + (internal_noise * sqrt(2 * alpha) * self.rec_noise_std)

            #eq 8
            rnn_output_t = self.ReLU(rnn_input_t)
            rnn_output_t_ex = rnn_output_t[:, self.n_in:]  # only read out from excitatory neurons
            #eq 9
            network_output_t = self.h2o(rnn_output_t_ex)

            rnn_input = torch.cat([rnn_input, rnn_input_t[:, None, :]], dim=1) # Appends along time axis, such that next iteration has access at [:,t,:] to basically [:,t-1,:]
            rnn_output = torch.cat([rnn_output, rnn_output_t[:, None, :]], dim=1)
            network_output = torch.cat([network_output, network_output_t[:, None, :]], dim=1)

        return network_output, rnn_output


def begin():
    test_mode = False 
    n_networks = 10 #20
    first_network = 1 # numbesr for the first networks
    enable_periodic_testing = False
    save_path = '/path_to_output/parameter_investigation/EPOCHINVESTIGATIONPAPER/'
    n_rnn_output_split = 2

    # instantiate task class
    tau = 100
    dt = tau / 5
    task_param = {}
    task_param['fmin'] = 9
    task_param['fmax'] = 16 
    task_param['freq_step'] = 1 # difference between two consecutive frequencies
    task_param['std_inp_noise'] = 0.01
    task_param['fixation'] = True
    task_param['tau'] = tau
    task = RaposoTask(task_param)

    # RNN settings
    rnn_param = {}
   
    rnn_param['hidden_size'] = 150
    rnn_param['ex_in_ratio'] = 0.8
    rnn_param['rec_noise_std'] = 0.15  

    # training hyperparameters
    test_size = 2048 #8 # 16384 =Use for testing 
    
    minibatch_size = 20
    test_minibatch_size = 4
    lr = 0.01 

    dt_test = 2 #0.5

    num_epochs = 5000

    # begin simulations
    if test_mode is False:
        for n in range(first_network, first_network + n_networks):
            start_time = time.time()
            print(f'Started {n}')
            rng = np.random.default_rng()  # seed for generating trials

            # create the network
            net = CustomRNN(task.Nin, rnn_param['hidden_size'], task.Nout, rnn_param)
            # load the model if it exists already
            if not os.path.exists(f'{save_path}{n}'):
                os.makedirs(f'{save_path}{n}')  # create directory for saving results if it does not exist
                os.makedirs(f'{save_path}{n}/EPOCH')  # create directory for saving results if it does not exist

            # define loss function and optimizer
            loss_fn = nn.MSELoss()
            optimizer = optim.SGD(net.parameters(), lr, weight_decay=0.1)

            with open(os.path.join(save_path, str(n), 'accuracy.txt'), 'a+') as file_accuracy:                
                for e in range(num_epochs):
                    
                    # generate trials
                    trials = task.generate_trials(rng, dt, minibatch_size)

                    #reset gradient to avoid accumulation
                    optimizer.zero_grad()

                    # feed trials to network
                    output, rnn_output = net(torch.Tensor(trials['inputs']), tau, dt)
                                        
                    # compute loss (dont penalize first 200ms of stimu)
                    if task_param['fixation']:
                        fixation = trials['phases']['fixation']
                        #Skip first 200ms of stimulus as punishment
                        stimulus = trials['phases']['stimulus'][10:]
                        time_steps_to_punish = np.concatenate((fixation, stimulus))
                        
                        loss = loss_fn(output[:, time_steps_to_punish, :],
                                    torch.tensor(trials['outputs'][:, time_steps_to_punish, :]))
                    else:
                        loss = loss_fn(output[:, trials['phases']['stimulus'][10:], :],
                                torch.tensor(trials['outputs'][:, trials['phases']['stimulus'][10:], :]))
                    
                    # update weights
                    loss.backward(torch.ones_like(loss))
                    optimizer.step()
                    net.set_weights()
                    

                    # check accuracy
                    prediction = torch.argmax(output[:, -1, :], dim=1)#Accuracy only on final timestep of data
                    nun_correct_prediction = np.sum(prediction.numpy() == trials['choice'])
                    accuracy = nun_correct_prediction * 100 / minibatch_size
                    
                    if e % 250 == 0:
                        print(f'Iteration {e} Accuracy = {str(accuracy)}')

                    # write training accuracy to file
                    file_accuracy.write(f'Iteration {e}: ')
                    file_accuracy.write(str(nun_correct_prediction * 100 / minibatch_size) + '\n')
                    if e % 250 == 0:
                        os.makedirs(f'{save_path}{n}/EPOCH/{e}')  # create directory for saving results if it does not exist
                        # save model
                        torch.save(net.state_dict(), f'{save_path}{n}/EPOCH/{e}/model')

if __name__ == '__main__':
    begin()
