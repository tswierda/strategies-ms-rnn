import os


def check_convergence(first_network, last_network, save_path):
    converged = []
    not_converged =[]
    for n in range(first_network, last_network + 1):
        if os.path.exists(os.path.join(save_path, str(n),'model')): 
            print(f'{n} converged')
            converged.append(n)
        else:
            print(f'{n} did not converge')
            not_converged.append(n)

    print(f'Percentage converged: {len(converged)/(last_network - first_network)*100}')
    return converged, not_converged

if __name__ == "__main__":
    check_convergence(141, 150,'./Output/' )