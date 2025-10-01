# Diverse and flexible behavioral strategies arise in recurrent neural networks trained on multisensory decision making

**Thomas S. Wierda¹,\*, Shirin Dora²,\*, Cyriel M. A. Pennartz¹, Jorge F. Mejias¹,#**

¹ Cognitive and Systems Neuroscience Group, Swammerdam Institute for Life Sciences, University of Amsterdam, 1090GE Amsterdam, the Netherlands.

² Department of Computer Science, School of Science, Loughborough University, Loughborough, UK.

\* Co-first authorship

#### Corresponding author: j.f.mejias@uva.nl

---

## Abstract

Behavioral variability across individuals leads to substantial performance differences during cognitive tasks, although its neuronal origin and mechanisms remain elusive. Here we use recurrent neural networks trained on a multisensory decision-making task to investigate inter-subject behavioral variability. By uniquely characterizing each network with a random synaptic-weights initialization, we observed a large variability in the level of accuracy, bias and decision speed across these networks, mimicking experimental observations in mice. Performance was generally improved when networks integrated multiple sensory modalities. Additionally, individual neurons developed modality-, choice- or mixed-selectivity, these preferences were different for excitatory and inhibitory neurons, and the concrete composition of each network reflected its preferred behavioral strategy: fast networks contained more choice- and mixed-selective units, while accurate networks had relatively less choice-selective units. External modulatory signals shifted the preferred behavioral strategies of networks, suggesting an explanation for the recently observed within-session strategy alternations in mice.

---

## Repository Structure

This repository contains the complete codebase for reproducing the results presented in our paper. The code implements recurrent neural networks trained on multisensory decision-making tasks and provides comprehensive analysis tools for investigating behavioral variability.

### Main Components

- **`main_raposo_stopping_condition.py`** - Primary training script for RNN models with bias parameters
- **`main_raposo_stopping_condition_nobias.py`** - Alternative training script for models without bias parameters
- **`main_raposo_stopping_condition_nodale.py`** - Training script without Dale's principle constraints
- **`network.py`** - Core neural network architecture implementation
- **`raposo_task.py`** - Multisensory decision-making task implementation
- **`generating_output.py`** - Script for generating model outputs after training
- **`Paper_visualizations.ipynb`** - Jupyter notebook containing all code to replicate paper figures

### Analysis Directory

The `analysis/` folder contains specialized scripts and notebooks for various analyses:

- **`behavioral_strat.ipynb`** - Behavioral strategy analysis
- **`psychometric.py`** - Psychometric curve analysis
- **`chronometric.py`** - Chronometric analysis (reaction time patterns)
- **`generate_selectivities.ipynb`** - Neural selectivity analysis
- **`generate_roc_selectivities.py`** - ROC curve-based selectivity computation
- **`comparison_selectivities.ipynb`** - Comparative analysis of neural selectivity measures
- **`lesion_experiment.ipynb`** - Lesioning experiments
- **`pertubation_experiment.ipynb`** - Network perturbation studies
- **`epoch_analyzing.ipynb`** - Training epoch analysis
- **`combining_results.ipynb`** - Results combination and statistical analysis
- **`ssm.ipynb`** - State-space modeling and analysis
- **`strategies.py`** - Strategy classification utilities
- **`check_model_convergence.py`** - Model convergence verification
- **`epoch_investigation.py`** - Detailed epoch-by-epoch training investigation

---

## Getting Started

### Prerequisites

- Python 3.7+
- PyTorch
- NumPy
- Matplotlib
- Jupyter Notebook
- Additional dependencies as specified in individual scripts

### Training Models

1. **Standard Training (with bias parameters):**

   ```bash
   python main_raposo_stopping_condition.py
   ```

   Training parameters can be modified directly within the script.

2. **Training without bias parameters:**
   ```bash
   python main_raposo_stopping_condition_nobias.py
   ```

### Generating Model Output

After successful training, generate model outputs by specifying the save directory of trained models:

```bash
python generating_output.py
```

**Note:** Update the save directory path in the script to point to your trained models.

### Running Analysis

1. Navigate to the `analysis/` directory
2. Run the desired analysis scripts for:

   - Psychometric analysis
   - Chronometric analysis
   - Neural selectivity analysis
   - Behavioral strategy classification
   - And more specialized analyses

3. **Reproducing Paper Figures:**
   Open and run `Paper_visualizations.ipynb` to generate all figures from the paper. Ensure all analysis data has been generated first.

---

## Workflow

1. **Train Models** → Use `main_raposo_stopping_condition.py` or the no-bias variant
2. **Generate Output** → Run `generating_output.py` with trained model paths
3. **Analyze Data** → Execute analysis scripts in the `analysis/` folder
4. **Visualize Results** → Run `Paper_visualizations.ipynb` to reproduce paper figures

---

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{wierda2024diverse,
  title={Diverse and flexible behavioral strategies arise in recurrent neural networks trained on multisensory decision making},
  author={Wierda, Thomas S. and Dora, Shirin and Pennartz, Cyriel M. A. and Mejias, Jorge F.},
  journal={[Journal Name]},
  year={2024},
  note={In preparation}
}
```

---

## Contact

For questions regarding the code or paper, please contact:

**Jorge F. Mejias** (Corresponding Author)  
Email: j.f.mejias@uva.nl  
Cognitive and Systems Neuroscience Group  
University of Amsterdam

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

_This repository accompanies the research paper on behavioral variability in recurrent neural networks trained on multisensory decision-making tasks._
