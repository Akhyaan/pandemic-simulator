\# Debugging a Pandemic

\---Agent-Based Disease Spread Simulator



A scientifically rigorous pandemic simulator modelling disease spread 

through a scale-free social contact network using Agent-Based Modelling (ABM).



\## Features

\- SEIRD Finite State Machine disease progression

\- Barabási–Albert scale-free contact network with superspreader hubs

\- Pre-symptomatic transmission (40% of spread before symptoms)

\- Age-assortative mixing (POLYMOD-calibrated contact matrix)

\- Reversible graph pruning for lockdown/reopening second-wave accuracy

\- Analytically correct beta calibration for heterogeneous networks

\- Counterfactual policy comparison (identical seed methodology)

\- Interactive Streamlit dashboard with Plotly visualizations



\## Tech Stack

Python · NetworkX · NumPy · SciPy · Pandas · Plotly · Streamlit



\## Setup

pip install -r requirements.txt

streamlit run app.py



\## Key Outputs

\- SEIRD infection curves

\- Effective Reproduction Number (Rt) with 95% CI

\- Daily/cumulative deaths, CFR, IFR

\- Years of Life Lost (YLL)

\- Intervention effectiveness comparison

