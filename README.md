# Polar gradient matching for periodic Navier–Stokes PINNs

This repository accompanies the article *Polar gradient matching for physics-informed solvers of periodic two-dimensional Navier–Stokes flow*. It compares standard, Cartesian-gradient, and polar-gradient PINNs on a decaying Taylor–Green vortex and a forced multimode flow.

## Reproduce the experiments

Download **MethodsX_PD_PINN_v1.0.0.zip** from the **v1.0.0** release and extract it. The archive contains the complete source and the recorded outputs for 60 runs, including the five seeds per case and objective at each initial sampling density. The two archived experiment directories include fitted weights, optimizer histories, metrics, and settings.

From the extracted directory, use Python 3.12 and run

~~~sh
python -m pip install -r requirements.txt
python pd_pinn.py --check --output verification
python pd_pinn.py --quick --output smoke_test
python plot_results.py --output regenerated_figures
~~~

The README inside the archive gives commands for rerunning all training and reproducing the figures and summary tables. The root [benchmark summary](benchmark_summary.csv) contains medians and ranges for each benchmark, objective, and sampling density. Relative errors are fractions in the CSV.

## Citation

Use the release tag when citing the implementation or archived results. Author and version information is in [CITATION.cff](CITATION.cff).
