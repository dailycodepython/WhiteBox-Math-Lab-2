# WhiteBox-Math-Lab-2


Functional, Kernel & Diffusion White-Box Models for Tabular Data.
Math over brute compute. Zero black-box gradient boosters. Grounded in George Pólya's Plausible Reasoning.
Companion repository to WhiteBox-Math-Lab. While the first lab focuses on Random Matrix Theory, Hodge Decomposition, and Information Geometry, WhiteBox-Math-Lab-2 isolates three orthogonal functional and spectral hypotheses for tabular learning—evaluated through strict structural falsification rather than leaderboard brute force.

Core Philosophy: The Pólya Stress-Test Protocol

Comparing models solely by a single CV score hides overfitting and metric artifacts. Every white box in this repository implements a unified scikit-learn-compatible contract (fit, predict_proba, effective_dof_) and is audited across five structural dimensions:
1. Calibration Fidelity: Out-of-fold LogLoss and Brier Score without post-hoc isotonic hacks.
2. Effective Degrees of Freedom (effective_dof_): Exact trace of the hat matrix \(H = Z(Z^\top Z + \alpha I)^{-1}Z^\top\), enabling fair comparison via AIC and BIC.
3. Sample Efficiency Curve: Performance scaling across \(1\% \rightarrow 5\% \rightarrow 20\% \rightarrow 100\%\) training subsamples to measure the strength of the mathematical prior.
4. Lipschitz Perturbation Stability: AUC degradation (\(\Delta \text{AUC}\)) under controlled \(15\%\sigma\) Gaussian feature noise.
5. Orthogonal Synergy (Pólya Independence Criterion): Error correlation and ensemble lift when combining structurally distinct mathematical priors.

Repository Architecture

<img width="802" height="257" alt="image" src="https://github.com/user-attachments/assets/2f7046cd-4d01-4fc1-8591-fc70de9052df" />


Implemented White-Box Cores


1. Penalized B-Spline GAM (src/smooth_additive.py)

• Mathematical Hypothesis: Target log-odds decompose into a sum of smooth, independent 1D functions \(g(P(y=1\vert{}x)) = \beta_0 + \sum_{j=1}^p f_j(x_j)\) with quantile knots and \(L_{2}\) curvature regularization.
• Interpretability: Exposes exact feature-level additive log-odds curves (get_feature_contributions(X)).
• Baseline Benchmark (Kaggle S6E12, 5-Fold OOF):
	• ROC-AUC: 0.83273 ± 0.00055
	• LogLoss / Brier: 0.35347 / 0.11059
	• Effective DoF: 145.7 / 189 basis functions
	• Noise Stability (\(\Delta \text{AUC}\) at \(15\%\sigma\)): -0.00202 (converges within \(0.0003\) of peak AUC using just \(20\%\) of training data).

2. RKHS Matérn Kernel Model (src/hilbert_kernels.py)

• Mathematical Hypothesis: Data lies on a once-differentiable manifold in a Reproducing Kernel Hilbert Space governed by a Matérn (\(\nu = 1.5\)) kernel, capturing multi-feature interactions missed by additive splines.
• Scalability & Uncertainty: Uses Nyström landmark projection (\(O(N \cdot m^2)\)) and provides analytical epistemic uncertainty (get_epistemic_uncertainty(X) = unexplained Hilbert norm \(1 - \Vert{}P_{\mathcal{M}}\phi(x)\Vert{}^2\)).

3. Anisotropic Diffusion Maps (src/diffusion_geometry.py)

• Mathematical Hypothesis: Intrinsic data geometry is governed by slow eigenmodes of a density-normalized Fokker-Planck Markov random walk (\(\alpha = 0.5\)), filtering out sampling density distortions and high-frequency feature noise.
• Diagnostics: Computes the spectral gap (\(\lambda_1 - \lambda_2\)) to quantify cluster separability and scales to \(10^6+\) rows via batched Nyström out-of-sample extension.

Quickstart

bash
git clone https://github.com/dailycodepython/WhiteBox-Math-Lab-2.git
cd WhiteBox-Math-Lab-2
pip install -r requirements.txt
Используйте код с осторожностью.
python
from src.smooth_additive import WhiteBoxSplineGAM
from src.hilbert_kernels import WhiteBoxRKHS
from src.diffusion_geometry import WhiteBoxDiffusionMaps
from src.polya_evaluator import evaluate_whitebox_suite

models = {
    "SplineGAM": WhiteBoxSplineGAM(n_knots=6, degree=3, alpha=5.0),
    "RKHS_Matern": WhiteBoxRKHS(n_components=350, length_scale=3.5, alpha=2.0),
    "DiffusionMaps": WhiteBoxDiffusionMaps(n_landmarks=550, n_components=45, diffusion_time=2),
}

report = evaluate_whitebox_suite(models, X_train, y_train, X_test)
Используйте код с осторожностью.

License

MIT License — free for research, quantitative modeling, and white-box benchmarking.

