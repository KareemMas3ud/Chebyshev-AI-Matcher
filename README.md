<div align="center">

# Chebyshev AI Matcher

**Hybrid RF/Microwave & Machine Learning Design Tool for 5-Section Chebyshev Broadband Impedance-Matching Transformers**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MATLAB](https://img.shields.io/badge/MATLAB-Dataset%20Generator-E16737?style=flat-square)](https://www.mathworks.com/)
[![Machine Learning](https://img.shields.io/badge/scikit--learn-MLPRegressor-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![RF Engineering](https://img.shields.io/badge/RF%20Engineering-Chebyshev%20N%3D5-06B6D4?style=flat-square)](#technical-methodology)

<br />

![Chebyshev AI Matcher Showcase](docs/assets/chebyshev-ai-matcher-showcase-16x9.png)

</div>

---

## Overview

**Chebyshev AI Matcher** combines classical microwave engineering with neural-network surrogate modeling to synthesize **5-section ($N = 5$) Chebyshev multi-section impedance transformers** for complex loads $Z_L = R_L + jX_L$.

- **MATLAB Synthetic Dataset Generator (`MatLab Code/chebychev_Transformer.m`)**: Applies **Small Reflection Theory** across 250 complex load points ($Z_0 = 85\;\Omega$, $R_L \in [30, 280]\;\Omega$, $X_L \in [-60, 190]\;\Omega$, passband ripple $a_m = 0.05$) to generate `Chebyshev_Dataset.xlsx` and compare passband bandwidth across $N = 1$ to $N = 5$ sections.
- **Neural Network Surrogate (`Al Model/train_model.py` & `Al Model/app.py`)**: Trains a two-hidden-layer `MLPRegressor` (`100 → 100`, ReLU, Adam) with dual `StandardScaler` normalization to predict all five characteristic section impedances ($Z_1\text{–}Z_5$) simultaneously, achieving **1.0527 Ω MAE** (**0.78% MAPE**) on the 20% held-out test split.
- **Interactive Validation Dashboard (`Al Model/app.py`)**: A live Streamlit workspace where engineers adjust $Z_0$, $R_L$, and $X_L$ in real time to inspect AI-predicted impedances side by side against analytical Small Reflection Theory, per-section percentage error metrics, and the equal-ripple Chebyshev frequency response $|\Gamma(f/f_0)|$.

---

## Key Features

| Capability | Implementation Details |
| :--- | :--- |
| **Synthetic RF Dataset Pipeline** | MATLAB script synthesizes 250 labeled complex-load designs ($N=5$, $a_m=0.05$, $Z_0=85\;\Omega$) and plots multi-order ($N=1\dots5$) bandwidth comparisons. |
| **Multi-Output Neural Inference** | `MLPRegressor(hidden_layer_sizes=(100, 100), activation='relu', solver='adam', max_iter=5000)` predicts $[Z_1, Z_2, Z_3, Z_4, Z_5]$ from $[Z_0, R_L, X_L]$ in milliseconds. |
| **Live Analytical Cross-Check** | Independently evaluates $|\Gamma_L|$, Chebyshev scaling constant $S$, symmetric step reflections ($\Gamma_0\text{–}\Gamma_5$), and theoretical $Z_1\text{–}Z_5$ for every user input. |
| **Per-Section Error Verification** | Formats a live comparison table reporting AI Prediction, Manual Theory, and percentage error for each section ($0.12\%\text{–}1.71\%$ even on the out-of-range default load $300 + j200\;\Omega$). |
| **Equal-Ripple Frequency Response** | Dynamically renders $|\Gamma(f/f_0)| = a_m |T_5(S\cos\theta)|$ over $f/f_0 \in [0, 2]$ with the dashed $a_m = 0.05$ ripple ceiling to verify matched bandwidth. |

---

## Screenshots Gallery

### Main Dashboard & Design Parameters
Interactive Streamlit interface displaying sidebar design inputs ($Z_0 = 85\;\Omega$, $Z_L = 300 + j200\;\Omega$), predicted vs. theoretical section impedances, and accuracy verification.

![Main Streamlit Dashboard](docs/screenshots/app-overview.png)

### AI Prediction vs. Analytical Chebyshev Theory
Side-by-side comparison of neural-network predictions and Small Reflection Theory values with section-by-section percentage error (`0.1168%` to `1.7057%` on an unseen out-of-range load).

![AI vs. Analytical Theory Comparison](docs/screenshots/ai-vs-theory-comparison.png)

### Chebyshev Equal-Ripple Frequency Response ($N = 5$)
Normalized frequency response $|\Gamma(f/f_0)|$ showing five passband transmission zeros and equal-ripple behavior bounded by $a_m = 0.05$.

![Chebyshev Frequency Response Plot](docs/screenshots/frequency-response.png)

### Live Recalculation on an Alternate Complex Load ($Z_L = 180 + j90\;\Omega$)
Updating $R_L$ and $X_L$ in the sidebar immediately updates section predictions (`0.1220%`–`1.1450%` error) and plots the wider matched passband for the lower mismatch magnitude.

![Alternate Complex Load Design](docs/screenshots/alternate-load-design.png)

---

## Architecture & Workflow

`train_model.py` provides a standalone CLI training and prediction script, while `app.py` loads the same MATLAB-generated `Chebyshev_Dataset.xlsx` and caches the trained `MLPRegressor` in memory via `@st.cache_resource` for instant interactive inference.

```mermaid
flowchart LR
    M["MatLab Code/chebychev_Transformer.m<br/>(N=5, am=0.05, Z0=85 Ohm, 250 samples)"]
    D[("Chebyshev_Dataset.xlsx<br/>(Z0, ZL_Real, ZL_Imag -> Z1..Z5)")]
    CLI["Al Model/train_model.py<br/>(CLI 80/20 Train, MAE Check & Prompt)"]
    APP["Al Model/app.py<br/>(Cached MLP 100x100 + StandardScaler)"]
    IN["Sidebar Design Inputs<br/>(Z0, RL, XL)"]
    AI["ML Inference<br/>(Predicted Z1..Z5)"]
    TH["Analytical Small Reflection Theory<br/>(Gamma_L, S, Symmetric Gamma_n, Z1..Z5)"]
    CMP["Side-by-Side Output & % Error Table"]
    PLT["Equal-Ripple Frequency Response<br/>(|Gamma| = am * |T5(S cos theta)|)"]

    M --> D
    D --> CLI
    D --> APP
    IN --> AI
    IN --> TH
    APP --> AI
    AI --> CMP
    TH --> CMP
    TH --> PLT
```

---

## Technical Methodology

### Analytical Chebyshev Design (Small Reflection Theory)
For a complex load $Z_L = R_L + jX_L$ matched to characteristic impedance $Z_0$ using $N = 5$ quarter-wave sections with maximum passband ripple $a_m = 0.05$:

1. **Load Reflection Magnitude**

   $$
   |\Gamma_L| = \left|\frac{Z_L - Z_0}{Z_L + Z_0}\right|
   $$

2. **Chebyshev Scaling Factor ($S$)** *(clamped to $S = 1$ when $|\Gamma_L| < a_m$)*

   $$
   S = \cosh\left(\frac{1}{N}\cosh^{-1}\left(\frac{|\Gamma_L|}{a_m}\right)\right)
   $$

3. **Symmetric Section Reflection Coefficients ($N = 5$)**

   $$
   \Gamma_0 = \Gamma_5 = \frac{a_m}{2}S^5, \qquad \Gamma_1 = \Gamma_4 = \frac{a_m}{2}\left(5S^5 - 5S^3\right), \qquad \Gamma_2 = \Gamma_3 = \frac{a_m}{2}\left(10S^5 - 15S^3 + 5S\right)
   $$

4. **Iterative Section Impedances**

   $$
   Z_{k+1} = Z_k \cdot e^{2\Gamma_k}, \qquad k = 0, 1, 2, 3, 4
   $$

5. **Frequency Response**

   $$
   |\Gamma(f/f_0)| = a_m \cdot \left|T_5(S\cos\theta)\right|, \qquad T_5(x) = 16x^5 - 20x^3 + 5x, \qquad \theta = \frac{\pi}{2}\frac{f}{f_0}
   $$

### Verified Model Accuracy
Evaluated on the repository's 250-sample `Chebyshev_Dataset.xlsx` (80/20 split, `random_state=42`, converged in 196 iterations):
- **Held-out Test Set (50 samples)**: `MAE = 1.0527 Ω` | `MAPE = 0.7793%`
- **Out-of-Range Default Benchmark ($Z_0 = 85\;\Omega,\; Z_L = 300 + j200\;\Omega$)**:

| Section | AI Prediction ($\Omega$) | Analytical Theory ($\Omega$) | % Error |
| :---: | :---: | :---: | :---: |
| $Z_1$ | `97.7080` | `97.5940` | `0.1168%` |
| $Z_2$ | `123.4990` | `122.9280` | `0.4645%` |
| $Z_3$ | `170.1010` | `167.2482` | `1.7057%` |
| $Z_4$ | `228.9725` | `227.5474` | `0.6263%` |
| $Z_5$ | `290.6976` | `286.6155` | `1.4243%` |

---

## Getting Started (Local Setup)

### Prerequisites
- **Python 3.8+** (`pip` and `venv`)
- **MATLAB R2020a+** *(optional — only needed to regenerate `Chebyshev_Dataset.xlsx` or plot the $N=1\dots5$ MATLAB comparison)*

### 1. Clone & Create a Virtual Environment
```bash
git clone https://github.com/KareemMas3ud/Chebyshev-AI-Matcher.git
cd Chebyshev-AI-Matcher

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Streamlit Application
Run Streamlit **from inside the `Al Model` directory** so relative paths to `Chebyshev_Dataset.xlsx`, `logo.png`, and `Black Text BUE Logo.png` resolve cleanly:

```bash
cd "Al Model"
streamlit run app.py
```

Open `http://localhost:8501` in your browser and adjust $Z_0$, $R_L$, and $X_L$ from the **Design Parameters** sidebar.

### 3. Run the Standalone CLI Training Script (Optional)
```bash
cd "Al Model"
python train_model.py
```
This trains the `MLPRegressor`, prints test-set MAE in Ohms, and prompts for custom $R_L$ and $X_L$ values (with $Z_0 = 85\;\Omega$) to output predicted $Z_1\text{–}Z_5$ impedances in the terminal.

### 4. Regenerate the Dataset in MATLAB (Optional)
1. Open `MatLab Code/chebychev_Transformer.m` in MATLAB.
2. Adjust `N_design`, `am`, `Z0_const`, `NumSamples`, or the $R_L$/$X_L$ ranges if desired, then run the script.
3. MATLAB exports a fresh `Chebyshev_Dataset.xlsx` in `MatLab Code/` and plots the $N = 1\dots5$ Chebyshev frequency responses. Copy the updated `.xlsx` file into `Al Model/` to retrain the Python app on the new dataset.

---

## Project Structure

```text
Chebyshev-AI-Matcher/
├── Al Model/                               # Python ML model, dataset & Streamlit app
│   ├── app.py                              # Interactive Streamlit GUI & analytical validation
│   ├── train_model.py                      # Standalone CLI MLP training & inference script
│   ├── Chebyshev_Dataset.xlsx              # 250-sample MATLAB-generated training dataset
│   ├── Black Text BUE Logo.png             # University sidebar logo
│   ├── logo.png                            # Project header logo (EMW AI Match)
│   └── Note run this Pyp lib before start the code.txt
├── MatLab Code/                            # MATLAB dataset synthesis & N=1..5 plotting
│   ├── chebychev_Transformer.m             # Small Reflection Theory generator script
│   └── Chebyshev_Dataset.xlsx              # Exported reference dataset
├── Report/
│   └── EMW Project Report.pdf              # Full technical course report
├── docs/
│   ├── assets/
│   │   └── chebyshev-ai-matcher-showcase-16x9.png
│   └── screenshots/
│       ├── app-overview.png
│       ├── ai-vs-theory-comparison.png
│       ├── frequency-response.png
│       └── alternate-load-design.png
├── requirements.txt                        # Python runtime dependencies
├── .gitignore                              # Git ignore rules (Python, venv, MATLAB, OS)
└── README.md                               # Project documentation
```

---

## Academic Context & Team

Developed for the **Electromagnetic Waves** course at **The British University in Egypt (BUE)**, Department of Electrical Engineering and Communications (Academic Year 2025–2026). Full derivations and experimental discussion are documented in [Report/EMW Project Report.pdf](Report/EMW%20Project%20Report.pdf).

- **Supervision**: Prof. Hani Ghali (Project Supervisor) · Eng. Malak Ibrahim (Teaching Assistant)
- **Group 5**:
  - **Kareem Mohammed** (`238253`) — Lead Developer & AI Implementation ([@KareemMas3ud](https://github.com/KareemMas3ud))
  - **Rawan Essam** (`235067`) — MATLAB Dataset Generation
  - **Kenzy Ashraf** (`219253`) — Theoretical Validation
  - **Jana Ahmed** (`219537`) — Documentation & Testing
