# Prognostic Modelling for Traumatic Brain Injury (TBI)

![R](https://img.shields.io/badge/Language-R-276DC3?style=flat-square&logo=r&logoColor=white)
![Method](https://img.shields.io/badge/Method-LASSO%20Logistic%20Regression-0072B2?style=flat-square)
![Validation](https://img.shields.io/badge/Validation-Nested%20CV%20%26%20External-2E8B57?style=flat-square)

## Project Overview

Traumatic Brain Injury (TBI) is a leading cause of global morbidity and mortality. Early, reliable prognostic estimates support clinical decision-making, family communication, and treatment planning. 

This project implements an end-to-end **clinical prediction modelling pipeline** to predict six-month unfavourable functional outcomes (death, vegetative state, or severe disability on the Glasgow Outcome Scale) in adults with moderate-to-severe TBI using routinely collected admission data. Developed as part of the *MSc in Applied Statistical Learning and Health Informatics* at King's College London, the study adheres to modern clinical prediction standards—combining formal sample size justification, regularised modelling, repeated nested cross-validation, and independent external validation.

---

## Data Source

Data are derived from two large multicentre clinical trials from the **IMPACT** (International Mission for Prognosis and Analysis of Clinical Trials in TBI) collaboration (Steyerberg et al., 2008):

* **Development & Internal Validation Cohort:** US Tirilazad Trial ($N = 1,041$; unfavourable outcome prevalence = $38\%$)
* **External Validation Cohort:** International Trial ($N = 1,118$; unfavourable outcome prevalence = $41\%$)
* **Predictors:** 16 admission clinical, physiological, and CT imaging variables (demographics, injury mechanism, motor score, pupillary reactivity, hypoxia, hypotension, Marshall CT classification, tSAH, epidural haematoma, compressed cisterns, midline shift, systolic BP, glucose, pH, sodium, and haemoglobin).

---

## Methodology & Workflow

1. **Exploratory Analysis & Case-Mix Comparison**
   * Generated publication-style baseline descriptive tables (`gtsummary`) comparing the US and International cohorts.
   * Identified key clinical case-mix differences: the US cohort had a higher burden of systemic secondary insults (hypoxia: $27.0\%$ vs. $13.6\%$; hypotension: $21.6\%$ vs. $13.9\%$), whereas the International cohort had higher rates of structural brain injuries (tSAH: $52.7\%$ vs. $42.2\%$; epidural haematoma: $16.4\%$ vs. $8.5\%$; midline shift: $20.5\%$ vs. $16.0\%$).

2. **Minimum Sample Size Justification**
   * **Model Development:** Applied Riley et al. (2018, 2020) criteria via `pmsampsize` (19 candidate parameters after dummy-coding `cause`, conservative Cox-Snell $R^2 = 0.20$, prevalence $= 0.38$). Confirmed the US cohort ($n = 1,041$) exceeded the minimum requirement ($n = 757$).
   * **External Validation:** Applied Riley et al. (2024) criteria via `pmvalsampsize` using the optimism-adjusted C-statistic ($0.820$) and logit-transformed linear predictor distribution. Determined that while the International cohort ($n = 1,118$) was well-powered for O/E ($n = 554$) and C-statistic ($n = 277$) estimation, it was underpowered for narrow calibration slope precision ($n = 5,310$ required for a $0.2$ CI width).

3. **LASSO Logistic Regression & Hyperparameter Tuning**
   * Dummy-coded the 5-category injury mechanism variable (`cause`) into 4 indicators (19 candidate parameters total); treated ordinal clinical scores as continuous.
   * Fitted an L1-regularised (LASSO) logistic regression model (`glmnet` via `caret`) using parallelised grid search over $\lambda$ with **10-fold cross-validation repeated 10 times**, optimising for ROC AUC.
   * At the optimal penalty ($\lambda = 0.0179$), LASSO performed automatic feature selection—shrinking 6 parameters (`cause4`, `cause5`, `cause6`, `edh`, `d.sysbpt`, `ph`) to zero and retaining **13 clinically aligned predictors**.

4. **Internal Validation & Optimism Estimation**
   * Implemented a **repeated nested cross-validation** pipeline (5 outer folds; 10-fold inner loop repeated 10 times) to produce unbiased internal performance estimates.
   * Quantified model optimism ($\text{Apparent} - \text{Internal}$) across discrimination and classification metrics at a $0.5$ probability threshold.

5. **External Validation & Calibration**
   * Evaluated the locked US model on the unseen International cohort.
   * Assessed **discrimination** (ROC curve, AUC with 95% CI), **classification performance** (accuracy, sensitivity, specificity, PPV, NPV), and **calibration** (calibration-in-the-large/intercept, calibration slope, decile-binned plot, and flexible Loess-smoothed calibration curve).

---

## Key Results

### Model Performance Across Validation Stages ($0.5$ Classification Threshold)

| Metric | Apparent (US, $N = 1,041$) | Internal Nested CV (US) | External Validation (Int., $N = 1,118$) |
| :--- | :---: | :---: | :---: |
| **AUC (C-statistic)** | 0.834 | 0.820 | **0.794** (95% CI: 0.77–0.82) |
| **Accuracy** | 0.760 | 0.761 | 0.728 |
| **Sensitivity** | 0.575 | 0.580 | 0.553 |
| **Specificity** | 0.873 | 0.871 | 0.849 |
| **PPV** | 0.735 | 0.734 | 0.716 |
| **NPV** | 0.770 | 0.775 | 0.734 |

### Top Clinical Predictors Retained by LASSO
* **Traumatic Subarachnoid Haemorrhage (`tsah`):** $\text{OR} = 1.60$
* **Pupillary Reactivity (`d.pupil`):** $\text{OR} = 1.46$
* **Hypoxia (`hypoxia`):** $\text{OR} = 1.45$
* **Compressed Cisterns (`cisterns`):** $\text{OR} = 1.36$
* **Admission Motor Score (`d.motor`):** $\text{OR} = 0.65$ *(higher motor score = lower odds of unfavourable outcome)*

### Generalisability, Calibration & Clinical Readiness
* **Low Overfitting:** Minimal AUC optimism ($0.015$) between apparent and nested CV performance, with only a modest drop on the geographically distinct International cohort.
* **Strong Calibration:** External calibration intercept was **$0.05$** (95% CI: $-0.08$ to $0.19$) and calibration slope was **$1.19$** (95% CI: $1.03$ to $1.35$), with the Loess curve tracking closely to the ideal 45-degree line.
* **Clinical Limitation & Next Steps:** Despite strong discrimination and calibration, sensitivity remained low ($\sim 55\text{--}58\%$) at the default $0.5$ threshold, resulting in a high false-negative rate. Future work should focus on **decision-curve analysis and ROC-guided threshold optimisation** tailored to clinical risk tolerance, alongside validation in routine (non-trial) hospital cohorts.

---

## Tech Stack & R Packages

* **Modelling & Parallel Computing:** `glmnet`, `caret`, `doParallel`
* **Validation & Sample Size:** `pROC`, `CalibrationCurves`, `calibrate`, `pmsampsize`, `pmvalsampsize`
* **Data Wrangling & Reporting:** `dplyr`, `tidyr`, `reshape2`, `readxl`, `ggplot2`, `gtsummary`, `flextable`, `officer`, `broom`

---

## Repository Structure

```text
├── Analysis R Notebook.Rmd     # Full reproducible R Markdown analysis pipeline
├── Project Report.pdf          # Complete academic report, figures, and conference abstract
├── data/
│   └── imp_TBI.xlsx            # Imputed IMPACT TBI dataset (if shareable)
└── README.md                   # Project overview and documentation
```

---

## References

1. Steyerberg EW, Mushkudiani N, Perel P, et al. *Predicting outcome after traumatic brain injury: development and internal validation of prognostic models based on admission characteristics.* PLOS Medicine. 2008;5(8):e165.
2. Riley RD, Ensor J, Snell KIE, et al. *Calculating the sample size required for developing a clinical prediction model.* BMJ. 2020;368:m441.
3. Riley RD, Snell KIE, Archer L, et al. *Evaluation of clinical prediction models (part 3): calculating the sample size required for an external validation study.* BMJ. 2024;384:e074821.
