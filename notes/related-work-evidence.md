# Related work evidence (Pima zero handling)

Compiled 2026-10-25 with AI-assisted search; verify anything marked unverified before citing.

## Papers cited by the example paper (Rajendra & Latifi 2021)

| Ref | Dataset | Zero handling | Protocol | Metrics | Headline |
|---|---|---|---|---|---|
| [3] Mujumdar & Vaidehi 2019 | **Not Pima**: 800 records, 10 attributes (adds Job Type), source unstated; class labels made by K-means on Glucose & Age (Sec IV.iii). Pima only as comparison (Table 4) | "we imputed missing values for few selected attributes like Glucose level, Blood Pressure, Skin Thickness, BMI and Age..." (Sec IV.ii, p. 295). Method unnamed; Insulin not listed | "Generate training set and test set randomly", no ratio (likely 70:30 from confusion matrix) | Acc, F1, P, R, confusion | LR 96%; on Pima LR 76%, best 77% |
| [6] Joshi & Chawan 2018 | No dataset named; "dimension of the feature is 7" (Pima has 8) | Not stated (pre-processing box in Fig. 1, never described) | Not stated | Accuracy only | SVM ~0.79, LR 0.78 |
| [8] Sisodia & Sisodia 2018 | Pima (per abstract) | **Full text not verified** | 10-fold CV claim unverified | P, Acc, F, R, ROC (abstract) | NB 76.30% |
| [9] Olaniyi & Khashman 2014 | Pima, 768 x 8 | **Zeros kept as real values**; only min-max normalization (Sec 2.4, p. 756; zeros visible in Tables 4-6) | Single split 500/268 | Accuracy only | Claims 82%, but Table 7 gives 228/268 = 85.1% |

Citation errors in the example paper: [6] is Vol. 5, Issue 11 (not "11(5)"); [9] co-author is Adnan **Khashman**.

## Citations

- [3] A. Mujumdar, V. Vaidehi, Procedia Comput. Sci. 165 (2019) 292-299. https://doi.org/10.1016/j.procs.2020.01.047 (full text verified)
- [6] T.N. Joshi, P.M. Chawan, Int. J. Technol. Res. Eng. 5(11) (2018) 4347-4350. No DOI (full text verified)
- [8] D. Sisodia, D.S. Sisodia, Procedia Comput. Sci. 132 (2018) 1578-1585. https://doi.org/10.1016/j.procs.2018.05.122 (abstract only; read it via ASU library)
- [9] E.O. Olaniyi, A. Khashman, Int. J. Sci. Eng. Res. 5(10) (2014) 754-759. No DOI (full text verified)

Theory:
- R. Mazumder, T. Hastie, R. Tibshirani, Spectral regularization algorithms for learning large incomplete matrices, JMLR 11 (2010) 2287-2322. https://jmlr.org/papers/v11/mazumder10a.html
- A.P. Dempster, N.M. Laird, D.B. Rubin, Maximum likelihood from incomplete data via the EM algorithm, JRSS-B 39(1) (1977) 1-22. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
- O. Troyanskaya et al., Missing value estimation methods for DNA microarrays, Bioinformatics 17(6) (2001) 520-525. https://doi.org/10.1093/bioinformatics/17.6.520 (abstract checked by the author 2026-11-29: SVDimpute, weighted KNNimpute and row average compared at 1-20% missing; KNNimpute more robust and sensitive than SVDimpute; both beat row average)
- R.J.A. Little, D.B. Rubin, Statistical Analysis with Missing Data, 3rd ed., Wiley, 2019. https://doi.org/10.1002/9781119482260

Prior imputation work on Pima (closest competitors):
- M. Maniruzzaman et al., Accurate diabetes risk stratification using machine learning: role of missing value and outliers, J. Med. Syst. 42(5):92 (2018). https://doi.org/10.1007/s10916-018-0940-7 (full text verified, PMC5893681). Median / group-median imputation, K2-K10 CV x10, 10 classifiers.
- Jain, Shukla, Khare, Analysis of various data imputation techniques for diabetes classification on PIMA dataset, IEEE SCEECS 2024. https://doi.org/10.1109/SCEECS61402.2024.10482050 (abstract only). Mean, median, kNN, MICE with DT/RF/SVC/GNB.
- L.O. Joel, W. Doorsamy, B.S. Paul, A comparative study of imputation techniques for missing values in healthcare diagnostic datasets, Int. J. Data Sci. Anal. 20(7) (2025) 6357-6373. https://doi.org/10.1007/s41060-025-00825-9 (abstract only; title and Pima inclusion checked by the author on the article page, 2026-11-29). 7 imputers incl. MissForest, MICE; RMSE/MAE at 10-25% injected missingness.

## Gap (honest version)

Imputation on Pima has been studied (median, kNN, MICE), so don't claim to be first. Not found in any search: a Pima study evaluating **Gaussian EM or low-rank/SVD (soft-impute)** completion against simple baselines with imputers fit **inside CV folds**, plus LR/SVM downstream. Phrase as "to our knowledge", not proven. Insulin's 374 zeros are plausibly MNAR (not measured for a reason) — discuss MCAR/MAR/MNAR.
