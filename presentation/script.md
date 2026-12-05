# Presentation script

26 slides, 2860 words, about 19 minutes at a normal reading pace. The time after each title is where the clock should be when that slide ends.

## 1. How Much Does Zero-Handling Matter?

*ends at 0:30*

Hi, I'm Edwin Huang, and this is my MAT 422 term project. I worked with the Pima Indians Diabetes dataset. The dataset has a lot of missing values that are recorded as zeros, and different papers deal with them in different ways. My project looks at how much that choice matters. I did the AI-agent track of the project and used Claude Code as the agent. I'll talk about how that went near the end.

## 2. Outline

*ends at 0:58*

This is the outline. I'll start with the problem and my hypotheses. Then I'll go over the methods, which are SVD imputation and maximum likelihood with the EM algorithm, both from this course. After that I'll explain how the experiments were set up, go through the results for each one, and finish with how I used the AI agent, the limitations, and my conclusions. The whole talk is about twenty minutes.

## 3. The Pima Indians Diabetes Dataset

*ends at 1:37*

The dataset has eight measurements for 768 women, including glucose, blood pressure, BMI and insulin, and whether each woman developed diabetes. The file has no blank entries, but five of the columns have zeros that are not possible. A blood pressure or a BMI of zero is not a real measurement, so these are missing values. The chart on the left shows how many there are. Insulin is zero in almost half of the rows and skin thickness in about thirty percent. Altogether there are 652 of these zeros, and only 392 of the 768 rows have none.

## 4. How Other Papers Handle the Zeros

*ends at 2:19*

Papers that use this dataset handle the zeros in different ways. Olaniyi and Khashman keep them as real values. The example paper for this course, by Rajendra and Latifi, replaces them with the column mean, and it does this before splitting the data into training and test sets, so the test data is used in preprocessing. Other papers use the median. The accuracies these papers report for standard classifiers are between about 74 and 79 percent, so they differ by a few points. The handling of the zeros could be part of that difference, and I wanted to measure how large its effect is.

## 5. Research Questions and Hypotheses

*ends at 3:07*

I had two questions. The first is about reconstruction: if I hide a value that I know, how close does each method get? The second is about prediction: does a better imputation method give a better classifier? I wrote four hypotheses in my research plan in October, before I had any code. H1 is that SVD and EM reduce the reconstruction error by more than 15 percent compared to the mean. H2 is that the imputation method changes the AUC by less than 0.02. H3 is that indicator features for missing values do not help. H4 is that the feature selection gain in the example paper is within noise. Before the results, think about which of these you expect to hold.

## 6. Why Are the Values Missing?

*ends at 3:49*

Before choosing a method I looked at whether the values are missing at random, since the methods make assumptions about that. This table compares the women with missing insulin to the women with recorded insulin. The women with missing insulin are about five years older on average and have had more pregnancies, so the values are not missing completely at random. Glucose is about the same in both groups, and the diabetes rate is also not significantly different. So the missingness depends on features that are observed, and it does not seem to be related to the outcome. This is relevant to H3 later.

## 7. Baseline Methods

*ends at 4:40*

The baseline is mean imputation, where each missing value is replaced by the mean of its column. The mean is the constant with the smallest squared error, but it does not use any of the other features. It also changes the data. If a fraction m of a column is missing, the correlation between that column and another feature is multiplied by the square root of one minus m. For insulin, m is 0.487, and the correlation between glucose and insulin is 0.58, so the formula gives 0.42. I checked this on the mean-filled data and got 0.42, and the heat map in the example paper shows 0.40. I also used the median, and k nearest neighbours, which fills a value with the average from the most similar patients.

## 8. SVD Imputation

*ends at 5:24*

The first method from the course is SVD imputation, based on the low-rank approximation from Section 1.4. If the features depend on a few underlying factors, the data matrix is close to low rank. By the Eckart-Young theorem, the best rank r approximation is the truncated SVD. Because the matrix has missing entries, the method is iterative. The missing entries are filled with the column means, the rank r SVD is computed, and only the missing entries are replaced with the reconstruction. This repeats until the values stop changing. I also used Soft-Impute, which subtracts a value lambda from every singular value instead of keeping only the first r.

## 9. EM Imputation (Maximum Likelihood)

*ends at 6:17*

The second method uses maximum likelihood from Section 2.4. I assume each row comes from a multivariate normal distribution with mean mu and covariance Sigma. With missing values there is no closed form for the estimates, so I use the EM algorithm. In the E-step, the missing values in each row are replaced by their expected value given the observed values, which is the first formula. The matrix in that formula is the regression coefficients of the missing features on the observed ones, so this step is a linear regression on the features observed in that row. In the M-step, mu and Sigma are updated, with an extra term C for the uncertainty in the imputed values. The log-likelihood increases at every iteration, and on this dataset it converged in 14 iterations.

## 10. Testing the Imputer Code

*ends at 7:00*

The SVD and EM imputers were written from scratch with numpy instead of using a library. To make sure they were correct, they were tested on synthetic data where the answer is known. For example, one test creates a matrix that is exactly rank 2, hides 20 percent of the entries, and checks that the SVD imputer recovers them. Another generates normal data with a known mean and covariance, hides 30 percent, and checks that EM recovers the parameters and that the log-likelihood never decreases. There are seven tests and they run each time the pipeline runs. One of them failed the first time, which I'll come back to.

## 11. Experiment Design

*ends at 7:46*

There are four experiments. E1 measures reconstruction error. The true value is only known where a value was recorded, so I use the 392 complete rows, hide some of the values, impute them, and compare to the true values. This is repeated for 20 random masks, and the masks follow the missing patterns in the real data. E2 and E3 measure classification with 10-fold cross-validation repeated 10 times, using logistic regression and an SVM. E4 repeats the comparison from the example paper over 100 random 70:30 splits. In all of them the imputer, the scaler and the classifier are fit only on the training data. The tuning parameters were chosen on separate validation masks.

## 12. E1: Choosing the SVD Rank

*ends at 8:34*

I'll start with choosing the rank for the SVD imputer. The x axis is the rank and the y axis is the reconstruction error on the validation masks. The dashed line is mean imputation. The yellow line is the SVD method on the raw data, as in my plan. It is worse than the mean at almost every rank, because insulin has much larger values than the other features. The red line standardizes the features first. Its best result is at rank 2, about 6 percent better than the mean, and for rank 3 and above it is worse than the mean. I think this is overfitting, since a row with insulin and skin thickness missing has only six observed values.

## 13. E1: Soft-Impute

*ends at 9:16*

Because the truncated SVD was overfitting, I added Soft-Impute, which shrinks the singular values. The red curve is its error for different values of lambda. It is much better than the truncated SVD and close to EM. The error is exactly the same for lambda from 0.05 to 0.30, which at first looked like a bug. It turned out that when lambda is smaller than the smallest singular value, none of the singular values become zero and lambda cancels out of the condition for the solution. So the completed matrix has full rank, and the improvement comes from the shrinkage, not from reducing the rank.

## 14. E1 Results: Reconstruction Error

*ends at 10:10*

These are the final results for E1 on 20 new masks. Lower is better. EM has the lowest error, 16.4 percent lower than mean imputation, and it was lower on all 20 masks. kNN and Soft-Impute are close. The truncated SVD from my plan is only 3.6 percent better than the mean, so H1 is not supported for SVD. For EM, the 16.4 percent is for normalized RMSE, where each feature's error is divided by its standard deviation. In the original units, where insulin has the largest errors, the reduction is 14.2 percent. So for EM the result is right around the 15 percent threshold and depends on which version of RMSE is used. I also repeated this with values hidden completely at random, and the ranking of the methods was the same.

## 15. Why Low Rank Does Not Fit This Data

*ends at 10:57*

This slide shows why the low-rank SVD did not work well here. The left side is the correlation matrix of the eight features for the complete rows. Only three pairs have a correlation above 0.5, which are age and pregnancies, BMI and skin thickness, and glucose and insulin. The right side shows how much variance each singular component explains. If the data were close to low rank, the first one or two components would explain most of the variance. Here the first two explain only 51 percent. So the data is not close to low rank, and a rank 2 approximation loses a lot of information. EM does not have this problem because it uses the full covariance matrix.

## 16. E2 Results: Classification

*ends at 11:36*

E2 looks at whether the imputation method changes classification. Each point is the mean test AUC for one imputation method over 100 folds, for logistic regression on the left and the SVM on the right. The shaded band is the 0.02 range from my hypothesis. All five imputers give almost the same AUC. The range is 0.0009 for logistic regression and 0.0025 for the SVM, which is smaller than the variation between repeats of the cross-validation. So H2 is supported. Computing the mean on all rows before splitting, like the example paper, only changed the AUC by 0.0001.

## 17. Why Better Imputation Did Not Improve Classification

*ends at 12:21*

EM reconstructs the values better than the mean, but it did not improve classification. I think the reason comes from the E-step formula. The imputed insulin value is a linear function of the other features in the same row, such as glucose, BMI and age. The classifier already has those features, so the imputed value does not give it any new information. Mean imputation fills in a constant, which also adds no information. The part of insulin that would help the classifier is the part that cannot be predicted from the other features, and none of the imputation methods can recover that. This was also my reasoning for H2 in the plan.

## 18. E3 Results: Missing-Value Indicators

*ends at 13:08*

E3 tests adding indicator features. For each of the five columns with zeros, I added a feature that is 1 if the value was missing and 0 otherwise. Each row in this figure is the change in AUC or accuracy after adding the indicators, with a 95 percent confidence interval. The changes are all close to zero. AUC went down slightly in every case. Accuracy went up a little for logistic regression and down a little for the SVM. With mean imputation all of the confidence intervals include zero, so H3 is supported. This matches what I showed on slide 6, where the diabetes rate was about the same for rows with missing and recorded values.

## 19. E4: Replicating the Example Paper

*ends at 13:54*

E4 is about the example paper. The authors create five new binary features, shown in the table. For example, NF1 is 1 if age is 30 or less and glucose is 140 or less. They keep eight of the thirteen features, which are shown in Figure 5 of their paper. On one 70:30 split, the accuracy of logistic regression goes from 0.7403 to 0.7532, and they conclude that feature selection improves performance. The test set has 231 patients, so this is a change from 171 correct to 174 correct, a difference of 3 patients on a single split. To test this, I ran the same comparison with the same eight features on 100 random splits.

## 20. E4 Results

*ends at 14:38*

This figure shows the result. The x axis is the accuracy with the paper's eight features minus the accuracy with the original eight, and the bars count the splits. The left panel follows the paper's procedure and the right panel computes the means on the training data only. The distribution is centered at zero. The mean gain is 0.0000, and the accuracy was higher in 47 splits and lower in 46. The dashed line is the gain reported in the paper, and 30 of my 100 splits had a gain at least that large. So a gain of that size can happen on a single split by chance, and H4 is supported.

## 21. Summary of Results

*ends at 15:19*

This table summarizes the four hypotheses. H1 was not supported for SVD, and for EM it was close to the threshold. H2, H3 and H4 were supported. The second table compares my results with the example paper. My logistic regression accuracy with the original features averaged 0.768 over 100 splits, with a range from 0.675 to 0.827. The paper's value of 0.7403 is inside that range. The gain from feature selection was 0.0129 in the paper and 0.0000 in my experiment. Overall, the imputation method made a difference for reconstructing the values, but it did not make a difference for classification.

## 22. AI Agent Workflow

*ends at 16:04*

For the AI-agent track I used Claude Code. The research questions, hypotheses and experiment designs came from my research plan. The agent read the plan and the data and proposed the details that the plan did not specify, such as how to hide the values in E1 and which error metric to use. It then wrote the Python code, ran it, looked at the output, and made changes when there were problems. The whole project can be rerun with one command, and when I ran it on my own computer all the tables matched. There were seven rounds of finding and fixing problems. These are documented in the repository along with the prompts.

## 23. AI Errors and Corrections

*ends at 16:53*

The agent made several errors. The first SVD imputer stopped at its iteration limit before converging and returned wrong values. This was found because the rank 2 test failed. The agent also suggested using the log of insulin for EM, which made the error higher, so it was removed. After the project was mostly done, I had a second agent review it independently. That review found two larger problems. E4 had used the wrong set of eight features, because the first agent could not read the figure in the paper. With the correct features the gain changed from 0.0052 to 0.0000. It also found that H1 for EM only passed with the normalized metric, which the agent had chosen. Both were corrected.

## 24. Limitations

*ends at 17:32*

There are several limitations. The reconstruction error was measured only on the complete rows, because that is where the true values are known. The incomplete rows have older women with more pregnancies, so the errors could be different for them. The normal distribution is not a good fit for insulin, which is very skewed. The classification results are only for logistic regression and an SVM, and tree-based models might respond differently to the imputation method. This is also one small dataset where the features are not strongly correlated, so the results might be different on other data.

## 25. Conclusions and Future Work

*ends at 18:18*

To conclude, EM imputation was the best method for reconstructing the missing values, about 14 to 16 percent better than mean imputation. The rank-truncated SVD did not work well because the data is not close to low rank, and Soft-Impute worked better because of the shrinkage. For classification with logistic regression and an SVM, the imputation method did not change the results, so mean imputation on the training data is enough. The feature selection gain in the example paper did not hold over 100 splits. For future work I would try multiple imputation, tree-based classifiers, and datasets with stronger correlations. I also learned to test code on cases with known answers and to have results checked independently.

## 26. Questions

*ends at 19:04*

I have a few questions to end with. Earlier I asked which hypotheses you expected to be supported, and the result was three of the four, with H1 only partly. Another question is when better imputation is still worth doing if it does not improve classification. I think it matters when the imputed values are used directly, for example to report average insulin levels. The last one is how much AI results should be checked. In this project the independent review changed two of my results, so I think it is necessary. The code, data and report are in the repository on the slide. Thank you, and I'm happy to answer any questions.

---

## Backup slide 27: Checking the Size of the E1 Improvement

Not part of the timed talk. Use it if someone asks why the improvement is about 16%.

I wanted to check whether an improvement of about 16 percent is reasonable. If one feature is predicted from another feature with correlation r, the largest possible reduction in RMSE is one minus the square root of one minus r squared. Skin thickness and BMI have a correlation of 0.66, which gives 25 percent, and EM got 23 percent. Insulin and glucose have a correlation of 0.58, which gives 19 percent, and EM got 14 percent. So the results are close to what the correlations allow. I also tried running EM on the log of insulin, because insulin is very skewed. The error was higher. The reason is that converting back from the log scale gives the median, which is lower than the mean for skewed data, and RMSE is minimized by the mean.
