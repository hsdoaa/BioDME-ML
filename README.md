# BioDME-ML: A Machine Learning pipeline for detecting Diabetic Macular Edema based on key biomarker genes

BioDME-ML, a machine learning (ML) pipeline that deploy various ML models for detecting DME using genetic biomarkers. Those biomarkers are extracted from two gene expression datasets GSE160306 and GSE160308, a publicly available human retinal transcriptomic datasets on the NCBI Gene Expression Omnibus (GEO) for studying DR and DME. Each dataset contains 16 Non-Proliferative Diabetic Retinopathy (NPDR) samples without DME (control samples) and 10 DME samples (NPDR/PDR samples with DME). BioDME-ML identifies the Differentially expressed genes (DEGs) and further refines them through a hybrid feature selection method (that combines univariate feature selection with Anova F-test and Lasso embedded model-based selector) for selecting the optimized gene features set. Next the selected features are used to train multiple machine learning models integrated in Bi0DME-ML to classify samples into control or DME.

BioDME-ML is implemented in python. where  DEGs analysis is implemented in pydeseq: a python implementation of the DESeq2 method for differential expression analysis, while the hybrid feature selection approach using Anova combined with Lasso, and the ML models integrated in BioDME-ML are implemented in in  Scikit-learn python library 

BioDME-ML run in two phases:

5-fold cross validation testing of ML models on GSE160306 dataset

5-fold cross validation testing on a combination of GSE160306 and GSE160308 datasets (Integrated 5-fold cross validation testing).
