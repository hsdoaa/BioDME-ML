# BioDME-ML: A Machine Learning pipeline for detecting Diabetic Macular Edema based on key biomarker genes

BioDME-ML, a machine learning (ML) pipeline that deploy various ML models for detecting DME using genetic biomarkers. Those biomarkers are extracted from two gene expression datasets GSE160306 and GSE160308, a publicly available human retinal transcriptomic datasets on the NCBI Gene Expression Omnibus (GEO) for studying DR and DME. Each dataset contains 16 Non-Proliferative Diabetic Retinopathy (NPDR) samples without DME (control samples) and 10 DME samples (NPDR/PDR samples with DME). BioDME-ML identifies the Differentially expressed genes (DEGs) and further refines them through a hybrid feature selection method (that combines univariate feature selection with Anova F-test and Lasso embedded model-based selector) for selecting the optimized gene features set. Next the selected features are used to train multiple machine learning models integrated in Bi0DME-ML to classify samples into control or DME.

BioDME-ML is implemented in python. where  DEGs analysis is implemented in pydeseq: a python implementation of the DESeq2 method for differential expression analysis, while the hybrid feature selection approach using Anova combined with Lasso, and the ML models integrated in BioDME-ML are implemented in in  Scikit-learn python library 

BioDME-ML run in two phases:

5-fold cross validation testing of ML models on GSE160306 dataset

5-fold cross validation testing on a combination of GSE160306 and GSE160308 datasets (Integrated 5-fold cross validation testing).

# Running  BioDME-ML:

In order to run  BioDME-ML, the user has to choose one of the two BioDME-ML running phases mentioned above and run one of following python commands corresponding to the chosen running phase:

1-python gse1_cv.py               
To run 5-fold cross validation testing of SVM (best performing ML model) on GSE160306 dataset

Or 

2-python merge2gse_cv.py          
To run 5-fold cross validation testing of NN (best performing ML model) on a combination of GSE160306 and  GSE160308 datasets  


# Note:
- The user should include the count matrix (GSE160306_count_matrix.csv) and metadata (GSE160306_metadata.csv) files of GSE160306 dataset in the same path of gse1_cv.py
- The user should include the count matrix and metadata files of GSE160306 (GSE160306_count_matrix.csv and GSE160306_metadata.csv) and GSE160308 dataset (GSE160308_count_matrix.csv and GSE160308_metadata.csv) in the same path of merge2gse_cv.py 

We applied BioDME-ML pipeline to GSE160306 and GSE160308 datasets for identifying the DME biomarkers and using them with ML for DME detection. However, the user is free to apply  BioDME-ML pipeline to other GSE datasets related to other diseases following the instructions mentioned above for identifying the biomarkers of those diseases and detecting them using ML models integrated in BioDME-ML pipeline.


