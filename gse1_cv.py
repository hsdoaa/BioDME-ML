import GEOparse
import pandas as pd

import os
import pickle as pkl

import numpy as np
import pandas as pd

from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from pydeseq2.utils import load_example_data


import logging
import warnings

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

FIG_SAVE_KWARGS = dict(dpi=300, bbox_inches="tight", facecolor="white")


def annotate_results(res: pd.DataFrame) -> pd.DataFrame:
    res = res.copy()
    res["neg_log10_padj"] = -np.log10(res["padj"].clip(lower=1e-300))
    res["significant"]    = (res["padj"] < 0.05) & (res["log2FoldChange"].abs() > 1.0)
    #res["significant"]    = (res["padj"] < 0.05) & (res["log2FoldChange"].abs() > 1.0)
    res["direction"]      = np.where(
        ~res["significant"], "NS",
        np.where(res["log2FoldChange"] > 0, "Up", "Down")
    )

    n_up   = (res["direction"] == "Up").sum()
    n_down = (res["direction"] == "Down").sum()
    log.info("Significant DE genes — Up: %d | Down: %d", n_up, n_down)
    return res

def get_top50(res: pd.DataFrame) -> pd.DataFrame:
    """Top 50 by adjusted p-value (ties broken by |LFC|)."""
    sig = res.dropna(subset=["padj"])
    sig = sig.sort_values(["padj", "log2FoldChange"],
                          key=lambda c: c if c.name != "log2FoldChange" else c.abs(),
                          ascending=[True, False])
    return sig.head(50)




def vst_normalise(counts: pd.DataFrame) -> pd.DataFrame:
    lib = counts.sum(axis=1)
    return np.log2(counts.div(lib, axis=0) * 1e6 + 1)


def load_data(n_top: int = 20):
    counts = pd.read_csv("merged_count_matrix.csv", index_col=0)
    meta   = pd.read_csv("merged_metadata.csv",   index_col=0)
    top50  = pd.read_csv("top50_genes.csv", index_col=0)
    #top50  = pd.read_csv("merged_top50_genes.csv", index_col=0) #make index column equal to symbol column (col#7) instead of ensmble _d column (col 0)

    common = counts.index.intersection(meta.index)
    counts = counts.loc[common]
    meta   = meta.loc[common]

    expr   = vst_normalise(counts)
    top_genes = top50.index[:n_top].tolist()
    top_genes = [g for g in top_genes if g in expr.columns]

    X = expr[top_genes]
    #y = meta["Condition_x"].map({"DME": 1, "Control": 0})
    y = meta["Condition"].map({"DME": 1, "Control": 0})

    log.info("Feature matrix: %d samples × %d genes", *X.shape)
    return X, y, top_genes, top50


def train_and_evaluate(X: pd.DataFrame, y: pd.Series, classifier):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    #######################################################################  
    # 2. Scale features (Mandatory for LASSO)
    scaler = StandardScaler()
    feature_names= X.columns
    X_scaled = scaler.fit_transform(X)

    #anova = SelectKBest(score_func=f_classif, k=20)

    selector1 = SelectKBest(score_func=f_classif, k=20)

    # 3. Fit and transform the data
    X_selected = selector1.fit_transform(X, y)
    

    lasso = LassoCV(cv=5, random_state=42)
    #lasso = Lasso(alpha=0.1)
    #selector = SelectFromModel(lasso, prefit=True)
    ## 1. Define the un-fitted Lasso model for selection
    selector = SelectFromModel(lasso, prefit=False)
    lasso.fit(X_selected, y)

    # 1. Create a Series of coefficients
    coef = pd.Series(lasso.coef_, index=feature_names)

    # 2. Filter for features selected (non-zero coefficients)
    selected_features = coef[coef != 0]

    # 3. Rank by absolute magnitude in descending order
    feature_ranking = selected_features.abs().sort_values(ascending=False)
    #############################################################################

    pipeline = Pipeline([
        ("scaler", scaler), ('feature_selection', selector),classifier]) 

    tprs, aucs, accs, f1s, mccs = [], [], [], [], []
    mean_fpr = np.linspace(0, 1, 200)
    fold_importances = []

    #######################################################################
    scoring = ["precision", "recall"]

    # 4. Perform K-Fold cross-validation (e.g., cv=5 folders)
    scores = cross_validate(pipeline, X, y, cv=5, scoring=scoring)

    #####################################################################

    log.info("Running 5-fold stratified cross-validation …")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        pipeline.fit(X_tr, y_tr)
        y_prob = pipeline.predict_proba(X_te)[:, 1]
        y_pred = pipeline.predict(X_te)
        print(f"Accuracy Score: {accuracy_score(y_te, y_pred):.4f}\n")
        print(classification_report(y_te, y_pred))
        acc = accuracy_score(y_te, y_pred)
        cr=classification_report(y_te, y_pred)
        cm=confusion_matrix(y_te, y_pred)
        fpr, tpr, _ = roc_curve(y_te, y_prob)
        roc_auc     = auc(fpr, tpr)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        aucs.append(roc_auc)
        accs.append(accuracy_score(y_te, y_pred))
        f1s.append(f1_score(y_te, y_pred))
        mccs.append(matthews_corrcoef(y_te, y_pred))
        ################################################################
        # Get names of selected probes/genes
        #k_features = 20
        #selected_indices = selector.get_support(indices=True)
        #selected_features = X.columns[selected_indices]
        #print(f"\nTop {k_features} Selected Features (Probes):")
        #print(list(selected_features))


        # 1. Create a pandas DataFrame for the feature scores
        #feature_scores = pd.DataFrame({
        #'Feature': X.columns,
        #'Score': selector.scores_
        #})

        # 2. Sort the features by score in descending order
        #feature_scores = feature_scores.sort_values(by='Score', ascending=False)

        ################################################################

        log.info("  Fold %d – AUC=%.3f  Acc=%.3f  F1=%.3f", fold, roc_auc,
                 accs[-1], f1s[-1])

    # ── Aggregate feature importances ────────────────────────────────────────
    
    #mean_selected = selected_features.importances_mean
    #std_selected  = selected_features.importances_std

    metrics = {
        "mean_precision": float(np.mean(scores["test_precision"])),
        "mean_recall": float(np.mean(scores["test_recall"])),
        "mean_auc"      : float(np.mean(aucs)),
        "std_auc"       : float(np.std(aucs)),
        "mean_accuracy" : float(np.mean(accs)),
        "std_accuracy"  : float(np.std(accs)),
        "mean_f1"       : float(np.mean(f1s)),
        "std_f1"        : float(np.std(f1s)),
        "mean_mcc"      : float(np.mean(mccs)),
        "std_mcc"       : float(np.std(mccs)),
        "fold_aucs"     : [float(a) for a in aucs],
    }
    # 5. Extract and compute the mean of all folders
    # Calculate mean precision and recall
    #mean_precision = np.mean(scores["test_precision"])
    #mean_recall = np.mean(scores["test_recall"])

    #print(f"Mean Precision: {mean_precision:.4f}")
    #print(f"Mean Recall: {mean_recall:.4f}")

    #return mean_fpr, tprs, aucs, mean_selected, std_selected, metrics 

    #return mean_fpr, tprs, aucs, scaler, selector,selected_features, feature_scores,metrics #
    return mean_fpr, tprs, aucs, scaler, selector,selected_features, feature_ranking,metrics,cr 

#  Plot 4a – ROC Curve
# ────────────────────────────────────────────────────────────────────────────

def plot_roc(mean_fpr, tprs, aucs) -> None:
    log.info("Generating ROC curve …")

    mean_tpr        = np.mean(tprs, axis=0)
    mean_tpr[-1]    = 1.0
    mean_auc        = auc(mean_fpr, mean_tpr)
    std_auc         = np.std(aucs)
    std_tpr         = np.std(tprs, axis=0)

    fig, ax = plt.subplots(figsize=(8, 7))

    # Individual fold curves (light)
    for i, tpr in enumerate(tprs):
        ax.plot(mean_fpr, tpr, lw=1, alpha=0.25, color="#E63946")

    # Mean ROC
    ax.plot(
        mean_fpr, mean_tpr,
        color="#C1121F", lw=2.5,
        label=f"Mean ROC (AUC = {mean_auc:.3f} ± {std_auc:.3f})",
    )

    # ± 1 SD band
    tpr_upper = np.minimum(mean_tpr + std_tpr, 1)
    tpr_lower = np.maximum(mean_tpr - std_tpr, 0)
    ax.fill_between(mean_fpr, tpr_lower, tpr_upper,
                    alpha=0.18, color="#E63946", label="± 1 SD")

    # Chance line
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5, label="Random chance")

    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curve — SVM Classifier\n"
                 "Top-20 DE Genes | 5-Fold Cross-Validation",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11, framealpha=0.9)

    plt.tight_layout()
    #out = os.path.join(Generated_Figures, "roc_curve.png")
    out = os.path.join(os.getcwd(), "Generated_Figures", "roc_curve.png")
    plt.savefig(out, **FIG_SAVE_KWARGS)
    plt.close()
    log.info("Saved → %s", out)



#########################################################################
counts1 = pd.read_csv("GSE160306_count_matrix.csv", index_col=0)
meta1   = pd.read_csv("GSE160306_metadata.csv",   index_col=0)
#counts2 = pd.read_csv("GSE160308_count_matrix.csv", index_col=0)
#meta2   = pd.read_csv("GSE160308_metadata.csv",   index_col=0)

###################################################################################
# تعيين عمود معرف الجينات كـ Index
#counts1.set_index(counts1.columns[0], inplace=True)
#counts2.set_index(counts2.columns[0], inplace=True)
#meta1.set_index(meta1.columns[0], inplace=True)
#meta2.set_index(meta2.columns[0], inplace=True)


# 2. تدوير المصفوفتين لتصبح (الصفوف = العينات، الأعمدة = الجينات/الميزات)
#counts1_T = counts1.T
#counts2_T = counts2.T
#meta1_T = meta1.T
#meta2_T = meta2.T

# 3. دمج المصفوفتين بناءً على العينات المشتركة (Inner Join)
# هذا يضمن أن العينة التي نقوم بتدريب النموذج عليها تمتلك بيانات mRNA و miRNA معاً

#count_combined =counts1
#count_combined = pd.merge(counts1, counts2, left_index=True, right_index=True, how='inner')
count_combined=counts1
meta_combined = meta1
#meta_combined = pd.merge(meta1, meta2, left_index=True, right_index=True, how='inner')
print(count_combined.shape)
print(meta_combined .shape)
print(count_combined.head())
print(meta_combined .head())

#count_combined.reset_index(drop=True, inplace=True)
print(".............")

# To deop NaN values
count_combined=count_combined.dropna()

print(count_combined.shape)

#to Keep samples of sum values >0
count_combined= count_combined[count_combined.iloc[:, 1:].sum(axis=1)>0]

print(count_combined.index)
count_combined.index.name = 'Sample_ID'

print(count_combined.head())
print(count_combined.index.name)

#print(count_combined.head())

#Ensure the index matches your count matrix samples
#print(expression_df.index.equals(metadata_df.index))
####################################################################################

count_combined = count_combined .round().astype(int)
#inference = DefaultInference(n_cpus=8)
dds = DeseqDataSet(
    counts=count_combined,
    metadata=meta_combined ,
    design_factors="Condition")

print(dds.var)
print(dds.obs)
print(dds.X)

print("#######################")
dds.fit_size_factors()
dds.obs["size_factors"]
print("@@@@@@@@@@@@@@@@@@@@@@@@@")
dds.fit_genewise_dispersions()

dds.var["genewise_dispersions"]

print("@@@@@@@@@@@@@@@@@@@@@@@@@")
dds.fit_dispersion_trend()
dds.uns["trend_coeffs"]
dds.var["fitted_dispersions"]

print("@@@@@@@@@@@@@@@@@@@@@@@@@")
dds.fit_dispersion_prior()
print(
    f"logres_prior={dds.uns['_squared_logres']}, sigma_prior={dds.uns['prior_disp_var']}"
)


dds.fit_MAP_dispersions()
dds.var["MAP_dispersions"]
dds.var["dispersions"]

dds.fit_LFC()
dds.varm["LFC"]

dds.calculate_cooks()
if dds.refit_cooks:
    # Replace outlier counts
    dds.refit()

# Compare tumor_A vs normal
#ds = DeseqStats(dds, contrast=['Condition_x', 'Control', 'DME'])
ds = DeseqStats(dds, contrast=['Condition', 'Control', 'DME'])
print(ds.summary())
#res_df_A = ds.results_df
print("@@@@@@@@@@@@")
ds.run_wald_test()
print(ds.p_values)
print("@@@@@@@@@@@@")
if ds.cooks_filter:
    ds._cooks_filtering()
print(ds.p_values)
print("@@@@@@@@@@@@")
if ds.independent_filter:
    ds._independent_filtering()
else:
    ds._p_value_adjustment()

print(ds.padj)

print("@@@@@@@@@@@@")

print(ds.summary())

print("@@@@@@@@@@@@")

print(dds.obsm["design_matrix"].columns)

#print(ds.lfc_shrink(coeff='Condition_x[T.DME]'))
print(ds.lfc_shrink(coeff='Condition[T.DME]'))

print("==========")
dds.deseq2()

#stat_Res=DeseqStats(dds,n_cpus=8, contrast=['Condition_x','Control','DME'])
stat_Res=DeseqStats(dds,n_cpus=8, contrast=['Condition','Control','DME'])

#res_df_A=stat_Res

print(stat_Res)

print(stat_Res.summary())
print("**************")

res=stat_Res.results_df
print(res)

print("WWWWWW")

#filter gene wuth baseMean>=10
res= res[res.baseMean >= 10]

print(res)
#To remove NaN values 
res= res.dropna()

print(res)

print("**************")

print("==========")

#find significnt genes with padj < 0.05 and log2FoldChange) > 0.5
sigs = res[(res.padj < 0.05) & (abs(res.log2FoldChange) > 1.00)] #0.5
print(sigs)
sigs['direction']=np.where(sigs["log2FoldChange"] > 0, "Up", "Down")
print(type(sigs))
print(sigs)

print("&&&&&&&&&&&&&&")

from sanbomics.tools import id_map
mapper = id_map(species = 'human')
res['Symbol'] = res.index.map(mapper.mapper)

sigs['Symbol']=sigs.index.map(mapper.mapper)



print(res)
print(sigs)

print("3333333333333333333", type(res))
print("4444444444444444444", type(sigs))
print("==========")

#filter significant genes

sigs['Symbol'] = sigs.index.map(mapper.mapper)
print(sigs)
print("3333333333333333333", type(sigs))


print(f"Identified {len(sigs)} significantly altered genes in DME.")

###########################     
print("**************")
import scanpy as sc
import matplotlib.pyplot as plt
print(dds)
      
sc.tl.pca(dds)
#sc.pl.pca(dds, color = 'Condition_x', size = 200)
sc.pl.pca(dds, color = 'Condition', size = 200)
plt.show()  # Forces the plot window to open

############GSEA
#import gseapy as gp
#from gseapy.plot import gseaplot

#ranking = res[['Symbol', 'stat']].dropna().sort_values('stat', ascending = False)
#print(ranking)
#print("==========")
#ranking = ranking.drop_duplicates('Symbol')
#print(ranking)

##################################################################################
#heatmap
import numpy as np
import seaborn as sns

print(dds.layers['normed_counts'])

dds.layers['log1p'] = np.log1p(dds.layers['normed_counts'])

print(dds.layers['log1p'])

print(sigs)

dds_sigs = dds[:, sigs.index]
print(dds_sigs)

grapher = pd.DataFrame(dds_sigs.layers['log1p'].T,
                       index=dds_sigs.var_names, columns=dds_sigs.obs_names)
grapher.index = grapher.index.map(mapper.mapper)
sns.clustermap(grapher, z_score=0, cmap = 'RdYlBu_r')
plt.show() 

with open('senGPT.txt') as f:
    senGPT = [x.strip() for x in list(f)]
print(senGPT)
print(sigs[sigs.Symbol.isin(senGPT)].index)
dds_sub = dds[:, sigs[sigs.Symbol.isin(senGPT)].index]
print(dds_sub)
grapher = pd.DataFrame(dds_sub.layers['log1p'].T,
                       index=dds_sub.var_names, columns=dds_sub.obs_names)
grapher.index = grapher.index.map(mapper.mapper)
print(grapher)
ax = sns.clustermap(grapher, z_score=0, cmap = 'RdYlBu_r', figsize=(4,4))

plt.show()
##################################################################################

#volcano plot

#keyword: Draw volcano plot of DEGs python

print(type(res))
print(res)
print(type(sigs))
print(sigs)

#To remove NaN values before making a volcano plot
#res= res.dropna(subset=['log2FoldChange', 'padj'])
res= res.dropna()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 2. تحويل قيم padj إلى مقياس neg_log10_padj للرسم البياني
res['neg_log10_padj'] = -np.log10(res['padj'])

# 3. تحديد حدود القطع (Cut-off thresholds) حسب طلبك
fc_thresh = 1.00        # حد الـ log2FoldChange
padj_thresh = 0.05      # حد الـ Adjusted p-value (FDR)
neg_log_thresh = -np.log10(padj_thresh)

# 4. تصنيف الجينات بناءً على الشروط الجديدة
res['status'] = 'Not Significant'
res.loc[(res['log2FoldChange'] > fc_thresh) & (res['padj'] < padj_thresh), 'status'] = 'Upregulated'
res.loc[(res['log2FoldChange'] < -fc_thresh) & (res['padj'] < padj_thresh), 'status'] = 'Downregulated'

print("VVVVVVVVVVVV")

print(res[res['status']=='Not Significant'])
print(res[res['status']=='Upregulated'])
print(res[res['status']=='Downregulated'])
          
print("VVVVVVVVVVVV")
          
# 5. بناء الرسم البياني (Volcano Plot)
plt.figure(figsize=(9, 7), dpi=100)

# تحديد الألوان لكل مجموعة
colors = {'Not Significant': 'lightgrey', 'Upregulated': '#d62728', 'Downregulated': '#1f77b4'}

# رسم النقاط لكل مجموعة بشكل منفصل
for status, group_data in res.groupby('status'):
    plt.scatter(
        group_data['log2FoldChange'], 
        group_data['neg_log10_padj'], 
        label=status, 
        color=colors[status], 
        alpha=0.75, 
        edgecolors='none', 
        s=25
    )

# إضافة خطوط حدود القطع (Cut-off Lines)
plt.axvline(x=fc_thresh, color='black', linestyle='--', linewidth=1, alpha=0.7)
plt.axvline(x=-fc_thresh, color='black', linestyle='--', linewidth=1, alpha=0.7)
plt.axhline(y=neg_log_thresh, color='black', linestyle='--', linewidth=1, alpha=0.7)

# تسمية المحاور والعناوين وتنسيقها
plt.xlabel('$\log_{2}$ Fold Change', fontsize=12)
plt.ylabel('$-\log_{10}$ Adjusted p-value (FDR)', fontsize=12) # تعديل اسم المحور ليظهر padj
plt.title('Volcano Plot of DEGs (using FDR/padj)', fontsize=14, fontweight='bold')
plt.legend(loc='upper right', frameon=True)
plt.grid(True, linestyle=':', alpha=0.5)

# [اختياري]: كتابة أسماء أعلى 5 جينات متميزة إحصائياً على الرسم
top_genes = res[res['status'] != 'Not Significant'].sort_values('padj').head(5)
for _, row in top_genes.iterrows():
    plt.text(row['log2FoldChange'] + 0.1, row['neg_log10_padj'] + 0.1, row['Symbol'], fontsize=9, weight='semibold')

# حفظ وإظهار الرسم
plt.tight_layout()
plt.savefig('volcano_plot_padj.png', dpi=300)
plt.show()
####################################################################################

##################################################################################

#Machine learning

from sklearn.ensemble          import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

from sklearn.model_selection   import StratifiedKFold
from sklearn.preprocessing     import label_binarize, StandardScaler, MinMaxScaler
from sklearn.metrics           import (
    roc_curve, auc,
    accuracy_score, f1_score, matthews_corrcoef,
    classification_report,confusion_matrix
)

from sklearn.pipeline          import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import SelectKBest, f_classif,chi2
from sklearn.linear_model import LassoCV
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import cross_validate


#classifier=("rf", RandomForestClassifier())
classifier =("svm", SVC(probability=True))
#classifier = ("LR",LogisticRegression())
#classifier = ("KNN",KNeighborsClassifier())
#classifier = ("NN",MLPClassifier())
#classifier  = ("NB",GaussianNB())
#classifier = ("xgbbost",XGBClassifier())



meta_combined.to_csv('merged_metadata.csv')

count_combined.to_csv('merged_count_matrix.csv')

# ── Top 50 genes ──────────────────────────────────────────────────────────
#top50 = get_top50(res)
top50=sigs.head(50)    
top50=top50.dropna() 
top50.to_csv("GSE160306_top50_genes.csv")
print(top50.head())


X, y, top_genes, top50 = load_data(n_top=20)

print("8888888888888888888888888")
print(type(X))
print(type(y))
print("8888888888888888888888888")
print(X.shape)
print(y.shape)
print("8888888888888888888888888")
print(y)
print("8888888888888888888888888")

#mean_fpr, tprs, aucs, mean_imp, std_imp, metrics = train_and_evaluate(X, y, classifier) #feature_importance


mean_fpr, tprs, aucs, scaler, selector, selected_features,feature_ranking, metrics,cr = train_and_evaluate(X, y, classifier)

print(selected_features)


print("99999999999")
print(selected_features)
print(type(selected_features))
#print(selected_features.head())

# Convert standard Index object to a DataFrame
#selected_features_df= selected_features.to_frame(index=False, name='Selected_features')
selected_features_df= selected_features.to_frame(name='Selected_features')  #convert selected_features series to dataframe

selected_features_df.to_csv("selected_features.csv")

print("888888888888888")
print(selected_features_df.columns)
selected_features_df['Symbol']=selected_features_df['Selected_features'].map(mapper.mapper)

selected_features_df.to_csv("selected_features.csv")

print(type(feature_ranking)) #series type
print(feature_ranking)


feature_ranking.index.name = "Gene" #To add name to a Series column
feature_ranking.name = "Score"
feature_ranking = feature_ranking.to_frame()
# Creates a new DataFrame with the index as a column
feature_ranking = feature_ranking.reset_index()
print(type(feature_ranking))
print(feature_ranking)

feature_ranking['Symbol']=feature_ranking['Gene'].map(mapper.mapper)
feature_ranking= feature_ranking.set_index('Symbol')


# ── Plots ─────────────────────────────────────────────────────────────────
plot_roc(mean_fpr, tprs, aucs)

'''
# 4. Plot the ranked features
plt.figure(figsize=(10, 6))
feature_ranking.plot(kind='barh', color='teal', edgecolor='black')
plt.title('Feature Ranking by LASSO Coefficients')
plt.xlabel('Absolute Coefficient Value')
plt.ylabel('Features')
plt.gca().invert_yaxis()  # Top feature at the very top
plt.tight_layout()
plt.legend([]) #To remove legend
plt.show()

'''
########################################

# ── Feature importance table ──────────────────────────────────────────────
print("000000000000000")
print(feature_ranking.index)
print(feature_ranking.head())
feature_ranking['Symbol']=feature_ranking['Gene'].map(mapper.mapper)
feature_ranking['direction']=[top50.loc[g, "direction"] for g in selected_features.index] #selected_features.index instead of top_genes.index
print("99999999999")
print(feature_ranking.head())



feature_ranking.to_csv("feature_ranking_lasso.csv", index=False)

color_map = {"Up": "#E63946", "Down": "#457B9D", "NS": "#AAAAAA"}
colors = feature_ranking["direction"].map(color_map)
print(colors)
print("MMMMMMMMMMMMM")


# 3. Plot the top k features
# Plotting
import matplotlib.patches as mpatches
red_patch = mpatches.Patch(color="#E63946", label="Up-regulated in DME")
blue_patch = mpatches.Patch(color="#457B9D", label="Down-regulated DME")

features = feature_ranking['Symbol'].to_numpy()
importances = feature_ranking['Score'].to_numpy()
indices = np.argsort(importances)




fig, ax = plt.subplots(figsize=(10, 6))
#plt.figure(figsize=(10, 6))
#ax=sns.barplot(x='Score', y='Feature', data=feature_scores.head(20), palette='viridis')
ax.barh(range(len(indices)), importances[indices], color=colors, edgecolor='black')
ax.set_yticks(range(len(indices)), features[indices])
#plt.title(f'Top {20} Selected Features based on SelectKBest Scores')
ax.set_title('Top selected gene features based on Lasso Scores')
#plt.xlabel('ANOVA F-value Score')
ax.set_xlabel('Feature Ranking by LASSO Coefficients-Score')
#plt.ylabel('Feature Name')
ax.set_ylabel('Feature Name')
ax.legend(handles=[red_patch, blue_patch],loc="lower right", fontsize=10, framealpha=0.9,)
fig.tight_layout()
plt.show()



#feature_ranking = feature_ranking.reset_index()

# ── Results summary ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MACHINE LEARNING RESULTS  (5-Fold CV)")
print("=" * 60)
print(f"Mean Precision: {metrics['mean_precision']:.4f}")
print(f"Mean Recall: {metrics['mean_recall']:.4f}")
print(f"  AUC      : {metrics['mean_auc']:.4f}  ±  {metrics['std_auc']:.4f}")
print(f"  Accuracy : {metrics['mean_accuracy']:.4f}  ±  {metrics['std_accuracy']:.4f}")
print(f"  F1 Score : {metrics['mean_f1']:.4f}  ±  {metrics['std_f1']:.4f}")
print(f"  MCC      : {metrics['mean_mcc']:.4f}  ±  {metrics['std_mcc']:.4f}")
print(f"\n  Per-fold AUC: {['%.3f' % a for a in metrics['fold_aucs']]}")
print(f"\n  Top 5 predictive genes:")
for _, row in feature_ranking.head().iterrows():
#for _, row in feature_ranking.head().items():    
    #print(f"    {row['Symbol']:15s}  importance={row['Score']:.4f} ± {row['std']:.4f}")
    print(f"    {row['Symbol']:15s}  importance={row['Score']:.4f}")
print("=" * 60 + "\n")

print("//////////////////////////")

print("//////////////////////////")


#Show number if upregulated versus number of downregulated genes

res = annotate_results(res)
sigs = annotate_results(sigs)

print("no of significanct genes=",len(sigs))

print(classifier)
print(scaler)
print(selector)




'''
###########################################################
# 1. تحميل مصفوفات التعبير الجيني 
# (افترضنا أن الصفوف هي الجينات والأعمدة هي العينات Sample IDs)
df_mrna = pd.read_csv("GSE160306_series_matrix.txt", sep="\t", skiprows=lambda x: x < 30 or x > 60) # تخطي الميتا داتا العلوية
df_mirna = pd.read_csv("GSE160308_series_matrix.txt", sep="\t", skiprows=lambda x: x < 30 or x > 60)

# تعيين عمود معرف الجينات كـ Index
df_mrna.set_index(df_mrna.columns[0], inplace=True)
df_mirna.set_index(df_mirna.columns[0], inplace=True)

# 2. تدوير المصفوفتين لتصبح (الصفوف = العينات، الأعمدة = الجينات/الميزات)
df_mrna_T = df_mrna.T
df_mirna_T = df_mirna.T

# 3. دمج المصفوفتين بناءً على العينات المشتركة (Inner Join)
# هذا يضمن أن العينة التي نقوم بتدريب النموذج عليها تمتلك بيانات mRNA و miRNA معاً
X_combined = pd.merge(df_mrna_T, df_mirna_T, left_index=True, right_index=True, how='inner')

print("===============")

print(X_combined.head())
print("===============")

print(f"عدد العينات المشتركة بعد الدمج: {X_combined.shape[0]}")
print(f"إجمالي عدد الميزات (الجينات المدمجة): {X_combined.shape[1]}")

# 4. تجهيز عمود الهدف (Target Label) بناءً على الميتا داتا الخاصة بالعينات
# (تستخرج الحالات السريرية عادة من ملف الخصائص phenoData)
# كمثال توضيحي نقوم بإنشاء لستة تعبر عن الحالات (يجب استبدالها بالقيم الحقيقية من الدراسة):
# 0 = Control / No DME, 1 = DME
# sample_status = [...] 

# لغرض الكود سنفترض وجود قاموس يحوي الحالات السريرية لمعرفات العينات:
# y = np.array([sample_status_dict[sample] for sample in X_combined.index])
y = np.random.choice([0, 1], size=X_combined.shape[0]) # (تأكدي من وضع الـ Labels الحقيقية هنا)
df1 = pd.DataFrame(y)
print(df1 .head())

print("===============")
# 5. تقسيم البيانات المدمجة إلى تدريب واختبار (Train/Test Split)
# نستخدم stratify للتأكد من توزيع نسب الـ DME بشكل متساوٍ في المجموعتين
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y, test_size=0.25, random_state=42, stratify=y
)

print(f"حجم مجموعة التدريب: {X_train.shape[0]} عينة")
print(f"حجم مجموعة الاختبار: {X_test.shape[0]} عينة")

# 6. تدريب نموذج مبدئي وتقييمه
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# التنبؤ والتقييم
y_pred = model.predict(X_test)
print("\n--- تقرير أداء النموذج في كشف DME ---")
print(classification_report(y_test, y_pred))
'''

