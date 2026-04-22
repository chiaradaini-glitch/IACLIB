import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold

benchmarksRootFolder = "benchmarks_results"
# benchmarkRunSession = "2024-05-07_11:54:30"

# benchmarkRunSession = "2024-05-16_11:13:45"
benchmarkRunSession = "2024-05-22_11:43:18"

# benchmarkRunSession = "test_2024-05-16_11:13:45"
# rmr_file = "test_raw_merged_reports_0.csv"
allruns_one_column_per_metric_file = "all_runs_filtered_merged_one_column_per_metric.csv"

dataFile = benchmarksRootFolder + '/run_' + benchmarkRunSession + '/' + allruns_one_column_per_metric_file
# Chargez vos données dans un DataFrame pandas
df = pd.read_csv(dataFile)
# print(df.head)
# df = orig_df.applymap(lambda x: pd.to_numeric(x, errors='coerce'))

# print(len(df.columns))
# Supprimez les valeurs manquantes
df.dropna(inplace=True)
# print(df.head())
# df = df.drop('_launch__grid_size', axis=1)
# df = df.drop('_launch__block_size', axis=1)


# 'group:memory__l2_cache_table_lts__t_sectors_aperture_sysmem_lookup_miss.sum',
# 'group:memory__l2_cache_table_lts__t_sectors_srcunit_tex_aperture_sysmem_lookup_miss.sum',
# 'group:memory__l2_cache_table_lts__t_sectors_srcunit_tex_aperture_sysmem_op_read_lookup_miss.sum',
# 'group:memory__l2_cache_table_lts__t_sectors_srcunit_tex_lookup_miss.sum',
# 'group:memory__l2_cache_table_lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum']

# df = df.drop('group:memory__l2_cache_table_lts__t_sectors_aperture_sysmem_lookup_miss.sum', axis=1)
# df = df.drop('group:memory__l2_cache_table_lts__t_sectors_srcunit_tex_aperture_sysmem_lookup_miss.sum', axis=1)
# df = df.drop('group:memory__l2_cache_table_lts__t_sectors_srcunit_tex_aperture_sysmem_op_read_lookup_miss.sum', axis=1)
# df = df.drop('group:memory__l2_cache_table_lts__t_sectors_srcunit_tex_lookup_miss.sum', axis=1)
# df = df.drop('group:memory__l2_cache_table_lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum', axis=1)

#####################################################################
# set your 'y' name here!!!
dependant_feature = 'group:memory__l2_cache_table_lts__t_sectors_lookup_miss.sum'
# dependant_feature = 'config_granularity'

print(len(df.columns))

# print(X.var(axis=0))
# exit()
#####################################################################
selector = VarianceThreshold(threshold=0.1)
# selector.fit(df)
selector.fit_transform(df)
const_cols = [c for c in df.columns if c not in df.columns[selector.get_support()]]
# print(const_cols)
df = df.drop(const_cols, axis=1)
print(len(df.columns))
# exit()
#####################################################################
# feature selection [cometic] - reorder feature for later display

df = df.reindex(sorted(df.columns), axis=1)

firstColumns = [dependant_feature]
idx = 0
for col in firstColumns:
    column_to_move = df.pop(col)
    df.insert(idx, col, column_to_move)
    idx+=1
# print(len(df.columns))

#####################################################################
# feature selection - setup train and test dataset parts
X = df.drop([dependant_feature] , axis=1)
y = df[dependant_feature]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(len(X_train.columns))
#####################################################################
# feature selection - cleanup too highly correlated features


def getColumns_between_correlation_thresholds(df, lowThreshold=-1.0, highThreshold=0.8):
    col_corr = set()
    corr = df.corr()
    # print(corr.shape)
    # print(corr.columns)
    for i in range(len(corr.columns)):
        # print("i:"+ str(i))
        for j in range(i):
            # print("j:"+ str(j))
            print("i:"+ str(i) + "   j:"+ str(j))
            val = corr.iloc[i,j]
            # print()
            # if (( val > lowThreshold ) and ( val < highThreshold )):
            if (( val > lowThreshold ) and ( val < highThreshold )):
                colname = corr.columns[i]
                col_corr.add(colname)
                # break
            # else:
                # print("rm: " + str(corr.columns[i]))
    return col_corr



def getColumns_between_correlation_thresholds_v2(df, lowThreshold=-1.0, highThreshold=0.8):
    # col_corr = set()
    col_corr = []
    corr = df.corr()
    # print(corr.shape)
    # print(corr.columns)
    for i in range(len(corr.columns)):
        correlated_colnames = []
        # print("i:"+ str(i))
        for j in range(i):
            # print("j:"+ str(j))
            # print("i:"+ str(i) + "   j:"+ str(j))
            val = corr.iloc[i,j]
            # print()
            if (( val < lowThreshold ) or ( val > highThreshold )):
            # if (( val > lowThreshold ) and ( val < highThreshold )):
                colname = corr.columns[i]
                # col_corr.add(colname)
                correlated_colnames.append(colname)
                # break
            # else:
                # print("rm: " + str(corr.columns[i]))
        col_corr.append(correlated_colnames)
    return col_corr

print("before correlation filtering: " + str(len(X_train.columns)))
# filtered_columns = getColumns_between_correlation_thresholds(X_train, lowThreshold=-1.0, highThreshold=0.9)
filtered_columns = getColumns_between_correlation_thresholds_v2(X_train, lowThreshold=-1.0, highThreshold=0.9)
# print("after correlation filtering: " + str(len(set(filtered_columns))))

# print(filtered_columns)
print()
# filtered_columns.remove('')
for c in filtered_columns:
    print(c)



# X_train = X_train.drop(filtered_columns, axis=1)
# X_test = X_test.drop(filtered_columns, axis=1)

# print(len(X_train.columns))
# print(X_train.head())
# print(X_test.head())
exit()

# df[pd.to_numeric(df['id'], errors='coerce').notnull()]
# df = df.T
# metrics = list(df)
# for metric in metrics:
#     print(metric)



import seaborn as sns
import matplotlib.pyplot as plt

# Calculez la matrice de corrélation
# corr_matrix = df.corr()
corr_matrix = X_train.corr()

# Affichez la matrice de corrélation à l'aide d'un heatmap seaborn
# plt.figure(figsize=(10, 8))
fig, ax = plt.subplots(figsize=(10, 10))
fig.subplots_adjust(bottom=0.3, left=0.3, top=0.95, right=0.99)
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax)
plt.tick_params(axis='both', which='major', labelsize=6)
plt.xticks(rotation=30, ha='right')
# plt.yticks(rotation=30, ha='right', va='top')
plt.title("Metrics correlation table")
plt.show()
# plt.show(block=False)

exit()

Xtest = [[2, 1, 32], [6,1,32]]





from sklearn.linear_model import LinearRegression

# Séparez vos données en ensembles d'entraînement et de test
# X = df['variable_indépendante_1', 'variable_indépendante_2']

# print(df)
# # X = df['config_granularity', 'config_numBlocks_x']
# X = df[['config_granularity', 'config_numBlocks_x']]
# exit()

# X = df[['config_granularity', 'config_numBlocks_x', 'config_numThreadsPerBlock_x' ]]
# y = df['group:memory__l2_cache_table_lts__t_sectors_lookup_miss.sum']

# X = df.drop(['group:memory__l2_cache_table_lts__t_sectors_lookup_miss.sum'] , axis=1)
# y = df[]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraînez votre modèle de régression linéaire
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

# Évaluez les performances de votre modèle
score_lr = model_lr.score(X_test, y_test)
print(f'Score de la régression linéaire : {score_lr}')






from sklearn.ensemble import RandomForestRegressor

# Entraînez votre modèle de forêt aléatoire
model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)

# Évaluez les performances de votre modèle
score_rf = model_rf.score(X_test, y_test)
print(f'Score de la forêt aléatoire : {score_rf}')







# for i in range(len(X)):
#     # print("X=%s, Expected=%s" % (X[i], y[i]))
#     # print("X=%s" % (X[i]))
#     print(X[i])
# print(X)
# print(y)



#######################################################
# example of training a final regression model
# from sklearn.linear_model import LinearRegression
# from sklearn.datasets import make_regression
# generate regression dataset
# X, y = make_regression(n_samples=100, n_features=2, noise=0.1, random_state=1)
# fit final model
model_lr = LinearRegression()
model_lr.fit(X, y)
score_model_lr = model_lr.score(X, y)
print("####### score_model_lr:")
print (score_model_lr)

# new instances where we do not know the answer
# Xnew, _ = make_regression(n_samples=3, n_features=3, noise=0.1, random_state=1)
# Xnew=[1 1   1]
# make a prediction
# yTest = model_lr.predict(Xtest)
# show the inputs and predicted outputs
# for i in range(len(Xtest)):
#  print("X=%s, Predicted=%s" % (Xtest[i], yTest[i]))





from sklearn.feature_selection import RFE
#######################################################
# from sklearn.linear_model import LogisticRegression

# df.head()
# df.info()

# # X = df.drop(['group:memory__l2_cache_table_lts__t_sectors_lookup_miss.sum'] , axis=1)
# # y = df['group:memory__l2_cache_table_lts__t_sectors_lookup_miss.sum']
# # X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
# X_train = X
# y_train = y
# print(X_train.shape)
# print(y_train.shape)
# print(X_test.shape)
# print(y_test.shape)

# model_logReg = LogisticRegression()

# model_logReg.fit(X_train, y_train)

# score_model_logReg = model_logReg.score(X_train, y_train)
# print("####### score_model_logReg:")
# print (score_model_logReg)


#######################################################
# model_rfe = RFE(estimator=model_lr, verbose=1)
model_rfe = RFE(estimator=model_rf, verbose=1)

model_rfe.fit(X, y)

mask = model_rfe.support_
print(mask)

reduced_X = X.loc[:, mask]
print(reduced_X.columns)

# corr_matrix = df.corr()

# # Affichez la matrice de corrélation à l'aide d'un heatmap seaborn
# # plt.figure(figsize=(10, 8))
# fig, ax = plt.subplots(figsize=(10, 10))
# fig.subplots_adjust(bottom=0.3, left=0.3, top=0.95, right=0.99)
# sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax)
# plt.tick_params(axis='both', which='major', labelsize=6)
# plt.xticks(rotation=30, ha='right')
# # plt.yticks(rotation=30, ha='right', va='top')
# plt.title("Metrics correlation table")
# plt.show()



