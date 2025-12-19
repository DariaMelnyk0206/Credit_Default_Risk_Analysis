**Home Credit Default Risk**

https://www.kaggle.com/competitions/home-credit-default-risk

*EDA*
- analyzed the data volume, missing values and duplicates
<img width="469" height="672" alt="image" src="https://github.com/user-attachments/assets/66fed77c-e37f-43eb-bdb9-80e6a6234501" />

- divided the data into categorical, numarical and boolean
- processed missing values (dropped 29 columns with many missings; filled in with mean value for numerical, mode for categorical and boolean)
- analyzed the distribution of data
- processed quasi-constants

Low variance features dropped: 11

- analyzed correlations, remove strongly correlated ones

Dropped highly correlated: 16

- after analysis, the number of selected features is 64


*Classification*
- divided the data into training and validation sets
- used LightGBM, a gradient boosting algorithm, for classification
- evaluated the trained model using the ROC-AUC metric

Validation ROC-AUC: 0.7575

*Result*

<img width="223" height="80" alt="image" src="https://github.com/user-attachments/assets/b4a9904f-519a-44ad-908c-23910554c282" />
