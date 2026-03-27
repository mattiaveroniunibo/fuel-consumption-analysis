import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
import scipy.stats as stats
from sklearn import metrics

# STEP 1: Selezionare e caricare il dataset
dati = pd.read_csv("MY2022 Fuel Consumption Ratings.csv", encoding='utf-8')

# Stampiamo colonne dataset
print()
print("Info dataset: ")
print(dati.info())

# Stampiamo le prime righe del dataset
print(dati.head())

# STEP 2: Pre-Processing
# rimozione colonne inutili
dati = dati.drop(columns=["Transmission", "Fuel Consumption(Comb (mpg))", "Model Year"])
print(dati.info())

# Rimozione NaN
dati = dati.dropna()
print()
print("Info dataset dopo rimozione NaN: ")
print(dati.info())

# Controlliamo i descrittori statistici delle variabili numeriche per poter capire se ci sono valori fuori soglia
print(dati.describe())

# Selezioniamo solo le variabili numeriche per analisi correlazione
dati_numerici = dati.select_dtypes(include=[np.number])

# Utilizzo boxplot per visualizzazione migliore
for colonna in dati_numerici.columns:
    plt.figure(figsize=(10, 4))
    sns.boxplot(data=dati_numerici, y=colonna)
    plt.title(f'Distribuzione di {colonna}')
    plt.show()

# STEP 3: Exploratory Data Analysis (EDA)
# Matrice di correlazione
matrice_correlazione = dati_numerici.corr()

# Visualizziamo la matrice di correlazione
plt.figure(figsize=(12, 8))
sns.heatmap(matrice_correlazione, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Matrice di Correlazione - MY2022 Fuel Consumption Dataset')
plt.show()

# Analisi univariate istogrammi delle variabili numeriche
dati_numerici.hist(bins=30, figsize=(20, 15), color='blue', edgecolor='black')
plt.suptitle('Istogrammi delle variabili numeriche')
plt.show()

# Analisi bivariate scatter plot tra variabili fortemente correlate
# Selezioniamo le coppie con correlazione più alta
coppie_alta_correlazione = [('Fuel Consumption(Comb (L/100 km))', 'CO2 Emissions(g/km)')]

# Visualizziamo gli scatter plot selezionati
for (var1, var2) in coppie_alta_correlazione:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=dati_numerici, x=var1, y=var2)
    plt.title(f'Scatter plot tra {var1} e {var2}')
    plt.xlabel(var1)
    plt.ylabel(var2)
    plt.show()

# Analisi multivariata pair plot per la visualizzazione delle relazioni bivariate
# Qui verrano selezionate le variabili con la correlazione più alta oltre a "CO2 Emissions(g/km)"
target_per_correlazione = 'CO2 Emissions(g/km)'
correlazioni = matrice_correlazione[target_per_correlazione].abs().sort_values(ascending=False)
soglia_correlazione = 0.8

# Variabili rilevanti incluse tutte le variabili sopra soglia per analisi completa
# (non applico filtri manuali per evitare bias nella selezione)
variabili_rilevanti = [var for var in correlazioni.index if correlazioni[var] > soglia_correlazione]
if target_per_correlazione not in variabili_rilevanti:
    variabili_rilevanti.append(target_per_correlazione)

# Creiamo il pair plot
if len(variabili_rilevanti) > 1:
    sns.pairplot(dati_numerici[variabili_rilevanti])
    plt.suptitle('Pair Plot delle Variabili Numeriche Rilevanti', y=1.02)
    plt.show()

# STEP 4: Splitting
# Definire le feature e il target (X) (y)
target = 'CO2 Emissions(g/km)'
X = dati_numerici.drop(columns=[target])  # IMPORTANTE: rimuovo il target dalle features
y = dati_numerici[target]

# Divido il dataset in 70% training, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"Training set: {X_train.shape[0]} campioni")
print(f"Validation set: {X_val.shape[0]} campioni")
print(f"Test set: {X_test.shape[0]} campioni")

# STEP 5: Regressione
# Prima regressione: Fuel Consumption vs CO2 Emissions
var1, var2 = 'Fuel Consumption(Comb (L/100 km))', 'CO2 Emissions(g/km)'
X_reg = dati_numerici[[var1]].values.reshape(-1, 1)
y_reg = dati_numerici[var2].values

# Creo il modello di regressione lineare
modello_regressione = LinearRegression()
modello_regressione.fit(X_reg, y_reg)

# Predizioni
y_pred = modello_regressione.predict(X_reg)

# Coefficienti della regressione
coefficiente = modello_regressione.coef_[0]
intercetta = modello_regressione.intercept_

# Calcolo del coefficiente di determinazione R^2
r2 = modello_regressione.score(X_reg, y_reg)

# Calcolo del Mean Squared Error (MSE)
mse = mean_squared_error(y_reg, y_pred)

# Analisi di normalità dei residui
residui = y_reg - y_pred
plt.figure(figsize=(10, 6))
sns.histplot(residui, kde=True, stat="density")
plt.title(f'Analisi di normalità dei residui per {var1} vs {var2}')
plt.xlabel('Residui')
plt.ylabel('Densità')
plt.show()

# Visualizziamo i risultati della regressione
plt.figure(figsize=(10, 6))
plt.scatter(X_reg, y_reg, color='blue', label='Dati', alpha=0.5)
plt.plot(X_reg, y_pred, color='red', linewidth=2, label='Retta di regressione')
plt.title(f'Regressione Lineare tra {var1} e {var2}')
plt.xlabel(var1)
plt.ylabel(var2)
plt.legend()
plt.show()

print()
print(f"Regressione tra {var1} e {var2}:")
print(f"Coefficiente: {coefficiente}")
print(f"Intercetta: {intercetta}")
print(f"R^2: {r2}")
print(f"MSE: {mse}")
print("\n")

# Salviamo l'R² della prima regressione
r2_prima_regressione = r2

# Seconda regressione: CO2 Emissions vs CO2 Rating
var1, var2 = 'CO2 Emissions(g/km)', 'CO2 Rating'
X_reg = dati_numerici[[var1]].values.reshape(-1, 1)
y_reg = dati_numerici[var2].values

# Creiamo il modello di regressione lineare
modello_regressione = LinearRegression()
modello_regressione.fit(X_reg, y_reg)

# Predizioni
y_pred = modello_regressione.predict(X_reg)

# Coefficienti della regressione
coefficiente = modello_regressione.coef_[0]
intercetta = modello_regressione.intercept_

# Calcolo del coefficiente di determinazione R^2
r2 = modello_regressione.score(X_reg, y_reg)

# Calcolo del Mean Squared Error (MSE)
mse = mean_squared_error(y_reg, y_pred)

# Analisi di normalità dei residui
residui = y_reg - y_pred
plt.figure(figsize=(10, 6))
sns.histplot(residui, kde=True, stat="density")
plt.title(f'Analisi di normalità dei residui per {var1} vs {var2}')
plt.xlabel('Residui')
plt.ylabel('Densità')
plt.show()

# Visualizziamo i risultati della regressione
plt.figure(figsize=(10, 6))
plt.scatter(X_reg, y_reg, color='blue', label='Dati', alpha=0.5)
plt.plot(X_reg, y_pred, color='red', linewidth=2, label='Retta di regressione')
plt.title(f'Regressione Lineare tra {var1} e {var2}')
plt.xlabel(var1)
plt.ylabel(var2)
plt.legend()
plt.show()

print()
print(f"Regressione tra {var1} e {var2}:")
print(f"Coefficiente: {coefficiente}")
print(f"Intercetta: {intercetta}")
print(f"R^2: {r2}")
print(f"MSE: {mse}")
print("\n")

# Salviamo l'R² della seconda regressione
r2_seconda_regressione = r2

# STEP 6: Addestramento del Modello - Classificazione con Regressione Logistica e SVM
# Trasformazione del target in binario
# Classifichiamo le emissioni CO2 sopra o sotto la media
y_binary = (y > y.mean()).astype(int)
print(f"Distribuzione classi: Classe 0: {(y_binary == 0).sum()}, Classe 1: {(y_binary == 1).sum()}")

# Utilizza i set di training, validation e test che sono definiti
X_train, X_temp, y_train, y_temp = train_test_split(X, y_binary, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Selezioniamo due feature per la visualizzazione
# IMPORTANTE: Prendiamo le 2 feature più correlate con il target SOLO dalle features (non dal dataset completo)
correlazioni_con_target_solo_features = X.corrwith(pd.Series(y_binary, index=X.index)).abs().sort_values(ascending=False)
top_features = correlazioni_con_target_solo_features.head(2).index.tolist()

col1, col2 = top_features[0], top_features[1]

X_train_2d = X_train[[col1, col2]]
X_val_2d = X_val[[col1, col2]]
X_test_2d = X_test[[col1, col2]]

# Controlli e pulizia dati
X_train_2d = X_train_2d.replace([np.inf, -np.inf], np.nan).dropna()
y_train_clean = y_train.loc[X_train_2d.index]
X_val_2d = X_val_2d.replace([np.inf, -np.inf], np.nan).dropna()
y_val_clean = y_val.loc[X_val_2d.index]
X_test_2d = X_test_2d.replace([np.inf, -np.inf], np.nan).dropna()
y_test_clean = y_test.loc[X_test_2d.index]

# Scaling - importante per SVM
scaler = StandardScaler()
X_train_2d_scaled = scaler.fit_transform(X_train_2d)
X_val_2d_scaled = scaler.transform(X_val_2d)
X_test_2d_scaled = scaler.transform(X_test_2d)

# Addestramento del modello di Regressione Logistica sul training set
print("Addestrando Regressione Logistica...")
logistic_model = LogisticRegression(max_iter=1000, class_weight='balanced')
logistic_model.fit(X_train_2d_scaled, y_train_clean)

# Predizioni sul validation set
y_val_pred_log = logistic_model.predict(X_val_2d_scaled)

# Valutazione del modello di Regressione Logistica sul validation set
print()
print("Valutazione del modello di Regressione Logistica (Validation Set):")
print(f"Accuracy: {accuracy_score(y_val_clean, y_val_pred_log)}")
print(classification_report(y_val_clean, y_val_pred_log, zero_division=0))

# Matrice di Confusione per Regressione Logistica sul validation set
conf_matrix_log_val = metrics.confusion_matrix(y_val_clean, y_val_pred_log)
cm_display_log_val = metrics.ConfusionMatrixDisplay(confusion_matrix=conf_matrix_log_val, display_labels=[False, True])
cm_display_log_val.plot()
plt.title('Matrice di Confusione - Regressione Logistica (Validation Set)')
plt.show()

# Addestramento del modello SVM con kernel lineare sul training set
print("Addestrando SVM lineare...")
modello_svm_linear = SVC(kernel='linear', C=1, class_weight='balanced')
modello_svm_linear.fit(X_train_2d_scaled, y_train_clean)

# Predizioni sul validation set
y_val_pred_svm_linear = modello_svm_linear.predict(X_val_2d_scaled)

# Valutazione del modello SVM con kernel lineare sul validation set
print()
print("Valutazione del modello SVM con kernel lineare (Validation Set):")
print(f"Accuracy: {accuracy_score(y_val_clean, y_val_pred_svm_linear)}")
print(classification_report(y_val_clean, y_val_pred_svm_linear))

# Matrice di Confusione per SVM con kernel lineare sul validation set
conf_matrix_svm_linear_val = metrics.confusion_matrix(y_val_clean, y_val_pred_svm_linear)
cm_display_svm_linear_val = metrics.ConfusionMatrixDisplay(confusion_matrix=conf_matrix_svm_linear_val, display_labels=[False, True])
cm_display_svm_linear_val.plot()
plt.title('Matrice di Confusione - SVM con kernel lineare (Validation Set)')
plt.show()

# Addestramento del modello SVM con kernel RBF sul training set
print("Addestrando SVM RBF...")
modello_svm_rbf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')
modello_svm_rbf.fit(X_train_2d_scaled, y_train_clean)

# Predizioni sul validation set
y_val_pred_svm_rbf = modello_svm_rbf.predict(X_val_2d_scaled)

# Valutazione del modello SVM con kernel RBF sul validation set
print()
print("Valutazione del modello SVM con kernel RBF (Validation Set):")
print(f"Accuracy: {accuracy_score(y_val_clean, y_val_pred_svm_rbf)}")
print(classification_report(y_val_clean, y_val_pred_svm_rbf))

# Matrice di Confusione per SVM con kernel RBF sul validation set
conf_matrix_svm_rbf_val = metrics.confusion_matrix(y_val_clean, y_val_pred_svm_rbf)
cm_display_svm_rbf_val = metrics.ConfusionMatrixDisplay(confusion_matrix=conf_matrix_svm_rbf_val, display_labels=[False, True])
cm_display_svm_rbf_val.plot()
plt.title('Matrice di Confusione - SVM con kernel RBF (Validation Set)')
plt.show()

# Visualizzazione delle previsioni di classificazione per SVM con kernel lineare
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_val_2d_scaled[:, 0], y=X_val_2d_scaled[:, 1], hue=y_val_pred_svm_linear, palette='coolwarm', marker='s', alpha=0.7)
plt.title('Grafico di separazione e Classificazione con SVM (kernel lineare)')
plt.xlabel(col1)
plt.ylabel(col2)
plt.legend(title='Classe', loc='upper left')

# Creazione della griglia per la visualizzazione della decision boundary
h = 0.1
x_min, x_max = X_val_2d_scaled[:, 0].min() - 1, X_val_2d_scaled[:, 0].max() + 1
y_min, y_max = X_val_2d_scaled[:, 1].min() - 1, X_val_2d_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

Z = modello_svm_linear.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.show()

# Visualizzazione delle previsioni di classificazione per SVM con kernel RBF
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_val_2d_scaled[:, 0], y=X_val_2d_scaled[:, 1], hue=y_val_pred_svm_rbf, palette='coolwarm', marker='s', alpha=0.7)
plt.title('Grafico di separazione e Classificazione con SVM (kernel RBF)')
plt.xlabel(col1)
plt.ylabel(col2)
plt.legend(title='Classe', loc='upper left')

# Creazione della griglia per la visualizzazione della decision boundary
Z = modello_svm_rbf.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.show()

# STEP 7: Hyperparameter Tuning
# Definiamo la griglia di parametri per SVM
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['linear', 'rbf']
}

# Configura la Grid Search con la validazione incrociata
grid_search = GridSearchCV(SVC(class_weight='balanced'), param_grid, refit=True, verbose=2, cv=5, n_jobs=-1)

# Esegue la Grid Search sul training set
grid_search.fit(X_train_2d_scaled, y_train_clean)

# Mostra i migliori iperparametri trovati
print(f"I migliori iperparametri sono: {grid_search.best_params_}")

# Valuta il modello ottimale sul validation set
best_svm_model = grid_search.best_estimator_
y_val_pred_best_svm = best_svm_model.predict(X_val_2d_scaled)

print()
print("Valutazione del modello ottimizzato SVM (Validation Set):")
print(f"Accuracy: {accuracy_score(y_val_clean, y_val_pred_best_svm)}")
print(classification_report(y_val_clean, y_val_pred_best_svm))

# Matrice di Confusione per SVM ottimizzato sul validation set
conf_matrix_best_svm_val = metrics.confusion_matrix(y_val_clean, y_val_pred_best_svm)
cm_display_best_svm_val = metrics.ConfusionMatrixDisplay(confusion_matrix=conf_matrix_best_svm_val, display_labels=[False, True])
cm_display_best_svm_val.plot()
plt.title('Matrice di Confusione - SVM Ottimizzato (Validation Set)')
plt.show()

# STEP 8: Valutazione della Performance
# Valutazione finale sul test set
y_test_pred_best_svm = best_svm_model.predict(X_test_2d_scaled)
print()
print("Valutazione finale del modello ottimizzato SVM sul test set:")
print(f"Accuracy: {accuracy_score(y_test_clean, y_test_pred_best_svm)}")
print(classification_report(y_test_clean, y_test_pred_best_svm))

# Matrice di Confusione finale per SVM ottimizzato sul test set
conf_matrix_test_best_svm = metrics.confusion_matrix(y_test_clean, y_test_pred_best_svm)
cm_display_test_best_svm = metrics.ConfusionMatrixDisplay(confusion_matrix=conf_matrix_test_best_svm, display_labels=[False, True])
cm_display_test_best_svm.plot()
plt.title('Matrice di Confusione - SVM Ottimizzato (Test Set)')
plt.show()

# STEP 9: Studio statistico sui risultati della valutazione
# Ripetiamo l'addestramento e il testing k volte (con k = 10) per valutare la robustezza del modello
k = 10
accuratezze = []

# Usare i migliori parametri trovati nel punto 7 per il modello
best_params_cv = grid_search.best_params_

for i in range(k):
    X_train_cv, X_test_cv, y_train_cv, y_test_cv = train_test_split(X, y_binary, test_size=0.2, random_state=i)
    
    # Usa le stesse feature del modello principale
    X_train_cv_2d = X_train_cv[[col1, col2]]
    X_test_cv_2d = X_test_cv[[col1, col2]]
    
    # Scaling
    scaler_cv = StandardScaler()
    X_train_cv_2d_scaled = scaler_cv.fit_transform(X_train_cv_2d)
    X_test_cv_2d_scaled = scaler_cv.transform(X_test_cv_2d)
    
    modello_svm = SVC(class_weight='balanced', **best_params_cv)
    modello_svm.fit(X_train_cv_2d_scaled, y_train_cv)
    predizioni = modello_svm.predict(X_test_cv_2d_scaled)
    acc = accuracy_score(y_test_cv, predizioni)
    accuratezze.append(acc)

# Analisi statistica descrittiva delle metriche di errore
accuratezze = np.array(accuratezze)
media_acc = np.mean(accuratezze)
std_acc = np.std(accuratezze)
intervallo_confidenza = stats.norm.interval(0.95, loc=media_acc, scale=std_acc/np.sqrt(k))

print()
print(f"Media Accuracy: {media_acc}")
print(f"Deviazione Standard: {std_acc}")
print(f"Intervallo di Confidenza al 95%: {intervallo_confidenza}")

# Istogramma e boxplot delle accuratezze
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(accuratezze, bins=10, edgecolor='black')
plt.title('Distribuzione delle Accuratezze')
plt.xlabel('Accuracy')
plt.ylabel('Frequenza')

plt.subplot(1, 2, 2)
plt.boxplot(accuratezze, vert=False)
plt.title('Boxplot delle Accuratezze')
plt.xlabel('Accuracy')

plt.tight_layout()
plt.show()

# Riepilogo finale del progetto
print("\n=== PROGETTO MY2022 FUEL CONSUMPTION COMPLETATO ===")
print(f"Dataset processato: {len(dati_numerici)} campioni")
print(f"Variabili numeriche utilizzate: {len(dati_numerici.columns)}")

print("\nRisultati delle regressioni:")
print(f"- Prima regressione (Fuel Consumption vs CO2): R² = {r2_prima_regressione:.3f}")
print(f"- Seconda regressione (CO2 vs CO2 Rating): R² = {r2_seconda_regressione:.3f}")

print(f"\nClassificazione:")
print(f"- Feature utilizzate: {col1}, {col2}")
print(f"- Modello finale: SVM con parametri {best_params_cv}")
print(f"- Accuracy media: {media_acc:.3f} ± {std_acc:.3f}")
print(f"- Intervallo di confidenza 95%: [{intervallo_confidenza[0]:.3f}, {intervallo_confidenza[1]:.3f}]")

print("\nTutti i 9 step del progetto sono stati completati")