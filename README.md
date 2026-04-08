# StatisticalModel

Questa è una raccolta di script Python per sperimentare modelli di serie storiche (ARMA/ARIMA/SARIMA/Theta/HWES) su dataset M3 mensile e altri file CSV presenti nella cartella.

**Installazione dipendenze**

Installare i pacchetti Python necessari (esempio):

```bash
python -m pip install --user pmdarima statsmodels pandas numpy matplotlib
```

**Dati**
- `M3C_monthly.CSV`: dataset principale (M3 monthly) usato negli script per estrarre serie temporali.
- `BoxJenkins.csv`, `FilRouge.csv`, `sarima_forecast.csv`: CSV aggiuntivi di input/output usati da alcuni script.

**Script principali**
**Script principali**
- `arima.py`: costruisce e valuta modelli ARIMA applicati a una singola serie estratta da `M3C_monthly.CSV`.
	- Output: stampa del sommario del modello, valori previsionali e metriche; opzionalmente salva grafici o risultati (dipende dalle impostazioni locali nello script).
- `ARMA.py`: costruisce modelli ARMA per analisi di processi stazionari.
	- Funzionalità principali: stima dei parametri AR e MA, valutazione diagnostica (ACF/PACF, residui), confronto di diversi ordini e calcolo di errori previsionali su hold-out.
	- Output: parametri stimati, diagnostica dei residui e metriche di performance.
- `Autoreg.py`: applica modelli autoregressivi semplici e regressioni su ritardi (lag regression).
	- Funzionalità principali: costruzione di regressori basati su lag, selezione del ritardo ottimale, fitting e previsione; utile per baseline o per confrontare con ARIMA/SARIMA.
	- Output: coefficienti, previsioni e metriche di valutazione.
- `sarima.py`: implementa modelli stagionali ARIMA (SARIMA) per serie con ciclicità nota (es. mensile, trimestrale).
	- Funzionalità principali: gestione della stagionalità (`m`), scelta di (p,d,q)(P,D,Q,m) — manuale o automatica — stima del modello e previsione stagionale.
	- Output: previsioni stagionali, eventuale salvataggio in `sarima_forecast.csv` e grafici di confronto tra train/test.
- `theta_HWES.py`: confronta ARIMA con Theta e Holt-Winters Exponential Smoothing (HWES).
	- Funzionalità principali: estrae la serie, stima ARIMA via `pmdarima`, calcola previsioni e intervalli di confidenza; stima HWES da `statsmodels` e ThetaModel (quando disponibile), confronta RMSE e genera grafici comparativi.
	- Output: valori previsionali per ciascun metodo, RMSE/MSE su test, e grafico con confronti e intervalli approssimati.
- `dm_test.py`: implementa il test di Diebold-Mariano per confrontare la precisione predittiva di due sequenze di previsioni.
	- Funzionalità principali: calcolo delle differenze di perdita (MSE o MAE), stima della statistica DM e p-value per verificare se una previsione è significativamente migliore dell'altra.


**Esempi di esecuzione**

```bash
# esegui ARIMA
python arima.py

# esegui confronto ARIMA / Theta / HWES
python theta_HWES.py

# esegui SARIMA
python sarima.py
```
