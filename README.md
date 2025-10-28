Model helper scripts

- `train_models.py` - trains a small RandomForestRegressor on the dataset and writes `saved_model/model.joblib` and `saved_model/encoder.joblib`.
- `predict.py` - loads saved model and encoder and runs predictions on `dataset/testData.csv` (first 20 rows).

To train locally (from project root):

```cmd
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r model\requirements.txt
python model\train_models.py
python model\predict.py
```

