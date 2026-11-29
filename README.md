# UXInsight
Musfirah Qadeer — Registration 101 | AIC354, COMSATS Lahore

Multi-label UX feedback classification using TF-IDF, Logistic Regression, Linear SVM and Complement Naive Bayes. The notebook is executed with real outputs. The original dataset and saved pipelines are included. No pretrained transformer is used.

## Run locally
Use Python 3.11 or 3.12. From this folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```
No retraining is needed. To reproduce training, install requirements-train.txt and run the notebook or `python train.py`.

## Deploy on Streamlit Community Cloud
1. Extract this ZIP. Create a GitHub repository named UXInsight.
2. Upload the contents of the UXInsight folder to the repository root, including artifacts, data, .streamlit/config.toml, app.py and requirements.txt. Do not upload the ZIP alone.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Create an app from the repository, select main branch and app.py as the entry point. Choose Python 3.12 in advanced settings if available.
5. Deploy and test single feedback, CSV upload and model comparison.
6. Copy the actual public URL into the top markdown cell of UXInsight.ipynb and submit the updated notebook, dataset and models.

## Verification and limitations
Notebook training and evaluation executed locally; saved models tested on the full held-out partition. Streamlit is not installed in the execution environment, so browser runtime and cloud deployment are not verified. The written assignment permits feature extraction; confirm any separate verbal pretrained-model requirement with the instructor. Dataset source: https://zenodo.org/records/22370774 — review source terms before publishing the original data publicly. The app only needs artifacts, app.py, requirements.txt and .streamlit for inference; keep the dataset private if redistribution is restricted.
