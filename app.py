import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
A=Path(__file__).resolve().parent/'artifacts'
st.set_page_config(page_title='UXInsight',page_icon='🔎',layout='wide')
labels=json.loads((A/'labels.json').read_text())
metrics=pd.DataFrame(json.loads((A/'metrics.json').read_text())).T
validation=pd.DataFrame(json.loads((A/'validation_metrics.json').read_text())).T
models=list(metrics.index)
best=validation.micro_f1.idxmax()
@st.cache_resource
def load(name):
    return joblib.load(A/(name+'.joblib'))
def predict(texts,name):
    return load(name).predict(texts)
st.title('UXInsight')
st.markdown('### Understand users. Discover friction. Improve experiences.')
st.caption('Multi-label feedback analysis · TF-IDF and supervised machine learning')
a,b,c=st.columns(3)
a.metric('Corpus reviews','10,011'); b.metric('UX aspects',len(labels)); c.metric('Selected model test F1',f'{metrics.loc[best,"micro_f1"]:.1%}')
name=st.sidebar.selectbox('Analysis model',models,index=models.index(best))
st.sidebar.caption('Default model selected using validation Micro F1.')
a,b,c=st.tabs(['Feedback analyzer','Bulk insights','Model comparison'])
with a:
    text=st.text_area('User feedback',height=150,placeholder='The app keeps crashing and takes too long to load.')
    if st.button('Analyze feedback',type='primary'):
        if not text.strip(): st.warning('Enter feedback first.')
        else:
            row=predict([text.strip()],name)[0]
            found=[l for l,v in zip(labels,row) if v]
            st.subheader('Detected UX aspects')
            if found:
                for label in found: st.success(label.title())
            else: st.info('No category detected.')
            st.dataframe(pd.DataFrame({'UX aspect':labels,'Detected':['Yes' if v else 'No' for v in row]}),hide_index=True,use_container_width=True)
with b:
    f=st.file_uploader('Upload a CSV of feedback',type='csv')
    if f:
        try: d=pd.read_csv(f)
        except Exception as e: st.error(f'Unable to read CSV: {e}'); d=None
        if d is not None and not d.empty:
            col=st.selectbox('Feedback column',d.columns)
            if st.button('Analyze CSV',type='primary'):
                valid=d[col].fillna('').astype(str).str.strip().ne('')
                out=d.copy()
                for label in labels: out['UX: '+label]=pd.NA
                if valid.any():
                    pred=predict(d.loc[valid,col].astype(str).tolist(),name)
                    out.loc[valid,['UX: '+l for l in labels]]=pred
                    st.metric('Reviews analyzed',int(valid.sum()))
                    st.bar_chart(pd.Series(pred.sum(axis=0),index=labels))
                    st.dataframe(out,use_container_width=True)
                    st.download_button('Export results',out.to_csv(index=False),'ux-results.csv','text/csv')
                else: st.warning('No nonempty feedback found.')
with c:
    st.subheader('Held-out test results')
    st.caption('All models evaluated on the same test partition. Higher F1 is better; lower Hamming loss is better.')
    st.bar_chart(metrics[['micro_f1','macro_f1']])
    st.dataframe(metrics.round(4),use_container_width=True)
    details=json.loads((A/'details.json').read_text())
    st.subheader('Per-category performance')
    st.dataframe(pd.DataFrame(details[name]['report']).T.loc[labels].round(3),use_container_width=True)
