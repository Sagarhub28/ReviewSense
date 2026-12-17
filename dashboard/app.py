import requests, streamlit as st
st.set_page_config(page_title='ReviewSense', page_icon='💬')
api = st.sidebar.text_input('API URL', 'http://api:8000')
st.title('💬 ReviewSense — Sentiment Analysis')
try:
    status = requests.get(api+'/health', timeout=3).json()
    st.success('Model ready' if status['model_loaded'] else 'API ready; train model to enable predictions')
except requests.RequestException:
    st.error('Cannot connect to API')
tab1, tab2 = st.tabs(['Single review','Batch reviews'])
with tab1:
    text = st.text_area('Review text')
    if st.button('Analyze', type='primary'):
        if text.strip():
            try:
                r = requests.post(api+'/predict', json={'text':text}, timeout=30); r.raise_for_status(); data=r.json()
                st.metric('Sentiment', data['sentiment'].upper()); st.metric('Confidence', f"{data['confidence']:.1%}")
                st.progress(data['positive_probability'])
            except requests.RequestException as e: st.error(str(e))
        else: st.warning('Enter review text')
with tab2:
    lines = st.text_area('One review per line')
    if st.button('Analyze batch'):
        texts = [x.strip() for x in lines.splitlines() if x.strip()]
        if not texts or len(texts)>100: st.warning('Enter 1–100 reviews')
        else:
            try:
                r=requests.post(api+'/batch_predict',json={'texts':texts},timeout=60); r.raise_for_status(); st.dataframe(r.json()['predictions'])
            except requests.RequestException as e: st.error(str(e))
